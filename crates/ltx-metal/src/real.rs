//! The macOS implementation: [`Metal`] on Apple's Metal API via the `metal`
//! crate. Ported from `ltx-wgpu`'s dispatch layer line by line — same params,
//! bindings, grids and row-chunking — with Metal's own submission model:
//! one lazy command buffer + compute encoder, committed every [`BATCH`]
//! dispatches, `StorageModeShared` buffers the host reads and writes
//! directly.

use crate::shaders;
use crate::{MBuf, MVsa, MWeight, MetalError, MetalOptions, Quant};
use ltx_core::backend::{
    Act, Backend, BoxRows, Conv1dShape, Conv3dShape, ConvEpilogue, ConvShape, ConvT1dShape,
    FlowStep, Gate, HeadNorm, Modulation, Pad, Rope, Snake,
};
use ltx_core::quant::{Mxfp8, Nvfp4, Q4, Q4Packed, Q8};
use ltx_core::vsa::VsaSpec;
use metal::{
    CommandBuffer, CommandQueue, CompileOptions, ComputeCommandEncoder, ComputePipelineState,
    Device, MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

/// Threadgroup memory `flash3.metal` declares (vec4 panels, S tile, partial
/// max / sum, row state, row tokens, the any-key flag).
const FLASH_SHARED: u64 = 512 * 16 + 4160 * 4 + 2 * 256 * 4 + 5 * 64 * 4 + 4;
/// Threadgroup memory `vsa_coarse.metal` declares (scores + keep flags +
/// reduction).
const COARSE_SHARED: u64 = 4096 * 4 + 128 * 4 + 256 * 4 + 4;
const MAX_TILES: usize = 4096;
/// Submit after this many recorded dispatches.
const BATCH: usize = 64;
/// Max threadgroups per dispatch dimension.
const MAX_DIM: u32 = 65535;

struct Pending {
    cmdbuf: Option<CommandBuffer>,
    enc: Option<ComputeCommandEncoder>,
    n: usize,
}

struct Inner {
    device: Device,
    queue: CommandQueue,
    pipelines: Mutex<HashMap<String, ComputePipelineState>>,
    dummy: MBuf,
    max_binding: Option<u64>,
    linear4: bool,
    flash_ok: bool,
    coarse_ok: bool,
    pending: Mutex<Pending>,
    last: Mutex<Option<CommandBuffer>>,
}

pub struct Metal {
    inner: Arc<Inner>,
}

impl Metal {
    pub fn new() -> Result<Self, MetalError> {
        Self::with_options(MetalOptions::from_env())
    }

    pub fn with_options(opts: MetalOptions) -> Result<Self, MetalError> {
        let device = Device::system_default().ok_or_else(|| {
            MetalError("no Metal device (Metal requires macOS / Apple Silicon)".into())
        })?;
        let queue = device.new_command_queue();
        let tgm = device.max_threadgroup_memory_length();
        let dummy = MBuf {
            buf: Arc::new(device.new_buffer(16, MTLResourceOptions::StorageModeShared)),
            len: 4,
        };
        Ok(Self {
            inner: Arc::new(Inner {
                device,
                queue,
                pipelines: Mutex::new(HashMap::new()),
                dummy,
                max_binding: opts.max_binding,
                linear4: opts.linear != 3,
                flash_ok: tgm >= FLASH_SHARED,
                coarse_ok: tgm >= COARSE_SHARED,
                pending: Mutex::new(Pending {
                    cmdbuf: None,
                    enc: None,
                    n: 0,
                }),
                last: Mutex::new(None),
            }),
        })
    }

    /// The device's name, for [`Backend::name`].
    pub fn device_name(&self) -> String {
        self.inner.device.name().to_string()
    }

    fn pipeline(&self, key: &str, src: impl FnOnce() -> String) -> ComputePipelineState {
        let mut map = self.inner.pipelines.lock().unwrap();
        if let Some(p) = map.get(key) {
            return p.clone();
        }
        let body = src();
        let code = format!("{}\n{}", shaders::COMMON, body);
        let opts = CompileOptions::new();
        let lib = self
            .inner
            .device
            .new_library_with_source(&code, &opts)
            .unwrap_or_else(|e| panic!("metal: compile {key}: {e}"));
        let fun = lib
            .get_function("main_", None)
            .unwrap_or_else(|e| panic!("metal: function main_ in {key}: {e}"));
        let p = self
            .inner
            .device
            .new_compute_pipeline_state_with_function(&fun)
            .unwrap_or_else(|e| panic!("metal: pipeline {key}: {e}"));
        map.insert(key.to_string(), p.clone());
        p
    }

    /// Bytes one storage binding may cover; larger activations are bound as
    /// row sub-ranges by the ops that touch them.
    fn max_binding_bytes(&self) -> u64 {
        let dev = self.inner.device.max_buffer_length();
        match self.inner.max_binding {
            Some(v) => v.min(dev),
            None => dev,
        }
    }

    /// Rows per chunk so that `rows × width × 4` bytes (plus the alignment
    /// remainder) fit one binding, for the widest of the given widths.
    fn row_chunk(&self, widths: &[usize]) -> usize {
        let lim = self.max_binding_bytes() as usize;
        let wmax = widths.iter().copied().max().unwrap_or(1).max(1);
        (lim.saturating_sub(256) / (wmax * 4)).max(1)
    }

    /// A binding covering elements `[start, start + len)`: the byte range,
    /// aligned down to Metal's 256-byte buffer-offset alignment, and the
    /// element offset of `start` inside it.
    fn sub_range(&self, start: usize, len: usize) -> ((u64, u64), usize) {
        let align = 256usize;
        let bytes = start * 4;
        let off = bytes - bytes % align;
        let rem = (bytes - off) / 4;
        ((off as u64, ((rem + len) * 4) as u64), rem)
    }

    /// `n` threadgroups as a (x, y) grid within the per-dimension limit.
    fn grid(n: usize) -> (u32, u32, u32) {
        let n = n.max(1) as u32;
        if n <= MAX_DIM {
            (n, 1, 1)
        } else {
            let y = n.div_ceil(MAX_DIM);
            (n.div_ceil(y), y, 1)
        }
    }

    /// (y, z) threadgroup counts for `m` 64-row tiles.
    fn mgrid(m: usize) -> (u32, u32) {
        let mt = m.div_ceil(64) as u32;
        if mt <= MAX_DIM {
            (mt.max(1), 1)
        } else {
            let z = mt.div_ceil(MAX_DIM);
            (mt.div_ceil(z), z)
        }
    }

    fn upload_u32_buf(&self, data: &[u32]) -> MBuf {
        let data = if data.is_empty() { &[0u32][..] } else { data };
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let buf = self.inner.device.new_buffer_with_data(
            bytes.as_ptr() as *const c_void,
            bytes.len() as u64,
            MTLResourceOptions::StorageModeShared,
        );
        MBuf {
            buf: Arc::new(buf),
            len: data.len(),
        }
    }

    fn dispatch(
        &self,
        pipe: &ComputePipelineState,
        params: &[u32],
        bufs: &[&MBuf],
        groups: (u32, u32, u32),
        threads: (u32, u32, u32),
    ) {
        let full: Vec<(&MBuf, Option<(u64, u64)>)> = bufs.iter().map(|b| (*b, None)).collect();
        self.dispatch_ranges(pipe, params, &full, groups, threads);
    }

    /// `dispatch` where a buffer may be bound as a byte sub-range `(offset, size)`.
    fn dispatch_ranges(
        &self,
        pipe: &ComputePipelineState,
        params: &[u32],
        bufs: &[(&MBuf, Option<(u64, u64)>)],
        groups: (u32, u32, u32),
        threads: (u32, u32, u32),
    ) {
        let mut pend = self.inner.pending.lock().unwrap();
        if pend.enc.is_none() {
            let cb = self.inner.queue.new_command_buffer().to_owned();
            let enc = cb.new_compute_command_encoder().to_owned();
            pend.cmdbuf = Some(cb);
            pend.enc = Some(enc);
        }
        let enc: &metal::ComputeCommandEncoderRef = pend.enc.as_ref().unwrap();
        enc.set_compute_pipeline_state(pipe);
        let mut words = [0u32; 32];
        let n = params.len().min(32);
        words[..n].copy_from_slice(&params[..n]);
        enc.set_bytes(0, 128, words.as_ptr() as *const c_void);
        for (i, (b, range)) in bufs.iter().enumerate() {
            let off = range.map_or(0, |(o, _)| o);
            enc.set_buffer((i + 1) as u64, Some(&*b.buf), off);
        }
        enc.dispatch_thread_groups(
            MTLSize::new(groups.0 as u64, groups.1 as u64, groups.2 as u64),
            MTLSize::new(threads.0 as u64, threads.1 as u64, threads.2 as u64),
        );
        pend.n += 1;
        if pend.n >= BATCH {
            let enc = pend.enc.take().unwrap();
            let cb = pend.cmdbuf.take().unwrap();
            pend.n = 0;
            drop(pend);
            enc.end_encoding();
            cb.commit();
            *self.inner.last.lock().unwrap() = Some(cb);
        }
    }

    /// End the pending encoder (if any) and submit it.
    fn flush(&self) {
        let mut pend = self.inner.pending.lock().unwrap();
        let enc = pend.enc.take();
        let cb = pend.cmdbuf.take();
        pend.n = 0;
        drop(pend);
        if let (Some(enc), Some(cb)) = (enc, cb) {
            enc.end_encoding();
            cb.commit();
            *self.inner.last.lock().unwrap() = Some(cb);
        }
    }

    /// Wait for the last submitted command buffer, if any.
    fn wait_last(&self) {
        if let Some(last) = self.inner.last.lock().unwrap().as_ref() {
            last.wait_until_completed();
        }
    }
}

/// Parameters of the elementwise kernel (see `elementwise.metal`).
#[derive(Default, Clone, Copy)]
struct Ep {
    n: usize,
    op: u32,
    dim: usize,
    slots: usize,
    slot: usize,
    off: usize,
    xoff: usize,
    c: usize,
    t: usize,
    h: usize,
    w: usize,
    pt: usize,
    ph: usize,
    pw: usize,
    t2: usize,
    h2: usize,
    w2: usize,
    left: usize,
    len: usize,
    r: usize,
    frames: usize,
    stride: usize,
    col: usize,
    has_z: bool,
    f: [f32; 4],
}

impl Ep {
    fn words(&self) -> Vec<u32> {
        let mut v: Vec<u32> = [
            self.n,
            self.op as usize,
            self.dim,
            self.slots,
            self.slot,
            self.off,
            self.xoff,
            self.c,
            self.t,
            self.h,
            self.w,
            self.pt,
            self.ph,
            self.pw,
            self.t2,
            self.h2,
            self.w2,
            self.left,
            self.len,
            self.r,
            self.frames,
            self.stride,
            self.col,
            self.has_z as usize,
        ]
        .iter()
        .map(|&x| x as u32)
        .collect();
        v.extend(self.f.iter().map(|f| f.to_bits()));
        v
    }
}

fn act_code(act: Act) -> u32 {
    match act {
        Act::None => 0,
        Act::GeluTanh => 1,
        Act::GeluErf => 2,
        Act::Silu => 3,
    }
}

impl Metal {
    /// [`Backend::linear`] without the MXFP8 activation rounding.
    #[allow(clippy::too_many_arguments)]
    fn linear_plain(
        &self,
        x: &MBuf,
        x_row: usize,
        rows: usize,
        w: &MWeight,
        bias: Option<&MBuf>,
        act: Act,
        y: &MBuf,
        y_row: usize,
    ) {
        if rows == 0 {
            return;
        }
        // 128×128 tiles for GEMMs of 128+ rows.
        let big = self.inner.linear4 && rows >= 128;
        let (src, tile, name) = if big {
            (shaders::LINEAR4, 128, "linear4")
        } else {
            (shaders::LINEAR3, 64, "linear3")
        };
        let pipe = if let Some((kind, ..)) = &w.quant {
            match kind {
                Quant::Q8 => self.pipeline(&format!("{name}_q8"), || shaders::q8_src(src)),
                Quant::Q4 => self.pipeline(&format!("{name}_q4"), || shaders::q4_src(src)),
            }
        } else {
            let key = format!("{name}_{}", if w.f16 { "f16" } else { "f32" });
            self.pipeline(&key, || shaders::weight_src(src, w.f16))
        };
        let p = [
            rows as u32,
            w.rows as u32,
            w.cols as u32,
            (x_row * w.cols) as u32,
            (y_row * w.rows) as u32,
            bias.is_some() as u32,
            act_code(act),
            w.quant.as_ref().map_or(0, |q| q.2) as u32,
        ];
        let b = bias.unwrap_or(&self.inner.dummy);
        let lim = self.max_binding_bytes();
        if (x.len as u64) * 4 <= lim && (y.len as u64) * 4 <= lim {
            let groups = (w.rows.div_ceil(tile) as u32, rows.div_ceil(tile) as u32, 1);
            return match &w.quant {
                Some((_, scales, _)) => {
                    self.dispatch(&pipe, &p, &[x, &w.buf, b, y, scales], groups, (16, 16, 1))
                }
                None => self.dispatch(&pipe, &p, &[x, &w.buf, b, y], groups, (16, 16, 1)),
            };
        }
        // An activation larger than one binding: run the GEMM over row
        // chunks, binding each chunk's rows of x and y as sub-ranges; the
        // binding offset is aligned down and the remainder rides in the
        // element offsets.
        let chunk = self.row_chunk(&[w.cols, w.rows]);
        let mut r0 = 0;
        while r0 < rows {
            let n = chunk.min(rows - r0);
            let mut pc = p;
            pc[0] = n as u32;
            let (xr, xo) = self.sub_range((x_row + r0) * w.cols, n * w.cols);
            let (yr, yo) = self.sub_range((y_row + r0) * w.rows, n * w.rows);
            pc[3] = xo as u32;
            pc[4] = yo as u32;
            let (xr, yr) = (Some(xr), Some(yr));
            let groups = (w.rows.div_ceil(tile) as u32, n.div_ceil(tile) as u32, 1);
            match &w.quant {
                Some((_, scales, _)) => self.dispatch_ranges(
                    &pipe,
                    &pc,
                    &[(x, xr), (&w.buf, None), (b, None), (y, yr), (scales, None)],
                    groups,
                    (16, 16, 1),
                ),
                None => self.dispatch_ranges(
                    &pipe,
                    &pc,
                    &[(x, xr), (&w.buf, None), (b, None), (y, yr)],
                    groups,
                    (16, 16, 1),
                ),
            }
            r0 += n;
        }
    }

    /// `Mxfp8::round_rows` of `rows` rows of `x` from `x_row` into a fresh
    /// `[rows, k]` buffer (`mx_act.metal`); the slice must fit one binding.
    fn mx_round(&self, x: &MBuf, x_row: usize, rows: usize, k: usize) -> MBuf {
        assert!(k.is_multiple_of(32), "MXFP8 needs k % 32 == 0");
        let out = self.alloc(rows * k);
        let blocks = rows * k / 32;
        let (xr, xo) = self.sub_range(x_row * k, rows * k);
        let pipe = self.pipeline("mx_act", || shaders::MX_ACT.to_string());
        let p = [blocks as u32, xo as u32, 0, 0];
        self.dispatch_ranges(
            &pipe,
            &p,
            &[(x, Some(xr)), (&out, None)],
            Self::grid(blocks.div_ceil(256)),
            (256, 1, 1),
        );
        out
    }

    /// max |bf16(x)| over elements `[start, start + len)` into a one-element
    /// buffer (`nv_amax.metal`, two levels of workgroup trees).
    fn nv_amax(&self, x: &MBuf, start: usize, len: usize) -> MBuf {
        const CHUNK: usize = 4096;
        let pipe = self.pipeline("nv_amax", || shaders::NV_AMAX.to_string());
        // First level over binding-sized slices of x, partials side by side.
        let slice = (self.row_chunk(&[1]) / CHUNK).max(1) * CHUNK;
        let groups: usize = (0..len)
            .step_by(slice)
            .map(|o| (len - o).min(slice).div_ceil(CHUNK))
            .sum();
        let mut part = self.alloc(groups.max(1));
        let mut g0 = 0;
        for o in (0..len).step_by(slice) {
            let n = (len - o).min(slice);
            let (xr, xo) = self.sub_range(start + o, n);
            let g = n.div_ceil(CHUNK);
            let p = [n, xo, CHUNK, 1, g0, 0, 0, 0].map(|v| v as u32);
            self.dispatch_ranges(
                &pipe,
                &p,
                &[(x, Some(xr)), (&part, None)],
                Self::grid(g),
                (256, 1, 1),
            );
            g0 += g;
        }
        let mut n = groups;
        while n > 1 {
            let g = n.div_ceil(CHUNK);
            let next = self.alloc(g);
            let p = [n, 0, CHUNK, 0, 0, 0, 0, 0].map(|v| v as u32);
            self.dispatch(&pipe, &p, &[&part, &next], Self::grid(g), (256, 1, 1));
            part = next;
            n = g;
        }
        part
    }

    /// `Nvfp4::round_rows` of `rows` rows of `x` from `x_row` with the call's
    /// maximum `amax` (from [`Self::nv_amax`]) into a fresh `[rows, k]` buffer.
    fn nv_round(&self, x: &MBuf, x_row: usize, rows: usize, k: usize, amax: &MBuf) -> MBuf {
        assert!(k.is_multiple_of(16), "NVFP4 needs k % 16 == 0");
        let out = self.alloc(rows * k);
        let blocks = rows * k / 16;
        let (xr, xo) = self.sub_range(x_row * k, rows * k);
        let pipe = self.pipeline("nv_act", || shaders::NV_ACT.to_string());
        let p = [blocks as u32, xo as u32, 0, 0];
        self.dispatch_ranges(
            &pipe,
            &p,
            &[(x, Some(xr)), (amax, None), (&out, None)],
            Self::grid(blocks.div_ceil(256)),
            (256, 1, 1),
        );
        out
    }

    fn elementwise(
        &self,
        p: &Ep,
        x: &MBuf,
        y: Option<&MBuf>,
        aux: Option<&MBuf>,
        z: Option<&MBuf>,
        ui: Option<&MBuf>,
    ) {
        let pipe = self.pipeline("elementwise", || shaders::ELEM.to_string());
        let d = &self.inner.dummy;
        self.dispatch(
            &pipe,
            &p.words(),
            &[
                x,
                y.unwrap_or(d),
                aux.unwrap_or(d),
                z.unwrap_or(d),
                ui.unwrap_or(d),
            ],
            Self::grid(p.n.div_ceil(256)),
            (256, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn norm(
        &self,
        h: &MBuf,
        a: Option<&MBuf>,
        rows: usize,
        dim: usize,
        mode: u32,
        gate: Gate<'_, MBuf>,
        w: Option<&MBuf>,
        modulation: Modulation<'_, MBuf>,
        eps: f32,
        out: &MBuf,
    ) {
        let pipe = self.pipeline("norm", || shaders::NORM.to_string());
        let d = &self.inner.dummy;
        let (gkind, gslots, gslot, gbuf, gidx) = match gate {
            Gate::None => (0u32, 0usize, 0usize, d, d),
            Gate::Vector(v) => (1, 0, 0, v, d),
            Gate::Table(m) => (2, m.table.slots, m.slot, m.table.table, m.table.idx),
        };
        let (has_mod, mslots, mscale, mshift, mt, midx) = match modulation {
            Modulation::None => (0u32, 0usize, 0usize, 0usize, d, d),
            Modulation::Table { m, scale, shift } => (1, m.slots, scale, shift, m.table, m.idx),
        };
        let p = [
            rows as u32,
            dim as u32,
            mode,
            gkind,
            gslots as u32,
            gslot as u32,
            w.is_some() as u32,
            has_mod,
            mslots as u32,
            mscale as u32,
            mshift as u32,
            (mode == 2 && a.is_some()) as u32,
            eps.to_bits(),
            0,
            0,
            0,
        ];
        self.dispatch(
            &pipe,
            &p,
            &[h, a.unwrap_or(d), gbuf, gidx, w.unwrap_or(d), mt, midx, out],
            Self::grid(rows),
            (256, 1, 1),
        );
    }

    /// Flash kernel dispatch: mode 0 dense, mode 1 VSA fine stage.
    #[allow(clippy::too_many_arguments)]
    fn flash(
        &self,
        mode: u32,
        q: &MBuf,
        k: &MBuf,
        v: &MBuf,
        out: &MBuf,
        heads: usize,
        kv_heads: usize,
        sq: usize,
        sk: usize,
        d: usize,
        scale: f32,
        causal: bool,
        vsa: Option<(&MVsa, Option<&MBuf>)>,
        pv8: Option<(&MBuf, &MBuf)>,
    ) {
        let pipe = self.pipeline("flash3", || shaders::FLASH3.to_string());
        let (nb, tile, sub, has_gate) = vsa.map_or((0, 64, 1, 0), |(s, g)| {
            (s.nb, s.tile, s.sub, g.is_some() as u32)
        });
        let p = [
            heads as u32,
            (heads / kv_heads) as u32,
            sq as u32,
            sk as u32,
            d as u32,
            (scale * std::f32::consts::LOG2_E).to_bits(),
            mode,
            causal as u32,
            nb as u32,
            tile as u32,
            sub as u32,
            has_gate,
            pv8.is_some() as u32,
            0,
            0,
            0,
        ];
        let blocks = if mode == 0 { sq.div_ceil(64) } else { nb * sub };
        let dm = &self.inner.dummy;
        let (slot, sel, coarse, gate) = match vsa {
            Some((s, g)) => (&s.slot, &s.sel, &s.coarse, g.unwrap_or(dm)),
            None => (dm, dm, dm, dm),
        };
        let (vmean, vscale) = pv8.unwrap_or((dm, dm));
        assert!(blocks as u32 <= MAX_DIM && heads as u32 <= MAX_DIM);
        self.dispatch(
            &pipe,
            &p,
            &[q, k, v, out, slot, sel, coarse, gate, vmean, vscale],
            (blocks as u32, heads as u32, 1),
            (256, 1, 1),
        );
    }

    fn conv_pipe(&self, name: &str, src: &str, w: &MWeight) -> ComputePipelineState {
        assert!(w.quant.is_none(), "conv weights are not quantized");
        self.pipeline(
            &format!("{name}_{}", if w.f16 { "f16" } else { "f32" }),
            || shaders::weight_src(src, w.f16),
        )
    }

    fn epilogue<'a>(&'a self, ep: &ConvEpilogue<'a, MBuf>) -> (u32, &'a MBuf) {
        match ep {
            ConvEpilogue::None => (0, &self.inner.dummy),
            ConvEpilogue::Relu => (1, &self.inner.dummy),
            ConvEpilogue::AddRelu(r) => (2, r),
            ConvEpilogue::Add(r) => (3, r),
            ConvEpilogue::Prelu(slope) => (4, slope),
        }
    }

    /// [`Backend::attention`] for head dims 128 < d ≤ 512 (multiple of 4).
    #[allow(clippy::too_many_arguments)]
    fn attn_wide(
        &self,
        q: &MBuf,
        k: &MBuf,
        v: &MBuf,
        heads: usize,
        kv_heads: usize,
        sq: usize,
        sk: usize,
        d: usize,
        causal: bool,
        out: &MBuf,
    ) {
        assert!(
            d <= 512 && d.is_multiple_of(4),
            "attention supports head_dim <= 512"
        );
        assert!(heads.is_multiple_of(kv_heads));
        assert!(sq as u32 <= MAX_DIM && heads as u32 <= MAX_DIM);
        if sq == 0 {
            return;
        }
        let pipe = self.pipeline("attn_wide", || shaders::ATTN_WIDE.to_string());
        let p = [
            heads as u32,
            (heads / kv_heads) as u32,
            sq as u32,
            sk as u32,
            d as u32,
            (1.0 / (d as f32).sqrt()).to_bits(),
            causal as u32,
            0,
        ];
        self.dispatch(
            &pipe,
            &p,
            &[q, k, v, out],
            (sq as u32, heads as u32, 1),
            (128, 1, 1),
        );
    }
}

impl Backend for Metal {
    type Buf = MBuf;
    type Vsa = MVsa;
    type Weight = MWeight;

    fn name(&self) -> String {
        format!("metal: {}", self.inner.device.name())
    }

    fn max_buffer_elems(&self) -> usize {
        (self.max_binding_bytes() / 4) as usize
    }

    fn alloc(&self, len: usize) -> MBuf {
        let bytes = (len.max(1) * 4) as u64;
        let buf = self
            .inner
            .device
            .new_buffer(bytes, MTLResourceOptions::StorageModeShared);
        // Metal does not zero-fill new buffers; the trait says `alloc` is
        // zero-filled, so clear it on the host (shared storage).
        unsafe {
            std::ptr::write_bytes(buf.contents() as *mut u8, 0, bytes as usize);
        }
        MBuf {
            buf: Arc::new(buf),
            len,
        }
    }

    fn upload(&self, data: &[f32]) -> MBuf {
        let padded;
        let bytes: &[u8] = if data.is_empty() {
            padded = [0f32];
            bytemuck::cast_slice(&padded)
        } else {
            bytemuck::cast_slice(data)
        };
        let buf = self.inner.device.new_buffer_with_data(
            bytes.as_ptr() as *const c_void,
            bytes.len() as u64,
            MTLResourceOptions::StorageModeShared,
        );
        MBuf {
            buf: Arc::new(buf),
            len: data.len(),
        }
    }

    fn upload_u32(&self, data: &[u32]) -> MBuf {
        self.upload_u32_buf(data)
    }

    fn write(&self, buf: &MBuf, data: &[f32]) {
        // Shared storage: wait for queued work that may still read the
        // buffer, then write on the host.
        self.flush();
        self.wait_last();
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                buf.buf.contents() as *mut f32,
                data.len(),
            );
        }
    }

    fn download(&self, buf: &MBuf) -> Vec<f32> {
        self.flush();
        self.wait_last();
        let ptr = buf.buf.contents() as *const f32;
        unsafe { std::slice::from_raw_parts(ptr, buf.len).to_vec() }
    }

    fn buf_len(&self, buf: &MBuf) -> usize {
        buf.len
    }

    fn box_rows(&self, grid: &MBuf, packed: &MBuf, b: &BoxRows, scatter: bool) {
        let n = b.len();
        if n == 0 {
            return;
        }
        assert!(
            u32::try_from(n).is_ok(),
            "box_rows: {n} elements exceed u32 indexing"
        );
        let pipe = self.pipeline("box_rows", || shaders::BOX_ROWS.to_string());
        let p = [
            n,
            b.width,
            b.rows(),
            b.heads,
            b.count.1,
            b.grid.1,
            b.grid.2,
            b.t.0,
            b.y.0,
            b.x.0,
            b.y.1 - b.y.0,
            b.x.1 - b.x.0,
            b.step.0,
            b.step.1,
            b.grid_off,
            b.grid_head,
            b.grid_row,
            b.packed_off,
            b.packed_win,
            b.packed_head,
            b.packed_row,
            scatter as usize,
            0,
            0,
        ]
        .map(|v| v as u32);
        self.dispatch(
            &pipe,
            &p,
            &[grid, packed],
            Self::grid(n.div_ceil(256)),
            (256, 1, 1),
        );
    }

    fn copy(&self, src: &MBuf, so: usize, dst: &MBuf, d: usize, len: usize) {
        if len == 0 {
            return;
        }
        if Arc::ptr_eq(&src.buf, &dst.buf) {
            // A buffer cannot be both source and destination of one copy.
            let tmp = self.alloc(len);
            self.copy(src, so, &tmp, 0, len);
            self.copy(&tmp, 0, dst, d, len);
            return;
        }
        self.flush();
        let cb = self.inner.queue.new_command_buffer().to_owned();
        let enc = cb.new_blit_command_encoder().to_owned();
        enc.copy_from_buffer(
            &src.buf,
            (so * 4) as u64,
            &dst.buf,
            (d * 4) as u64,
            (len * 4) as u64,
        );
        enc.end_encoding();
        cb.commit();
        *self.inner.last.lock().unwrap() = Some(cb);
    }

    fn fill(&self, buf: &MBuf, off: usize, len: usize, value: f32) {
        if len == 0 {
            return;
        }
        let p = Ep {
            n: len,
            op: 14,
            off,
            f: [value, 0.0, 0.0, 0.0],
            ..Default::default()
        };
        self.elementwise(&p, buf, None, None, None, None);
    }

    fn weight(&self, data: &[f32], rows: usize, cols: usize) -> MWeight {
        assert_eq!(data.len(), rows * cols);
        let fits = data.iter().all(|v| v.abs() <= 65000.0);
        if cols.is_multiple_of(2) && fits {
            let packed: Vec<u32> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| {
                    let lo = half::f16::from_f32(p[0]).to_bits() as u32;
                    let hi = half::f16::from_f32(p[1]).to_bits() as u32;
                    lo | (hi << 16)
                })
                .collect();
            MWeight {
                buf: self.upload_u32_buf(&packed),
                rows,
                cols,
                f16: true,
                quant: None,
                mx: false,
                a4: false,
            }
        } else {
            MWeight {
                buf: self.upload(data),
                rows,
                cols,
                f16: false,
                quant: None,
                mx: false,
                a4: false,
            }
        }
    }

    fn weight_nvfp4(&self, q: &Nvfp4) -> MWeight {
        MWeight {
            a4: q.act4,
            ..self.weight(&q.dequantize(), q.rows, q.cols)
        }
    }

    fn weight_mxfp8(&self, q: &Mxfp8) -> MWeight {
        MWeight {
            mx: true,
            a4: false,
            ..self.weight(&q.dequantize(), q.rows, q.cols)
        }
    }

    fn weight_q8(&self, q: &Q8) -> MWeight {
        let packed: Vec<u32> =
            q.q.chunks(4)
                .map(|c| {
                    c.iter()
                        .enumerate()
                        .fold(0u32, |a, (j, &v)| a | ((v as u8 as u32) << (8 * j)))
                })
                .collect();
        MWeight {
            buf: self.upload_u32_buf(&packed),
            rows: q.rows,
            cols: q.cols,
            f16: false,
            quant: Some((Quant::Q8, self.upload(&q.scales), q.group)),
            mx: false,
            a4: false,
        }
    }

    fn weight_q4(&self, q: &Q4) -> MWeight {
        self.weight_q4_packed(&q.to_packed())
    }

    fn weight_q4_packed(&self, q: &Q4Packed) -> MWeight {
        // `packed` is a multiple of 4 bytes; a Vec<u8> need not be 4-aligned.
        let copy: Vec<u32>;
        let words: &[u32] = match bytemuck::try_cast_slice(&q.packed) {
            Ok(w) => w,
            Err(_) => {
                copy = q
                    .packed
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                &copy
            }
        };
        MWeight {
            buf: self.upload_u32_buf(words),
            rows: q.rows,
            cols: q.cols,
            f16: false,
            quant: Some((Quant::Q4, self.upload(&q.sz), q.group)),
            mx: false,
            a4: false,
        }
    }

    fn weight_bytes(&self, w: &MWeight) -> usize {
        w.buf.len * 4 + w.quant.as_ref().map_or(0, |q| q.1.len * 4)
    }

    fn sync(&self) {
        self.flush();
        self.wait_last();
    }

    fn linear(
        &self,
        x: &MBuf,
        x_row: usize,
        rows: usize,
        w: &MWeight,
        bias: Option<&MBuf>,
        act: Act,
        y: &MBuf,
        y_row: usize,
    ) {
        if rows == 0 {
            return;
        }
        if w.a4 {
            // NVFP4 W4A4: the whole call's maximum first, then each row chunk
            // rounded with it (`Nvfp4::round_rows` is per call, not per chunk).
            let k = w.cols;
            let amax = self.nv_amax(x, x_row * k, rows * k);
            let chunk = self.row_chunk(&[w.cols, w.rows]);
            let mut r0 = 0;
            while r0 < rows {
                let n = chunk.min(rows - r0);
                let xq = self.nv_round(x, x_row + r0, n, k, &amax);
                self.linear_plain(&xq, 0, n, w, bias, act, y, y_row + r0);
                r0 += n;
            }
            return;
        }
        if w.mx {
            // MXFP8 W8A8: round the activations per 32-column block into a
            // scratch copy first, in row chunks that fit one binding.
            let chunk = self.row_chunk(&[w.cols, w.rows]);
            let mut r0 = 0;
            while r0 < rows {
                let n = chunk.min(rows - r0);
                let xq = self.mx_round(x, x_row + r0, n, w.cols);
                self.linear_plain(&xq, 0, n, w, bias, act, y, y_row + r0);
                r0 += n;
            }
            return;
        }
        self.linear_plain(x, x_row, rows, w, bias, act, y, y_row);
    }

    fn swiglu(&self, x: &MBuf, rows: usize, dim: usize, out: &MBuf) {
        let p = Ep {
            n: rows * dim,
            op: 13,
            dim,
            ..Default::default()
        };
        self.elementwise(&p, out, Some(x), None, None, None);
    }

    fn rms_norm(
        &self,
        x: &MBuf,
        rows: usize,
        dim: usize,
        w: Option<&MBuf>,
        modulation: Modulation<'_, MBuf>,
        eps: f32,
        out: &MBuf,
    ) {
        self.norm(x, None, rows, dim, 0, Gate::None, w, modulation, eps, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn residual_rms_norm(
        &self,
        h: &MBuf,
        a: &MBuf,
        rows: usize,
        dim: usize,
        gate: Gate<'_, MBuf>,
        w: Option<&MBuf>,
        modulation: Modulation<'_, MBuf>,
        eps: f32,
        normed: &MBuf,
    ) {
        self.norm(h, Some(a), rows, dim, 1, gate, w, modulation, eps, normed);
    }

    fn gate_residual(&self, h: &MBuf, a: &MBuf, rows: usize, dim: usize, gate: Gate<'_, MBuf>) {
        let n = rows * dim;
        match gate {
            Gate::None => self.elementwise(
                &Ep {
                    n,
                    op: 0,
                    dim,
                    ..Default::default()
                },
                h,
                Some(a),
                None,
                None,
                None,
            ),
            Gate::Vector(g) => self.elementwise(
                &Ep {
                    n,
                    op: 1,
                    dim,
                    ..Default::default()
                },
                h,
                Some(a),
                Some(g),
                None,
                None,
            ),
            Gate::Table(m) => self.elementwise(
                &Ep {
                    n,
                    op: 2,
                    dim,
                    slots: m.table.slots,
                    slot: m.slot,
                    ..Default::default()
                },
                h,
                Some(a),
                Some(m.table.table),
                None,
                Some(m.table.idx),
            ),
        }
    }

    fn layer_norm(
        &self,
        x: &MBuf,
        rows: usize,
        dim: usize,
        w: Option<&MBuf>,
        b: Option<&MBuf>,
        eps: f32,
        out: &MBuf,
    ) {
        self.norm(
            x,
            b,
            rows,
            dim,
            2,
            Gate::None,
            w,
            Modulation::None,
            eps,
            out,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn head_split(
        &self,
        src: &MBuf,
        rows: usize,
        stride: usize,
        col_off: usize,
        heads: usize,
        hd: usize,
        norm: Option<HeadNorm<'_, MBuf>>,
        rope: Option<Rope<'_, MBuf>>,
        out: &MBuf,
    ) {
        assert!(heads <= 256, "head_split handles at most 256 heads");
        let pipe = self.pipeline("head_split", || shaders::HEADS.to_string());
        let d = &self.inner.dummy;
        let (has_norm, w, eps) = match norm {
            Some(n) => (1u32, n.w.unwrap_or(d), n.eps),
            None => (0, d, 0.0),
        };
        let (has_rope, cs, sn, rot) = match rope {
            Some(r) => (1u32, r.cos, r.sin, r.rot),
            None => (0, d, d, 0),
        };
        let has_w = norm.and_then(|n| n.w).is_some() as u32;
        let chunk = if (src.len as u64) * 4 <= self.max_binding_bytes() {
            rows
        } else {
            self.row_chunk(&[stride])
        };
        let mut r0 = 0;
        while r0 < rows {
            let n = chunk.min(rows - r0);
            let (sr, rem) = if chunk == rows {
                (None, 0)
            } else {
                let (r, rem) = self.sub_range(r0 * stride, n * stride);
                (Some(r), rem)
            };
            let p = [
                n as u32,
                stride as u32,
                (col_off + rem) as u32,
                heads as u32,
                hd as u32,
                has_norm,
                has_w,
                has_rope,
                rot as u32,
                eps.to_bits(),
                r0 as u32,
                rows as u32,
            ];
            self.dispatch_ranges(
                &pipe,
                &p,
                &[(src, sr), (w, None), (cs, None), (sn, None), (out, None)],
                Self::grid(n),
                (256, 1, 1),
            );
            r0 += n;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        q: &MBuf,
        k: &MBuf,
        v: &MBuf,
        heads: usize,
        kv_heads: usize,
        sq: usize,
        sk: usize,
        d: usize,
        causal: bool,
        out: &MBuf,
    ) {
        if d > 128 {
            // ltx text: Gemma 4's 256 / 512-wide heads (`attn_wide.metal`).
            self.attn_wide(q, k, v, heads, kv_heads, sq, sk, d, causal, out);
            return;
        }
        assert!(heads.is_multiple_of(kv_heads));
        if self.inner.flash_ok && d.is_multiple_of(16) {
            self.flash(
                0,
                q,
                k,
                v,
                out,
                heads,
                kv_heads,
                sq,
                sk,
                d,
                1.0 / (d as f32).sqrt(),
                causal,
                None,
                None,
            );
            return;
        }
        // Fallback for head dims that are not multiples of 16, BK = 16
        // (ks + vs = 16 KiB of the 32 KiB threadgroup budget).
        let pipe = self.pipeline("attention_bk16", || shaders::ATTN.to_string());
        let p = [
            heads as u32,
            (heads / kv_heads) as u32,
            sq as u32,
            sk as u32,
            d as u32,
            (1.0 / (d as f32).sqrt()).to_bits(),
            causal as u32,
            0,
        ];
        assert!(heads as u32 <= MAX_DIM);
        self.dispatch(
            &pipe,
            &p,
            &[q, k, v, out],
            (sq.div_ceil(64) as u32, heads as u32, 1),
            (64, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_qk8(
        &self,
        q: &MBuf,
        k: &MBuf,
        v: &MBuf,
        heads: usize,
        kv_heads: usize,
        sq: usize,
        sk: usize,
        d: usize,
        causal: bool,
        pv8: bool,
        out: &MBuf,
    ) {
        // Emulation: the rounded f32 copies through the exact kernel (or, with
        // FP8 P·V, through the oracle's two-pass kernel).
        let (kmean, q8, k8) = (
            self.alloc(kv_heads * d),
            self.alloc(heads * sq * d),
            self.alloc(kv_heads * sk * d),
        );
        let pipe = self.pipeline("attn_qk8", || shaders::ATTN_QK8.to_string());
        let mut p = [
            heads as u32,
            kv_heads as u32,
            sq as u32,
            sk as u32,
            d as u32,
            0,
            0,
            0,
        ];
        self.dispatch(
            &pipe,
            &p,
            &[q, k, &kmean, &q8, &k8],
            (kv_heads as u32, 1, 1),
            (256, 1, 1),
        );
        p[5] = 1;
        self.dispatch(
            &pipe,
            &p,
            &[q, k, &kmean, &q8, &k8],
            (sq.div_ceil(64) as u32, heads as u32, 1),
            (256, 1, 1),
        );
        p[5] = 2;
        self.dispatch(
            &pipe,
            &p,
            &[q, k, &kmean, &q8, &k8],
            (sk.div_ceil(64) as u32, kv_heads as u32, 1),
            (256, 1, 1),
        );
        if !pv8 {
            self.attention(&q8, &k8, v, heads, kv_heads, sq, sk, d, causal, out);
            return;
        }
        // V: mean (mode 0 on V), scale (mode 3), codes (mode 4).
        let (vmean, v8, vscale) = (
            self.alloc(kv_heads * d),
            self.alloc(kv_heads * sk * d),
            self.alloc(kv_heads.max(1)),
        );
        p[5] = 0;
        self.dispatch(
            &pipe,
            &p,
            &[q, v, &vmean, &v8, &vscale],
            (kv_heads as u32, 1, 1),
            (256, 1, 1),
        );
        p[5] = 3;
        self.dispatch(
            &pipe,
            &p,
            &[q, v, &vmean, &v8, &vscale],
            (kv_heads as u32, 1, 1),
            (256, 1, 1),
        );
        p[5] = 4;
        self.dispatch(
            &pipe,
            &p,
            &[q, v, &vmean, &v8, &vscale],
            (sk.div_ceil(64) as u32, kv_heads as u32, 1),
            (256, 1, 1),
        );
        let pipe8 = self.pipeline("attn_pv8", || shaders::ATTN_PV8.to_string());
        let p8 = [
            heads as u32,
            kv_heads as u32,
            sq as u32,
            sk as u32,
            d as u32,
            causal as u32,
            (1.0 / (d as f32).sqrt()).to_bits(),
            0,
        ];
        self.dispatch(
            &pipe8,
            &p8,
            &[&q8, &k8, &v8, &vmean, &vscale, out],
            (sq.div_ceil(64) as u32, heads as u32, 1),
            (64, 1, 1),
        );
    }

    fn vsa_supported(&self, head_dim: usize) -> bool {
        self.inner.flash_ok
            && self.inner.coarse_ok
            && head_dim.is_multiple_of(16)
            && head_dim <= 128
    }

    fn vsa_prepare(&self, spec: &VsaSpec) -> MVsa {
        let plan = &spec.plan;
        let (nb, h, d) = (plan.num_tiles(), spec.heads, spec.head_dim);
        assert!(
            nb <= MAX_TILES,
            "VSA coarse stage holds at most {MAX_TILES} tiles ({nb} tiles)"
        );
        assert!(plan.tile_elems.is_multiple_of(64));
        let mut regions = Vec::new();
        for r in &plan.regions {
            regions.extend([r.start as u32, r.end as u32, r.topk as u32, 0]);
        }
        MVsa {
            slot: self.upload_u32_buf(&plan.slot_src),
            bsz: self.upload_u32_buf(&plan.block_sizes),
            regions: self.upload_u32_buf(&regions),
            pooled: self.alloc(3 * h * nb * d),
            coarse: self.alloc(h * nb * d),
            sel: self.upload_u32_buf(&vec![0u32; h * nb * (nb + 1)]),
            nb,
            nprefix: plan.num_prefix_tiles,
            nregions: plan.regions.len(),
            heads: h,
            d,
            seq: plan.seq,
            scale: spec.scale,
            tile: plan.tile_elems,
            sub: plan.tile_elems / 64,
            qk8: spec.qk8.then(|| {
                (
                    self.alloc(h * d),
                    self.alloc(h * plan.seq * d),
                    self.alloc(h * plan.seq * d),
                )
            }),
            pv8: spec.pv8.then(|| {
                (
                    self.alloc(h * d),
                    self.alloc(h * plan.seq * d),
                    self.alloc(h),
                )
            }),
            dense: plan.is_dense(),
            rowslot: self.upload_u32_buf(&plan.slot_of_row()),
        }
    }

    fn vsa_attention(
        &self,
        q: &MBuf,
        k: &MBuf,
        v: &MBuf,
        gate: Option<&MBuf>,
        s: &MVsa,
        out: &MBuf,
    ) {
        assert!(
            self.vsa_supported(s.d),
            "VSA needs the flash kernel (head_dim multiple of 16, <= 128)"
        );
        let pool = self.pipeline("vsa_pool", || shaders::VSA_POOL.to_string());
        self.dispatch(
            &pool,
            &[
                s.heads as u32,
                s.seq as u32,
                s.d as u32,
                s.nb as u32,
                s.tile as u32,
                0,
                0,
                0,
            ],
            &[q, k, v, &s.slot, &s.bsz, &s.pooled],
            (s.nb as u32, s.heads as u32, 1),
            (128, 1, 1),
        );
        let coarse = self.pipeline("vsa_coarse", || shaders::VSA_COARSE.to_string());
        let p = [
            s.heads as u32,
            s.d as u32,
            s.nb as u32,
            s.nprefix as u32,
            s.nregions as u32,
            s.scale.to_bits(),
            0,
            0,
        ];
        self.dispatch(
            &coarse,
            &p,
            &[&s.pooled, &s.coarse, &s.sel, &s.regions],
            (s.nb as u32, s.heads as u32, 1),
            (256, 1, 1),
        );
        if s.dense {
            // A dense plan: the dense attention (its INT8 / FP8 recipe when the
            // spec asks) plus the gated pooled branch.
            if s.qk8.is_some() || s.pv8.is_some() {
                self.attention_qk8(
                    q,
                    k,
                    v,
                    s.heads,
                    s.heads,
                    s.seq,
                    s.seq,
                    s.d,
                    false,
                    s.pv8.is_some(),
                    out,
                );
            } else {
                self.attention(q, k, v, s.heads, s.heads, s.seq, s.seq, s.d, false, out);
            }
            if let Some(g) = gate {
                let n = s.seq * s.heads * s.d;
                self.elementwise(
                    &Ep {
                        n,
                        op: 20,
                        dim: s.d,
                        slots: s.heads,
                        slot: s.nb,
                        off: s.tile,
                        len: s.seq,
                        ..Default::default()
                    },
                    out,
                    Some(g),
                    Some(&s.coarse),
                    None,
                    Some(&s.rowslot),
                );
            }
            return;
        }
        // INT8 Q·Kᵀ emulation: the fine stage reads the rounded copies; the
        // tile means and selection above used the exact values.
        if let Some((kmean, q8, k8)) = &s.qk8 {
            let pipe = self.pipeline("vsa_qk8", || shaders::VSA_QK8.to_string());
            let base = [
                s.heads as u32,
                s.seq as u32,
                s.d as u32,
                s.nb as u32,
                s.tile as u32,
                0,
                0,
                0,
            ];
            self.dispatch(
                &pipe,
                &base,
                &[q, k, &s.slot, &s.bsz, kmean, q8, k8],
                (s.heads as u32, 1, 1),
                (256, 1, 1),
            );
            let mut p1 = base;
            p1[5] = 1;
            self.dispatch(
                &pipe,
                &p1,
                &[q, k, &s.slot, &s.bsz, kmean, q8, k8],
                (s.nb as u32, s.heads as u32, 1),
                (256, 1, 1),
            );
            if let Some((vmean, v8, vscale)) = &s.pv8 {
                // V: mean (mode 0 on V), per-head scale (mode 3), codes (mode 4).
                let pipe = self.pipeline("attn_qk8", || shaders::ATTN_QK8.to_string());
                let mut pv = [
                    s.heads as u32,
                    s.heads as u32,
                    s.seq as u32,
                    s.seq as u32,
                    s.d as u32,
                    0,
                    0,
                    0,
                ];
                self.dispatch(
                    &pipe,
                    &pv,
                    &[q, v, vmean, v8, vscale],
                    (s.heads as u32, 1, 1),
                    (256, 1, 1),
                );
                pv[5] = 3;
                self.dispatch(
                    &pipe,
                    &pv,
                    &[q, v, vmean, v8, vscale],
                    (s.heads as u32, 1, 1),
                    (256, 1, 1),
                );
                pv[5] = 4;
                self.dispatch(
                    &pipe,
                    &pv,
                    &[q, v, vmean, v8, vscale],
                    (s.seq.div_ceil(64) as u32, s.heads as u32, 1),
                    (256, 1, 1),
                );
                self.flash(
                    1,
                    q8,
                    k8,
                    v8,
                    out,
                    s.heads,
                    s.heads,
                    s.seq,
                    s.seq,
                    s.d,
                    s.scale,
                    false,
                    Some((s, gate)),
                    Some((vmean, vscale)),
                );
                return;
            }
            self.flash(
                1,
                q8,
                k8,
                v,
                out,
                s.heads,
                s.heads,
                s.seq,
                s.seq,
                s.d,
                s.scale,
                false,
                Some((s, gate)),
                None,
            );
            return;
        }
        self.flash(
            1,
            q,
            k,
            v,
            out,
            s.heads,
            s.heads,
            s.seq,
            s.seq,
            s.d,
            s.scale,
            false,
            Some((s, gate)),
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn patchify(
        &self,
        latent: &MBuf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        patch: (usize, usize, usize),
        out: &MBuf,
        out_row: usize,
    ) {
        let n = c * t * h * w;
        let p = Ep {
            n,
            op: 11,
            off: out_row,
            c,
            t,
            h,
            w,
            pt: patch.0,
            ph: patch.1,
            pw: patch.2,
            ..Default::default()
        };
        self.elementwise(&p, out, Some(latent), None, None, None);
    }

    #[allow(clippy::too_many_arguments)]
    fn unpatchify(
        &self,
        x: &MBuf,
        x_row: usize,
        x_stride: usize,
        col: usize,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        patch: (usize, usize, usize),
        out: &MBuf,
    ) {
        let n = c * t * h * w;
        let p = Ep {
            n,
            op: 12,
            off: x_row,
            stride: x_stride,
            col,
            c,
            t,
            h,
            w,
            pt: patch.0,
            ph: patch.1,
            pw: patch.2,
            ..Default::default()
        };
        self.elementwise(&p, out, Some(x), None, None, None);
    }

    fn flow_step(
        &self,
        x: &MBuf,
        off: usize,
        v: &MBuf,
        v_off: usize,
        noise: Option<&MBuf>,
        n: usize,
        step: FlowStep,
    ) {
        let (op, f) = match step {
            FlowStep::Euler { sigma, next } => (3, [sigma, next, 0.0, 0.0]),
            FlowStep::Renoise { sigma, next } => (4, [sigma, next, 0.0, 0.0]),
            FlowStep::Terminal { sigma } => (5, [sigma, 0.0, 0.0, 0.0]),
        };
        let z = if op == 4 {
            Some(noise.expect("renoise needs noise"))
        } else {
            None
        };
        let p = Ep {
            n,
            op,
            off,
            xoff: v_off,
            f,
            ..Default::default()
        };
        self.elementwise(&p, x, Some(v), z, None, None);
    }

    fn axpby(&self, y: &MBuf, off: usize, a: f32, x: &MBuf, x_off: usize, b: f32, n: usize) {
        if Arc::ptr_eq(&y.buf, &x.buf) {
            let p = Ep {
                n,
                op: 9,
                off,
                xoff: x_off,
                f: [a, b, 0.0, 0.0],
                ..Default::default()
            };
            self.elementwise(&p, y, None, None, None, None);
        } else {
            let p = Ep {
                n,
                op: 8,
                off,
                xoff: x_off,
                f: [a, b, 0.0, 0.0],
                ..Default::default()
            };
            self.elementwise(&p, y, Some(x), None, None, None);
        }
    }

    fn channel_affine(
        &self,
        x: &MBuf,
        c: usize,
        inner: usize,
        scale: &MBuf,
        shift: Option<&MBuf>,
        out: &MBuf,
    ) {
        let p = Ep {
            n: c * inner,
            op: 10,
            dim: inner,
            has_z: shift.is_some(),
            ..Default::default()
        };
        self.elementwise(&p, out, Some(x), Some(scale), shift, None);
    }

    fn conv2d(
        &self,
        a: &MBuf,
        b: Option<&MBuf>,
        s: &ConvShape,
        w: &MWeight,
        bias: Option<&MBuf>,
        ep: ConvEpilogue<'_, MBuf>,
        out: &MBuf,
    ) {
        assert_eq!((w.rows, w.cols), (s.cout, s.k_len()), "conv weight shape");
        let pipe = self.conv_pipe("conv2d", shaders::CONV, w);
        let (epc, res) = self.epilogue(&ep);
        let p = [
            s.frames as u32,
            s.cin_a as u32,
            s.cin_b as u32,
            s.cout as u32,
            s.h as u32,
            s.w as u32,
            if s.upsample { 2 } else { 1 },
            s.k as u32,
            b.is_some() as u32,
            bias.is_some() as u32,
            epc,
            0,
        ];
        let (oh, ow) = s.out_hw();
        let (gy, gz) = Self::mgrid(s.frames * oh * ow);
        let groups = (s.cout.div_ceil(64) as u32, gy, gz);
        self.dispatch(
            &pipe,
            &p,
            &[
                a,
                b.unwrap_or(&self.inner.dummy),
                &w.buf,
                bias.unwrap_or(&self.inner.dummy),
                res,
                out,
            ],
            groups,
            (16, 16, 1),
        );
    }

    fn conv3d(
        &self,
        x: &MBuf,
        s: &Conv3dShape,
        w: &MWeight,
        bias: Option<&MBuf>,
        ep: ConvEpilogue<'_, MBuf>,
        out: &MBuf,
    ) {
        assert!(
            !matches!(ep, ConvEpilogue::Prelu(_)),
            "PReLU is a conv2d epilogue"
        );
        assert_eq!((w.rows, w.cols), (s.cout, s.k_len()), "conv3d weight shape");
        let (epc, res) = self.epilogue(&ep);
        let (ot, oh, ow) = s.out_dims();
        let mut p = vec![
            s.cin as u32,
            s.cout as u32,
            s.t as u32,
            s.h as u32,
            s.w as u32,
            s.k.0 as u32,
            s.k.1 as u32,
            s.k.2 as u32,
            s.stride.0 as u32,
            s.stride.1 as u32,
            s.stride.2 as u32,
            s.pad_t.0 as u32,
            s.pad_h.0 as u32,
            s.pad_w.0 as u32,
            (s.spatial_pad == Pad::Reflect) as u32,
            bias.is_some() as u32,
            epc,
            ot as u32,
            oh as u32,
            ow as u32,
        ];
        let bufs = [x, &w.buf, bias.unwrap_or(&self.inner.dummy), res, out];
        if s.groups == 1 {
            let pipe = self.conv_pipe("conv3d", shaders::CONV3D, w);
            let (gy, gz) = Self::mgrid(ot * oh * ow);
            self.dispatch(
                &pipe,
                &p,
                &bufs,
                (s.cout.div_ceil(64) as u32, gy, gz),
                (16, 16, 1),
            );
        } else {
            let pipe = self.conv_pipe("conv3d_direct", shaders::CONV3D_DIRECT, w);
            let n = s.out_len();
            p.extend([s.groups as u32, n as u32, 0, 0]);
            self.dispatch(&pipe, &p, &bufs, Self::grid(n.div_ceil(256)), (256, 1, 1));
        }
    }

    fn conv1d(
        &self,
        x: &MBuf,
        s: &Conv1dShape,
        w: &MWeight,
        bias: Option<&MBuf>,
        ep: ConvEpilogue<'_, MBuf>,
        out: &MBuf,
    ) {
        assert!(
            !matches!(ep, ConvEpilogue::Prelu(_)),
            "PReLU is a conv2d epilogue"
        );
        assert_eq!(
            (w.rows, w.cols),
            (s.cout, (s.cin / s.groups) * s.k),
            "conv1d weight shape"
        );
        let pipe = self.conv_pipe("conv1d", shaders::CONV1D, w);
        let (epc, res) = self.epilogue(&ep);
        let n = s.out_len();
        let p = [
            s.cin as u32,
            s.cout as u32,
            s.groups as u32,
            s.len as u32,
            s.k as u32,
            s.stride as u32,
            s.dilation as u32,
            s.pad.0 as u32,
            s.out_len_1d() as u32,
            bias.is_some() as u32,
            epc,
            n as u32,
        ];
        self.dispatch(
            &pipe,
            &p,
            &[x, &w.buf, bias.unwrap_or(&self.inner.dummy), res, out],
            Self::grid(n.div_ceil(256)),
            (256, 1, 1),
        );
    }

    fn replicate_pad1d(
        &self,
        x: &MBuf,
        c: usize,
        len: usize,
        left: usize,
        right: usize,
        out: &MBuf,
    ) {
        let p = Ep {
            n: c * (len + left + right),
            op: 15,
            left,
            len,
            r: right,
            ..Default::default()
        };
        self.elementwise(&p, out, Some(x), None, None, None);
    }

    fn conv_transpose1d(
        &self,
        x: &MBuf,
        s: &ConvT1dShape,
        w: &MWeight,
        bias: Option<&MBuf>,
        out: &MBuf,
    ) {
        assert_eq!(
            (w.rows, w.cols),
            (s.cin, (s.cout / s.groups) * s.k),
            "conv_transpose1d weight shape"
        );
        let pipe = self.conv_pipe("convt1d", shaders::CONVT1D, w);
        let n = s.out_len();
        let p = [
            s.cin as u32,
            s.cout as u32,
            s.groups as u32,
            s.len as u32,
            s.k as u32,
            s.stride as u32,
            s.pad as u32,
            s.out_len_1d() as u32,
            bias.is_some() as u32,
            n as u32,
            0,
            0,
        ];
        self.dispatch(
            &pipe,
            &p,
            &[x, &w.buf, bias.unwrap_or(&self.inner.dummy), out],
            Self::grid(n.div_ceil(256)),
            (256, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn group_norm(
        &self,
        x: &MBuf,
        c: usize,
        t: usize,
        hw: usize,
        groups: usize,
        per_frame: bool,
        w: &MBuf,
        b: &MBuf,
        eps: f32,
        act: Act,
        out: &MBuf,
    ) {
        let pipe = self.pipeline("group_norm", || shaders::GROUP_NORM.to_string());
        let p = [
            c as u32,
            t as u32,
            hw as u32,
            groups as u32,
            per_frame as u32,
            act_code(act),
            eps.to_bits(),
            (c / groups) as u32,
        ];
        let n = if per_frame { t * groups } else { groups };
        assert!(n as u32 <= MAX_DIM);
        self.dispatch(&pipe, &p, &[x, w, b, out], (n as u32, 1, 1), (256, 1, 1));
    }

    fn snake(&self, x: &MBuf, c: usize, len: usize, snake: Snake<'_, MBuf>) {
        match snake {
            Snake::Alpha(a) => self.elementwise(
                &Ep {
                    n: c * len,
                    op: 17,
                    len,
                    ..Default::default()
                },
                x,
                None,
                Some(a),
                None,
                None,
            ),
            Snake::AlphaBeta { alpha, beta } => self.elementwise(
                &Ep {
                    n: c * len,
                    op: 18,
                    len,
                    ..Default::default()
                },
                x,
                None,
                Some(alpha),
                Some(beta),
                None,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn trilinear_resize(
        &self,
        x: &MBuf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        t2: usize,
        h2: usize,
        w2: usize,
        out: &MBuf,
    ) {
        let p = Ep {
            n: c * t2 * h2 * w2,
            op: 19,
            c,
            t,
            h,
            w,
            t2,
            h2,
            w2,
            ..Default::default()
        };
        self.elementwise(&p, out, Some(x), None, None, None);
    }

    fn pixel_shuffle(
        &self,
        x: &MBuf,
        frames: usize,
        c: usize,
        h: usize,
        w: usize,
        r: usize,
        out: &MBuf,
    ) {
        let p = Ep {
            n: frames * c * h * w * r * r,
            op: 16,
            c,
            h,
            w,
            r,
            frames,
            ..Default::default()
        };
        self.elementwise(&p, out, Some(x), None, None, None);
    }

    fn tanh_clamp(&self, x: &MBuf, n: usize, s: f32) {
        self.elementwise(
            &Ep {
                n,
                op: 6,
                f: [s, 0.0, 0.0, 0.0],
                ..Default::default()
            },
            x,
            None,
            None,
            None,
            None,
        );
    }

    fn clamp(&self, x: &MBuf, n: usize, lo: f32, hi: f32) {
        self.elementwise(
            &Ep {
                n,
                op: 7,
                f: [lo, hi, 0.0, 0.0],
                ..Default::default()
            },
            x,
            None,
            None,
            None,
            None,
        );
    }

    // ---- ltx audio ----
    fn pixel_norm(&self, x: &MBuf, c: usize, inner: usize, eps: f32, act: Act, out: &MBuf) {
        let pipe = self.pipeline("audio_pixel_norm", || shaders::AUDIO_PIXEL_NORM.to_string());
        let p = [c as u32, inner as u32, act_code(act), eps.to_bits()];
        self.dispatch(
            &pipe,
            &p,
            &[x, out],
            Self::grid(inner.div_ceil(256)),
            (256, 1, 1),
        );
    }

    fn stft_magnitude(&self, spec: &MBuf, groups: usize, nf: usize, len: usize, out: &MBuf) {
        let pipe = self.pipeline("audio_spec", || shaders::AUDIO_SPEC.to_string());
        let n = groups * nf * len;
        let p = [0, nf as u32, len as u32, n as u32, 0, 0, 0, 0];
        self.dispatch(
            &pipe,
            &p,
            &[spec, out],
            Self::grid(n.div_ceil(256)),
            (256, 1, 1),
        );
    }

    fn log_clamp(&self, x: &MBuf, n: usize, lo: f32) {
        let pipe = self.pipeline("audio_spec", || shaders::AUDIO_SPEC.to_string());
        let p = [1, 1, 1, n as u32, lo.to_bits(), 0, 0, 0];
        self.dispatch(
            &pipe,
            &p,
            &[&self.inner.dummy, x],
            Self::grid(n.div_ceil(256)),
            (256, 1, 1),
        );
    }

    // ---- ltx dit ----
    fn head_split_rope_heads(
        &self,
        src: &MBuf,
        rows: usize,
        stride: usize,
        col_off: usize,
        heads: usize,
        hd: usize,
        cos: &MBuf,
        sin: &MBuf,
        rot: usize,
        out: &MBuf,
    ) {
        assert!(rot.is_multiple_of(2) && rot <= hd);
        assert!(heads * rows * hd <= out.len && rows * heads * (rot / 2) <= cos.len);
        let pipe = self.pipeline("head_split_rope_heads", || {
            shaders::HEAD_SPLIT_ROPE_HEADS.to_string()
        });
        let chunk = if (src.len as u64) * 4 <= self.max_binding_bytes() {
            rows
        } else {
            self.row_chunk(&[stride])
        };
        let mut r0 = 0;
        while r0 < rows {
            let n = chunk.min(rows - r0);
            let (sr, rem) = if chunk == rows {
                (None, 0)
            } else {
                let (r, rem) = self.sub_range(r0 * stride, n * stride);
                (Some(r), rem)
            };
            let p = [
                n as u32,
                stride as u32,
                (col_off + rem) as u32,
                heads as u32,
                hd as u32,
                rot as u32,
                r0 as u32,
                rows as u32,
            ];
            self.dispatch_ranges(
                &pipe,
                &p,
                &[(src, sr), (cos, None), (sin, None), (out, None)],
                Self::grid(n),
                (256, 1, 1),
            );
            r0 += n;
        }
    }

    fn head_gate(&self, x: &MBuf, rows: usize, heads: usize, hd: usize, logits: &MBuf) {
        let width = heads * hd;
        assert!(rows * width <= x.len && rows * heads <= logits.len);
        let pipe = self.pipeline("head_gate", || shaders::HEAD_GATE.to_string());
        let chunk = if (x.len as u64) * 4 <= self.max_binding_bytes() {
            rows
        } else {
            self.row_chunk(&[width])
        };
        let mut r0 = 0;
        while r0 < rows {
            let n = chunk.min(rows - r0);
            let ((xr, xo), (lr, lo)) = if chunk == rows {
                ((None, 0), (None, 0))
            } else {
                let (a, ao) = self.sub_range(r0 * width, n * width);
                let (b, bo) = self.sub_range(r0 * heads, n * heads);
                ((Some(a), ao), (Some(b), bo))
            };
            let p = [(n * width) as u32, hd as u32, xo as u32, lo as u32];
            self.dispatch_ranges(
                &pipe,
                &p,
                &[(x, xr), (logits, lr)],
                Self::grid((n * width).div_ceil(256)),
                (256, 1, 1),
            );
            r0 += n;
        }
    }

    // ---- ltx vae ----
    fn channel_norm(
        &self,
        x: &MBuf,
        c: usize,
        t: usize,
        hw: usize,
        center: bool,
        w: Option<&MBuf>,
        b: Option<&MBuf>,
        eps: f32,
        act: Act,
        pad_t: (usize, usize),
        out: &MBuf,
    ) {
        assert!(t > 0 && c * (t + pad_t.0 + pad_t.1) * hw <= out.len && c * t * hw <= x.len);
        let pipe = self.pipeline("vae_channel_norm", || shaders::VAE_CHANNEL_NORM.to_string());
        let p = [
            c as u32,
            t as u32,
            hw as u32,
            center as u32,
            w.is_some() as u32,
            b.is_some() as u32,
            act_code(act),
            pad_t.0 as u32,
            pad_t.1 as u32,
            eps.to_bits(),
        ];
        let d = &self.inner.dummy;
        self.dispatch(
            &pipe,
            &p,
            &[x, w.unwrap_or(d), b.unwrap_or(d), out],
            Self::grid((t * hw).div_ceil(256)),
            (256, 1, 1),
        );
    }

    fn space_to_depth3d(
        &self,
        x: &MBuf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        stride: (usize, usize, usize),
        pad_t: (usize, usize),
        group: usize,
        add: Option<&MBuf>,
        out: &MBuf,
    ) {
        let (st, sh, sw) = stride;
        let tp = pad_t.0 + t + pad_t.1;
        assert!(t > 0 && tp.is_multiple_of(st) && h.is_multiple_of(sh) && w.is_multiple_of(sw));
        let full = c * st * sh * sw;
        assert!(group > 0 && full.is_multiple_of(group));
        let (ot, oh, ow) = (tp / st, h / sh, w / sw);
        let n = full / group * ot * oh * ow;
        assert!(n <= out.len && c * t * h * w <= x.len);
        let pipe = self.pipeline("vae_space_to_depth", || shaders::VAE_S2D.to_string());
        let p = [
            n as u32,
            t as u32,
            h as u32,
            w as u32,
            st as u32,
            sh as u32,
            sw as u32,
            pad_t.0 as u32,
            group as u32,
            add.is_some() as u32,
            ot as u32,
            oh as u32,
            ow as u32,
        ];
        self.dispatch(
            &pipe,
            &p,
            &[x, add.unwrap_or(&self.inner.dummy), out],
            Self::grid(n.div_ceil(256)),
            (256, 1, 1),
        );
    }

    fn depth_to_space3d(
        &self,
        x: &MBuf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        stride: (usize, usize, usize),
        drop_front: usize,
        out: &MBuf,
    ) {
        let (st, sh, sw) = stride;
        assert!(drop_front < t * st);
        let (ot, oh, ow) = (t * st - drop_front, h * sh, w * sw);
        let n = c * ot * oh * ow;
        assert!(n <= out.len && c * st * sh * sw * t * h * w <= x.len);
        let pipe = self.pipeline("vae_depth_to_space", || shaders::VAE_D2S.to_string());
        let p = [
            n as u32,
            t as u32,
            h as u32,
            w as u32,
            st as u32,
            sh as u32,
            sw as u32,
            drop_front as u32,
            ot as u32,
            oh as u32,
            ow as u32,
        ];
        self.dispatch(
            &pipe,
            &p,
            &[x, out],
            Self::grid(n.div_ceil(256)),
            (256, 1, 1),
        );
    }

    // ---- ltx latent upsampler ----
    fn add_act(&self, x: &MBuf, r: &MBuf, n: usize, act: Act) {
        assert!(n <= x.len && n <= r.len);
        assert!(
            (n as u64) * 4 <= self.max_binding_bytes(),
            "add_act: {n} elements exceed one binding"
        );
        if n == 0 {
            return;
        }
        assert!(!Arc::ptr_eq(&x.buf, &r.buf), "add_act: x and r must differ");
        let pipe = self.pipeline("add_act", || shaders::ADD_ACT.to_string());
        let p = [n as u32, act_code(act), 0, 0];
        self.dispatch(&pipe, &p, &[x, r], Self::grid(n.div_ceil(256)), (256, 1, 1));
    }

    // ---- ltx ic ----
    fn attention_grouped(
        &self,
        q: &MBuf,
        k: &MBuf,
        v: &MBuf,
        heads: usize,
        kv_heads: usize,
        n: usize,
        d: usize,
        groups: &MBuf,
        weights: &MBuf,
        out: &MBuf,
    ) {
        assert!(
            d <= 512 && d.is_multiple_of(4),
            "attention_grouped: head_dim {d}"
        );
        assert!(heads.is_multiple_of(kv_heads));
        assert!(n as u32 <= MAX_DIM && heads as u32 <= MAX_DIM);
        assert!(n <= groups.len && n <= weights.len);
        if n == 0 {
            return;
        }
        let pipe = self.pipeline("attn_grouped", || shaders::ATTN_GROUPED.to_string());
        let p = [
            heads as u32,
            (heads / kv_heads) as u32,
            n as u32,
            d as u32,
            (1.0 / (d as f32).sqrt()).to_bits(),
            0,
            0,
            0,
        ];
        self.dispatch(
            &pipe,
            &p,
            &[q, k, v, groups, weights, out],
            (n as u32, heads as u32, 1),
            (128, 1, 1),
        );
    }

    // ---- ltx decoders ----
    fn tone_map(&self, x: &MBuf, n: usize, compression: f32) {
        assert!(n <= x.len);
        assert!(
            (n as u64) * 4 <= self.max_binding_bytes(),
            "tone_map: {n} elements exceed one binding"
        );
        if n == 0 {
            return;
        }
        let pipe = self.pipeline("tone_map", || shaders::TONE_MAP.to_string());
        let p = [n as u32, (compression * 0.75).to_bits(), 0, 0];
        self.dispatch(&pipe, &p, &[x], Self::grid(n.div_ceil(256)), (256, 1, 1));
    }

    fn neighborhood_attention(
        &self,
        q: &MBuf,
        k: &MBuf,
        v: &MBuf,
        heads: usize,
        grid: (usize, usize, usize),
        kernel: (usize, usize, usize),
        d: usize,
        out: &MBuf,
    ) {
        let (gt, gh, gw) = grid;
        let rows = gt * gh * gw;
        let n = heads * rows * d;
        assert!(d <= 128, "neighborhood_attention: head dim {d} > 128");
        assert!(n <= q.len && n <= k.len && n <= v.len && n <= out.len);
        // The window spans whole frames of keys, so the buffers bind whole:
        // checked against the device's own limit, not a forced `max_binding`.
        let dev = self.inner.device.max_buffer_length();
        assert!(
            (n as u64) * 4 <= dev,
            "neighborhood_attention: {n} elements exceed one binding"
        );
        if n == 0 {
            return;
        }
        let pipe = self.pipeline("neighborhood_attn", || {
            shaders::NEIGHBORHOOD_ATTN.to_string()
        });
        let p = [
            rows as u32,
            heads as u32,
            d as u32,
            gt as u32,
            gh as u32,
            gw as u32,
            kernel.0.min(gt) as u32,
            kernel.1.min(gh) as u32,
            kernel.2.min(gw) as u32,
            (1.0 / (d as f32).sqrt()).to_bits(),
            0,
            0,
        ];
        self.dispatch(
            &pipe,
            &p,
            &[q, k, v, out],
            Self::grid(rows * heads),
            (64, 1, 1),
        );
    }
}
