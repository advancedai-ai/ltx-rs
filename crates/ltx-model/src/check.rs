//! Backend conformance: every op, then the tiny models, against the CPU
//! reference on the same random inputs. `ltx check --backend …` runs this on
//! real hardware; the WebGPU backend runs it in CI on lavapipe.
//!
//! Shapes hit tile edges: rows and columns that are not multiples of 64, odd
//! head counts, sequence lengths below one VSA tile, partial tiles.

use ltx_core::{
    backend::{
        Act, Backend, Conv1dShape, Conv3dShape, ConvEpilogue, ConvShape, ConvT1dShape, FlowStep,
        Gate, HeadNorm, ModRef, ModTable, Modulation, Pad, Rope, Snake,
    },
    quant::{Mxfp8, Nvfp4, Q4, Q8},
    rng::Rng,
    vsa::{Segment, VsaSpec},
};
use ltx_cpu::Cpu;

#[derive(Debug, Clone)]
pub struct CheckResult {
    pub name: String,
    /// `max |a − b| / (max |b| + 1e-6)` over the output.
    pub rel_err: f32,
    pub ok: bool,
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    rel_slack(a, b, None)
}

/// [`rel`] with a per-element allowance taken off each difference first:
/// the FP8 cases pass the oracle's rounding-boundary slack here.
fn rel_slack(a: &[f32], b: &[f32], slack: Option<&[f32]>) -> f32 {
    assert_eq!(a.len(), b.len(), "output lengths differ");
    if let Some(s) = slack {
        assert_eq!(s.len(), b.len(), "slack length differs");
    }
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    let worst = a.iter().zip(b).enumerate().fold(0f32, |m, (i, (x, y))| {
        let d = (x - y).abs() - slack.map_or(0.0, |s| s[i]);
        if d.is_nan() { f32::INFINITY } else { m.max(d) }
    });
    worst / scale
}

struct Pair<'a, B: Backend> {
    be: &'a B,
    tol: f32,
    out: Vec<CheckResult>,
}

impl<B: Backend> Pair<'_, B> {
    fn record(&mut self, name: impl Into<String>, got: Vec<f32>, want: Vec<f32>) {
        self.record_deep(name, got, want, 1.0);
    }

    /// [`Pair::record`] for a whole tiny model of 20+ layers, allowed
    /// `slack` × the op tolerance: bf16 activations (CUDA) round once per
    /// layer, and the tiny vocoder + BWE and VAE decode sit at 3.3–3.8e-2 of
    /// the CPU on an RTX PRO 6000 while every op case and the real-weights
    /// decode (CUDA vs WebGPU, no element off by 10 %) are inside the band.
    fn record_deep(&mut self, name: impl Into<String>, got: Vec<f32>, want: Vec<f32>, slack: f32) {
        let e = rel(&got, &want);
        self.out.push(CheckResult {
            name: name.into(),
            rel_err: e,
            ok: e <= self.tol * slack,
        });
    }
}

/// Type-erased access so one closure can drive two backends.
trait Runner {
    fn run(&self, f: &mut dyn FnMut(&dyn ErasedBackend) -> Vec<f32>) -> Vec<f32>;
}

/// The subset of ops exercised by the checks, over erased buffers.
pub trait ErasedBackend {
    fn linear(
        &self,
        x: &[f32],
        x_row: usize,
        rows: usize,
        w: &Mat,
        bias: Option<&[f32]>,
        act: Act,
        y_rows: usize,
        y_row: usize,
    ) -> Vec<f32>;
    /// `y0` with `x[x_row..x_row + rows] · Wᵀ` added at row `y_row`.
    fn linear_add(
        &self,
        x: &[f32],
        x_row: usize,
        rows: usize,
        w: &Mat,
        y0: &[f32],
        y_row: usize,
    ) -> Vec<f32>;
    fn swiglu(&self, x: &[f32], rows: usize, dim: usize) -> Vec<f32>;
    fn rms_norm(
        &self,
        x: &[f32],
        rows: usize,
        dim: usize,
        w: Option<&[f32]>,
        m: Option<(&[f32], &[u32], usize, usize, usize)>,
        eps: f32,
    ) -> Vec<f32>;
    fn residual_rms_norm(
        &self,
        h: &[f32],
        a: &[f32],
        rows: usize,
        dim: usize,
        gate: GateSpec<'_>,
        w: Option<&[f32]>,
        m: Option<(&[f32], &[u32], usize, usize, usize)>,
        eps: f32,
    ) -> (Vec<f32>, Vec<f32>);
    fn gate_residual(
        &self,
        h: &[f32],
        a: &[f32],
        rows: usize,
        dim: usize,
        gate: GateSpec<'_>,
    ) -> Vec<f32>;
    fn layer_norm(
        &self,
        x: &[f32],
        rows: usize,
        dim: usize,
        w: Option<&[f32]>,
        b: Option<&[f32]>,
        eps: f32,
    ) -> Vec<f32>;
    fn head_split(
        &self,
        src: &[f32],
        rows: usize,
        stride: usize,
        col: usize,
        heads: usize,
        hd: usize,
        norm: Option<(Option<&[f32]>, f32)>,
        rope: Option<(&[f32], &[f32], usize)>,
    ) -> Vec<f32>;
    fn attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        heads: usize,
        kv: usize,
        sq: usize,
        sk: usize,
        d: usize,
        causal: bool,
    ) -> Vec<f32>;
    fn attention_qk8(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        heads: usize,
        kv: usize,
        sq: usize,
        sk: usize,
        d: usize,
        causal: bool,
        pv8: bool,
    ) -> Vec<f32>;
    fn vsa(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gate: Option<&[f32]>,
        spec: &VsaSpec,
    ) -> Vec<f32>;
    fn patchify(
        &self,
        latent: &[f32],
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        patch: (usize, usize, usize),
        out_rows: usize,
        out_row: usize,
    ) -> Vec<f32>;
    fn unpatchify(
        &self,
        x: &[f32],
        x_row: usize,
        stride: usize,
        col: usize,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        patch: (usize, usize, usize),
    ) -> Vec<f32>;
    fn flow_step(
        &self,
        x: &[f32],
        off: usize,
        v: &[f32],
        v_off: usize,
        noise: Option<&[f32]>,
        n: usize,
        step: FlowStep,
    ) -> Vec<f32>;
    fn axpby(
        &self,
        y: &[f32],
        off: usize,
        a: f32,
        x: &[f32],
        x_off: usize,
        b: f32,
        n: usize,
    ) -> Vec<f32>;
    fn channel_affine(
        &self,
        x: &[f32],
        c: usize,
        inner: usize,
        scale: &[f32],
        shift: Option<&[f32]>,
    ) -> Vec<f32>;
    fn conv2d(
        &self,
        a: &[f32],
        b: Option<&[f32]>,
        shape: &ConvShape,
        w: &[f32],
        bias: Option<&[f32]>,
        ep: Ep<'_>,
    ) -> Vec<f32>;
    fn conv3d(
        &self,
        x: &[f32],
        shape: &Conv3dShape,
        w: &[f32],
        bias: Option<&[f32]>,
        ep: Ep<'_>,
    ) -> Vec<f32>;
    fn conv1d(
        &self,
        x: &[f32],
        shape: &Conv1dShape,
        w: &[f32],
        bias: Option<&[f32]>,
        ep: Ep<'_>,
    ) -> Vec<f32>;
    fn replicate_pad1d(
        &self,
        x: &[f32],
        c: usize,
        len: usize,
        left: usize,
        right: usize,
    ) -> Vec<f32>;
    fn conv_transpose1d(
        &self,
        x: &[f32],
        shape: &ConvT1dShape,
        w: &[f32],
        bias: Option<&[f32]>,
    ) -> Vec<f32>;
    fn group_norm(
        &self,
        x: &[f32],
        c: usize,
        t: usize,
        hw: usize,
        groups: usize,
        per_frame: bool,
        w: &[f32],
        b: &[f32],
        eps: f32,
        act: Act,
    ) -> Vec<f32>;
    fn snake(
        &self,
        x: &[f32],
        c: usize,
        len: usize,
        alpha: &[f32],
        beta: Option<&[f32]>,
    ) -> Vec<f32>;
    fn trilinear(
        &self,
        x: &[f32],
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        t2: usize,
        h2: usize,
        w2: usize,
    ) -> Vec<f32>;
    fn pixel_shuffle(
        &self,
        x: &[f32],
        frames: usize,
        c: usize,
        h: usize,
        w: usize,
        r: usize,
    ) -> Vec<f32>;
    fn tanh_clamp(&self, x: &[f32], s: f32) -> Vec<f32>;
    fn clamp(&self, x: &[f32], lo: f32, hi: f32) -> Vec<f32>;
    // ---- ltx dit ----
    #[allow(clippy::too_many_arguments)]
    fn head_split_rope_heads(
        &self,
        src: &[f32],
        rows: usize,
        stride: usize,
        col: usize,
        heads: usize,
        hd: usize,
        cos: &[f32],
        sin: &[f32],
        rot: usize,
    ) -> Vec<f32>;
    fn head_gate(
        &self,
        x: &[f32],
        rows: usize,
        heads: usize,
        hd: usize,
        logits: &[f32],
    ) -> Vec<f32>;
}

/// A weight in one of the formats the backends accept.
pub enum Mat<'a> {
    F32(&'a [f32], usize, usize),
    Q8(&'a Q8),
    Q4(&'a Q4),
    Nvfp4(&'a Nvfp4),
    Mxfp8(&'a Mxfp8),
}

#[derive(Clone, Copy)]
pub enum GateSpec<'a> {
    None,
    Vector(&'a [f32]),
    Table(&'a [f32], &'a [u32], usize, usize),
}

#[derive(Clone, Copy)]
pub enum Ep<'a> {
    None,
    Relu,
    AddRelu(&'a [f32]),
    Add(&'a [f32]),
    /// Per-output-channel PReLU slopes (`conv2d` only).
    Prelu(&'a [f32]),
}

struct BackendRunner<'a, B: Backend>(&'a B);

impl<B: Backend> Runner for BackendRunner<'_, B> {
    fn run(&self, f: &mut dyn FnMut(&dyn ErasedBackend) -> Vec<f32>) -> Vec<f32> {
        f(self)
    }
}

impl<B: Backend> BackendRunner<'_, B> {
    fn mat(&self, m: &Mat<'_>) -> B::Weight {
        match m {
            Mat::F32(w, r, c) => self.0.weight(w, *r, *c),
            Mat::Q8(q) => self.0.weight_q8(q),
            Mat::Q4(q) => self.0.weight_q4(q),
            Mat::Nvfp4(q) => self.0.weight_nvfp4(q),
            Mat::Mxfp8(q) => self.0.weight_mxfp8(q),
        }
    }
}

impl<B: Backend> ErasedBackend for BackendRunner<'_, B> {
    fn linear(
        &self,
        x: &[f32],
        x_row: usize,
        rows: usize,
        w: &Mat,
        bias: Option<&[f32]>,
        act: Act,
        y_rows: usize,
        y_row: usize,
    ) -> Vec<f32> {
        let be = self.0;
        let (gx, gw) = (be.upload(x), self.mat(w));
        let gb = bias.map(|b| be.upload(b));
        let n = match w {
            Mat::F32(_, r, _) => *r,
            Mat::Q8(q) => q.rows,
            Mat::Q4(q) => q.rows,
            Mat::Nvfp4(q) => q.rows,
            Mat::Mxfp8(q) => q.rows,
        };
        let gy = be.alloc(y_rows * n);
        be.linear(&gx, x_row, rows, &gw, gb.as_ref(), act, &gy, y_row);
        be.download(&gy)
    }
    fn linear_add(
        &self,
        x: &[f32],
        x_row: usize,
        rows: usize,
        w: &Mat,
        y0: &[f32],
        y_row: usize,
    ) -> Vec<f32> {
        let be = self.0;
        let n = match w {
            Mat::F32(_, r, _) => *r,
            Mat::Q8(q) => q.rows,
            Mat::Q4(q) => q.rows,
            Mat::Nvfp4(q) => q.rows,
            Mat::Mxfp8(q) => q.rows,
        };
        let (gx, gw, gy) = (be.upload(x), self.mat(w), be.upload(y0));
        be.linear_add(&gx, x_row, rows, &gw, n, &gy, y_row);
        be.download(&gy)
    }
    fn swiglu(&self, x: &[f32], rows: usize, dim: usize) -> Vec<f32> {
        let be = self.0;
        let o = be.alloc(rows * dim);
        be.swiglu(&be.upload(x), rows, dim, &o);
        be.download(&o)
    }
    fn rms_norm(
        &self,
        x: &[f32],
        rows: usize,
        dim: usize,
        w: Option<&[f32]>,
        m: Option<(&[f32], &[u32], usize, usize, usize)>,
        eps: f32,
    ) -> Vec<f32> {
        let be = self.0;
        let gx = be.upload(x);
        let gw = w.map(|w| be.upload(w));
        let gm = m.map(|(t, i, _, _, _)| (be.upload_table(t), be.upload_u32(i)));
        let o = be.alloc(rows * dim);
        let modulation = match (&gm, m) {
            (Some((t, i)), Some((_, _, slots, sc, sh))) => Modulation::Table {
                m: ModTable {
                    table: t,
                    idx: i,
                    slots,
                },
                scale: sc,
                shift: sh,
            },
            _ => Modulation::None,
        };
        be.rms_norm(&gx, rows, dim, gw.as_ref(), modulation, eps, &o);
        be.download(&o)
    }
    fn residual_rms_norm(
        &self,
        h: &[f32],
        a: &[f32],
        rows: usize,
        dim: usize,
        gate: GateSpec<'_>,
        w: Option<&[f32]>,
        m: Option<(&[f32], &[u32], usize, usize, usize)>,
        eps: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let be = self.0;
        let (gh, ga) = (be.upload(h), be.upload(a));
        let gw = w.map(|w| be.upload(w));
        let gm = m.map(|(t, i, _, _, _)| (be.upload_table(t), be.upload_u32(i)));
        let gg = match gate {
            GateSpec::Vector(v) => Some((be.upload(v), None)),
            GateSpec::Table(t, i, _, _) => Some((be.upload_table(t), Some(be.upload_u32(i)))),
            GateSpec::None => None,
        };
        let o = be.alloc(rows * dim);
        let modulation = match (&gm, m) {
            (Some((t, i)), Some((_, _, slots, sc, sh))) => Modulation::Table {
                m: ModTable {
                    table: t,
                    idx: i,
                    slots,
                },
                scale: sc,
                shift: sh,
            },
            _ => Modulation::None,
        };
        let g = match (&gg, gate) {
            (Some((v, None)), GateSpec::Vector(_)) => Gate::Vector(v),
            (Some((t, Some(i))), GateSpec::Table(_, _, slots, slot)) => Gate::Table(ModRef {
                table: ModTable {
                    table: t,
                    idx: i,
                    slots,
                },
                slot,
            }),
            _ => Gate::None,
        };
        be.residual_rms_norm(&gh, &ga, rows, dim, g, gw.as_ref(), modulation, eps, &o);
        (be.download(&gh), be.download(&o))
    }
    fn gate_residual(
        &self,
        h: &[f32],
        a: &[f32],
        rows: usize,
        dim: usize,
        gate: GateSpec<'_>,
    ) -> Vec<f32> {
        let be = self.0;
        let (gh, ga) = (be.upload(h), be.upload(a));
        let gg = match gate {
            GateSpec::Vector(v) => Some((be.upload(v), None)),
            GateSpec::Table(t, i, _, _) => Some((be.upload_table(t), Some(be.upload_u32(i)))),
            GateSpec::None => None,
        };
        let g = match (&gg, gate) {
            (Some((v, None)), GateSpec::Vector(_)) => Gate::Vector(v),
            (Some((t, Some(i))), GateSpec::Table(_, _, slots, slot)) => Gate::Table(ModRef {
                table: ModTable {
                    table: t,
                    idx: i,
                    slots,
                },
                slot,
            }),
            _ => Gate::None,
        };
        be.gate_residual(&gh, &ga, rows, dim, g);
        be.download(&gh)
    }
    fn layer_norm(
        &self,
        x: &[f32],
        rows: usize,
        dim: usize,
        w: Option<&[f32]>,
        b: Option<&[f32]>,
        eps: f32,
    ) -> Vec<f32> {
        let be = self.0;
        let gw = w.map(|w| be.upload(w));
        let gb = b.map(|b| be.upload(b));
        let o = be.alloc(rows * dim);
        be.layer_norm(&be.upload(x), rows, dim, gw.as_ref(), gb.as_ref(), eps, &o);
        be.download(&o)
    }
    fn head_split(
        &self,
        src: &[f32],
        rows: usize,
        stride: usize,
        col: usize,
        heads: usize,
        hd: usize,
        norm: Option<(Option<&[f32]>, f32)>,
        rope: Option<(&[f32], &[f32], usize)>,
    ) -> Vec<f32> {
        let be = self.0;
        let gs = be.upload(src);
        let nw = norm.and_then(|(w, _)| w.map(|w| be.upload(w)));
        let rp = rope.map(|(c, s, _)| (be.upload_table(c), be.upload_table(s)));
        let o = be.alloc(heads * rows * hd);
        let hn = norm.map(|(_, eps)| HeadNorm {
            w: nw.as_ref(),
            eps,
        });
        let rr = match (&rp, rope) {
            (Some((c, s)), Some((_, _, rot))) => Some(Rope {
                cos: c,
                sin: s,
                rot,
            }),
            _ => None,
        };
        be.head_split(&gs, rows, stride, col, heads, hd, hn, rr, &o);
        be.download(&o)
    }
    fn attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        heads: usize,
        kv: usize,
        sq: usize,
        sk: usize,
        d: usize,
        causal: bool,
    ) -> Vec<f32> {
        let be = self.0;
        let o = be.alloc(sq * heads * d);
        be.attention(
            &be.upload(q),
            &be.upload(k),
            &be.upload(v),
            heads,
            kv,
            sq,
            sk,
            d,
            causal,
            &o,
        );
        be.download(&o)
    }
    fn attention_qk8(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        heads: usize,
        kv: usize,
        sq: usize,
        sk: usize,
        d: usize,
        causal: bool,
        pv8: bool,
    ) -> Vec<f32> {
        let be = self.0;
        let o = be.alloc(sq * heads * d);
        be.attention_qk8(
            &be.upload(q),
            &be.upload(k),
            &be.upload(v),
            heads,
            kv,
            sq,
            sk,
            d,
            causal,
            pv8,
            &o,
        );
        be.download(&o)
    }
    fn vsa(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gate: Option<&[f32]>,
        spec: &VsaSpec,
    ) -> Vec<f32> {
        let be = self.0;
        let st = be.vsa_prepare(spec);
        let o = be.alloc(spec.plan.seq * spec.heads * spec.head_dim);
        let g = gate.map(|g| be.upload(g));
        be.vsa_attention(
            &be.upload(q),
            &be.upload(k),
            &be.upload(v),
            g.as_ref(),
            &st,
            &o,
        );
        be.download(&o)
    }
    fn patchify(
        &self,
        latent: &[f32],
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        patch: (usize, usize, usize),
        out_rows: usize,
        out_row: usize,
    ) -> Vec<f32> {
        let be = self.0;
        let f = c * patch.0 * patch.1 * patch.2;
        let o = be.alloc(out_rows * f);
        be.patchify(&be.upload(latent), c, t, h, w, patch, &o, out_row);
        be.download(&o)
    }
    fn unpatchify(
        &self,
        x: &[f32],
        x_row: usize,
        stride: usize,
        col: usize,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        patch: (usize, usize, usize),
    ) -> Vec<f32> {
        let be = self.0;
        let o = be.alloc(c * t * h * w);
        be.unpatchify(&be.upload(x), x_row, stride, col, c, t, h, w, patch, &o);
        be.download(&o)
    }
    fn flow_step(
        &self,
        x: &[f32],
        off: usize,
        v: &[f32],
        v_off: usize,
        noise: Option<&[f32]>,
        n: usize,
        step: FlowStep,
    ) -> Vec<f32> {
        let be = self.0;
        let gx = be.upload(x);
        let gn = noise.map(|z| be.upload(z));
        be.flow_step(&gx, off, &be.upload(v), v_off, gn.as_ref(), n, step);
        be.download(&gx)
    }
    fn axpby(
        &self,
        y: &[f32],
        off: usize,
        a: f32,
        x: &[f32],
        x_off: usize,
        b: f32,
        n: usize,
    ) -> Vec<f32> {
        let be = self.0;
        let gy = be.upload(y);
        be.axpby(&gy, off, a, &be.upload(x), x_off, b, n);
        be.download(&gy)
    }
    fn channel_affine(
        &self,
        x: &[f32],
        c: usize,
        inner: usize,
        scale: &[f32],
        shift: Option<&[f32]>,
    ) -> Vec<f32> {
        let be = self.0;
        let o = be.alloc(c * inner);
        let sh = shift.map(|s| be.upload(s));
        be.channel_affine(&be.upload(x), c, inner, &be.upload(scale), sh.as_ref(), &o);
        be.download(&o)
    }
    fn conv2d(
        &self,
        a: &[f32],
        b: Option<&[f32]>,
        shape: &ConvShape,
        w: &[f32],
        bias: Option<&[f32]>,
        ep: Ep<'_>,
    ) -> Vec<f32> {
        let be = self.0;
        let ga = be.upload(a);
        let gb = b.map(|b| be.upload(b));
        let gw = be.weight(w, shape.cout, shape.k_len());
        let gbias = bias.map(|b| be.upload(b));
        let res = match ep {
            Ep::AddRelu(r) | Ep::Add(r) | Ep::Prelu(r) => Some(be.upload(r)),
            _ => None,
        };
        let o = be.alloc(shape.out_len());
        let e = match (ep, &res) {
            (Ep::None, _) => ConvEpilogue::None,
            (Ep::Relu, _) => ConvEpilogue::Relu,
            (Ep::AddRelu(_), Some(r)) => ConvEpilogue::AddRelu(r),
            (Ep::Add(_), Some(r)) => ConvEpilogue::Add(r),
            (Ep::Prelu(_), Some(r)) => ConvEpilogue::Prelu(r),
            _ => unreachable!(),
        };
        be.conv2d(&ga, gb.as_ref(), shape, &gw, gbias.as_ref(), e, &o);
        be.download(&o)
    }
    fn conv3d(
        &self,
        x: &[f32],
        shape: &Conv3dShape,
        w: &[f32],
        bias: Option<&[f32]>,
        ep: Ep<'_>,
    ) -> Vec<f32> {
        let be = self.0;
        let gw = be.weight(w, shape.cout, shape.k_len());
        let gbias = bias.map(|b| be.upload(b));
        let res = match ep {
            Ep::AddRelu(r) | Ep::Add(r) => Some(be.upload(r)),
            _ => None,
        };
        let o = be.alloc(shape.out_len());
        let e = match (ep, &res) {
            (Ep::None, _) => ConvEpilogue::None,
            (Ep::Relu, _) => ConvEpilogue::Relu,
            (Ep::AddRelu(_), Some(r)) => ConvEpilogue::AddRelu(r),
            (Ep::Add(_), Some(r)) => ConvEpilogue::Add(r),
            _ => unreachable!(),
        };
        be.conv3d(&be.upload(x), shape, &gw, gbias.as_ref(), e, &o);
        be.download(&o)
    }
    fn conv1d(
        &self,
        x: &[f32],
        shape: &Conv1dShape,
        w: &[f32],
        bias: Option<&[f32]>,
        ep: Ep<'_>,
    ) -> Vec<f32> {
        let be = self.0;
        let gw = be.weight(w, shape.cout, (shape.cin / shape.groups) * shape.k);
        let gbias = bias.map(|b| be.upload(b));
        let res = match ep {
            Ep::AddRelu(r) | Ep::Add(r) => Some(be.upload(r)),
            _ => None,
        };
        let o = be.alloc(shape.out_len());
        let e = match (ep, &res) {
            (Ep::None, _) => ConvEpilogue::None,
            (Ep::Relu, _) => ConvEpilogue::Relu,
            (Ep::AddRelu(_), Some(r)) => ConvEpilogue::AddRelu(r),
            (Ep::Add(_), Some(r)) => ConvEpilogue::Add(r),
            _ => unreachable!(),
        };
        be.conv1d(&be.upload(x), shape, &gw, gbias.as_ref(), e, &o);
        be.download(&o)
    }
    fn replicate_pad1d(
        &self,
        x: &[f32],
        c: usize,
        len: usize,
        left: usize,
        right: usize,
    ) -> Vec<f32> {
        let be = self.0;
        let o = be.alloc(c * (len + left + right));
        be.replicate_pad1d(&be.upload(x), c, len, left, right, &o);
        be.download(&o)
    }
    fn conv_transpose1d(
        &self,
        x: &[f32],
        shape: &ConvT1dShape,
        w: &[f32],
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        let be = self.0;
        let gw = be.weight(w, shape.cin, (shape.cout / shape.groups) * shape.k);
        let gbias = bias.map(|b| be.upload(b));
        let o = be.alloc(shape.out_len());
        be.conv_transpose1d(&be.upload(x), shape, &gw, gbias.as_ref(), &o);
        be.download(&o)
    }
    fn group_norm(
        &self,
        x: &[f32],
        c: usize,
        t: usize,
        hw: usize,
        groups: usize,
        per_frame: bool,
        w: &[f32],
        b: &[f32],
        eps: f32,
        act: Act,
    ) -> Vec<f32> {
        let be = self.0;
        let o = be.alloc(c * t * hw);
        be.group_norm(
            &be.upload(x),
            c,
            t,
            hw,
            groups,
            per_frame,
            &be.upload(w),
            &be.upload(b),
            eps,
            act,
            &o,
        );
        be.download(&o)
    }
    fn snake(
        &self,
        x: &[f32],
        c: usize,
        len: usize,
        alpha: &[f32],
        beta: Option<&[f32]>,
    ) -> Vec<f32> {
        let be = self.0;
        let gx = be.upload(x);
        let ga = be.upload(alpha);
        match beta {
            None => be.snake(&gx, c, len, Snake::Alpha(&ga)),
            Some(b) => {
                let gb = be.upload(b);
                be.snake(
                    &gx,
                    c,
                    len,
                    Snake::AlphaBeta {
                        alpha: &ga,
                        beta: &gb,
                    },
                );
            }
        }
        be.download(&gx)
    }
    fn trilinear(
        &self,
        x: &[f32],
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        t2: usize,
        h2: usize,
        w2: usize,
    ) -> Vec<f32> {
        let be = self.0;
        let o = be.alloc(c * t2 * h2 * w2);
        be.trilinear_resize(&be.upload(x), c, t, h, w, t2, h2, w2, &o);
        be.download(&o)
    }
    fn pixel_shuffle(
        &self,
        x: &[f32],
        frames: usize,
        c: usize,
        h: usize,
        w: usize,
        r: usize,
    ) -> Vec<f32> {
        let be = self.0;
        let o = be.alloc(frames * c * h * w * r * r);
        be.pixel_shuffle(&be.upload(x), frames, c, h, w, r, &o);
        be.download(&o)
    }
    fn tanh_clamp(&self, x: &[f32], s: f32) -> Vec<f32> {
        let be = self.0;
        let gx = be.upload(x);
        be.tanh_clamp(&gx, x.len(), s);
        be.download(&gx)
    }
    fn clamp(&self, x: &[f32], lo: f32, hi: f32) -> Vec<f32> {
        let be = self.0;
        let gx = be.upload(x);
        be.clamp(&gx, x.len(), lo, hi);
        be.download(&gx)
    }
    // ---- ltx dit ----
    fn head_split_rope_heads(
        &self,
        src: &[f32],
        rows: usize,
        stride: usize,
        col: usize,
        heads: usize,
        hd: usize,
        cos: &[f32],
        sin: &[f32],
        rot: usize,
    ) -> Vec<f32> {
        let be = self.0;
        let (gs, gc, gn) = (be.upload(src), be.upload_table(cos), be.upload_table(sin));
        let o = be.alloc(heads * rows * hd);
        be.head_split_rope_heads(&gs, rows, stride, col, heads, hd, &gc, &gn, rot, &o);
        be.download(&o)
    }
    fn head_gate(
        &self,
        x: &[f32],
        rows: usize,
        heads: usize,
        hd: usize,
        logits: &[f32],
    ) -> Vec<f32> {
        let be = self.0;
        let (gx, gl) = (be.upload(x), be.upload(logits));
        be.head_gate(&gx, rows, heads, hd, &gl);
        be.download(&gx)
    }
}

impl<B: Backend> Pair<'_, B> {
    fn op(&mut self, name: impl Into<String>, f: impl Fn(&dyn ErasedBackend) -> Vec<f32>) {
        let mut g = |r: &dyn ErasedBackend| f(r);
        let got = BackendRunner(self.be).run(&mut g);
        let want = BackendRunner(&Cpu).run(&mut g);
        self.record(name, got, want);
    }

    /// Two device outputs that must be bit-for-bit the same (a tolerance of
    /// 1e-6 covers nothing but the metric's own epsilon).
    fn record_exact(&mut self, name: impl Into<String>, got: Vec<f32>, want: Vec<f32>) {
        let e = rel(&got, &want);
        self.out.push(CheckResult {
            name: name.into(),
            rel_err: e,
            ok: e <= 1e-6,
        });
    }

    /// An op whose reference comes with a per-element slack (the FP8 P·V
    /// oracles): `want` is what the CPU backend computes for the same call.
    fn op_slack(
        &mut self,
        name: impl Into<String>,
        f: impl Fn(&dyn ErasedBackend) -> Vec<f32>,
        want: Vec<f32>,
        slack: Vec<f32>,
    ) {
        let mut g = |r: &dyn ErasedBackend| f(r);
        let got = BackendRunner(self.be).run(&mut g);
        let e = rel_slack(&got, &want, Some(&slack));
        self.out.push(CheckResult {
            name: name.into(),
            rel_err: e,
            ok: e <= self.tol,
        });
    }
}

/// f32 → bf16 → f32 over a slice: the FP8 cases hand both sides values the
/// device's bf16 upload keeps, so both quantise the same numbers.
fn bf16_all(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| ltx_core::quant::bf16_round(v)).collect()
}

pub fn run_all<B: Backend>(be: &B, tol: f32) -> Vec<CheckResult> {
    let mut p = Pair {
        be,
        tol,
        out: Vec::new(),
    };
    let mut rng = Rng::new(42);
    ops(&mut p, &mut rng);
    models(&mut p);
    p.out
}

/// Just the op checks (fast).
pub fn run_ops<B: Backend>(be: &B, tol: f32) -> Vec<CheckResult> {
    let mut p = Pair {
        be,
        tol,
        out: Vec::new(),
    };
    let mut rng = Rng::new(42);
    ops(&mut p, &mut rng);
    p.out
}

/// `box_rows` (the fast VAE decoder's window gather / scatter): a 2×2
/// batch of boxes off every edge of a padded, per-head grid into the
/// `[window·heads, rows, d]` layout, a token-major grid scattered from an
/// attention output's `[rows, window·heads·d]`, and a repeated box (step
/// 0); its own RNG so the other cases keep their draws.
fn box_rows_check<B: Backend>(p: &mut Pair<'_, B>) {
    // Width 5 takes CUDA's one-bf16 kernel, 16 its 16-byte one.
    for width in [5, 16] {
        box_rows_cases(p, width);
    }
}

fn box_rows_cases<B: Backend>(p: &mut Pair<'_, B>, width: usize) {
    use ltx_core::backend::BoxRows;
    let (be, cpu) = (p.be, &Cpu);
    let mut r = Rng::new(91);
    let grid = (4, 9, 11);
    let g_rows = grid.0 * grid.1 * grid.2;
    let heads = 3;
    let base = BoxRows {
        grid,
        t: (1, 3),
        y: (2, 5),
        x: (1, 6),
        count: (2, 2),
        step: (4, 5),
        heads,
        width,
        grid_off: 2,
        grid_head: g_rows + 3,
        grid_row: 1,
        packed_off: 1,
        packed_win: heads * 32,
        packed_head: 32,
        packed_row: 1,
    };
    let rows = base.rows();
    let cases = [
        ("gather head-major", base, false),
        ("scatter head-major", base, true),
        (
            "scatter token-major",
            BoxRows {
                grid_off: 1,
                grid_head: 1,
                grid_row: heads,
                packed_off: 0,
                packed_win: heads,
                packed_head: 1,
                packed_row: 4 * heads,
                ..base
            },
            true,
        ),
        (
            "gather repeated box",
            BoxRows {
                step: (0, 0),
                ..base
            },
            false,
        ),
    ];
    let g_len = (2 + heads * (g_rows + 3)) * width;
    let p_len = (1 + 4 * heads * 32).max(4 * heads * rows) * width;
    let g = r.normal(g_len);
    let pk = r.normal(p_len);
    for (name, b, scatter) in cases {
        let (gg, gp) = (be.upload(&g), be.upload(&pk));
        be.box_rows(&gg, &gp, &b, scatter);
        let (cg, cp) = (cpu.upload(&g), cpu.upload(&pk));
        cpu.box_rows(&cg, &cp, &b, scatter);
        let (got, want) = if scatter {
            (be.download(&gg), cpu.download(&cg))
        } else {
            (be.download(&gp), cpu.download(&cp))
        };
        p.record(
            format!("box_rows {name}, 2x2 boxes 2x3x5 of 4x9x11, width {width}"),
            got,
            want,
        );
    }
}

fn ops<B: Backend>(p: &mut Pair<'_, B>, rng: &mut Rng) {
    box_rows_check(p);
    audio_ops(p);

    vae_ops(p);
    // linear: odd M/N/K, row offsets, every activation and weight format.
    for &(m, k, n, act) in &[
        (1, 8, 4, Act::None),
        (37, 70, 33, Act::GeluTanh),
        (130, 96, 200, Act::GeluErf),
        (65, 256, 64, Act::Silu),
        (300, 96, 260, Act::None),
        (129, 1536, 130, Act::None),
        (1100, 1536, 200, Act::GeluTanh),
    ] {
        let x = rng.normal((m + 3) * k);
        let w = rng.uniform(n * k, 0.2);
        let b = rng.normal(n);
        p.op(format!("linear {m}x{k}x{n} {act:?}"), |r| {
            r.linear(&x, 3, m, &Mat::F32(&w, n, k), Some(&b), act, m + 2, 2)
        });
        if k % 2 == 0 && m > 1 {
            let q8 = Q8::quantize(&w, n, k);
            p.op(format!("linear int8/{} {m}x{k}x{n}", q8.group), |r| {
                r.linear(&x, 3, m, &Mat::Q8(&q8), Some(&b), act, m + 2, 2)
            });
            let q4 = Q4::quantize(&w, n, k, 64, k % 64 != 0);
            p.op(format!("linear int4/{} {m}x{k}x{n}", q4.group), |r| {
                r.linear(&x, 3, m, &Mat::Q4(&q4), Some(&b), act, m + 2, 2)
            });
            if k % 16 == 0 {
                let nv = synth_nvfp4(&w, n, k);
                p.op(format!("linear nvfp4 {m}x{k}x{n}"), |r| {
                    r.linear(&x, 3, m, &Mat::Nvfp4(&nv), None, act, m + 2, 2)
                });
                // The same matrix in ComfyUI's nibble order (first code high).
                let nvh = Nvfp4 {
                    packed: nv.packed.iter().map(|b| (b << 4) | (b >> 4)).collect(),
                    first_high: true,
                    ..nv.clone()
                };
                p.op(format!("linear nvfp4 first-high {m}x{k}x{n}"), |r| {
                    r.linear(&x, 3, m, &Mat::Nvfp4(&nvh), None, act, m + 2, 2)
                });
                // W4A4: the activations through NVFP4 as well (FP4 tensor
                // cores on sm_100+, emulated elsewhere), with a bias.
                if k % 32 == 0 {
                    let nva = Nvfp4 {
                        act4: true,
                        ..nvh.clone()
                    };
                    p.op(format!("linear nvfp4 w4a4 {m}x{k}x{n} {act:?}"), |r| {
                        r.linear(&x, 3, m, &Mat::Nvfp4(&nva), Some(&b), act, m + 2, 2)
                    });
                }
            }
            if k % 32 == 0 {
                // MXFP8 W8A8: the reference rounds the activations too, so the
                // FP8 tensor-core path and the emulation must both match it.
                let mx = Mxfp8::quantize(&w, n, k);
                p.op(format!("linear mxfp8 {m}x{k}x{n} {act:?}"), |r| {
                    r.linear(&x, 3, m, &Mat::Mxfp8(&mx), Some(&b), act, m + 2, 2)
                });
                p.op(format!("linear mxfp8 no-bias {m}x{k}x{n}"), |r| {
                    r.linear(&x, 0, m, &Mat::Mxfp8(&mx), None, Act::None, m, 0)
                });
            }
        }
    }
    // MXFP8 with n a multiple of 256: the CUDA backend splits such GEMMs along N
    // when `LTX_CUDA_MX_SPLIT_MIN` allows (the default threshold is 24576).
    {
        let (m, k, n) = (130, 64, 512);
        let x = rng.normal((m + 3) * k);
        let w = rng.uniform(n * k, 0.2);
        let b = rng.normal(n);
        let mx = Mxfp8::quantize(&w, n, k);
        p.op(
            format!("linear mxfp8 {m}x{k}x{n} GeluTanh (split-able)"),
            |r| {
                r.linear(
                    &x,
                    3,
                    m,
                    &Mat::Mxfp8(&mx),
                    Some(&b),
                    Act::GeluTanh,
                    m + 2,
                    2,
                )
            },
        );
        p.op(
            format!("linear mxfp8 no-bias {m}x{k}x{n} (split-able)"),
            |r| r.linear(&x, 1, m, &Mat::Mxfp8(&mx), None, Act::Silu, m + 1, 1),
        );
    }
    // A shape the CUDA backend's per-shape split decision applies to (n ≥ 16384,
    // n % 256 == 0, rows ≥ 1024): its first call times the whole and split
    // plans (and, under `LTX_STALL` / `LTX_PROFILE`, a plain-FP8 probe) and must
    // return the chosen plan's output. A probe that wrote into y once passed
    // every case above because none of them reached this branch
    // (`docs/runs/2026-11-14-runpod-6000s-probe-bug`); the first and second
    // calls must also agree exactly on every backend.
    {
        let (m, k, n) = (1024, 64, 16384);
        let x = rng.normal(m * k);
        let w = rng.uniform(n * k, 0.2);
        let b = rng.normal(n);
        let mx = Mxfp8::quantize(&w, n, k);
        let mut g =
            |r: &dyn ErasedBackend| r.linear(&x, 0, m, &Mat::Mxfp8(&mx), Some(&b), Act::None, m, 0);
        let first = BackendRunner(p.be).run(&mut g);
        let second = BackendRunner(p.be).run(&mut g);
        let want = BackendRunner(&Cpu).run(&mut g);
        p.record(
            format!("linear mxfp8 {m}x{k}x{n} first call (split-decided)"),
            first.clone(),
            want,
        );
        p.record_exact(
            format!("linear mxfp8 {m}x{k}x{n} second call == first"),
            second,
            first,
        );
    }
    // linear_add (an unmerged LoRA branch's up-projection): y += x·Wᵀ into a
    // row offset of a buffer that already holds values.
    {
        let (m, k, n) = (37, 24, 40);
        let x = rng.normal((m + 3) * k);
        let w = rng.uniform(n * k, 0.3);
        let y0 = rng.normal((m + 5) * n);
        p.op(format!("linear_add {m}x{k}x{n}"), |r| {
            r.linear_add(&x, 3, m, &Mat::F32(&w, n, k), &y0, 2)
        });
    }
    // swiglu
    {
        let x = rng.normal(19 * 2 * 48);
        p.op("swiglu 19x48", |r| r.swiglu(&x, 19, 48));
    }
    // Norms with row-indexed tables.
    let (rows, dim) = (19, 96);
    let h = rng.normal(rows * dim);
    let a = rng.normal(rows * dim);
    let table = rng.uniform(3 * 6 * dim, 0.5);
    let idx: Vec<u32> = (0..rows as u32).map(|i| i % 3).collect();
    let nw: Vec<f32> = rng.uniform(dim, 0.5).iter().map(|v| v + 1.0).collect();
    let nb = rng.uniform(dim, 0.5);
    p.op("rms_norm plain", |r| {
        r.rms_norm(&h, rows, dim, Some(&nw), None, 1e-5)
    });
    p.op("rms_norm mod", |r| {
        r.rms_norm(
            &h,
            rows,
            dim,
            Some(&nw),
            Some((&table, &idx, 6, 1, 0)),
            1e-5,
        )
    });
    p.op("residual_rms_norm table-gate", |r| {
        let (hh, nn) = r.residual_rms_norm(
            &h,
            &a,
            rows,
            dim,
            GateSpec::Table(&table, &idx, 6, 2),
            Some(&nw),
            Some((&table, &idx, 6, 4, 3)),
            1e-5,
        );
        [hh, nn].concat()
    });
    p.op("residual_rms_norm vector-gate", |r| {
        let (hh, nn) = r.residual_rms_norm(
            &h,
            &a,
            rows,
            dim,
            GateSpec::Vector(&nb),
            Some(&nw),
            None,
            1e-5,
        );
        [hh, nn].concat()
    });
    p.op("residual_rms_norm plain", |r| {
        let (hh, nn) = r.residual_rms_norm(&h, &a, rows, dim, GateSpec::None, None, None, 1e-5);
        [hh, nn].concat()
    });
    p.op("gate_residual table", |r| {
        r.gate_residual(&h, &a, rows, dim, GateSpec::Table(&table, &idx, 6, 5))
    });
    p.op("gate_residual vector", |r| {
        r.gate_residual(&h, &a, rows, dim, GateSpec::Vector(&nb))
    });
    p.op("layer_norm", |r| {
        r.layer_norm(&h, rows, dim, Some(&nw), Some(&nb), 1e-5)
    });
    p.op("layer_norm no-affine", |r| {
        r.layer_norm(&h, rows, dim, None, None, 1e-6)
    });
    // head_split: 3 heads of 32 out of a 3·96-wide row, per-head norm, partial rope (24 of 32).
    {
        let (rows, heads, hd) = (23, 3, 32);
        let src = rng.normal(rows * 3 * heads * hd);
        let w = rng
            .uniform(hd, 0.5)
            .iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>();
        let rot = 24;
        let cos = rng.uniform(rows * rot / 2, 1.0);
        let sin = rng.uniform(rows * rot / 2, 1.0);
        p.op("head_split norm+rope", |r| {
            r.head_split(
                &src,
                rows,
                3 * heads * hd,
                heads * hd,
                heads,
                hd,
                Some((Some(&w), 1e-5)),
                Some((&cos, &sin, rot)),
            )
        });
        let cos2 = rng.uniform(rows * hd / 2, 1.0);
        let sin2 = rng.uniform(rows * hd / 2, 1.0);
        p.op("head_split no-affine norm full rope", |r| {
            r.head_split(
                &src,
                rows,
                3 * heads * hd,
                0,
                heads,
                hd,
                Some((None, 1e-5)),
                Some((&cos2, &sin2, hd)),
            )
        });
        p.op("head_split plain", |r| {
            r.head_split(
                &src,
                rows,
                3 * heads * hd,
                2 * heads * hd,
                heads,
                hd,
                None,
                None,
            )
        });
    }
    // attention: odd lengths, GQA, causal, head_dim 16/32/64/128.
    for &(heads, kv, sq, sk, d, causal) in &[
        (3, 3, 37, 37, 16, false),
        (4, 2, 70, 70, 32, true),
        (2, 2, 130, 65, 64, false),
        (2, 1, 33, 33, 128, true),
    ] {
        let q = rng.normal(heads * sq * d);
        let k = rng.normal(kv * sk * d);
        let v = rng.normal(kv * sk * d);
        p.op(
            format!("attention h{heads} kv{kv} {sq}x{sk} d{d} causal={causal}"),
            |r| r.attention(&q, &k, &v, heads, kv, sq, sk, d, causal),
        );
        // INT8 Q·Kᵀ: K shifted on one channel so the mean subtraction matters;
        // the int8 kernels exist for d 64 / 128, the others emulate.
        let kshift: Vec<f32> = k
            .iter()
            .enumerate()
            .map(|(i, x)| if i % d == 1 { x + 3.0 } else { *x })
            .collect();
        p.op(
            format!("attention qk8 h{heads} kv{kv} {sq}x{sk} d{d} causal={causal}"),
            |r| r.attention_qk8(&q, &kshift, &v, heads, kv, sq, sk, d, causal, false),
        );
        // FP8 P·V on top: V shifted on one channel so its mean matters.
        // E4M3 has 3 mantissa bits, so this metric is sensitive to single
        // rounding flips between the oracle and a kernel: (1) the inputs
        // are bf16-representable, since the device rounds its uploads to
        // bf16 and a V code taken from the f32 value differs from the one
        // taken from the bf16 value once in 32 elements (2–3.4e-2 of this
        // metric on a 5090); (2) the oracle reports the P roundings that sit
        // within a few f32 ulps of a boundary as slack, so a kernel's own
        // `ex2` and score arithmetic are not charged for them; (3) the
        // causal cases get 32 more keys than queries, so no row averages one
        // or two keys where one flip is 6 % of the row (the mask is
        // exercised either way).
        let psk = if causal { sk + 32 } else { sk };
        let (k2, v2) = if causal {
            (rng.normal(kv * psk * d), rng.normal(kv * psk * d))
        } else {
            (k.clone(), v.clone())
        };
        let q16 = bf16_all(&q);
        let kshift2: Vec<f32> = bf16_all(
            &k2.iter()
                .enumerate()
                .map(|(i, x)| if i % d == 1 { x + 3.0 } else { *x })
                .collect::<Vec<_>>(),
        );
        let vshift: Vec<f32> = bf16_all(
            &v2.iter()
                .enumerate()
                .map(|(i, x)| if i % d == 2 { x + 2.0 } else { *x })
                .collect::<Vec<_>>(),
        );
        let (want, slack) = ltx_core::vsa::attention_pv8_reference_slack(
            &q16, &kshift2, &vshift, heads, kv, sq, psk, d, causal,
        );
        p.op_slack(
            format!("attention qk8+pv8 h{heads} kv{kv} {sq}x{psk} d{d} causal={causal}"),
            |r| r.attention_qk8(&q16, &kshift2, &vshift, heads, kv, sq, psk, d, causal, true),
            want,
            slack,
        );
    }
    // VSA: a dense prefix, two regions (one sparse, one dense), partial tiles, with and without gate.
    for &(tile, d, odd) in &[(64usize, 32usize, false), (128, 64, false), (64, 128, true)] {
        // `odd`: the H3 shape (64-token tiles, 128-wide heads) with an odd
        // number of tiles and a single prefix tile, so the paired-tile fine
        // stage sees a prefix + video pair and a partnerless last tile.
        let segs = if odd {
            [
                Segment::Dense(40),
                Segment::Video {
                    grid: (5, 6, 9),
                    sparsity: 0.7,
                },
                Segment::Dense(3),
                Segment::Video {
                    grid: (3, 4, 4),
                    sparsity: 0.5,
                },
            ]
        } else {
            [
                Segment::Dense(70),
                Segment::Video {
                    grid: (3, 5, 9),
                    sparsity: 0.6,
                },
                Segment::Dense(5),
                Segment::Video {
                    grid: (2, 4, 4),
                    sparsity: 0.0,
                },
            ]
        };
        let spec = VsaSpec::new(&segs, tile, 2, d);
        let n = spec.plan.seq * 2 * d;
        let (q, k, v, g) = (rng.normal(n), rng.normal(n), rng.normal(n), rng.normal(n));
        p.op(format!("vsa tile{tile} d{d} gate"), |r| {
            r.vsa(&q, &k, &v, Some(&g), &spec)
        });
        p.op(format!("vsa tile{tile} d{d} no-gate"), |r| {
            r.vsa(&q, &k, &v, None, &spec)
        });
        // INT8 Q·Kᵀ in the fine stage: K shifted by its mean so the rounding
        // matters (a mean of 3 on one channel).
        let spec8 = spec.clone().with_qk8(true);
        let kshift: Vec<f32> = k
            .iter()
            .enumerate()
            .map(|(i, x)| if i % d == 1 { x + 3.0 } else { *x })
            .collect();
        p.op(format!("vsa tile{tile} d{d} qk8 gate"), |r| {
            r.vsa(&q, &kshift, &v, Some(&g), &spec8)
        });
        p.op(format!("vsa tile{tile} d{d} qk8 no-gate"), |r| {
            r.vsa(&q, &kshift, &v, None, &spec8)
        });
        // FP8 P·V on top: V shifted on one channel so its mean matters;
        // bf16-representable inputs and the oracle's rounding slack as in
        // the dense pv8 cases above.
        let spec88 = spec.clone().with_pv8(true);
        let (q16, k16, g16) = (bf16_all(&q), bf16_all(&kshift), bf16_all(&g));
        let vshift: Vec<f32> = bf16_all(
            &v.iter()
                .enumerate()
                .map(|(i, x)| if i % d == 2 { x + 2.0 } else { *x })
                .collect::<Vec<_>>(),
        );
        for gated in [true, false] {
            let gate = gated.then_some(&g16[..]);
            let (mut want, mut slack) = (vec![0f32; n], vec![0f32; n]);
            ltx_cpu::vsa_reference_slack(&q16, &k16, &vshift, gate, &spec88, &mut want, &mut slack);
            let name = format!(
                "vsa tile{tile} d{d} qk8+pv8 {}",
                if gated { "gate" } else { "no-gate" }
            );
            p.op_slack(
                name,
                |r| r.vsa(&q16, &k16, &vshift, gate, &spec88),
                want,
                slack,
            );
        }
        // The dense plan (every tile kept: dense layers, dense first steps):
        // dense attention over the natural order plus the gated pooled branch,
        // with the dense 8-bit recipes; backends run their dense kernel here.
        let (specd, specd8, specd88) = (spec.dense(), spec8.dense(), spec88.dense());
        p.op(format!("vsa tile{tile} d{d} dense-plan gate"), |r| {
            r.vsa(&q, &k, &v, Some(&g), &specd)
        });
        p.op(format!("vsa tile{tile} d{d} dense-plan no-gate"), |r| {
            r.vsa(&q, &k, &v, None, &specd)
        });
        p.op(format!("vsa tile{tile} d{d} dense-plan qk8 gate"), |r| {
            r.vsa(&q, &kshift, &v, Some(&g), &specd8)
        });
        for gated in [true, false] {
            let gate = gated.then_some(&g16[..]);
            let (mut want, mut slack) = (vec![0f32; n], vec![0f32; n]);
            ltx_cpu::vsa_reference_slack(
                &q16, &k16, &vshift, gate, &specd88, &mut want, &mut slack,
            );
            let name = format!(
                "vsa tile{tile} d{d} dense-plan qk8+pv8 {}",
                if gated { "gate" } else { "no-gate" }
            );
            p.op_slack(
                name,
                |r| r.vsa(&q16, &k16, &vshift, gate, &specd88),
                want,
                slack,
            );
        }
    }
    // patchify / unpatchify with offsets.
    {
        let (c, t, h, w) = (6, 3, 6, 10);
        let lat = rng.normal(c * t * h * w);
        p.op("patchify 1x2x2", |r| {
            r.patchify(&lat, c, t, h, w, (1, 2, 2), 3 * 3 * 5 + 4, 4)
        });
        p.op("patchify 1x1x1", |r| {
            r.patchify(&lat, c, t, h, w, (1, 1, 1), t * h * w, 0)
        });
        let rows = rng.normal((45 + 2) * (24 + 5));
        p.op("unpatchify", |r| {
            r.unpatchify(&rows, 2, 29, 5, c, t, h, w, (1, 2, 2))
        });
        let tok = rng.normal(2 * 4 * 3 * 3 * 4 * 16 * 16);
        p.op("unpatchify 4x16x16", |r| {
            r.unpatchify(&tok, 0, 3 * 4 * 16 * 16, 0, 3, 8, 48, 64, (4, 16, 16))
        });
    }
    // flow steps, axpby, channel_affine.
    {
        let n = 1000;
        let x = rng.normal(n + 7);
        let v = rng.normal(n + 7);
        let z = rng.normal(n + 7);
        p.op("flow euler", |r| {
            r.flow_step(
                &x,
                7,
                &v,
                3,
                None,
                n,
                FlowStep::Euler {
                    sigma: 0.9,
                    next: 0.6,
                },
            )
        });
        p.op("flow renoise", |r| {
            r.flow_step(
                &x,
                7,
                &v,
                3,
                Some(&z),
                n,
                FlowStep::Renoise {
                    sigma: 0.9,
                    next: 0.6,
                },
            )
        });
        p.op("flow terminal", |r| {
            r.flow_step(&x, 0, &v, 0, None, n, FlowStep::Terminal { sigma: 0.3 })
        });
        p.op("axpby", |r| r.axpby(&x, 7, 0.5, &v, 3, -1.5, n));
        let (c, inner) = (7, 33);
        let s = rng.uniform(c, 1.0);
        let sh = rng.uniform(c, 1.0);
        p.op("channel_affine", |r| {
            r.channel_affine(&x[..c * inner], c, inner, &s, Some(&sh))
        });
    }
    // conv2d (TAEH3 shapes): concat, upsample, epilogues.
    for &(frames, cin_a, cin_b, cout, h, w, up, k, ep) in &[
        (
            2usize, 5usize, 5usize, 7usize, 6usize, 9usize, false, 3usize, 1u8,
        ),
        (3, 6, 0, 8, 5, 7, true, 3, 0),
        (2, 4, 0, 12, 6, 6, false, 1, 0),
        (1, 3, 0, 3, 17, 33, false, 3, 2),
        // PReLU (the Real-ESRGAN upscaler's body), at its 64-channel width.
        (2, 3, 0, 64, 9, 13, false, 3, 3),
        (1, 64, 0, 48, 10, 12, false, 3, 3),
    ] {
        let s = ConvShape {
            frames,
            cin_a,
            cin_b,
            cout,
            h,
            w,
            upsample: up,
            k,
        };
        let a = rng.normal(frames * cin_a * h * w);
        let b = rng.normal(frames * cin_b.max(1) * h * w);
        let wt = rng.uniform(cout * s.k_len(), 0.3);
        let bias = rng.normal(cout);
        let res = rng.normal(s.out_len());
        let slope = rng.uniform(cout, 0.5);
        p.op(
            format!("conv2d {frames}x{cin_a}+{cin_b}->{cout} {h}x{w} up={up} k{k} ep{ep}"),
            |r| {
                let e = match ep {
                    0 => Ep::None,
                    1 => Ep::Relu,
                    3 => Ep::Prelu(&slope),
                    _ => Ep::AddRelu(&res),
                };
                r.conv2d(&a, (cin_b > 0).then_some(&b[..]), &s, &wt, Some(&bias), e)
            },
        );
    }
    // conv3d: causal reflect, zero same, strided downsampler, depthwise temporal, 1×1×1 shortcut, Add epilogue.
    {
        let (c, t, h, w) = (5, 4, 6, 7);
        let x = rng.normal(c * t * h * w);
        let mk =
            |cout: usize, s: Conv3dShape, rng: &mut Rng| -> (Conv3dShape, Vec<f32>, Vec<f32>) {
                let wt = rng.uniform(cout * s.k_len(), 0.3);
                let b = rng.normal(cout);
                (s, wt, b)
            };
        let (s1, w1, b1) = mk(6, Conv3dShape::causal(c, 6, t, h, w, 3), rng);
        p.op("conv3d causal reflect", |r| {
            r.conv3d(&x, &s1, &w1, Some(&b1), Ep::None)
        });
        let (s2, w2, b2) = mk(c, Conv3dShape::same(c, c, t, h, w, 3), rng);
        p.op("conv3d same add", |r| {
            r.conv3d(&x, &s2, &w2, Some(&b2), Ep::Add(&x))
        });
        let s3 = Conv3dShape {
            stride: (2, 2, 2),
            pad_h: (0, 1),
            pad_w: (0, 1),
            ..Conv3dShape::causal(c, 8, t, h, w, 3)
        };
        let (s3, w3, b3) = mk(8, s3, rng);
        p.op("conv3d strided downsampler", |r| {
            r.conv3d(&x, &s3, &w3, Some(&b3), Ep::None)
        });
        let s4 = Conv3dShape {
            groups: c,
            k: (5, 1, 1),
            pad_t: (2, 2),
            pad_h: (0, 0),
            pad_w: (0, 0),
            ..Conv3dShape::same(c, c, t, h, w, 1)
        };
        let (s4, w4, b4) = mk(c, s4, rng);
        p.op("conv3d depthwise temporal", |r| {
            r.conv3d(&x, &s4, &w4, Some(&b4), Ep::None)
        });
        let s5 = Conv3dShape {
            pad_t: (0, 0),
            pad_h: (0, 0),
            pad_w: (0, 0),
            ..Conv3dShape::causal(c, 9, t, h, w, 1)
        };
        let (s5, w5, b5) = mk(9, s5, rng);
        p.op("conv3d 1x1x1", |r| {
            r.conv3d(&x, &s5, &w5, Some(&b5), Ep::None)
        });
        let s6 = Conv3dShape {
            spatial_pad: Pad::Zero,
            ..Conv3dShape::causal(c, 4, t, h, w, 3)
        };
        let (s6, w6, b6) = mk(4, s6, rng);
        p.op("conv3d causal zero relu", |r| {
            r.conv3d(&x, &s6, &w6, Some(&b6), Ep::Relu)
        });
    }
    // conv1d / transposed / replicate pad / snake.
    {
        let (c, len) = (6, 53);
        let x = rng.normal(c * len);
        let s1 = Conv1dShape {
            cin: c,
            cout: 8,
            groups: 1,
            len,
            k: 7,
            stride: 1,
            dilation: 3,
            pad: (9, 9),
        };
        let w1 = rng.uniform(8 * c * 7, 0.3);
        let b1 = rng.normal(8);
        p.op("conv1d dilated", |r| {
            r.conv1d(&x, &s1, &w1, Some(&b1), Ep::None)
        });
        let s2 = Conv1dShape {
            cin: c,
            cout: 12,
            groups: 1,
            len,
            k: 8,
            stride: 4,
            dilation: 1,
            pad: (2, 2),
        };
        let w2 = rng.uniform(12 * c * 8, 0.3);
        p.op("conv1d strided", |r| r.conv1d(&x, &s2, &w2, None, Ep::None));
        let s3 = Conv1dShape {
            cin: c,
            cout: c,
            groups: c,
            len,
            k: 12,
            stride: 2,
            dilation: 1,
            pad: (0, 0),
        };
        let w3 = rng.uniform(c * 12, 0.3);
        p.op("conv1d depthwise stride2", |r| {
            r.conv1d(&x, &s3, &w3, None, Ep::None)
        });
        let s4 = Conv1dShape {
            cin: c,
            cout: c,
            groups: 1,
            len,
            k: 1,
            stride: 1,
            dilation: 1,
            pad: (0, 0),
        };
        let w4 = rng.uniform(c * c, 0.3);
        p.op("conv1d 1x1 add", |r| {
            r.conv1d(&x, &s4, &w4, None, Ep::Add(&x))
        });
        p.op("replicate_pad1d", |r| r.replicate_pad1d(&x, c, len, 5, 6));
        let ts = ConvT1dShape {
            cin: c,
            cout: 4,
            groups: 1,
            len,
            k: 9,
            stride: 5,
            pad: 2,
        };
        let wt = rng.uniform(c * 4 * 9, 0.3);
        let bt = rng.normal(4);
        p.op("conv_transpose1d", |r| {
            r.conv_transpose1d(&x, &ts, &wt, Some(&bt))
        });
        let td = ConvT1dShape {
            cin: c,
            cout: c,
            groups: c,
            len,
            k: 12,
            stride: 2,
            pad: 0,
        };
        let wd = rng.uniform(c * 12, 0.3);
        p.op("conv_transpose1d depthwise", |r| {
            r.conv_transpose1d(&x, &td, &wd, None)
        });
        // The snake parameters enter sin(e^α·x): a bf16 backend's rounding of α
        // is a phase error, so every backend gets bf16-representable values.
        let r16 = |v: &f32| half::bf16::from_f32(*v).to_f32();
        let alpha = rng
            .uniform(c, 0.5)
            .iter()
            .map(|v| r16(&(v + 1.0)))
            .collect::<Vec<_>>();
        let beta = rng.uniform(c, 0.5).iter().map(r16).collect::<Vec<_>>();
        p.op("snake alpha", |r| r.snake(&x, c, len, &alpha, None));
        p.op("snake beta", |r| r.snake(&x, c, len, &alpha, Some(&beta)));
    }
    // group_norm, trilinear, pixel_shuffle, clamps.
    {
        let (c, t, hw) = (8, 3, 15);
        let x = rng.normal(c * t * hw);
        let w = rng
            .uniform(c, 0.5)
            .iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>();
        let b = rng.uniform(c, 0.5);
        p.op("group_norm per-frame silu", |r| {
            r.group_norm(&x, c, t, hw, 4, true, &w, &b, 1e-6, Act::Silu)
        });
        p.op("group_norm volume", |r| {
            r.group_norm(&x, c, t, hw, 2, false, &w, &b, 1e-5, Act::None)
        });
        let v = rng.normal(3 * 2 * 4 * 5);
        p.op("trilinear up", |r| r.trilinear(&v, 3, 2, 4, 5, 2, 7, 11));
        p.op("trilinear same-t", |r| {
            r.trilinear(&v, 3, 2, 4, 5, 2, 8, 10)
        });
        let ps = rng.normal(2 * 12 * 3 * 4);
        p.op("pixel_shuffle", |r| r.pixel_shuffle(&ps, 2, 3, 3, 4, 2));
        let big = rng.uniform(777, 6.0);
        p.op("tanh_clamp", |r| r.tanh_clamp(&big, 3.0));
        p.op("clamp", |r| r.clamp(&big, -1.0, 1.0));
    }
    dit_ops(p);
    text_ops(p, rng);
    conv_gemm_ops(p);
    upsampler_ops(p);
    ic_ops(p);
    decoders_ops(p);
}

/// conv3d at shapes that take CUDA's im2col + cuBLAS path (cin ≥ 64, ≥ 4096
/// output voxels): the LTX decoder's padded-time zero-pad conv with a
/// residual, a causal reflect conv with relu(y + r), a strided
/// downsampler; its own RNG.
fn conv_gemm_ops<B: Backend>(p: &mut Pair<'_, B>) {
    let mut rng = Rng::new(0xc0_77);
    let (c, t, h, w) = (64, 6, 32, 40);
    let x = rng.normal(c * t * h * w);
    let s1 = Conv3dShape {
        spatial_pad: Pad::Zero,
        pad_t: (0, 0),
        ..Conv3dShape::same(c, 72, t, h, w, 3)
    };
    let (w1, b1) = (rng.uniform(72 * s1.k_len(), 0.05), rng.normal(72));
    let r1 = rng.normal(s1.out_len());
    p.op("conv3d gemm-path zero pad + add", |r| {
        r.conv3d(&x, &s1, &w1, Some(&b1), Ep::Add(&r1))
    });
    let s2 = Conv3dShape::causal(c, 64, t, h, w, 3);
    let (w2, b2) = (rng.uniform(64 * s2.k_len(), 0.05), rng.normal(64));
    let r2 = rng.normal(s2.out_len());
    p.op("conv3d gemm-path causal reflect add-relu", |r| {
        r.conv3d(&x, &s2, &w2, Some(&b2), Ep::AddRelu(&r2))
    });
    let x3 = rng.normal(c * 8 * 64 * 64);
    let s3 = Conv3dShape {
        stride: (2, 2, 2),
        pad_h: (0, 1),
        pad_w: (0, 1),
        ..Conv3dShape::causal(c, 32, 8, 64, 64, 3)
    };
    let (w3, b3) = (rng.uniform(32 * s3.k_len(), 0.05), rng.normal(32));
    p.op("conv3d gemm-path strided", |r| {
        r.conv3d(&x3, &s3, &w3, Some(&b3), Ep::None)
    });
    // conv1d through the same path: the vocoder's dilated resblock convs
    // and a strided one.
    let (c, len) = (96, 1500);
    let x1 = rng.normal(c * len);
    for (cout, k, stride, dil, pad) in [
        (96, 7, 1, 3, (9, 9)),
        (64, 11, 2, 1, (5, 5)),
        (80, 3, 1, 5, (5, 5)),
    ] {
        let s = Conv1dShape {
            cin: c,
            cout,
            groups: 1,
            len,
            k,
            stride,
            dilation: dil,
            pad,
        };
        let (w, b) = (rng.uniform(cout * c * k, 0.05), rng.normal(cout));
        let r1 = rng.normal(s.out_len());
        p.op(format!("conv1d gemm-path k{k} s{stride} d{dil} add"), |r| {
            r.conv1d(&x1, &s, &w, Some(&b), Ep::Add(&r1))
        });
    }
}

/// The DiT's ops (`head_split_rope_heads`, `head_gate`), on their own RNG so
/// the other cases keep their draws.
fn dit_ops<B: Backend>(p: &mut Pair<'_, B>) {
    let mut rng = Rng::new(0x17_d17);
    // Per-head split RoPE: 3 heads of 32 out of a wider row at an offset,
    // full rotation (LTX) and a partial one; 2 heads of 64 (the a2v shape).
    for &(rows, heads, hd, rot) in &[
        (23, 3, 32, 32),
        (37, 3, 32, 24),
        (5, 2, 64, 64),
        (130, 4, 128, 128),
    ] {
        let stride = 2 * heads * hd + 3;
        let src = rng.normal(rows * stride);
        let cos = rng.uniform(rows * heads * rot / 2, 1.0);
        let sin = rng.uniform(rows * heads * rot / 2, 1.0);
        p.op(
            format!("head_split_rope_heads {rows}x{heads}x{hd} rot {rot}"),
            |r| {
                r.head_split_rope_heads(
                    &src,
                    rows,
                    stride,
                    heads * hd + 1,
                    heads,
                    hd,
                    &cos,
                    &sin,
                    rot,
                )
            },
        );
    }
    for &(rows, heads, hd) in &[(1, 1, 8), (37, 3, 32), (300, 32, 64)] {
        let x = rng.normal(rows * heads * hd);
        let lg = rng.uniform(rows * heads, 4.0);
        p.op(format!("head_gate {rows}x{heads}x{hd}"), |r| {
            r.head_gate(&x, rows, heads, hd, &lg)
        });
    }
}

// ---- ltx text ----
/// The text encoder's wide heads (Gemma 4: 256 on sliding layers, 512 with
/// one KV head on full layers): `attention` past d 128, chunk edges (128 keys)
/// crossed, GQA, causal with sk ≥ sq.
fn text_ops<B: Backend>(p: &mut Pair<'_, B>, rng: &mut Rng) {
    for &(heads, kv, sq, sk, d, causal) in &[
        (4, 2, 70, 70, 256, true),
        (3, 1, 130, 130, 512, true),
        (2, 2, 37, 200, 256, false),
        (4, 1, 20, 140, 512, true),
        (2, 1, 5, 5, 132, false),
    ] {
        let q = rng.normal(heads * sq * d);
        let k = rng.normal(kv * sk * d);
        let v = rng.normal(kv * sk * d);
        p.op(
            format!("attention (wide) h{heads} kv{kv} {sq}x{sk} d{d} causal={causal}"),
            |r| r.attention(&q, &k, &v, heads, kv, sq, sk, d, causal),
        );
    }
}

/// A deterministic NVFP4 matrix: quantize `w` to E2M1 with per-16 E4M3 scales.
pub fn synth_nvfp4(w: &[f32], rows: usize, cols: usize) -> Nvfp4 {
    use ltx_core::quant::{E2M1, NVFP4_GROUP};
    let groups = cols / NVFP4_GROUP;
    let alpha = 1.0f32;
    let mut scales = vec![0u8; rows * groups];
    let mut packed = vec![0u8; rows * cols / 2];
    for r in 0..rows {
        for g in 0..groups {
            let blk = &w[r * cols + g * NVFP4_GROUP..r * cols + (g + 1) * NVFP4_GROUP];
            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            // E4M3 scale ≈ amax / 6, encoded as the nearest representable.
            let s = (amax / 6.0).max(2f32.powi(-6));
            let e = s.log2().floor().clamp(-6.0, 8.0);
            let man = ((s / 2f32.powf(e) - 1.0) * 8.0).round().clamp(0.0, 7.0);
            let byte = (((e as i32 + 7) as u8) << 3) | man as u8;
            let sv = ltx_core::quant::e4m3_to_f32(byte) * alpha;
            scales[r * groups + g] = byte;
            for (i, &v) in blk.iter().enumerate() {
                let target = v / sv;
                let code = (0..16u8)
                    .min_by(|&a, &b| {
                        (E2M1[a as usize] - target)
                            .abs()
                            .total_cmp(&(E2M1[b as usize] - target).abs())
                    })
                    .unwrap();
                let c = g * NVFP4_GROUP + i;
                let idx = (r * cols + c) / 2;
                if c % 2 == 0 {
                    packed[idx] |= code;
                } else {
                    packed[idx] |= code << 4;
                }
            }
        }
    }
    Nvfp4 {
        packed,
        scales,
        alpha,
        rows,
        cols,
        first_high: false,
        act4: false,
    }
}
/// The tiny LTX models against the CPU reference (filled as the model
/// modules land).
fn models<B: Backend>(p: &mut Pair<'_, B>) {
    audio_models(p);
    dit_model(p);
    text_models(p);
    vae_model(p);
    upsampler_model(p);
    audio_encoder_model(p);
    decoders_models(p);
}

/// The ltx audio ops (`pixel_norm`, `stft_magnitude`, `log_clamp`) on
/// their own RNG so the other cases keep their draws.
fn audio_ops<B: Backend>(p: &mut Pair<'_, B>) {
    let (be, cpu) = (p.be, &Cpu);
    let mut r = Rng::new(77);
    // Odd channel counts and lengths off the 256-thread grid.
    for (c, inner, act) in [(5, 300, Act::Silu), (64, 37, Act::None), (3, 1, Act::Silu)] {
        let x = r.normal(c * inner);
        let run = |b: &dyn Fn(&[f32]) -> Vec<f32>| b(&x);
        let got = run(&|x| {
            let (gx, o) = (be.upload(x), be.alloc(x.len()));
            be.pixel_norm(&gx, c, inner, 1e-6, act, &o);
            be.download(&o)
        });
        let want = run(&|x| {
            let (gx, o) = (cpu.upload(x), cpu.alloc(x.len()));
            cpu.pixel_norm(&gx, c, inner, 1e-6, act, &o);
            cpu.download(&o)
        });
        p.record(format!("pixel_norm c {c} inner {inner} {act:?}"), got, want);
    }
    let (g, nf, len) = (2, 17, 261);
    let spec = r.normal(g * 2 * nf * len);
    let got = {
        let o = be.alloc(g * nf * len);
        be.stft_magnitude(&be.upload(&spec), g, nf, len, &o);
        be.download(&o)
    };
    let want = {
        let o = cpu.alloc(g * nf * len);
        cpu.stft_magnitude(&cpu.upload(&spec), g, nf, len, &o);
        cpu.download(&o)
    };
    p.record("stft_magnitude 2 groups x 17 freqs x 261", got, want);
    // Values on both sides of the clamp (mel energies are positive).
    let x: Vec<f32> = r
        .uniform(613, 1.0)
        .iter()
        .map(|v| if *v < -0.5 { 0.0 } else { (v + 1.0) * 3.0 })
        .collect();
    let lc = |b: &dyn Fn() -> Vec<f32>| b();
    let got = lc(&|| {
        let gx = be.upload(&x);
        be.log_clamp(&gx, x.len(), 1e-5);
        be.download(&gx)
    });
    let want = lc(&|| {
        let gx = cpu.upload(&x);
        cpu.log_clamp(&gx, x.len(), 1e-5);
        cpu.download(&gx)
    });
    p.record("log_clamp 613", got, want);
}

/// The tiny audio VAE decoder and vocoder + BWE (synthetic weights).
fn audio_models<B: Backend>(p: &mut Pair<'_, B>) {
    use crate::{audio_vae, vocoder};
    use ltx_core::weights::Synthetic;
    let (be, cpu) = (p.be, &Cpu);
    let src = Synthetic { seed: 11 };
    let acfg = audio_vae::AudioVaeConfig::tiny();
    let frames = 6;
    let packed = Rng::new(5).normal(frames * acfg.packed_dim());
    let vae_b = audio_vae::AudioVae::load(be, acfg.clone(), &src).expect("tiny audio VAE");
    let vae_c = audio_vae::AudioVae::load(cpu, acfg.clone(), &src).expect("tiny audio VAE");
    let (mb, t) = vae_b.decode_packed(be, &be.upload(&packed), frames);
    let (mc, _) = vae_c.decode_packed(cpu, &cpu.upload(&packed), frames);
    let n = acfg.output_channels * t * acfg.mel_bins;
    let mel = cpu.download(&mc)[..n].to_vec();
    p.record(
        format!("tiny audio VAE decode, {frames} latent frames"),
        be.download(&mb)[..n].to_vec(),
        mel.clone(),
    );
    let vcfg = vocoder::VocoderConfig::tiny();
    let vb = vocoder::Vocoder::load(be, vcfg.clone(), &src).expect("tiny vocoder");
    let vc = vocoder::Vocoder::load(cpu, vcfg.clone(), &src).expect("tiny vocoder");
    // Both sides start from the CPU mel so the vocoder is judged alone.
    let (wb, on) = vb.forward(be, &be.upload(&mel), t);
    let (wc, _) = vc.forward(cpu, &cpu.upload(&mel), t);
    p.record_deep(
        format!("tiny vocoder + BWE, {t} mel frames"),
        be.download(&wb)[..2 * on].to_vec(),
        cpu.download(&wc)[..2 * on].to_vec(),
        2.0,
    );
}

/// The tiny DiT (synthetic weights) on mixed per-token timesteps, keyframes
/// and both cross-timestep modes, against the CPU.
fn dit_model<B: Backend>(p: &mut Pair<'_, B>) {
    use crate::dit::{DitInputs, LoadOptions, LtxDit, LtxDitConfig};
    use ltx_core::weights::Synthetic;
    let cfg = LtxDitConfig::tiny();
    let (f, h, w, na, lt) = (3, 4, 5, 7, 8);
    let nv = f * h * w;
    let mut rng = Rng::new(0xd17);
    let video = rng.normal(nv * cfg.in_channels);
    let audio = rng.normal(na * cfg.audio_in_channels);
    let cv = rng.normal(lt * cfg.cross_attention_dim);
    let ca = rng.normal(lt * cfg.audio_cross_attention_dim);
    let tv: Vec<f32> = (0..nv)
        .map(|r| if r < h * w { 0.0 } else { 812.5 })
        .collect();
    let ta = [790.0f32];
    let kf: Vec<bool> = (0..nv).map(|r| r < h * w).collect();
    let src = Synthetic { seed: 7 };
    #[allow(clippy::too_many_arguments)]
    fn run<B: Backend>(
        be: &B,
        cfg: &LtxDitConfig,
        src: &Synthetic,
        data: [&[f32]; 4],
        tv: &[f32],
        ta: &[f32],
        kf: &[bool],
        geo: (usize, usize, usize, usize, usize),
        cross: bool,
        stg: &[usize],
    ) -> Vec<f32> {
        let (f, h, w, na, lt) = geo;
        let dit =
            LtxDit::load(be, cfg.clone(), src, &LoadOptions::default()).expect("tiny DiT loads");
        let pos = dit.positions(be, &cfg.video_coords(f, h, w, 24.0), &cfg.audio_coords(na));
        let [v, a, c1, c2] = data.map(|d| be.upload(d));
        let inp = DitInputs {
            video: &v,
            audio: &a,
            ctx_video: &c1,
            ctx_audio: &c2,
            text_rows: lt,
            audio_text_rows: lt,
            video_timestep: tv,
            audio_timestep: ta,
            sigma: 812.5,
            audio_sigma: ta[0],
            use_cross_timestep: cross,
            isolate_modalities: false,
            keyframes: Some(kf),
            stg_blocks: stg,
            pos: &pos,
        };
        let (vo, ao) = dit.forward(be, &inp);
        let mut out = be.download(&vo);
        out.extend(be.download(&ao));
        out
    }
    for cross in [true, false] {
        let data = [&video[..], &audio[..], &cv[..], &ca[..]];
        let got = run(
            p.be,
            &cfg,
            &src,
            data,
            &tv,
            &ta,
            &kf,
            (f, h, w, na, lt),
            cross,
            &[],
        );
        let want = run(
            &Cpu,
            &cfg,
            &src,
            data,
            &tv,
            &ta,
            &kf,
            (f, h, w, na, lt),
            cross,
            &[],
        );
        p.record(format!("ltx dit tiny (cross timestep {cross})"), got, want);
    }
    // STG: block 1's self-attentions perturbed (value passthrough).
    let data = [&video[..], &audio[..], &cv[..], &ca[..]];
    let got = run(
        p.be,
        &cfg,
        &src,
        data,
        &tv,
        &ta,
        &kf,
        (f, h, w, na, lt),
        true,
        &[1],
    );
    let want = run(
        &Cpu,
        &cfg,
        &src,
        data,
        &tv,
        &ta,
        &kf,
        (f, h, w, na, lt),
        true,
        &[1],
    );
    p.record("ltx dit tiny (STG block 1)", got, want);
}

// ---- ltx text ----
/// The tiny text connectors (synthetic weights) on random stacked states:
/// 11 real rows of 16, registers after.
fn text_models<B: Backend>(p: &mut Pair<'_, B>) {
    use crate::connectors::{Connectors, ConnectorsConfig};
    let cfg = ConnectorsConfig::tiny();
    let src = ltx_core::weights::Synthetic { seed: 7 };
    let (n, t) = (11, 16);
    let x = Rng::new(9).normal(cfg.text_proj_in_factor * n * cfg.caption_channels);
    let cpu = Cpu;
    let want = {
        let c = Connectors::load(&cpu, &src, cfg).expect("tiny connectors (cpu)");
        let ctx = c.forward_stacked(&cpu, &cpu.upload(&x), n, t).unwrap();
        (cpu.download(&ctx.video), cpu.download(&ctx.audio))
    };
    let be = p.be;
    let c = Connectors::load(be, &src, cfg).expect("tiny connectors");
    let ctx = c.forward_stacked(be, &be.upload(&x), n, t).unwrap();
    let (gv, ga) = (be.download(&ctx.video), be.download(&ctx.audio));
    p.record("text connectors tiny (video)", gv, want.0);
    p.record("text connectors tiny (audio)", ga, want.1);
}

// ---- ltx vae ----

/// `channel_norm` (RMS and LayerNorm, padded both ways and causally),
/// `space_to_depth3d` (pad, group mean, addend) and `depth_to_space3d`; their
/// own RNG so the other cases keep their draws.
fn vae_ops<B: Backend>(p: &mut Pair<'_, B>) {
    let (be, cpu) = (p.be, &Cpu);
    let mut r = Rng::new(97);
    // Channel counts on both sides of a warp, odd planes.
    let (c, t, hw) = (37, 3, 5 * 7);
    let x: Vec<f32> = r.normal(c * t * hw).iter().map(|v| v * 2.0 + 0.5).collect();
    let w = r
        .uniform(c, 0.5)
        .iter()
        .map(|v| 1.0 + v)
        .collect::<Vec<_>>();
    let b = r.normal(c);
    for (name, center, aff, act, pad) in [
        ("rms silu, pad 1/1", false, false, Act::Silu, (1, 1)),
        ("rms none, causal pad 2/0", false, false, Act::None, (2, 0)),
        ("layer norm affine, no pad", true, true, Act::None, (0, 0)),
    ] {
        let len = c * (t + pad.0 + pad.1) * hw;
        let (gx, gw, gb, go) = (be.upload(&x), be.upload(&w), be.upload(&b), be.alloc(len));
        let eps = if center { 1e-6 } else { 1e-8 };
        be.channel_norm(
            &gx,
            c,
            t,
            hw,
            center,
            aff.then_some(&gw),
            aff.then_some(&gb),
            eps,
            act,
            pad,
            &go,
        );
        let (cx, cw, cb, co) = (
            cpu.upload(&x),
            cpu.upload(&w),
            cpu.upload(&b),
            cpu.alloc(len),
        );
        cpu.channel_norm(
            &cx,
            c,
            t,
            hw,
            center,
            aff.then_some(&cw),
            aff.then_some(&cb),
            eps,
            act,
            pad,
            &co,
        );
        p.record(
            format!("channel_norm {name}, [{c}, {t}, {hw}]"),
            be.download(&go),
            cpu.download(&co),
        );
    }
    // space_to_depth3d: [5, 3, 6, 10] at (2, 2, 2) with one front frame
    // (the downsampler residual), group 4 + addend; a plain (1, 1, 1) pad;
    // the patchify stride (1, 2, 5).
    let (c, t, h, w) = (5, 3, 6, 10);
    let x = r.normal(c * t * h * w);
    for (name, stride, pad, group, with_add) in [
        ("st2 front 1, group 4 + add", (2, 2, 2), (1, 0), 4, true),
        ("pad 2/1", (1, 1, 1), (2, 1), 1, false),
        ("patch 1x2x5", (1, 2, 5), (0, 0), 1, false),
        ("temporal, front 1, group 2", (2, 1, 1), (1, 0), 2, false),
    ] {
        let tp = t + pad.0 + pad.1;
        let n = c * stride.0 * stride.1 * stride.2 / group
            * (tp / stride.0)
            * (h / stride.1)
            * (w / stride.2);
        let add = r.normal(n);
        let (gx, ga, go) = (be.upload(&x), be.upload(&add), be.alloc(n));
        be.space_to_depth3d(
            &gx,
            c,
            t,
            h,
            w,
            stride,
            pad,
            group,
            with_add.then_some(&ga),
            &go,
        );
        let (cx, ca, co) = (cpu.upload(&x), cpu.upload(&add), cpu.alloc(n));
        cpu.space_to_depth3d(
            &cx,
            c,
            t,
            h,
            w,
            stride,
            pad,
            group,
            with_add.then_some(&ca),
            &co,
        );
        p.record(
            format!("space_to_depth3d {name}, [{c}, {t}, {h}, {w}]"),
            be.download(&go),
            cpu.download(&co),
        );
    }
    for (name, stride, drop) in [
        ("st2 drop 1", (2, 2, 2), 1),
        ("spatial", (1, 2, 2), 0),
        ("patch 1x4x4", (1, 4, 4), 0),
    ] {
        let (c, t, h, w) = (3, 3, 5, 7);
        let prod = stride.0 * stride.1 * stride.2;
        let x = r.normal(c * prod * t * h * w);
        let n = c * (t * stride.0 - drop) * h * stride.1 * w * stride.2;
        let (gx, go) = (be.upload(&x), be.alloc(n));
        be.depth_to_space3d(&gx, c, t, h, w, stride, drop, &go);
        let (cx, co) = (cpu.upload(&x), cpu.alloc(n));
        cpu.depth_to_space3d(&cx, c, t, h, w, stride, drop, &co);
        p.record(
            format!("depth_to_space3d {name}, [{c}, {t}, {h}, {w}]"),
            be.download(&go),
            cpu.download(&co),
        );
    }
}

/// The tiny video VAE (`VaeConfig::tiny`, synthetic weights rounded to
/// bf16 so that the f16 (WebGPU) and bf16 (CUDA) weight stores hold them
/// exactly; unrounded, the storage alone moved the decode 2.3e-3): decode
/// `[16, 2, 2, 2]` latents and encode `[3, 9, 64, 64]` pixels on the backend
/// and on the CPU.
fn vae_model<B: Backend>(p: &mut Pair<'_, B>) {
    use crate::vae::{VaeConfig, VideoVae, Vol};
    use ltx_core::weights::{Synthetic, WeightSource};
    struct Bf16(Synthetic);
    impl WeightSource for Bf16 {
        fn contains(&self, name: &str) -> bool {
            self.0.contains(name)
        }
        fn get(&self, name: &str, shape: &[usize]) -> ltx_core::Result<Vec<f32>> {
            Ok(bf16_all(&self.0.get(name, shape)?))
        }
    }
    fn run<C: Backend>(be: &C, z: &[f32], x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let src = Bf16(Synthetic { seed: 7 });
        let vae = VideoVae::load(be, VaeConfig::tiny(), &src, true, true).expect("tiny vae loads");
        // As the pipeline runs it: denormalise, then decode; encode, then
        // normalise (the statistics go through `channel_affine`).
        let zv = Vol {
            buf: be.upload(z),
            c: 16,
            t: 2,
            h: 2,
            w: 2,
        };
        vae.denormalize(be, &zv.buf, 8);
        let frames = vae.decode(be, &zv).expect("tiny vae decodes");
        let xv = Vol {
            buf: be.upload(x),
            c: 3,
            t: 9,
            h: 64,
            w: 64,
        };
        let mean = vae.encode(be, &xv).expect("tiny vae encodes");
        vae.normalize(be, &mean.buf, mean.t * mean.h * mean.w);
        (be.download(&frames.buf), be.download(&mean.buf))
    }
    let mut r = Rng::new(98);
    let z = bf16_all(&r.normal(16 * 2 * 2 * 2));
    let x = bf16_all(&r.uniform(3 * 9 * 64 * 64, 1.0));
    let (gf, gm) = run(p.be, &z, &x);
    let (cf, cm) = run(&Cpu, &z, &x);
    p.record_deep(
        "vae tiny denormalize + decode [16, 2, 2, 2] → [3, 9, 64, 64]",
        gf,
        cf,
        2.0,
    );
    p.record(
        "vae tiny encode + normalize [3, 9, 64, 64] → [16, 2, 2, 2]",
        gm,
        cm,
    );
}

// ---- ltx latent upsampler ----
/// `add_act` (in place `act(x + r)`), off the 256-thread grid; its own RNG.
fn upsampler_ops<B: Backend>(p: &mut Pair<'_, B>) {
    let (be, cpu) = (p.be, &Cpu);
    let mut r = Rng::new(131);
    for (n, act) in [(1000, Act::Silu), (257, Act::None), (3, Act::GeluErf)] {
        let (x, y) = (r.normal(n), r.normal(n));
        let got = {
            let gx = be.upload(&x);
            be.add_act(&gx, &be.upload(&y), n, act);
            be.download(&gx)
        };
        let want = {
            let cx = cpu.upload(&x);
            cpu.add_act(&cx, &cpu.upload(&y), n, act);
            cpu.download(&cx)
        };
        p.record(
            format!("add_act {n} {act:?}"),
            got[..n].to_vec(),
            want[..n].to_vec(),
        );
    }
}

/// The tiny latent upsampler (synthetic weights) on a `[16, 2, 3, 5]`
/// latent, against the CPU.
fn upsampler_model<B: Backend>(p: &mut Pair<'_, B>) {
    use crate::latent_upsampler::{LatentUpsampler, LatentUpsamplerConfig};
    use crate::vae::Vol;
    let cfg = LatentUpsamplerConfig::tiny();
    let src = ltx_core::weights::Synthetic { seed: 13 };
    let (t, h, w) = (2, 3, 5);
    let x = Rng::new(17).normal(cfg.in_channels * t * h * w);
    fn run<B: Backend>(
        be: &B,
        cfg: &LatentUpsamplerConfig,
        src: &dyn ltx_core::weights::WeightSource,
        x: &[f32],
        d: (usize, usize, usize),
    ) -> Vec<f32> {
        let up = LatentUpsampler::load(be, cfg.clone(), src).expect("tiny latent upsampler");
        let v = Vol {
            buf: be.upload(x),
            c: cfg.in_channels,
            t: d.0,
            h: d.1,
            w: d.2,
        };
        let y = up.forward(be, &v).expect("upsample");
        be.download(&y.buf)[..y.len()].to_vec()
    }
    let got = run(p.be, &cfg, &src, &x, (t, h, w));
    let want = run(&Cpu, &cfg, &src, &x, (t, h, w));
    p.record("latent upsampler tiny [16, 2, 3, 5] -> x2", got, want);
}

// ---- ltx audio encoder ----

/// The tiny audio VAE encoder (synthetic weights; stride-2 causal
/// downsamples with asymmetric zero padding) on a 25-frame mel, against
/// the CPU.
fn audio_encoder_model<B: Backend>(p: &mut Pair<'_, B>) {
    use crate::audio_vae::{AudioEncoder, AudioVaeConfig};
    use ltx_core::weights::Synthetic;
    let (be, cpu) = (p.be, &Cpu);
    let src = Synthetic { seed: 12 };
    let cfg = AudioVaeConfig::tiny();
    let t = 25;
    let mel = Rng::new(9).normal(2 * t * cfg.mel_bins);
    let eb = AudioEncoder::load(be, cfg.clone(), &src).expect("tiny audio encoder");
    let ec = AudioEncoder::load(cpu, cfg.clone(), &src).expect("tiny audio encoder");
    let (yb, l) = eb.moments(be, &be.upload(&mel), t).expect("encode");
    let (yc, _) = ec.moments(cpu, &cpu.upload(&mel), t).expect("encode");
    let n = 2 * cfg.latent_channels * l * cfg.latent_mel();
    p.record(
        format!("tiny audio VAE encode, {t} mel frames"),
        be.download(&yb)[..n].to_vec(),
        cpu.download(&yc)[..n].to_vec(),
    );
}

// ---- ltx ic ----
/// `attention_grouped` (the IC-LoRA reference mask): generated, keyframe and
/// two reference groups crossing the 128-key chunks, hard (0 / 1), soft
/// (0.5) and near-1 (bias −1) weights, GQA; its own RNG.
fn ic_ops<B: Backend>(p: &mut Pair<'_, B>) {
    use ltx_core::ic::{NOISY, PREFIX, REF0};
    let (be, cpu) = (p.be, &Cpu);
    let mut r = Rng::new(211);
    for &(heads, kv, d, (nn, np, nr0, nr1), w0, w1) in &[
        (2, 2, 32, (100, 20, 90, 40), 1.0f32, 1.0f32),
        (4, 2, 64, (70, 0, 150, 0), 0.9999, 0.5),
        (2, 1, 128, (33, 9, 17, 12), 0.25, 0.9995),
    ] {
        let n = nn + np + nr0 + nr1;
        let mut g = vec![NOISY; nn];
        g.extend(std::iter::repeat_n(PREFIX, np));
        g.extend(std::iter::repeat_n(REF0, nr0));
        g.extend(std::iter::repeat_n(REF0 + 1, nr1));
        let mut w = vec![1.0f32; nn + np];
        // A spatially varying first reference (a pixel mask), the second flat.
        w.extend((0..nr0).map(|i| if i % 3 == 0 { 1.0 } else { w0 }));
        w.extend(std::iter::repeat_n(w1, nr1));
        let q = r.normal(heads * n * d);
        let k = r.normal(kv * n * d);
        let v = r.normal(kv * n * d);
        let run = |b: &B| {
            let o = b.alloc(n * heads * d);
            b.attention_grouped(
                &b.upload(&q),
                &b.upload(&k),
                &b.upload(&v),
                heads,
                kv,
                n,
                d,
                &b.upload_u32(&g),
                &b.upload_table(&w),
                &o,
            );
            b.download(&o)[..n * heads * d].to_vec()
        };
        let want = {
            let o = cpu.alloc(n * heads * d);
            cpu.attention_grouped(
                &cpu.upload(&q),
                &cpu.upload(&k),
                &cpu.upload(&v),
                heads,
                kv,
                n,
                d,
                &cpu.upload_u32(&g),
                &cpu.upload_table(&w),
                &o,
            );
            cpu.download(&o)[..n * heads * d].to_vec()
        };
        p.record(
            format!("attention_grouped h{heads} kv{kv} n{n} d{d} w{w0}/{w1}"),
            run(be),
            want,
        );
    }
}

// ---- ltx decoders ----
/// The latent upsampler's other modes (synthetic weights) against the CPU:
/// temporal ×2 (the depth-to-space with a dropped first frame), the
/// rational resampler at 1.5 (the depthwise strided blur), `dims = 2`.
fn upsampler_modes_model<B: Backend>(p: &mut Pair<'_, B>) {
    use crate::latent_upsampler::{LatentUpsampler, LatentUpsamplerConfig, UpsampleMode};
    use crate::vae::Vol;
    let src = ltx_core::weights::Synthetic { seed: 23 };
    fn run<B: Backend>(
        be: &B,
        cfg: &LatentUpsamplerConfig,
        src: &dyn ltx_core::weights::WeightSource,
        x: &[f32],
        d: (usize, usize, usize),
    ) -> Vec<f32> {
        let up = LatentUpsampler::load(be, cfg.clone(), src).expect("tiny latent upsampler");
        let v = Vol {
            buf: be.upload(x),
            c: cfg.in_channels,
            t: d.0,
            h: d.1,
            w: d.2,
        };
        let y = up.forward(be, &v).expect("upsample");
        be.download(&y.buf)[..y.len()].to_vec()
    }
    for (name, mode, dims) in [
        ("temporal", UpsampleMode::Temporal, 3),
        ("rational 1.5", UpsampleMode::Rational { num: 3, den: 2 }, 3),
        ("dims 2", UpsampleMode::Spatial, 2),
    ] {
        let cfg = LatentUpsamplerConfig::tiny_with(mode, dims);
        let (t, h, w) = (3, 4, 5);
        let x = Rng::new(29).normal(cfg.in_channels * t * h * w);
        let got = run(p.be, &cfg, &src, &x, (t, h, w));
        let want = run(&Cpu, &cfg, &src, &x, (t, h, w));
        p.record(
            format!("latent upsampler tiny {name} [16, 3, 4, 5]"),
            got,
            want,
        );
    }
}

/// The diffusion decoder (synthetic weights) end to end against the CPU:
/// stages 1–4 (neighbourhood attention, the interleaved RoPE, pixel
/// shuffles with a dropped frame, the ghost-frame crop) and one stage-5
/// x0 step on fixed noise.
fn diffusion_decoder_model<B: Backend>(p: &mut Pair<'_, B>) {
    use crate::diffusion_decoder::{DiffusionDecoder, DiffusionDecoderConfig};
    use crate::vae::Vol;
    let src = ltx_core::weights::Synthetic { seed: 31 };
    let cfg = DiffusionDecoderConfig::tiny();
    let (t, h, w) = (2, 3, 3);
    let z = Rng::new(37).normal(cfg.latent_channels * t * h * w);
    let (f, ph, pw) = cfg.pixel_dims(t, h, w);
    let noise = Rng::new(41).normal(cfg.out_channels * f * ph * pw);
    fn run<B: Backend>(
        be: &B,
        cfg: &DiffusionDecoderConfig,
        src: &dyn ltx_core::weights::WeightSource,
        z: &[f32],
        d: (usize, usize, usize),
        noise: &[f32],
    ) -> Vec<f32> {
        let dec = DiffusionDecoder::load(be, cfg.clone(), src).expect("tiny diffusion decoder");
        let v = Vol {
            buf: be.upload(z),
            c: cfg.latent_channels,
            t: d.0,
            h: d.1,
            w: d.2,
        };
        let y = dec.decode(be, &v, noise, None).expect("diffusion decode");
        be.download(&y.buf)[..y.len()].to_vec()
    }
    let got = run(p.be, &cfg, &src, &z, (t, h, w), &noise);
    let want = run(&Cpu, &cfg, &src, &z, (t, h, w), &noise);
    p.record_deep(
        "diffusion decoder tiny [16, 2, 3, 3] -> [3, 9, 48, 48]",
        got,
        want,
        2.0,
    );
}

/// Every tiny-model case of the decoders work (called from `models`).
fn decoders_models<B: Backend>(p: &mut Pair<'_, B>) {
    upsampler_modes_model(p);
    diffusion_decoder_model(p);
}

/// The decoders work's ops (`tone_map`, `neighborhood_attention`), on
/// their own RNG so the other cases keep their draws.
fn decoders_ops<B: Backend>(p: &mut Pair<'_, B>) {
    let (be, cpu) = (p.be, &Cpu);
    let mut r = Rng::new(0xdec0);
    for (n, comp) in [(1000, 0.6f32), (257, 1.0), (3, 0.05)] {
        let x = r.uniform(n, 3.0);
        let run = |b: &dyn Fn() -> Vec<f32>| b();
        let got = run(&|| {
            let g = be.upload(&x);
            be.tone_map(&g, n, comp);
            be.download(&g)[..n].to_vec()
        });
        let want = run(&|| {
            let g = cpu.upload(&x);
            cpu.tone_map(&g, n, comp);
            cpu.download(&g)[..n].to_vec()
        });
        p.record(format!("tone_map {n} compression {comp}"), got, want);
    }
    // Windows of one chunk and of several (64 keys per chunk), shifted at
    // every border, kernels clamped to the grid, head dims 8 to 128.
    for &(heads, grid, kernel, d) in &[
        (
            2usize,
            (3usize, 5usize, 6usize),
            (3usize, 3usize, 3usize),
            16usize,
        ),
        (1, (4, 7, 9), (3, 5, 5), 64),
        (3, (2, 3, 4), (3, 7, 7), 8),
        (2, (2, 4, 4), (1, 3, 3), 128),
        (2, (5, 8, 8), (3, 7, 7), 96),
    ] {
        let rows = grid.0 * grid.1 * grid.2;
        let (q, k, v) = (
            r.normal(heads * rows * d),
            r.normal(heads * rows * d),
            r.normal(heads * rows * d),
        );
        let run = |b: &dyn Fn() -> Vec<f32>| b();
        let got = run(&|| {
            let o = be.alloc(rows * heads * d);
            be.neighborhood_attention(
                &be.upload(&q),
                &be.upload(&k),
                &be.upload(&v),
                heads,
                grid,
                kernel,
                d,
                &o,
            );
            be.download(&o)[..rows * heads * d].to_vec()
        });
        let want = run(&|| {
            let o = cpu.alloc(rows * heads * d);
            cpu.neighborhood_attention(
                &cpu.upload(&q),
                &cpu.upload(&k),
                &cpu.upload(&v),
                heads,
                grid,
                kernel,
                d,
                &o,
            );
            cpu.download(&o)[..rows * heads * d].to_vec()
        });
        p.record(
            format!("neighborhood_attention h{heads} grid {grid:?} kernel {kernel:?} d{d}"),
            got,
            want,
        );
    }
}
