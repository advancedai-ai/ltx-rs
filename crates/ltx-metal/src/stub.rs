//! Non-macOS stub: [`Metal::new`] always fails with a clear message, and the
//! `Backend` methods panic if ever reached, so the workspace builds and the
//! CLI lists `--backend metal` on Linux while the real implementation lives
//! in `real.rs` (macOS only).

use crate::{MBuf, MVsa, MWeight, MetalError, MetalOptions};
use ltx_core::backend::{
    Act, Backend, BoxRows, Conv1dShape, Conv3dShape, ConvEpilogue, ConvShape, ConvT1dShape,
    FlowStep, Gate, HeadNorm, Modulation, Rope, Snake,
};
use ltx_core::quant::{Mxfp8, Nvfp4, Q4, Q4Packed, Q8};
use ltx_core::vsa::VsaSpec;

pub struct Metal;

impl Metal {
    pub fn new() -> Result<Self, MetalError> {
        Err(MetalError(
            "Metal requires macOS / Apple Silicon (this build is not macOS)".into(),
        ))
    }

    pub fn with_options(_opts: MetalOptions) -> Result<Self, MetalError> {
        Self::new()
    }
}

impl Backend for Metal {
    type Buf = MBuf;
    type Vsa = MVsa;
    type Weight = MWeight;

    fn name(&self) -> String {
        "metal (unavailable: requires macOS / Apple Silicon)".into()
    }

    fn alloc(&self, len: usize) -> MBuf {
        MBuf { len }
    }

    fn upload(&self, data: &[f32]) -> MBuf {
        MBuf { len: data.len() }
    }

    fn upload_u32(&self, data: &[u32]) -> MBuf {
        MBuf { len: data.len() }
    }

    fn write(&self, _buf: &MBuf, _data: &[f32]) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn download(&self, _buf: &MBuf) -> Vec<f32> {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn buf_len(&self, buf: &MBuf) -> usize {
        buf.len
    }

    fn copy(&self, _src: &MBuf, _so: usize, _dst: &MBuf, _d: usize, _len: usize) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn fill(&self, _buf: &MBuf, _off: usize, _len: usize, _value: f32) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn box_rows(&self, _grid: &MBuf, _packed: &MBuf, _b: &BoxRows, _scatter: bool) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn weight(&self, _data: &[f32], rows: usize, cols: usize) -> MWeight {
        MWeight {
            buf: MBuf { len: rows * cols },
            rows,
            cols,
            f16: false,
            quant: None,
            mx: false,
            a4: false,
        }
    }

    fn weight_q8(&self, q: &Q8) -> MWeight {
        MWeight {
            buf: MBuf {
                len: q.q.len().div_ceil(4),
            },
            rows: q.rows,
            cols: q.cols,
            f16: false,
            quant: None,
            mx: false,
            a4: false,
        }
    }

    fn weight_q4(&self, q: &Q4) -> MWeight {
        MWeight {
            buf: MBuf {
                len: q.q.len().div_ceil(8),
            },
            rows: q.rows,
            cols: q.cols,
            f16: false,
            quant: None,
            mx: false,
            a4: false,
        }
    }

    fn weight_q4_packed(&self, q: &Q4Packed) -> MWeight {
        MWeight {
            buf: MBuf {
                len: q.packed.len().div_ceil(4),
            },
            rows: q.rows,
            cols: q.cols,
            f16: false,
            quant: None,
            mx: false,
            a4: false,
        }
    }

    fn weight_nvfp4(&self, q: &Nvfp4) -> MWeight {
        self.weight(&q.dequantize(), q.rows, q.cols)
    }

    fn weight_mxfp8(&self, q: &Mxfp8) -> MWeight {
        MWeight {
            mx: true,
            a4: false,
            ..self.weight(&q.dequantize(), q.rows, q.cols)
        }
    }

    fn weight_bytes(&self, w: &MWeight) -> usize {
        w.buf.len * 4
    }

    fn sync(&self) {}

    fn linear(
        &self,
        _x: &MBuf,
        _x_row: usize,
        _rows: usize,
        _w: &MWeight,
        _bias: Option<&MBuf>,
        _act: Act,
        _y: &MBuf,
        _y_row: usize,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn swiglu(&self, _x: &MBuf, _rows: usize, _dim: usize, _out: &MBuf) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn rms_norm(
        &self,
        _x: &MBuf,
        _rows: usize,
        _dim: usize,
        _w: Option<&MBuf>,
        _modulation: Modulation<'_, MBuf>,
        _eps: f32,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn residual_rms_norm(
        &self,
        _h: &MBuf,
        _a: &MBuf,
        _rows: usize,
        _dim: usize,
        _gate: Gate<'_, MBuf>,
        _w: Option<&MBuf>,
        _modulation: Modulation<'_, MBuf>,
        _eps: f32,
        _normed: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn gate_residual(
        &self,
        _h: &MBuf,
        _a: &MBuf,
        _rows: usize,
        _dim: usize,
        _gate: Gate<'_, MBuf>,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn layer_norm(
        &self,
        _x: &MBuf,
        _rows: usize,
        _dim: usize,
        _w: Option<&MBuf>,
        _b: Option<&MBuf>,
        _eps: f32,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn head_split(
        &self,
        _src: &MBuf,
        _rows: usize,
        _stride: usize,
        _col_off: usize,
        _heads: usize,
        _hd: usize,
        _norm: Option<HeadNorm<'_, MBuf>>,
        _rope: Option<Rope<'_, MBuf>>,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn attention(
        &self,
        _q: &MBuf,
        _k: &MBuf,
        _v: &MBuf,
        _heads: usize,
        _kv_heads: usize,
        _sq: usize,
        _sk: usize,
        _d: usize,
        _causal: bool,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn attention_qk8(
        &self,
        _q: &MBuf,
        _k: &MBuf,
        _v: &MBuf,
        _heads: usize,
        _kv_heads: usize,
        _sq: usize,
        _sk: usize,
        _d: usize,
        _causal: bool,
        _pv8: bool,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn vsa_prepare(&self, _spec: &VsaSpec) -> MVsa {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn vsa_attention(
        &self,
        _q: &MBuf,
        _k: &MBuf,
        _v: &MBuf,
        _gate: Option<&MBuf>,
        _vsa: &MVsa,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn patchify(
        &self,
        _latent: &MBuf,
        _c: usize,
        _t: usize,
        _h: usize,
        _w: usize,
        _patch: (usize, usize, usize),
        _out: &MBuf,
        _out_row: usize,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn unpatchify(
        &self,
        _x: &MBuf,
        _x_row: usize,
        _x_stride: usize,
        _col: usize,
        _c: usize,
        _t: usize,
        _h: usize,
        _w: usize,
        _patch: (usize, usize, usize),
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn flow_step(
        &self,
        _x: &MBuf,
        _off: usize,
        _v: &MBuf,
        _v_off: usize,
        _noise: Option<&MBuf>,
        _n: usize,
        _step: FlowStep,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn axpby(&self, _y: &MBuf, _off: usize, _a: f32, _x: &MBuf, _x_off: usize, _b: f32, _n: usize) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn channel_affine(
        &self,
        _x: &MBuf,
        _c: usize,
        _inner: usize,
        _scale: &MBuf,
        _shift: Option<&MBuf>,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn conv2d(
        &self,
        _a: &MBuf,
        _b: Option<&MBuf>,
        _shape: &ConvShape,
        _w: &MWeight,
        _bias: Option<&MBuf>,
        _epilogue: ConvEpilogue<'_, MBuf>,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn conv3d(
        &self,
        _x: &MBuf,
        _shape: &Conv3dShape,
        _w: &MWeight,
        _bias: Option<&MBuf>,
        _epilogue: ConvEpilogue<'_, MBuf>,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn conv1d(
        &self,
        _x: &MBuf,
        _shape: &Conv1dShape,
        _w: &MWeight,
        _bias: Option<&MBuf>,
        _epilogue: ConvEpilogue<'_, MBuf>,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn replicate_pad1d(
        &self,
        _x: &MBuf,
        _c: usize,
        _len: usize,
        _left: usize,
        _right: usize,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn conv_transpose1d(
        &self,
        _x: &MBuf,
        _shape: &ConvT1dShape,
        _w: &MWeight,
        _bias: Option<&MBuf>,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn group_norm(
        &self,
        _x: &MBuf,
        _c: usize,
        _t: usize,
        _hw: usize,
        _groups: usize,
        _per_frame: bool,
        _w: &MBuf,
        _b: &MBuf,
        _eps: f32,
        _act: Act,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn snake(&self, _x: &MBuf, _c: usize, _len: usize, _snake: Snake<'_, MBuf>) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn trilinear_resize(
        &self,
        _x: &MBuf,
        _c: usize,
        _t: usize,
        _h: usize,
        _w: usize,
        _t2: usize,
        _h2: usize,
        _w2: usize,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn pixel_shuffle(
        &self,
        _x: &MBuf,
        _frames: usize,
        _c: usize,
        _h: usize,
        _w: usize,
        _r: usize,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn tanh_clamp(&self, _x: &MBuf, _n: usize, _s: f32) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn clamp(&self, _x: &MBuf, _n: usize, _lo: f32, _hi: f32) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn pixel_norm(&self, _x: &MBuf, _c: usize, _inner: usize, _eps: f32, _act: Act, _out: &MBuf) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn stft_magnitude(
        &self,
        _spec: &MBuf,
        _groups: usize,
        _n_freqs: usize,
        _len: usize,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn log_clamp(&self, _x: &MBuf, _n: usize, _lo: f32) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn head_split_rope_heads(
        &self,
        _src: &MBuf,
        _rows: usize,
        _stride: usize,
        _col_off: usize,
        _heads: usize,
        _hd: usize,
        _cos: &MBuf,
        _sin: &MBuf,
        _rot: usize,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn head_gate(&self, _x: &MBuf, _rows: usize, _heads: usize, _hd: usize, _logits: &MBuf) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn channel_norm(
        &self,
        _x: &MBuf,
        _c: usize,
        _t: usize,
        _hw: usize,
        _center: bool,
        _w: Option<&MBuf>,
        _b: Option<&MBuf>,
        _eps: f32,
        _act: Act,
        _pad_t: (usize, usize),
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn space_to_depth3d(
        &self,
        _x: &MBuf,
        _c: usize,
        _t: usize,
        _h: usize,
        _w: usize,
        _stride: (usize, usize, usize),
        _pad_t: (usize, usize),
        _group: usize,
        _add: Option<&MBuf>,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn depth_to_space3d(
        &self,
        _x: &MBuf,
        _c: usize,
        _t: usize,
        _h: usize,
        _w: usize,
        _stride: (usize, usize, usize),
        _drop_front: usize,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn add_act(&self, _x: &MBuf, _r: &MBuf, _n: usize, _act: Act) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn attention_grouped(
        &self,
        _q: &MBuf,
        _k: &MBuf,
        _v: &MBuf,
        _heads: usize,
        _kv_heads: usize,
        _n: usize,
        _d: usize,
        _groups: &MBuf,
        _weights: &MBuf,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn tone_map(&self, _x: &MBuf, _n: usize, _compression: f32) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }

    fn neighborhood_attention(
        &self,
        _q: &MBuf,
        _k: &MBuf,
        _v: &MBuf,
        _heads: usize,
        _grid: (usize, usize, usize),
        _kernel: (usize, usize, usize),
        _d: usize,
        _out: &MBuf,
    ) {
        unimplemented!("Metal requires macOS / Apple Silicon")
    }
}
