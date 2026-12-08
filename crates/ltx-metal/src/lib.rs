//! Native Metal backend (Apple Silicon): one MSL kernel per [`Backend`] op,
//! ported from the WGSL kernels of `ltx-wgpu`.
//!
//! Activations are f32; weights are f16 pairs packed in `u32`, int8 / 4-bit
//! codes with their scales, or f32 when the values do not fit f16.
//! Dispatches are recorded into one command buffer and submitted in batches;
//! a host write or read flushes first, so queue order always matches program
//! order.
//!
//! Environment: `LTX_METAL_LINEAR` (`3` = 64×64 tiles, `4` = 128×128, the
//! default; the two agree bit for bit), `LTX_METAL_MAX_BINDING` (cap one
//! storage binding at this many bytes, forcing the row-chunked GEMM /
//! head_split paths; the conformance test sets 64 KiB).
//!
//! On non-macOS targets this crate is a stub: [`Metal::new`] returns an
//! error saying Metal requires macOS / Apple Silicon, so the workspace still
//! builds and the CLI still lists the backend.

#[cfg(target_os = "macos")]
mod real;
mod shaders;
#[cfg(not(target_os = "macos"))]
mod stub;

#[cfg(target_os = "macos")]
pub use real::Metal;
#[cfg(not(target_os = "macos"))]
pub use stub::Metal;

use ltx_core::quant::{Mxfp8, Nvfp4, Q4, Q4Packed, Q8};
#[cfg(target_os = "macos")]
use std::sync::Arc;

/// A flat device buffer of activations (f32 elements, or u32 words for a
/// packed weight / integer table — the same convention as `ltx-wgpu`'s `GBuf`).
#[derive(Clone)]
pub struct MBuf {
    #[cfg(target_os = "macos")]
    pub(crate) buf: Arc<metal::Buffer>,
    pub(crate) len: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) enum Quant {
    Q8,
    Q4,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub struct MWeight {
    pub(crate) buf: MBuf,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) f16: bool,
    /// Weight-only quantized: `buf` holds the codes, this buffer the
    /// per-group scales (Q8) or interleaved scale / zero pairs (Q4), then the
    /// group size.
    pub(crate) quant: Option<(Quant, MBuf, usize)>,
    /// MXFP8 W8A8: the weight is stored dequantized and `linear` rounds its
    /// activations through E4M3 / E8M0 blocks first (`mx_act.metal`).
    pub(crate) mx: bool,
    /// NVFP4 W4A4: stored dequantized like `mx`, and `linear` rounds its
    /// activations through NVFP4 first (`nv_amax.metal` + `nv_act.metal`).
    pub(crate) a4: bool,
}

/// VSA state for one layout.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub struct MVsa {
    pub(crate) slot: MBuf,
    pub(crate) bsz: MBuf,
    pub(crate) regions: MBuf,
    pub(crate) pooled: MBuf,
    pub(crate) coarse: MBuf,
    pub(crate) sel: MBuf,
    pub(crate) nb: usize,
    pub(crate) nprefix: usize,
    pub(crate) nregions: usize,
    pub(crate) heads: usize,
    pub(crate) d: usize,
    pub(crate) seq: usize,
    pub(crate) scale: f32,
    pub(crate) tile: usize,
    /// INT8 Q·Kᵀ emulation (`vsa_qk8.metal`): per-head K mean, rounded Q / K copies.
    pub(crate) qk8: Option<(MBuf, MBuf, MBuf)>,
    /// FP8 P·V emulation (`attn_qk8.metal` modes 0 / 3 / 4 on V): per-head V mean, E4M3 codes, per-head scale.
    pub(crate) pv8: Option<(MBuf, MBuf, MBuf)>,
    pub(crate) sub: usize,
    /// Every tile kept: the dense attention path plus the gated pooled branch.
    pub(crate) dense: bool,
    /// `slot_of_row` (tile = slot / tile), for the dense path's gate add.
    pub(crate) rowslot: MBuf,
}

#[derive(Debug)]
pub struct MetalError(pub String);

impl std::fmt::Display for MetalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for MetalError {}

#[derive(Debug, Clone, Copy, Default)]
pub struct MetalOptions {
    /// Cap one storage binding at this many bytes, below the device's limit,
    /// forcing the row-chunked GEMM / head_split paths (`LTX_METAL_MAX_BINDING`;
    /// the conformance test sets 64 KiB).
    pub max_binding: Option<u64>,
    /// GEMM kernel (`LTX_METAL_LINEAR`): 4 = 128×128 tiles, 8×8 per thread
    /// (`linear4.metal`, the default; GEMMs under 128 rows run 3), 3 = 64×64,
    /// 4×4 per thread (`linear3.metal`). The two agree bit for bit.
    pub linear: u32,
}

impl MetalOptions {
    pub fn from_env() -> Self {
        Self {
            max_binding: std::env::var("LTX_METAL_MAX_BINDING")
                .ok()
                .and_then(|v| v.parse().ok()),
            linear: match std::env::var("LTX_METAL_LINEAR").as_deref() {
                Ok("3") => 3,
                _ => 4,
            },
        }
    }
}

// Keep the quant types referenced so the crate's public surface documents the
// contract `weight_q8` / `weight_q4` / `weight_nvfp4` / `weight_mxfp8` fulfil.
#[allow(dead_code)]
fn _quant_types(_: &Q8, _: &Q4, _: &Q4Packed, _: &Nvfp4, _: &Mxfp8) {}
