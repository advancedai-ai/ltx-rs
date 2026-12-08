//! MSL sources (one file per kernel, `common.metal` prepended to each,
//! exactly as the WGSL backend prepends `common.wgsl`) and the weight
//! storage templating (`{W_TYPE}` / `{W_LOAD}`), mirroring
//! `ltx-wgpu`'s `weight_src` / `q8_src` / `q4_src`.
//!
//! The Metal `load_w` takes the weight buffer, the scales buffer, the group
//! size and the element index as arguments (WGSL's version reads module
//! globals instead); the f16 / f32 loaders ignore the scales.
//!
//! Only `real.rs` (macOS) reads these; on other targets they are dead code
//! by design, hence the blanket allow.
#![allow(dead_code)]

pub(crate) const COMMON: &str = include_str!("shaders/common.metal");
pub(crate) const LINEAR3: &str = include_str!("shaders/linear3.metal");
pub(crate) const LINEAR4: &str = include_str!("shaders/linear4.metal");
pub(crate) const NORM: &str = include_str!("shaders/norm.metal");
pub(crate) const HEADS: &str = include_str!("shaders/head_split.metal");
pub(crate) const ATTN: &str = include_str!("shaders/attention.metal");
pub(crate) const FLASH3: &str = include_str!("shaders/flash3.metal");
pub(crate) const VSA_POOL: &str = include_str!("shaders/vsa_pool.metal");
pub(crate) const VSA_COARSE: &str = include_str!("shaders/vsa_coarse.metal");
pub(crate) const ELEM: &str = include_str!("shaders/elementwise.metal");
pub(crate) const MX_ACT: &str = include_str!("shaders/mx_act.metal");
pub(crate) const NV_AMAX: &str = include_str!("shaders/nv_amax.metal");
pub(crate) const NV_ACT: &str = include_str!("shaders/nv_act.metal");
pub(crate) const VSA_QK8: &str = include_str!("shaders/vsa_qk8.metal");
pub(crate) const ATTN_QK8: &str = include_str!("shaders/attn_qk8.metal");
pub(crate) const ATTN_PV8: &str = include_str!("shaders/attn_pv8.metal");
pub(crate) const GROUP_NORM: &str = include_str!("shaders/group_norm.metal");
pub(crate) const CONV: &str = include_str!("shaders/conv.metal");
pub(crate) const CONV3D: &str = include_str!("shaders/conv3d.metal");
pub(crate) const CONV3D_DIRECT: &str = include_str!("shaders/conv3d_direct.metal");
pub(crate) const CONV1D: &str = include_str!("shaders/conv1d.metal");
pub(crate) const CONVT1D: &str = include_str!("shaders/convt1d.metal");
pub(crate) const BOX_ROWS: &str = include_str!("shaders/box_rows.metal");
// ---- ltx vae ----
pub(crate) const VAE_CHANNEL_NORM: &str = include_str!("shaders/vae_channel_norm.metal");
pub(crate) const VAE_S2D: &str = include_str!("shaders/vae_space_to_depth.metal");
pub(crate) const VAE_D2S: &str = include_str!("shaders/vae_depth_to_space.metal");
pub(crate) const AUDIO_PIXEL_NORM: &str = include_str!("shaders/audio_pixel_norm.metal");
pub(crate) const AUDIO_SPEC: &str = include_str!("shaders/audio_spec.metal");
// ---- ltx dit ----
pub(crate) const HEAD_SPLIT_ROPE_HEADS: &str = include_str!("shaders/head_split_rope_heads.metal");
pub(crate) const HEAD_GATE: &str = include_str!("shaders/head_gate.metal");
pub(crate) const ATTN_WIDE: &str = include_str!("shaders/attn_wide.metal");
// ---- ltx latent upsampler ----
pub(crate) const ADD_ACT: &str = include_str!("shaders/add_act.metal");
pub(crate) const ATTN_GROUPED: &str = include_str!("shaders/attn_grouped.metal");
// ---- ltx decoders ----
pub(crate) const TONE_MAP: &str = include_str!("shaders/tone_map.metal");
pub(crate) const NEIGHBORHOOD_ATTN: &str = include_str!("shaders/neighborhood_attn.metal");

/// f16 pairs packed in u32 (`as_type<half2>`, no half math needed) or plain f32.
pub(crate) fn weight_src(src: &str, f16: bool) -> String {
    if f16 {
        src.replace("{W_TYPE}", "u32").replace(
            "{W_LOAD}",
            "half2 v = as_type<half2>(w[i >> 1u]); return float((i & 1u) == 1u ? v.y : v.x);",
        )
    } else {
        src.replace("{W_TYPE}", "f32")
            .replace("{W_LOAD}", "return w[i];")
    }
}

/// GEMM reading int8 codes packed 4 per word, scaled per group (`grp`
/// columns per scale, `wscale` at binding 5).
pub(crate) fn q8_src(src: &str) -> String {
    src.replace("{W_TYPE}", "u32").replace(
        "{W_LOAD}",
        "uint b = (w[i >> 2u] >> ((i & 3u) * 8u)) << 24u; return float(as_type<int>(b) >> 24) * wscale[i / grp];",
    )
}

/// The 4-bit twin: 8 codes per word, `(q − zero) · scale` per group with
/// (scale, zero) pairs interleaved in `wscale` at binding 5.
pub(crate) fn q4_src(src: &str) -> String {
    src.replace("{W_TYPE}", "u32").replace(
        "{W_LOAD}",
        "float c = float((w[i >> 3u] >> ((i & 7u) * 4u)) & 15u); float2 g = float2(wscale[2u * (i / grp)], wscale[2u * (i / grp) + 1u]); return (c - g.y) * g.x;",
    )
}
