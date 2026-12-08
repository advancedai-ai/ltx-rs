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

/// f16 pairs packed in uint words (`as_type<half2>`, no half math needed) or plain float.
pub(crate) fn weight_src(src: &str, f16: bool) -> String {
    if f16 {
        src.replace("{W_TYPE}", "uint").replace(
            "{W_LOAD}",
            "half2 v = as_type<half2>(w[i >> 1u]); return float((i & 1u) == 1u ? v.y : v.x);",
        )
    } else {
        // NOTE: MSL has no `f32` type (nor `u32`); the WGSL spellings must
        // not leak into the generated source — the NoMac gate failed on
        // exactly this (`unknown type name 'u32'`, linear3_f16).
        src.replace("{W_TYPE}", "float")
            .replace("{W_LOAD}", "return w[i];")
    }
}

/// GEMM reading int8 codes packed 4 per word, scaled per group (`grp`
/// columns per scale, `wscale` at binding 5).
pub(crate) fn q8_src(src: &str) -> String {
    src.replace("{W_TYPE}", "uint").replace(
        "{W_LOAD}",
        "uint b = (w[i >> 2u] >> ((i & 3u) * 8u)) << 24u; return float(as_type<int>(b) >> 24) * wscale[i / grp];",
    )
}

/// The 4-bit twin: 8 codes per word, `(q − zero) · scale` per group with
/// (scale, zero) pairs interleaved in `wscale` at binding 5.
pub(crate) fn q4_src(src: &str) -> String {
    src.replace("{W_TYPE}", "uint").replace(
        "{W_LOAD}",
        "float c = float((w[i >> 3u] >> ((i & 7u) * 4u)) & 15u); float2 g = float2(wscale[2u * (i / grp)], wscale[2u * (i / grp) + 1u]); return (c - g.y) * g.x;",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rust / WGSL-style type spellings that are not MSL types. MSL wants
    /// `uint` / `int` / `float` (plus `half`, `ushort`, `ulong`); `u32`,
    /// `f32`, … are hard errors from the Metal compiler — which is why the
    /// first NoMac gate failed (`unknown type name 'u32'`, linear3_f16).
    const FORBIDDEN_MSL_TYPES: &[&str] = &[
        "u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64", "f32", "f64", "usize", "isize",
    ];

    /// True if `src` contains a forbidden type spelling as a whole word.
    /// Word-boundary split, so `uint`, `float2`, `1u`, `half2` do not trip it.
    fn has_forbidden_msl_type(src: &str) -> bool {
        src.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .any(|tok| FORBIDDEN_MSL_TYPES.contains(&tok))
    }

    const TEMPLATE: &str = "float load_w(device const {W_TYPE}* w, device const float* wscale, uint grp, uint i) { {W_LOAD} }";

    #[test]
    fn templated_weight_loaders_use_msl_types() {
        for (name, out) in [
            ("f16", weight_src(TEMPLATE, true)),
            ("f32", weight_src(TEMPLATE, false)),
            ("q8", q8_src(TEMPLATE)),
            ("q4", q4_src(TEMPLATE)),
        ] {
            assert!(
                !out.contains("{W_TYPE}"),
                "{name}: unsubstituted {{W_TYPE}}"
            );
            assert!(
                !out.contains("{W_LOAD}"),
                "{name}: unsubstituted {{W_LOAD}}"
            );
            assert!(
                !has_forbidden_msl_type(&out),
                "{name}: forbidden MSL type in generated source:\n{out}"
            );
        }
        assert!(weight_src(TEMPLATE, true).contains("device const uint* w"));
        assert!(weight_src(TEMPLATE, false).contains("device const float* w"));
        assert!(q8_src(TEMPLATE).contains("device const uint* w"));
        assert!(q4_src(TEMPLATE).contains("device const uint* w"));
    }

    #[test]
    fn forbidden_msl_type_detector_catches_the_old_bug() {
        // The exact spelling that killed the first NoMac gate.
        assert!(has_forbidden_msl_type(
            "float load_w(device const u32* w, uint i)"
        ));
        assert!(has_forbidden_msl_type("device const f32* w"));
        // ... and the fixed spellings pass.
        assert!(!has_forbidden_msl_type(
            "float load_w(device const uint* w, uint i)"
        ));
        assert!(!has_forbidden_msl_type(
            "float load_w(device const float* w, uint i)"
        ));
        assert!(!has_forbidden_msl_type(
            "uint b = as_type<uint>(x); float2 g;"
        ));
    }
}
