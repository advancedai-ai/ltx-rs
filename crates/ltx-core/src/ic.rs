//! The IC-LoRA reference mask (`LTX2InContextPipeline.
//! _build_video_self_attention_mask`) in a compact per-token form, the
//! contract of [`crate::Backend::attention_grouped`].
//!
//! Every video token carries a group and a weight. Group [`NOISY`] is the
//! generated video, [`PREFIX`] the appended keyframe tokens, and each
//! reference video is its own group `REF0 + r`; the weight is the token's
//! cross-attention strength (`conditioning_attention_strength`, times the
//! downsampled pixel mask), 1 for non-reference tokens. The multiplicative
//! mask the reference builds is
//!
//! * 1 within a group, and between the generated and keyframe tokens;
//! * `w_j` from a generated token to a reference token `j`, and `w_i` from a
//!   reference token `i` to a generated token (symmetric);
//! * 0 otherwise (keyframes ↔ references, between two references).
//!
//! The DiT turns it into the additive bias `(1 − m) · −10000`
//! (`LTX2VideoTransformer3DModel.forward`), added to the scaled scores.

/// The generated (noisy) video tokens.
pub const NOISY: u32 = 0;
/// Appended keyframe-condition tokens.
pub const PREFIX: u32 = 1;
/// The first reference group; reference `r` is `REF0 + r`.
pub const REF0: u32 = 2;

/// The additive bias of a fully masked pair.
pub const MASKED_BIAS: f32 = -10000.0;

/// The multiplicative mask value between query token `(gi, wi)` and key
/// token `(gj, wj)`.
#[inline]
pub fn mask_value(gi: u32, wi: f32, gj: u32, wj: f32) -> f32 {
    if gi == gj || (gi < REF0 && gj < REF0) {
        1.0
    } else if gi == NOISY && gj >= REF0 {
        wj
    } else if gi >= REF0 && gj == NOISY {
        wi
    } else {
        0.0
    }
}

/// The additive bias the DiT adds to a scaled score.
#[inline]
pub fn bias(gi: u32, wi: f32, gj: u32, wj: f32) -> f32 {
    (1.0 - mask_value(gi, wi, gj, wj)) * MASKED_BIAS
}

/// The dense `[n, n]` multiplicative mask (tests, small sizes).
pub fn dense_mask(groups: &[u32], weights: &[f32]) -> Vec<f32> {
    let n = groups.len();
    let mut m = vec![0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            m[i * n + j] = mask_value(groups[i], weights[i], groups[j], weights[j]);
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The block structure of `_build_video_self_attention_mask` with two
    /// noisy, one keyframe and two reference groups of 2 and 1 tokens.
    #[test]
    fn blocks_match_the_reference_layout() {
        let g = [NOISY, NOISY, PREFIX, REF0, REF0, REF0 + 1];
        let w = [1.0, 1.0, 1.0, 0.5, 0.25, 0.75];
        let m = dense_mask(&g, &w);
        let row = |i: usize| m[i * 6..(i + 1) * 6].to_vec();
        assert_eq!(row(0), vec![1.0, 1.0, 1.0, 0.5, 0.25, 0.75]);
        assert_eq!(row(2), vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
        assert_eq!(row(3), vec![0.5, 0.5, 0.0, 1.0, 1.0, 0.0]);
        assert_eq!(row(5), vec![0.75, 0.75, 0.0, 0.0, 0.0, 1.0]);
    }
}
