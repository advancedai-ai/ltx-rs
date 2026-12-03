//! LTX-2's rotary tables on the host (`LTX2AudioVideoRotaryPosEmbed`),
//! built once per generation in the reference's precision: coordinates in
//! f32, the frequency grid `θ^linspace(0, 1)` in f64 (`rope_double_precision`)
//! then f32, angles and cos / sin in f32.
//!
//! The "split" layout gives every head its own slice of the frequency
//! vector: the `dim / 2` angles of a row (padded in front with cos 1 /
//! sin 0) are reshaped `[heads, dim / (2·heads)]`, so the tables here are
//! `[rows, heads, half]` for [`ltx_core::Backend::head_split_rope_heads`].

/// Patch boundaries `[3][rows][2]` (`[start, end)` per axis, frame / height /
/// width) in pixel space for a `frames × height × width` latent grid, rows
/// `(f·H + y)·W + x` (`prepare_video_coords`): the time axis is shifted by
/// `causal_offset − scale[0]`, clamped at 0 and divided by `fps`.
#[allow(clippy::too_many_arguments)]
pub fn video_coords(
    frames: usize,
    height: usize,
    width: usize,
    patch_t: usize,
    patch: usize,
    scale: [usize; 3],
    causal_offset: usize,
    fps: f32,
) -> Vec<f32> {
    let (nf, nh, nw) = (
        frames.div_ceil(patch_t),
        height.div_ceil(patch),
        width.div_ceil(patch),
    );
    let n = nf * nh * nw;
    let mut out = vec![0f32; 3 * n * 2];
    let ps = [patch_t, patch, patch];
    for f in 0..nf {
        for y in 0..nh {
            for x in 0..nw {
                let r = (f * nh + y) * nw + x;
                let start = [(f * patch_t) as f32, (y * patch) as f32, (x * patch) as f32];
                for d in 0..3 {
                    let mut s = start[d] * scale[d] as f32;
                    let mut e = (start[d] + ps[d] as f32) * scale[d] as f32;
                    if d == 0 {
                        let shift =
                            |v: f32| ((v + causal_offset as f32) - scale[0] as f32).max(0.0) / fps;
                        s = shift(s);
                        e = shift(e);
                    }
                    out[(d * n + r) * 2] = s;
                    out[(d * n + r) * 2 + 1] = e;
                }
            }
        }
    }
    out
}

/// Audio latent frame boundaries `[rows][2]` in seconds
/// (`prepare_audio_coords`): mel frame `i·scale + causal_offset − scale`
/// (clamped at 0) times `hop / sampling_rate`, latent index offset `shift`.
pub fn audio_coords(
    frames: usize,
    patch_t: usize,
    scale: usize,
    causal_offset: usize,
    hop: usize,
    sampling_rate: usize,
    shift: usize,
) -> Vec<f32> {
    let n = frames.div_ceil(patch_t);
    let mut out = vec![0f32; n * 2];
    let sec = |mel: f32| {
        let m = ((mel + causal_offset as f32) - scale as f32).max(0.0);
        m * hop as f32 / sampling_rate as f32
    };
    for i in 0..n {
        let g = (shift + i * patch_t) as f32;
        out[i * 2] = sec(g * scale as f32);
        out[i * 2 + 1] = sec((g + patch_t as f32) * scale as f32);
    }
    out
}

/// The temporal axis of `[dims][rows][2]` coordinates (`coords[:, 0:1]`).
pub fn temporal(coords: &[f32], dims: usize) -> Vec<f32> {
    coords[..coords.len() / dims].to_vec()
}

/// Split-RoPE `(cos, sin)` `[rows, heads, dim / (2·heads)]` for `[dims][rows][2]`
/// patch boundaries: positions are the midpoints over `max_pos[d]`, angle
/// `(2·p − 1)·θ^lin·π/2` with `dim / (2·dims)` frequencies per axis,
/// interleaved axis-fastest and padded in front to `dim / 2`.
pub fn split_tables(
    coords: &[f32],
    dims: usize,
    max_pos: &[f32],
    dim: usize,
    heads: usize,
    theta: f64,
    double: bool,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(max_pos.len(), dims);
    assert_eq!(coords.len() % (dims * 2), 0);
    let rows = coords.len() / (dims * 2);
    let steps = dim / (2 * dims);
    let freqs: Vec<f32> = (0..steps)
        .map(|i| {
            if double {
                let t = linspace_f64(i, steps);
                (theta.powf(t) * std::f64::consts::PI / 2.0) as f32
            } else {
                let t = linspace_f64(i, steps) as f32;
                (theta as f32).powf(t) * std::f32::consts::PI / 2.0
            }
        })
        .collect();
    let half = dim / 2;
    assert!(
        half.is_multiple_of(heads),
        "split RoPE: dim / 2 = {half} is not a multiple of {heads} heads"
    );
    let pad = half - steps * dims;
    let mut cos = vec![0f32; rows * half];
    let mut sin = vec![0f32; rows * half];
    for r in 0..rows {
        let c = &mut cos[r * half..][..half];
        let s = &mut sin[r * half..][..half];
        for j in 0..pad {
            c[j] = 1.0;
            s[j] = 0.0;
        }
        for d in 0..dims {
            let (a, b) = (coords[(d * rows + r) * 2], coords[(d * rows + r) * 2 + 1]);
            let mid = (a + b) / 2.0;
            let g = mid / max_pos[d];
            let u = g * 2.0 - 1.0;
            for (f, &fr) in freqs.iter().enumerate() {
                let ang = u * fr;
                let j = pad + f * dims + d;
                c[j] = ang.cos();
                s[j] = ang.sin();
            }
        }
    }
    (cos, sin)
}

/// `torch.linspace(0, 1, steps)[i]` (forward from the start below the
/// halfway point, backward from the end above it).
fn linspace_f64(i: usize, steps: usize) -> f64 {
    if steps == 1 {
        return 0.0;
    }
    let step = 1.0 / (steps - 1) as f64;
    let halfway = steps / 2;
    if i < halfway {
        i as f64 * step
    } else {
        1.0 - step * (steps - 1 - i) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_coords_shift_the_first_frame() {
        let c = video_coords(2, 1, 1, 1, 1, [8, 32, 32], 1, 24.0);
        // Frame 0: [0, 8) → (0 + 1 − 8) clamped to 0, (8 + 1 − 8) = 1 → /24.
        assert_eq!(c[0], 0.0);
        assert!((c[1] - 1.0 / 24.0).abs() < 1e-7);
        // Frame 1: [8, 16) → [1, 9) / 24.
        assert!((c[2] - 1.0 / 24.0).abs() < 1e-7);
        assert!((c[3] - 9.0 / 24.0).abs() < 1e-7);
        // Height axis: [0, 32).
        assert_eq!(&c[4..6], &[0.0, 32.0]);
    }

    #[test]
    fn audio_coords_are_mel_hops() {
        let c = audio_coords(2, 1, 4, 1, 160, 16000, 0);
        assert_eq!(c[0], 0.0);
        assert!((c[1] - 0.01).abs() < 1e-7);
        assert!((c[2] - 0.01).abs() < 1e-7);
        assert!((c[3] - 0.05).abs() < 1e-7);
    }
}
