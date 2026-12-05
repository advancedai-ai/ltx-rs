//! The DFR (Diffusion Fidelity Rendering) canvas layout, diffusers 0.43.0
//! `pipelines/ltx2/dfr_layout.py` plus the host arithmetic of the DFR
//! pipelines (`utils.py` constants, the temporal round's audio window and
//! the ancestral RF step): pure host code, no device.
//!
//! A DFR pass adds *keyframe slots* to the packed sequence: one latent
//! frame's worth of tokens per slot, each describing a single pixel frame
//! (RoPE extent one pixel timestep, marked with the DiT's
//! `keyframes_abs_pos_embedding`). The slots sit on a segment grid
//! ([`resolve_canvas`]) of 24 or 32 pixel frames (3 or 4 latent frames),
//! whichever pads the request less. A temporal refine round doubles the
//! canvas in time and denoises it in windows cut on those keyframe seams
//! ([`temporal_tile_plan`]); the spatial epilogue tiles a large canvas in
//! frames × height × width ([`epilogue_tiles`]) and every tile's prediction
//! is blended back per token ([`video_tile_plan`]).
//!
//! Coordinates are this crate's `[3][rows][2]` patch boundaries (axis,
//! token, start / end), batch 1.

use crate::{Error, Result};
use std::ops::Range;

/// Keyframe segment lengths in latent frames (24 / 32 pixel frames on the
/// LTX-2.5 VAE).
pub const SEGMENT_LATENT_CANDIDATES: [usize; 2] = [3, 4];
/// Latent-grid overlap of the spatial epilogue's height and width tiles.
pub const EPILOGUE_SPATIAL_OVERLAP: usize = 12;
/// Seam keyframes carried between temporal rounds are pinned just short of
/// clean (`ANCHOR_KEYFRAME_STRENGTH`).
pub const ANCHOR_KEYFRAME_STRENGTH: f32 = 0.95;
/// The epilogue's rebuilt keyframes are pinned fully clean.
pub const EPILOGUE_KEYFRAME_STRENGTH: f32 = 1.0;
/// `eta` of the temporal rounds' `LTXEulerAncestralRFScheduler`.
pub const TEMPORAL_ANCESTRAL_ETA: f32 = 0.5;
/// RoPE time snaps to 60 fps whenever playback is above 30 fps.
pub const MAX_CONDITIONING_FPS: f32 = 60.0;
pub const SNAP_CONDITIONING_FPS_ABOVE: f32 = 30.0;

/// The fps the transformer sees for a playback rate.
pub fn conditioning_fps(playback: f32) -> f32 {
    if playback > SNAP_CONDITIONING_FPS_ABOVE {
        MAX_CONDITIONING_FPS
    } else {
        playback
    }
}

/// One tile's extent along an axis: `[start, end)` and the overlap with the
/// previous / next tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub start: usize,
    pub end: usize,
    pub left_ramp: usize,
    pub right_ramp: usize,
}

impl Interval {
    pub fn len(&self) -> usize {
        self.end - self.start
    }
    pub fn is_empty(&self) -> bool {
        self.end == self.start
    }
}

/// One temporal-refine window (`LTX2DFRTemporalTile`): its latent interval,
/// inclusive pixel bounds, the seam keyframes inside it (`anchors`, carried
/// from the previous round) and the mid-segment positions it invents
/// (`slots`), all pixel frames of the round's canvas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemporalTile {
    pub interval: Interval,
    pub pixel_start: usize,
    pub pixel_end: usize,
    pub anchors: Vec<usize>,
    pub slots: Vec<usize>,
}

/// One spatial-epilogue tile (`LTX2DFREpilogueTile`): latent ranges and the
/// separable blend window (`blend_weight = f ⊗ h ⊗ w`).
#[derive(Debug, Clone, PartialEq)]
pub struct EpilogueTile {
    pub frames: Range<usize>,
    pub heights: Range<usize>,
    pub widths: Range<usize>,
    pub frame_mask: Vec<f32>,
    pub height_mask: Vec<f32>,
    pub width_mask: Vec<f32>,
}

impl EpilogueTile {
    /// `frame_mask[:, None, None] * height_mask[None, :, None] *
    /// width_mask[None, None, :]`, flattened `(f, h, w)`.
    pub fn blend_weight(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(
            self.frame_mask.len() * self.height_mask.len() * self.width_mask.len(),
        );
        for &f in &self.frame_mask {
            for &h in &self.height_mask {
                let fh = f * h;
                for &w in &self.width_mask {
                    out.push(fh * w);
                }
            }
        }
        out
    }
}

/// One tile's slice of a packed token sequence (`LTX2DFRTokenPlan`).
#[derive(Debug, Clone, PartialEq)]
pub struct TokenPlan {
    /// Token indices, base-grid tokens first.
    pub keep: Vec<usize>,
    /// One blend weight per kept token.
    pub weights: Vec<f32>,
    /// `[3][keep.len()][2]`, rebased on the tile's first base token.
    pub coords: Vec<f32>,
}

/// The padded DFR canvas of a request ([`resolve_canvas`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Canvas {
    /// Pixel frames after padding to whole segments (`8k + 1`).
    pub frames: usize,
    /// Segment length in pixel frames.
    pub segment: usize,
    /// Keyframe slot positions `[S, 2S, …, frames − 1]`.
    pub positions: Vec<usize>,
}

/// The segment length (pixel frames) that pads `content_frames` least;
/// ties keep the larger segment.
pub fn choose_segment_length(content_frames: usize, tcr: usize) -> usize {
    let mut best: Option<(i64, usize)> = None;
    for c in SEGMENT_LATENT_CANDIDATES.map(|c| c * tcr) {
        let key = (-(((c - content_frames % c) % c) as i64), c);
        if best.is_none_or(|b| key > b) {
            best = Some(key);
        }
    }
    best.expect("candidates").1
}

/// `resolve_canvas`: pad `num_frames − 1` up to whole segments.
pub fn resolve_canvas(num_frames: usize, tcr: usize) -> Result<Canvas> {
    if num_frames == 0 || !(num_frames - 1).is_multiple_of(tcr) {
        return Err(Error::Geometry(format!(
            "`num_frames` must satisfy (num_frames - 1) % {tcr} == 0, got {num_frames}"
        )));
    }
    let content = num_frames - 1;
    if content < tcr {
        return Err(Error::Geometry(format!(
            "The DFR canvas needs at least {} pixel frames",
            tcr + 1
        )));
    }
    let segment = choose_segment_length(content, tcr);
    let padded = content + (segment - content % segment) % segment;
    let positions = (1..=padded / segment).map(|i| segment * i).collect();
    Ok(Canvas {
        frames: padded + 1,
        segment,
        positions,
    })
}

/// A pixel frame on a latent border → its latent index.
pub fn pixel_to_latent_index(pixel_frame: usize, tcr: usize) -> Result<usize> {
    if !pixel_frame.is_multiple_of(tcr) {
        return Err(Error::Geometry(format!(
            "Pixel frame {pixel_frame} is not on the x{tcr} latent border"
        )));
    }
    Ok(pixel_frame / tcr)
}

/// `split_canvas_at_seams`: split an axis on segment edges `seams` (`0 …
/// dim_size − 1`), dealing segments out so the leading tiles take the
/// remainder; each tile but the first reaches `overlap` cells back before
/// the boundary it resumes after (its `left_ramp`).
pub fn split_canvas_at_seams(
    seams: &[usize],
    num_tiles: usize,
    overlap: usize,
    dim_size: usize,
) -> Result<Vec<Interval>> {
    if seams.len() < 2 || seams[0] != 0 {
        return Err(Error::Geometry(format!(
            "`seams` must start at 0 and hold at least one segment, got {seams:?}"
        )));
    }
    if seams.windows(2).any(|w| w[1] <= w[0]) {
        return Err(Error::Geometry(format!(
            "`seams` must be strictly increasing, got {seams:?}"
        )));
    }
    if dim_size == 0 || *seams.last().unwrap() != dim_size - 1 {
        return Err(Error::Geometry(format!(
            "`seams` must end at the last cell ({}), got {}",
            dim_size as i64 - 1,
            seams.last().unwrap()
        )));
    }
    if num_tiles < 1 {
        return Err(Error::Geometry(format!(
            "`num_tiles` must be >= 1, got {num_tiles}"
        )));
    }
    let segments = seams.len() - 1;
    let num_tiles = num_tiles.min(segments);
    let (base, rem) = (segments / num_tiles, segments % num_tiles);
    let mut out = Vec::with_capacity(num_tiles);
    let mut cursor = 0;
    for t in 0..num_tiles {
        let count = base + usize::from(t < rem);
        let resume = seams[cursor] + 1;
        let start = if t == 0 {
            0
        } else {
            resume.saturating_sub(overlap)
        };
        cursor += count;
        out.push(Interval {
            start,
            end: seams[cursor] + 1,
            left_ramp: if t == 0 { 0 } else { resume - start },
            right_ramp: 0,
        });
    }
    Ok(out)
}

/// `temporal_tile_plan`: one refine round's canvas cut into keyframe-seam
/// windows. `seam_positions` are the round's keyframe pixel positions
/// (strictly increasing, ending at `num_frames − 1`); the overlap is one
/// segment plus the shared seam cell.
pub fn temporal_tile_plan(
    seam_positions: &[usize],
    num_frames: usize,
    num_tiles: usize,
    tcr: usize,
) -> Result<Vec<TemporalTile>> {
    let mut seams = vec![0usize];
    for &p in seam_positions {
        seams.push(pixel_to_latent_index(p, tcr)?);
    }
    if seams.len() < 2 {
        return Err(Error::Geometry(
            "temporal tile plan: no seam positions".into(),
        ));
    }
    let latent_length = (num_frames - 1) / tcr + 1;
    let overlap = seams[1] - seams[0] + 1;
    let mut tiles = Vec::new();
    for iv in split_canvas_at_seams(&seams, num_tiles, overlap, latent_length)? {
        let pixel_start = iv.start * tcr;
        let pixel_end = (iv.end - 1) * tcr;
        let anchors: Vec<usize> = seam_positions
            .iter()
            .copied()
            .filter(|&p| pixel_start <= p && p <= pixel_end)
            .collect();
        let mut marks = vec![pixel_start];
        marks.extend(
            seam_positions
                .iter()
                .copied()
                .filter(|&p| pixel_start < p && p <= pixel_end),
        );
        let slots = marks.windows(2).map(|w| (w[0] + w[1]) / 2).collect();
        tiles.push(TemporalTile {
            interval: iv,
            pixel_start,
            pixel_end,
            anchors,
            slots,
        });
    }
    Ok(tiles)
}

/// `split_by_count`: `num_tiles` even tiles over `[0, dim_size)`, adjacent
/// ones sharing exactly `overlap` cells; leading tiles take the remainder.
pub fn split_by_count(dim_size: usize, num_tiles: usize, overlap: usize) -> Result<Vec<Interval>> {
    if num_tiles == 1 {
        return Ok(vec![Interval {
            start: 0,
            end: dim_size,
            left_ramp: 0,
            right_ramp: 0,
        }]);
    }
    let total = dim_size + overlap * (num_tiles - 1);
    let (tile, rem) = (total / num_tiles, total % num_tiles);
    if tile <= overlap {
        return Err(Error::Geometry(format!(
            "Tile size {tile} is not larger than the overlap {overlap} for dim_size={dim_size}, num_tiles={num_tiles}"
        )));
    }
    let stride = tile - overlap;
    Ok((0..num_tiles)
        .map(|i| {
            let shift = i.min(rem);
            let grow = usize::from(i < rem);
            Interval {
                start: i * stride + shift,
                end: i * stride + tile + shift + grow,
                left_ramp: if i == 0 { 0 } else { overlap },
                right_ramp: if i == num_tiles - 1 { 0 } else { overlap },
            }
        })
        .collect())
}

/// `torch.linspace(start, end, steps)` in f32 as ATen's scalar CPU loop
/// computes it: the first half counted from `start`, the second from
/// `end`, each a fused multiply-add. Bit-exact with torch (AVX-512 build)
/// below 32 steps, where ATen does not take its vectorised loop (the masks
/// here use at most `EPILOGUE_SPATIAL_OVERLAP + 2` = 14); above that it
/// can differ in the last bit.
pub fn torch_linspace(start: f32, end: f32, steps: usize) -> Vec<f32> {
    if steps == 1 {
        return vec![start];
    }
    let step = (end - start) / (steps - 1) as f32;
    let half = steps / 2;
    (0..steps)
        .map(|i| {
            if i < half {
                step.mul_add(i as f32, start)
            } else {
                (-step).mul_add((steps - i - 1) as f32, end)
            }
        })
        .collect()
}

/// `trapezoidal_mask_1d`: ones, faded in over `left_ramp` and out over
/// `right_ramp` cells (interior of a linspace, so two tiles sharing `k`
/// cells sum to one).
pub fn trapezoidal_mask_1d(length: usize, left_ramp: usize, right_ramp: usize) -> Vec<f32> {
    let mut m = vec![1f32; length];
    if left_ramp > 0 {
        let r = torch_linspace(0.0, 1.0, left_ramp + 2);
        for i in 0..left_ramp.min(length) {
            m[i] *= r[i + 1];
        }
    }
    if right_ramp > 0 {
        let r = torch_linspace(1.0, 0.0, right_ramp + 2);
        let from = length.saturating_sub(right_ramp);
        let skip = right_ramp.saturating_sub(length);
        for (k, i) in (from..length).enumerate() {
            m[i] *= r[skip + k + 1];
        }
    }
    m
}

/// `rectangular_mask_1d`: the first `left_ramp` cells dropped, the rest 1.
pub fn rectangular_mask_1d(length: usize, left_ramp: usize) -> Vec<f32> {
    (0..length)
        .map(|i| if i < left_ramp { 0.0 } else { 1.0 })
        .collect()
}

/// `epilogue_tiles`: the spatial epilogue's tiling of a `(F, H, W)` latent
/// grid. Height and width split in two with [`EPILOGUE_SPATIAL_OVERLAP`]
/// trapezoidal cells; frames cut on the interior `frame_seams` (rectangular
/// masks, one segment plus the seam cell of run-up) when there are any,
/// else blended. Short axes fall back to one tile; overlaps that do not
/// fit are clamped (with a warning on stderr, as the reference logs).
pub fn epilogue_tiles(
    latent_shape: (usize, usize, usize),
    frame_tiles: usize,
    frame_seams: &[usize],
) -> Result<Vec<EpilogueTile>> {
    let (frame_size, _, _) = latent_shape;
    let frame_overlap = if frame_tiles > 1 && !frame_seams.is_empty() {
        frame_seams[0] + 1
    } else {
        0
    };
    let mut axes = Vec::new();
    for (dim, tiles, overlap, name) in [
        (latent_shape.0, frame_tiles, frame_overlap, "frames"),
        (latent_shape.1, 2, EPILOGUE_SPATIAL_OVERLAP, "height"),
        (latent_shape.2, 2, EPILOGUE_SPATIAL_OVERLAP, "width"),
    ] {
        let (mut t, mut o) = (tiles, overlap);
        if t > 1 && dim < t {
            eprintln!(
                "Spatial epilogue: latent {name} is {dim} cells, too short for {t} tiles; running this axis untiled."
            );
            t = 1;
            o = 0;
        } else if t > 1 && o > dim - t {
            eprintln!(
                "Spatial epilogue: latent {name} is {dim} cells, so an overlap of {o} leaves no room for {t} tiles; clamping the overlap to {}.",
                dim - t
            );
            o = dim - t;
        }
        axes.push((dim, t, o));
    }
    let (_, ft, fo) = axes[0];
    let mut interior: Vec<usize> = frame_seams
        .iter()
        .copied()
        .filter(|&c| 0 < c && c + 1 < frame_size)
        .collect();
    interior.sort_unstable();
    interior.dedup();
    let seam_cut = ft > 1 && !interior.is_empty();
    let frame_iv = if seam_cut {
        let mut s = vec![0];
        s.extend(&interior);
        s.push(frame_size - 1);
        split_canvas_at_seams(&s, ft, fo, frame_size)?
    } else {
        if !frame_seams.is_empty() && ft > 1 {
            eprintln!(
                "Spatial epilogue: seams {frame_seams:?} are not interior to {frame_size} latent frames; blending the temporal tiles instead of cutting them."
            );
        }
        split_by_count(frame_size, ft, fo)?
    };
    let h_iv = split_by_count(axes[1].0, axes[1].1, axes[1].2)?;
    let w_iv = split_by_count(axes[2].0, axes[2].1, axes[2].2)?;
    let mut out = Vec::new();
    for f in &frame_iv {
        for h in &h_iv {
            for w in &w_iv {
                out.push(EpilogueTile {
                    frames: f.start..f.end,
                    heights: h.start..h.end,
                    widths: w.start..w.end,
                    frame_mask: if seam_cut {
                        rectangular_mask_1d(f.len(), f.left_ramp)
                    } else {
                        trapezoidal_mask_1d(f.len(), f.left_ramp, f.right_ramp)
                    },
                    height_mask: trapezoidal_mask_1d(h.len(), h.left_ramp, h.right_ramp),
                    width_mask: trapezoidal_mask_1d(w.len(), w.left_ramp, w.right_ramp),
                });
            }
        }
    }
    Ok(out)
}

/// `video_tile_plan`: each tile's tokens — the base tokens of its window,
/// then every appended conditioning token whose RoPE interval overlaps the
/// window on all three axes — with blend weights (the tile window for base
/// tokens, `1 / n` for a conditioning token kept by `n` tiles) and
/// positions rebased on the tile's own first base token. `video_coords` is
/// `[3][N][2]` with the `lf·lh·lw` base tokens first.
pub fn video_tile_plan(
    tiles: &[EpilogueTile],
    video_coords: &[f32],
    lf: usize,
    lh: usize,
    lw: usize,
) -> Result<Vec<TokenPlan>> {
    let n = video_coords.len() / 6;
    let per_frame = lh * lw;
    let nb = lf * per_frame;
    if n < nb {
        return Err(Error::Geometry(format!(
            "video tile plan: {n} tokens, {nb} base tokens"
        )));
    }
    let c = |d: usize, r: usize, k: usize| video_coords[(d * n + r) * 2 + k];
    let mut bases = Vec::new();
    let mut starts_all = Vec::new();
    let mut kept = Vec::new();
    for t in tiles {
        if t.frames.end > lf || t.heights.end > lh || t.widths.end > lw {
            return Err(Error::Geometry(
                "video tile plan: a tile leaves the latent grid".into(),
            ));
        }
        let mut base = Vec::with_capacity(t.frames.len() * t.heights.len() * t.widths.len());
        for f in t.frames.clone() {
            for y in t.heights.clone() {
                for x in t.widths.clone() {
                    base.push(f * per_frame + y * lw + x);
                }
            }
        }
        let mut starts = [f32::INFINITY; 3];
        let mut ends = [f32::NEG_INFINITY; 3];
        for &r in &base {
            for d in 0..3 {
                starts[d] = starts[d].min(c(d, r, 0));
                ends[d] = ends[d].max(c(d, r, 1));
            }
        }
        let keep: Vec<bool> = (nb..n)
            .map(|r| (0..3).all(|d| c(d, r, 0) < ends[d] && c(d, r, 1) > starts[d]))
            .collect();
        bases.push(base);
        starts_all.push(starts);
        kept.push(keep);
    }
    let counts: Vec<usize> = (0..n - nb)
        .map(|j| kept.iter().filter(|k| k[j]).count())
        .collect();
    let unclaimed: Vec<usize> = counts
        .iter()
        .enumerate()
        .filter(|(_, c)| **c == 0)
        .map(|(j, _)| j)
        .collect();
    if !unclaimed.is_empty() {
        return Err(Error::Geometry(format!(
            "Conditioning tokens {unclaimed:?} fall outside every tile, so no tile would denoise them. Their RoPE position lies off the canvas the tiling covers."
        )));
    }
    let mut plan = Vec::new();
    for (((t, base), starts), keep_c) in tiles.iter().zip(bases).zip(starts_all).zip(kept) {
        let mut keep = base;
        let mut weights = t.blend_weight();
        for (j, &k) in keep_c.iter().enumerate() {
            if k {
                keep.push(nb + j);
                weights.push(1.0 / counts[j] as f32);
            }
        }
        let m = keep.len();
        let mut coords = vec![0f32; 6 * m];
        for d in 0..3 {
            for (i, &r) in keep.iter().enumerate() {
                coords[(d * m + i) * 2] = c(d, r, 0) - starts[d];
                coords[(d * m + i) * 2 + 1] = c(d, r, 1) - starts[d];
            }
        }
        plan.push(TokenPlan {
            keep,
            weights,
            coords,
        });
    }
    Ok(plan)
}

/// `trim_canvas`: the latent frames that cover `num_frames` pixel frames.
pub fn trim_latent_frames(num_frames: usize, tcr: usize) -> usize {
    (num_frames - 1) / tcr + 1
}

/// `_audio_window_for_tile`: the frozen stage-1 audio (packed `[frames, d]`)
/// cut to a temporal tile's wall-clock window and linearly resampled to
/// the tile's audio token count `round(tile_frames / conditioning_fps ·
/// latents_per_second)`. Returns `(window, tile_audio_frames)`.
#[allow(clippy::too_many_arguments)]
pub fn audio_window_for_tile(
    audio: &[f32],
    d: usize,
    pixel_start: usize,
    tile_frames: usize,
    playback_fps: f32,
    source_seconds: f64,
    conditioning_fps: f32,
    latents_per_second: f64,
) -> (Vec<f32>, usize) {
    let src = audio.len() / d;
    let n = crate::plan::round_half_even(
        tile_frames as f64 / conditioning_fps as f64 * latents_per_second,
    ) as usize;
    // Python floats (f64), then a float32 arange: `start + (span / n) · i`
    // is a float32 tensor op with the scalars rounded to f32.
    let start = pixel_start as f64 / playback_fps as f64 / source_seconds * src as f64;
    let span = tile_frames as f64 / playback_fps as f64 / source_seconds * src as f64;
    let (start32, step32) = (start as f32, (span / n as f64) as f32);
    let mut out = vec![0f32; n * d];
    for i in 0..n {
        let p = (start32 + step32 * i as f32).clamp(0.0, (src - 1) as f32);
        let lo = p.floor() as usize;
        let hi = (lo + 1).min(src - 1);
        let w = p - lo as f32;
        for k in 0..d {
            out[i * d + k] = audio[lo * d + k] * (1.0 - w) + audio[hi * d + k] * w;
        }
    }
    (out, n)
}

/// `LTXEulerAncestralRFScheduler.step`'s coefficients for `σ → σ'` with
/// `eta` (and `s_noise` 1): `x' = a·(r·x + (1 − r)·x0) + c·noise`; returns
/// `(r, a, c)`, or `None` when `σ'` is 0 (the step returns `x0`).
pub fn ancestral_coefficients(sigma: f32, sigma_next: f32, eta: f32) -> Option<(f32, f32, f32)> {
    if sigma_next.abs() < 1e-8 {
        return None;
    }
    let ratio = 1.0 + (sigma_next / sigma - 1.0) * eta;
    let sigma_down = sigma_next * ratio;
    let alpha_ip1 = 1.0 - sigma_next;
    let alpha_down = 1.0 - sigma_down;
    let r = sigma_down / sigma;
    let renoise = (sigma_next * sigma_next
        - sigma_down * sigma_down * alpha_ip1 * alpha_ip1 / (alpha_down * alpha_down + 1e-12))
        .max(0.0)
        .sqrt();
    Some((
        r,
        alpha_ip1 / (alpha_down + 1e-12),
        if eta > 0.0 { renoise } else { 0.0 },
    ))
}

/// Pillow's `Image.resize(…, LANCZOS)` of an 8-bit RGB image (`[h][w][3]`)
/// to `ow × oh`, as `Resample.c` computes it: per-axis coefficients in f64
/// (support 3 × max(scale, 1), normalised), quantised to 22-bit fixed
/// point, a horizontal pass to 8 bits then a vertical one. The DFR
/// epilogue's keyframe rebuild stretches decoded frames ×2 with it
/// (`rebuild_epilogue_keyframes`).
pub fn pil_lanczos_rgb8(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    const PREC: u32 = 22;
    fn lanczos(x: f64) -> f64 {
        let sinc = |x: f64| {
            if x == 0.0 {
                1.0
            } else {
                (x * std::f64::consts::PI).sin() / (x * std::f64::consts::PI)
            }
        };
        if (-3.0..3.0).contains(&x) {
            sinc(x) * sinc(x / 3.0)
        } else {
            0.0
        }
    }
    // `precompute_coeffs` + `normalize_coeffs_8bpc`: (xmin, taps) per output.
    let coeffs = |in_size: usize, out_size: usize| -> Vec<(usize, Vec<i64>)> {
        let scale = in_size as f64 / out_size as f64;
        let filterscale = scale.max(1.0);
        let support = 3.0 * filterscale;
        (0..out_size)
            .map(|xx| {
                let center = (xx as f64 + 0.5) * scale;
                let ss = 1.0 / filterscale;
                let xmin = ((center - support + 0.5) as i64).max(0) as usize;
                let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
                let mut k: Vec<f64> = (0..xmax)
                    .map(|x| lanczos((x as f64 + xmin as f64 - center + 0.5) * ss))
                    .collect();
                let ww: f64 = k.iter().sum();
                if ww != 0.0 {
                    for v in &mut k {
                        *v /= ww;
                    }
                }
                let q = k
                    .iter()
                    .map(|&v| {
                        let f = (1u64 << PREC) as f64;
                        if v < 0.0 {
                            (-0.5 + v * f) as i32 as i64
                        } else {
                            (0.5 + v * f) as i32 as i64
                        }
                    })
                    .collect();
                (xmin, q)
            })
            .collect()
    };
    let clip8 = |v: i64| ((v as i32) >> PREC).clamp(0, 255) as u8;
    let (hk, vk) = (coeffs(w, ow), coeffs(h, oh));
    let need_h = ow != w;
    let need_v = oh != h;
    // Rows the vertical pass reads.
    let (y0, y1) = (vk[0].0, vk[oh - 1].0 + vk[oh - 1].1.len());
    let (tmp, tw, ty0) = if need_h {
        let mut t = vec![0u8; (y1 - y0) * ow * 3];
        for y in y0..y1 {
            for (xx, (xmin, k)) in hk.iter().enumerate() {
                for c in 0..3 {
                    let mut ss: i64 = 1 << (PREC - 1);
                    for (x, kv) in k.iter().enumerate() {
                        ss += src[(y * w + xmin + x) * 3 + c] as i64 * kv;
                    }
                    t[((y - y0) * ow + xx) * 3 + c] = clip8(ss);
                }
            }
        }
        (t, ow, y0)
    } else {
        (src.to_vec(), w, 0)
    };
    if !need_v {
        return tmp;
    }
    let mut out = vec![0u8; oh * tw * 3];
    for (yy, (ymin, k)) in vk.iter().enumerate() {
        for x in 0..tw {
            for c in 0..3 {
                let mut ss: i64 = 1 << (PREC - 1);
                for (y, kv) in k.iter().enumerate() {
                    ss += tmp[((ymin + y - ty0) * tw + x) * 3 + c] as i64 * kv;
                }
                out[(yy * tw + x) * 3 + c] = clip8(ss);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canvas_basics() {
        let c = resolve_canvas(121, 8).unwrap();
        assert_eq!((c.frames, c.segment), (121, 24));
        assert_eq!(c.positions, vec![24, 48, 72, 96, 120]);
        let c = resolve_canvas(81, 8).unwrap();
        assert_eq!((c.frames, c.segment), (97, 32));
        assert!(resolve_canvas(5, 8).is_err());
        assert!(resolve_canvas(1, 8).is_err());
    }

    #[test]
    fn masks_sum_to_one() {
        let iv = split_by_count(30, 2, 12).unwrap();
        let (a, b) = (&iv[0], &iv[1]);
        let ma = trapezoidal_mask_1d(a.len(), a.left_ramp, a.right_ramp);
        let mb = trapezoidal_mask_1d(b.len(), b.left_ramp, b.right_ramp);
        let mut acc = vec![0f32; 30];
        for (i, v) in ma.iter().enumerate() {
            acc[a.start + i] += v;
        }
        for (i, v) in mb.iter().enumerate() {
            acc[b.start + i] += v;
        }
        assert!(acc.iter().all(|v| (v - 1.0).abs() < 1e-6), "{acc:?}");
    }
}
