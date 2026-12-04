//! LTX-2.5's DFR (Diffusion Fidelity Rendering) pipelines, diffusers 0.43.0
//! `LTX2DFRPipeline` and `LTX2DFRTemporalRefinePipeline`, on any
//! [`Backend`], plus the composed recipe of diffusers' LTX-2 docs.
//!
//! DFR trades time for detail. A pass ([`Pipeline::dfr_pass`]) denoises
//! the video *and* extra single-pixel-frame keyframe slots: each slot costs
//! a latent frame of tokens (RoPE extent one pixel timestep, marked with the
//! DiT's `keyframes_abs_pos_embedding`) to buy one genuinely generated
//! pixel frame on a 24 / 32-frame segment grid ([`ltx_core::dfr`]). The
//! recipe composes passes: stage 1 at half the canvas with the distilled
//! schedule, the ×2 spatial latent upsampler on the video and on the slots,
//! stage 2 at the full canvas from those latents with the stage-1 latent as
//! an IC-LoRA reference (`STAGE_2` sigmas), then temporal refine rounds
//! ([`Pipeline::dfr_temporal_round`]): the ×2 *temporal* latent upsampler,
//! the doubled canvas cut into windows on the keyframe seams, each window
//! denoised (`TEMPORAL_ROUND` sigmas, ancestral RF Euler with `eta` 0.5)
//! with the carried keyframes pinned at strength 0.95 and new slots invented
//! mid-segment, the windows stitched by dropping each later one's run-up,
//! and the keyframe bag merged. Audio is stage 1's: later passes run an
//! audio stream for the cross-modal attention but keep it frozen (σ 0) or
//! throw it away. An optional third spatial stage (the "epilogue") re-runs
//! a pass at twice the canvas, tiled in frames × height × width, with the
//! carried keyframes rebuilt through RGB ([`Pipeline::dfr_rebuild_epilogue_keyframes`]).
//!
//! Everything here is batch 1 and works on normalised latents on the host
//! ([`Latent`], `(x − mean)·s / std` as `_normalize_latents`); the
//! reference passes raw latents between pipelines and normalises them on
//! entry, the same values up to float rounding. Noise is [`Noise`]: seeded
//! ([`Rng`]: a seed reproduces a run here, not torch's) or replayed from a
//! reference run's draws in order (parity).
//!
//! Left to the caller (the CLI has them): the prompt enhancer, the duration
//! head (`num_frames` is required), the CRF re-compression of single-image
//! conditions. Not ported: batches,
//! `timestep_conditioning` VAEs (LTX-2.5's has none). The IC-LoRA of stage
//! 2 and the epilogue is the caller's: a [`Detailer`] (or the DiT that
//! carries it to [`Pipeline::dfr_pass_with`]).

#![allow(clippy::needless_range_loop, clippy::type_complexity)]

use crate::connectors::TextContext;
use crate::dit::{DitInputs, LtxDit, Positions};
use crate::latent_upsampler::LatentUpsampler;
use crate::pipeline::{
    FrameCondition, Pipeline, concat_coords, condition_pixels, keyframe_coords, to_frames,
};
use crate::vae::Vol;
use ltx_core::{
    Backend, Error, Result,
    chain::Frames,
    dfr::{self, EpilogueTile, TokenPlan},
    plan::{PlacedCondition, round_half_even},
    rng::Rng,
    schedule::TIMESTEP_SCALE,
    stitch::Audio,
};
use std::collections::{BTreeMap, VecDeque};

/// A latent resampler on denormalised latents `[c, F, H, W]`: the ×2
/// spatial [`LatentUpsampler`] (`[c, F, 2H, 2W]`), or the ×2 temporal one
/// a temporal round needs (`[c, 2F − 1, H, W]`, `LTX2LatentUpsamplerModel`
/// with `temporal_upsample`, which drops the first of its `2F` frames).
pub trait LatentResample<B: Backend> {
    fn resample(&self, be: &B, x: &Vol<B>) -> Result<Vol<B>>;
}

impl<B: Backend> LatentResample<B> for LatentUpsampler<B> {
    fn resample(&self, be: &B, x: &Vol<B>) -> Result<Vol<B>> {
        self.forward(be, x)
    }
}

/// The detailing pass's model (diffusers' recipe loads the ×2 spatial
/// detailing IC-LoRA at 0.5 after stage 1 and runs stage 2 and the epilogue
/// with it, stage 1 and the temporal rounds without): the DiT that carries
/// it and, when the adapter also touches the connectors, the prompt encoded
/// through them.
pub struct Detailer<'a, B: Backend> {
    pub dit: &'a LtxDit<B>,
    pub ctx: Option<&'a TextContext<B>>,
}

/// A closure as a [`LatentResample`] (stubs, adapters).
pub struct FnResample<F>(pub F);

impl<B: Backend, F: Fn(&B, &Vol<B>) -> Result<Vol<B>>> LatentResample<B> for FnResample<F> {
    fn resample(&self, be: &B, x: &Vol<B>) -> Result<Vol<B>> {
        (self.0)(be, x)
    }
}

/// A latent volume `[c, f, h, w]` on the host (normalised unless said
/// otherwise).
#[derive(Debug, Clone, PartialEq)]
pub struct Latent {
    pub c: usize,
    pub f: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

impl Latent {
    pub fn new(c: usize, f: usize, h: usize, w: usize, data: Vec<f32>) -> Result<Self> {
        if data.len() != c * f * h * w {
            return Err(Error::Geometry(format!(
                "latent [{c}, {f}, {h}, {w}] with {} values",
                data.len()
            )));
        }
        Ok(Self { c, f, h, w, data })
    }

    /// Frames `r` (`latents[:, :, r]`).
    pub fn frames(&self, r: std::ops::Range<usize>) -> Latent {
        let hw = self.h * self.w;
        let mut data = Vec::with_capacity(self.c * r.len() * hw);
        for ch in 0..self.c {
            data.extend_from_slice(
                &self.data[(ch * self.f + r.start) * hw..(ch * self.f + r.end) * hw],
            );
        }
        Latent {
            c: self.c,
            f: r.len(),
            h: self.h,
            w: self.w,
            data,
        }
    }

    /// `torch.cat(parts, dim=2)`.
    pub fn cat_frames(parts: &[Latent]) -> Result<Latent> {
        let first = parts
            .first()
            .ok_or_else(|| Error::Geometry("cat of no latents".into()))?;
        let (c, h, w) = (first.c, first.h, first.w);
        if parts.iter().any(|p| (p.c, p.h, p.w) != (c, h, w)) {
            return Err(Error::Geometry("cat of latents of different shapes".into()));
        }
        let f: usize = parts.iter().map(|p| p.f).sum();
        let hw = h * w;
        let mut data = Vec::with_capacity(c * f * hw);
        for ch in 0..c {
            for p in parts {
                data.extend_from_slice(&p.data[ch * p.f * hw..(ch + 1) * p.f * hw]);
            }
        }
        Ok(Latent { c, f, h, w, data })
    }

    /// `_pack_latents` with patch 1: `[f·h·w, c]` tokens.
    pub fn pack(&self) -> Vec<f32> {
        let n = self.f * self.h * self.w;
        let mut out = vec![0f32; n * self.c];
        for ch in 0..self.c {
            for (r, v) in self.data[ch * n..(ch + 1) * n].iter().enumerate() {
                out[r * self.c + ch] = *v;
            }
        }
        out
    }

    /// `_unpack_latents` with patch 1 of `[f·h·w, c]` tokens.
    pub fn unpack(rows: &[f32], c: usize, f: usize, h: usize, w: usize) -> Latent {
        let n = f * h * w;
        let mut data = vec![0f32; c * n];
        for r in 0..n {
            for ch in 0..c {
                data[ch * n + r] = rows[r * c + ch];
            }
        }
        Latent { c, f, h, w, data }
    }
}

/// Where the Gaussian draws come from. The reference draws, in order: each
/// pass's packed video noise (`prepare_latents`, keyframe / slot /
/// reference tokens included) then its audio noise (fresh, or for the
/// re-noising of supplied audio, even at scale 0); a temporal round draws
/// each tile's video noise and then that tile's ancestral step noise
/// (every step whose next σ is not 0) from a generator seeded `seed + 1000·
/// round + tile`.
pub enum Noise {
    Seeded {
        seed: u64,
        main: Rng,
        ancestral: Rng,
    },
    /// The reference run's draws, consumed in order.
    Replay(VecDeque<Vec<f32>>),
}

impl Noise {
    pub fn seeded(seed: u64) -> Self {
        Noise::Seeded {
            seed,
            main: Rng::new(seed),
            ancestral: Rng::new(seed),
        }
    }

    pub fn replay(draws: Vec<Vec<f32>>) -> Self {
        Noise::Replay(draws.into())
    }

    fn take(q: &mut VecDeque<Vec<f32>>, n: usize) -> Result<Vec<f32>> {
        let v = q
            .pop_front()
            .ok_or_else(|| Error::Config("replayed noise exhausted".into()))?;
        if v.len() != n {
            return Err(Error::Config(format!(
                "replayed draw has {} values, the pipeline wants {n}",
                v.len()
            )));
        }
        Ok(v)
    }

    fn normal(&mut self, n: usize) -> Result<Vec<f32>> {
        match self {
            Noise::Seeded { main, .. } => Ok(main.normal(n)),
            Noise::Replay(q) => Self::take(q, n),
        }
    }

    /// Start a tile's ancestral stream (`torch.Generator().manual_seed(seed
    /// + 1000·round + tile)`).
    fn begin_ancestral(&mut self, offset: u64) {
        if let Noise::Seeded {
            seed, ancestral, ..
        } = self
        {
            *ancestral = Rng::new(seed.wrapping_add(offset));
        }
    }

    fn ancestral(&mut self, n: usize) -> Result<Vec<f32>> {
        match self {
            Noise::Seeded { ancestral, .. } => Ok(ancestral.normal(n)),
            Noise::Replay(q) => Self::take(q, n),
        }
    }

    /// Draws left in a replay (0 when seeded).
    pub fn remaining(&self) -> usize {
        match self {
            Noise::Seeded { .. } => 0,
            Noise::Replay(q) => q.len(),
        }
    }
}

/// A VAE-encoded frame condition placed by *pixel* frame
/// (`encode_conditions`): pixel 0 overwrites the first latent frames,
/// anything else is appended as keyframe tokens.
#[derive(Debug, Clone)]
pub struct EncodedCondition {
    pub pixel_index: usize,
    /// Normalised (scaling 1, as `encode_conditions`).
    pub latent: Latent,
    pub strength: f32,
    pub pixel_frames: usize,
}

/// One appended conditioning block: tokens, coordinates, strength.
struct Appended {
    tokens: Vec<f32>,
    coords: Vec<f32>,
    strength: f32,
    keyframe: bool,
}

/// `prepare_latents`' result: the packed sequence `[base | keyframes |
/// slots | reference]`.
struct Prepared {
    x: Vec<f32>,
    mask: Vec<f32>,
    clean: Vec<f32>,
    coords: Vec<f32>,
    keyframes: Vec<bool>,
    slots: Option<std::ops::Range<usize>>,
    tokens: usize,
}

/// `prepare_latents`' inputs (all latents normalised).
struct PrepareArgs<'a> {
    conditions: &'a [EncodedCondition],
    keyframes: &'a [(usize, Latent, f32)],
    slot_positions: &'a [usize],
    slot_initial: Option<&'a Latent>,
    reference: Option<(&'a Latent, usize)>,
    width: usize,
    height: usize,
    num_frames: usize,
    fps: f32,
    noise_scale: f32,
    latents: Option<&'a Latent>,
}

/// The scheduler of a pass: the distilled passes' flow-match Euler, or the
/// temporal rounds' `LTXEulerAncestralRFScheduler(eta)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sampler {
    Euler,
    Ancestral { eta: f32 },
}

/// One `LTX2DFRPipeline.__call__` (batch 1, latents normalised).
#[derive(Clone)]
pub struct DfrPass<'a> {
    /// This pass's canvas, not the composed output's.
    pub width: usize,
    pub height: usize,
    /// Pixel frames requested (`8k + 1`); the canvas pads it to whole
    /// segments ([`dfr::resolve_canvas`]).
    pub num_frames: usize,
    /// Playback fps; RoPE time snaps to 60 above 30.
    pub frame_rate: f32,
    /// Frame conditions, `index` a latent index on `num_frames`.
    pub conditions: &'a [FrameCondition],
    /// Base-grid content to re-denoise (`[c, canvas latent frames, h, w]`).
    pub latents: Option<&'a Latent>,
    /// Packed normalised audio `[frames, audio_in_channels]` to carry (a
    /// previous pass's [`DfrOutput::audio`]); `None` draws fresh noise.
    pub audio: Option<&'a [f32]>,
    /// Slot initials `[c, slots, h, w]` (`keyframes_latents`).
    pub keyframes: Option<&'a Latent>,
    /// Slot positions; default the canvas grid.
    pub keyframe_positions: Option<&'a [usize]>,
    /// IC-LoRA reference latent and its downscale factor (default 2).
    pub reference: Option<(&'a Latent, usize)>,
    /// Pinned guidance keyframes `[c, K, h, w]`, their pixel positions and
    /// strength (the epilogue: [`dfr::EPILOGUE_KEYFRAME_STRENGTH`]).
    pub guidance_keyframes: Option<(&'a Latent, &'a [usize], f32)>,
    pub generate_slots: bool,
    /// Without the terminal 0 (default [`ltx_core::schedule::DISTILLED`]).
    pub sigmas: &'a [f32],
    /// Default `sigmas[0]`.
    pub noise_scale: Option<f32>,
    /// Hold audio at σ 0 (no audio step), still cross-attended.
    pub freeze_audio: bool,
    /// Epilogue tiling ([`dfr::epilogue_tiles`]).
    pub video_tiles: Option<&'a [EpilogueTile]>,
}

impl<'a> DfrPass<'a> {
    /// The pipeline's defaults for a canvas: no inputs, slots on, the
    /// distilled schedule, audio live.
    pub fn new(width: usize, height: usize, num_frames: usize, frame_rate: f32) -> Self {
        Self {
            width,
            height,
            num_frames,
            frame_rate,
            conditions: &[],
            latents: None,
            audio: None,
            keyframes: None,
            keyframe_positions: None,
            reference: None,
            guidance_keyframes: None,
            generate_slots: true,
            sigmas: &ltx_core::schedule::DISTILLED,
            noise_scale: None,
            freeze_audio: false,
            video_tiles: None,
        }
    }
}

/// One temporal refine round (`LTX2DFRTemporalRefinePipeline.__call__`).
#[derive(Clone)]
pub struct TemporalRound<'a> {
    /// The input canvas (a previous pass's output, untrimmed).
    pub latents: &'a Latent,
    /// Carry keyframes `[c, K, h, w]` and their pixel positions on the input.
    pub keyframes: &'a Latent,
    pub keyframe_positions: &'a [usize],
    /// Stage 1's packed normalised audio (frozen; each tile gets its window).
    pub audio: &'a [f32],
    pub conditions: &'a [FrameCondition],
    pub width: usize,
    pub height: usize,
    /// Pixel frames of the input canvas.
    pub num_frames: usize,
    /// Playback fps of the input; the round doubles it.
    pub frame_rate: f32,
    /// Stage 1's duration (default `num_frames / frame_rate`).
    pub source_seconds: Option<f64>,
    /// The original request the conditions are indexed on (default
    /// `num_frames`).
    pub condition_num_frames: Option<usize>,
    /// 1-based: `2^round` tiles, conditions at `2^round ×` their pixel.
    pub round_index: usize,
    /// Default [`ltx_core::schedule::TEMPORAL_ROUND`].
    pub sigmas: &'a [f32],
    pub noise_scale: Option<f32>,
    /// Default [`dfr::TEMPORAL_ANCESTRAL_ETA`]; must be > 0.
    pub eta: f32,
}

/// A pass's or a round's result, latents normalised.
#[derive(Debug, Clone)]
pub struct DfrOutput {
    /// The padded canvas `[c, latent frames, h, w]`.
    pub video: Latent,
    /// Generated slots (a pass), the merged carry bag (a round), or the
    /// guidance the epilogue was given.
    pub keyframes: Option<Latent>,
    pub keyframe_positions: Option<Vec<usize>>,
    /// Packed normalised audio `[audio_frames, audio_in_channels]`.
    pub audio: Vec<f32>,
    pub audio_frames: usize,
    /// Pixel frames of the padded canvas, of the request, and the playback fps.
    pub canvas_frames: usize,
    pub requested_frames: usize,
    pub frame_rate: f32,
}

/// The composed recipe's knobs ([`Pipeline::dfr_generate`]).
pub struct DfrRecipe<'a> {
    /// The final width / height of the spatial stages (stage 1 runs at half:
    /// both multiples of 64).
    pub width: usize,
    pub height: usize,
    pub num_frames: usize,
    pub frame_rate: f32,
    pub conditions: &'a [FrameCondition],
    /// Temporal refine rounds (each doubles frames and fps).
    pub temporal_rounds: usize,
    /// A third, tiled spatial stage at twice the size (multiples of 128).
    pub epilogue: bool,
    pub stage1_sigmas: &'a [f32],
    pub stage2_sigmas: &'a [f32],
    pub temporal_sigmas: &'a [f32],
    pub eta: f32,
}

/// The decoded result of a recipe.
pub struct DfrVideo {
    pub frames: Frames,
    pub audio: Option<Audio>,
    pub sample_rate: usize,
    /// Playback fps of `frames`.
    pub fps: f32,
}

fn geometry_check(width: usize, height: usize, ratio: usize) -> Result<()> {
    if width == 0 || height == 0 || !width.is_multiple_of(ratio) || !height.is_multiple_of(ratio) {
        return Err(Error::Geometry(format!(
            "{width}x{height}: must be multiples of {ratio}"
        )));
    }
    Ok(())
}

impl<B: Backend> Pipeline<B> {
    fn tcr(&self) -> usize {
        self.vae.cfg.temporal_ratio()
    }
    fn scr(&self) -> usize {
        self.vae.cfg.spatial_ratio()
    }

    /// `_normalize_latents(z, mean, std, s)`: `(z − mean)·s / std` per
    /// channel, in place.
    pub fn dfr_normalize(&self, z: &mut Latent, scaling: f32) {
        let inner = z.f * z.h * z.w;
        for ch in 0..z.c {
            let (m, d) = (self.vae.latents_mean[ch], self.vae.latents_std[ch]);
            for v in &mut z.data[ch * inner..(ch + 1) * inner] {
                *v = (*v - m) * scaling / d;
            }
        }
    }

    /// `_denormalize_latents`: `z·std / s + mean`, in place.
    pub fn dfr_denormalize(&self, z: &mut Latent) {
        let s = self.vae.cfg.scaling_factor;
        let inner = z.f * z.h * z.w;
        for ch in 0..z.c {
            let (m, d) = (self.vae.latents_mean[ch], self.vae.latents_std[ch]);
            for v in &mut z.data[ch * inner..(ch + 1) * inner] {
                *v = *v * d / s + m;
            }
        }
    }

    /// Normalised latents through a [`LatentResample`] (`upsample_latents`:
    /// denormalise, resample, normalise).
    pub fn dfr_resample(&self, be: &B, up: &dyn LatentResample<B>, x: &Latent) -> Result<Latent> {
        let mut raw = x.clone();
        self.dfr_denormalize(&mut raw);
        let v = Vol {
            buf: be.upload(&raw.data),
            c: raw.c,
            t: raw.f,
            h: raw.h,
            w: raw.w,
        };
        let y = up.resample(be, &v)?;
        let n = y.c * y.t * y.h * y.w;
        let mut out = Latent::new(y.c, y.t, y.h, y.w, be.download(&y.buf)[..n].to_vec())?;
        self.dfr_normalize(&mut out, self.vae.cfg.scaling_factor);
        Ok(out)
    }

    /// `encode_conditions`: preprocess (cover-resize, centre crop, trim to
    /// `num_frames`), VAE-encode and normalise each condition, positioned by
    /// pixel frame (`0` for latent index 0, else `(index − 1)·8 + 1`).
    pub fn dfr_encode_conditions(
        &self,
        be: &B,
        conditions: &[FrameCondition],
        width: usize,
        height: usize,
        num_frames: usize,
    ) -> Result<Vec<EncodedCondition>> {
        let tcr = self.tcr();
        let lf = (num_frames - 1) / tcr + 1;
        let mut out = Vec::new();
        for (i, c) in conditions.iter().enumerate() {
            let idx = if c.index < 0 {
                c.index.rem_euclid(lf as isize) as usize
            } else {
                c.index as usize
            };
            if idx >= lf {
                eprintln!(
                    "The starting latent index {idx} of condition {i} is too big for the specified number of latent frames {lf}. This condition will be skipped."
                );
                continue;
            }
            let start = if idx == 0 { 0 } else { (idx - 1) * tcr + 1 };
            let n = c.frames.t.min(num_frames - start);
            if n == 0 {
                return Err(Error::Geometry(format!("condition {i} has no frames")));
            }
            let keep = (n - 1) / tcr * tcr + 1;
            let px = condition_pixels(&c.frames, width, height, keep);
            let x = Vol {
                buf: be.upload(&px),
                c: 3,
                t: keep,
                h: height,
                w: width,
            };
            let z = self.vae.encode(be, &x)?;
            let len = z.c * z.t * z.h * z.w;
            let mut latent = Latent::new(z.c, z.t, z.h, z.w, be.download(&z.buf)[..len].to_vec())?;
            self.dfr_normalize(&mut latent, 1.0);
            out.push(EncodedCondition {
                pixel_index: if idx == 0 { 0 } else { (idx - 1) * tcr + 1 },
                latent,
                strength: c.strength,
                pixel_frames: keep,
            });
        }
        Ok(out)
    }

    fn keyframe_coords_for(
        &self,
        lf: usize,
        lh: usize,
        lw: usize,
        pixel: usize,
        pixel_frames: usize,
        fps: f32,
    ) -> Vec<f32> {
        keyframe_coords(
            &PlacedCondition {
                pixel_frames,
                latent_frames: lf,
                latent_index: 1,
                strength: 0.0,
                token_offset: 0,
                tokens: lf * lh * lw,
                pixel_frame_idx: pixel,
            },
            lh,
            lw,
            self.dit.cfg.vae_scale_factors,
            fps,
        )
    }

    /// `prepare_latents` of the DFR pipelines.
    fn dfr_prepare(
        &self,
        dit: &LtxDit<B>,
        a: &PrepareArgs<'_>,
        noise: &mut Noise,
    ) -> Result<Prepared> {
        let lc = dit.cfg.in_channels;
        let (scr, tcr) = (self.scr(), self.tcr());
        let (lh, lw) = (a.height / scr, a.width / scr);
        let lf = (a.num_frames - 1) / tcr + 1;
        let per_frame = lh * lw;
        let nb = lf * per_frame;
        let check = |l: &Latent, what: &str, f: Option<usize>| -> Result<()> {
            if l.c != lc || l.h != lh || l.w != lw || f.is_some_and(|f| f != l.f) {
                return Err(Error::Geometry(format!(
                    "{what}: [{}, {}, {}, {}] does not fit a [{lc}, {}, {lh}, {lw}] canvas",
                    l.c,
                    l.f,
                    l.h,
                    l.w,
                    f.unwrap_or(l.f)
                )));
            }
            Ok(())
        };
        let mut x = match a.latents {
            Some(l) => {
                check(l, "latents", Some(lf))?;
                l.pack()
            }
            None => vec![0f32; nb * lc],
        };
        let mut mask = vec![0f32; nb];
        let mut clean = vec![0f32; nb * lc];
        let mut appended: Vec<Appended> = Vec::new();
        for c in a.conditions {
            check(&c.latent, "condition", None)?;
            let tokens = c.latent.pack();
            if c.pixel_index == 0 {
                let n = tokens.len() / lc;
                if n > nb {
                    return Err(Error::Geometry(
                        "a first-frame condition longer than the canvas".into(),
                    ));
                }
                mask[..n].fill(c.strength);
                clean[..n * lc].copy_from_slice(&tokens);
                continue;
            }
            appended.push(Appended {
                coords: self.keyframe_coords_for(
                    c.latent.f,
                    lh,
                    lw,
                    c.pixel_index,
                    c.pixel_frames,
                    a.fps,
                ),
                tokens,
                strength: c.strength,
                keyframe: false,
            });
        }
        for (pixel, l, strength) in a.keyframes {
            check(l, "keyframe", None)?;
            appended.push(Appended {
                coords: self.keyframe_coords_for(l.f, lh, lw, *pixel, 1, a.fps),
                tokens: l.pack(),
                strength: *strength,
                keyframe: false,
            });
        }
        let mut keyframes = vec![false; nb];
        keyframes[..per_frame].fill(true);
        let mut coords = dit.cfg.video_coords(lf, lh, lw, a.fps);
        for ap in &appended {
            let n = ap.tokens.len() / lc;
            x.extend(std::iter::repeat_n(0f32, n * lc));
            clean.extend_from_slice(&ap.tokens);
            mask.extend(std::iter::repeat_n(ap.strength, n));
            keyframes.extend(std::iter::repeat_n(ap.keyframe, n));
            coords = concat_coords(&coords, &ap.coords);
        }
        let mut slots = None;
        if !a.slot_positions.is_empty() {
            let tokens = match a.slot_initial {
                None => vec![0f32; per_frame * a.slot_positions.len() * lc],
                Some(l) => {
                    check(l, "slot initials", None)?;
                    l.pack()
                }
            };
            let n = tokens.len() / lc;
            let start = x.len() / lc;
            slots = Some(start..start + n);
            x.extend_from_slice(&tokens);
            clean.extend(std::iter::repeat_n(0f32, n * lc));
            mask.extend(std::iter::repeat_n(0f32, n));
            keyframes.extend(std::iter::repeat_n(true, n));
            for &p in a.slot_positions {
                coords = concat_coords(&coords, &self.keyframe_coords_for(1, lh, lw, p, 1, a.fps));
            }
        }
        if let Some((r, factor)) = a.reference {
            if r.c != lc {
                return Err(Error::Geometry("reference latent channels".into()));
            }
            let tokens = r.pack();
            let n = tokens.len() / lc;
            x.extend(std::iter::repeat_n(0f32, n * lc));
            clean.extend_from_slice(&tokens);
            mask.extend(std::iter::repeat_n(1f32, n));
            keyframes.extend(std::iter::repeat_n(false, n));
            let mut rc = dit.cfg.video_coords(r.f, r.h, r.w, a.fps);
            // Spatial axes into the target's coordinate space.
            for v in &mut rc[2 * n..] {
                *v *= factor as f32;
            }
            coords = concat_coords(&coords, &rc);
        }
        let tokens = mask.len();
        let z = noise.normal(tokens * lc)?;
        let ns = a.noise_scale;
        for (i, xi) in x.iter_mut().enumerate() {
            let v = z[i] * ns + *xi * (1.0 - ns);
            let m = mask[i / lc];
            *xi = clean[i] * m + v * (1.0 - m);
        }
        Ok(Prepared {
            x,
            mask,
            clean,
            coords,
            keyframes,
            slots,
            tokens,
        })
    }

    /// `denoise`: one pass over `sigmas` (no terminal 0) on the prepared
    /// sequence, optionally tiled; returns the packed video and audio.
    #[allow(clippy::too_many_arguments)]
    fn dfr_denoise(
        &self,
        be: &B,
        dit: &LtxDit<B>,
        ctx: &TextContext<B>,
        p: &Prepared,
        sigmas: &[f32],
        mut xa: Vec<f32>,
        freeze_audio: bool,
        tiles: Option<&[TokenPlan]>,
        sampler: Sampler,
        noise: &mut Noise,
        on_step: &mut dyn FnMut(),
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = &dit.cfg;
        let lc = cfg.in_channels;
        let la = cfg.audio_in_channels;
        let na = xa.len() / la;
        let n = p.tokens;
        // The scheduler's ladder: the given sigmas and a terminal 0, in f32;
        // timesteps σ·1000.
        let mut s = sigmas.to_vec();
        s.push(0.0);
        if !freeze_audio && matches!(sampler, Sampler::Ancestral { .. }) {
            return Err(Error::Config(
                "an ancestral pass with live audio is not ported (temporal rounds freeze it)"
                    .into(),
            ));
        }
        let audio_coords = cfg.audio_coords(na);
        // Per-tile positions and row gathers, once.
        struct TileRun<B: Backend> {
            pos: Positions<B>,
            plan: TokenPlan,
        }
        let runs: Option<Vec<TileRun<B>>> = tiles.map(|t| {
            t.iter()
                .map(|pl| TileRun {
                    pos: dit.positions(be, &pl.coords, &audio_coords),
                    plan: pl.clone(),
                })
                .collect()
        });
        let pos_full = match runs {
            None => Some(dit.positions(be, &p.coords, &audio_coords)),
            Some(_) => None,
        };
        let mut x = p.x.clone();
        for i in 0..sigmas.len() {
            let (sigma, sigma_next) = (s[i], s[i + 1]);
            let t = sigma * TIMESTEP_SCALE;
            let tv: Vec<f32> = p.mask.iter().map(|m| t * (1.0 - m)).collect();
            let ta = if freeze_audio { 0.0 } else { t };
            let a_buf = be.upload(&xa);
            let forward = |v: &[f32], tv: &[f32], kf: &[bool], pos: &Positions<B>| {
                let v_buf = be.upload(v);
                let (vv, va) = dit.forward(
                    be,
                    &DitInputs {
                        video: &v_buf,
                        audio: &a_buf,
                        ctx_video: &ctx.video,
                        ctx_audio: &ctx.audio,
                        text_rows: ctx.seq_len,
                        audio_text_rows: ctx.seq_len,
                        video_timestep: tv,
                        audio_timestep: &[ta],
                        sigma: t,
                        audio_sigma: ta,
                        use_cross_timestep: true,
                        isolate_modalities: false,
                        keyframes: if cfg.use_keyframes_abs_pos_embedding {
                            Some(kf)
                        } else {
                            None
                        },
                        stg_blocks: &[],
                        pos,
                    },
                );
                let rows = tv.len();
                (
                    be.download(&vv)[..rows * lc].to_vec(),
                    be.download(&va)[..na * la].to_vec(),
                )
            };
            let (vv, va) = match &runs {
                None => forward(
                    &x,
                    &tv,
                    &p.keyframes,
                    pos_full.as_ref().expect("full positions"),
                ),
                Some(runs) => {
                    // Blending velocities = blending x0 (affine in v, the
                    // same x and per-token σ, weights summing to one).
                    let mut acc = vec![0f32; n * lc];
                    let mut acc_a = vec![0f32; na * la];
                    for r in runs {
                        let keep = &r.plan.keep;
                        let mut xs = Vec::with_capacity(keep.len() * lc);
                        for &k in keep {
                            xs.extend_from_slice(&x[k * lc..(k + 1) * lc]);
                        }
                        let ts: Vec<f32> = keep.iter().map(|&k| tv[k]).collect();
                        let kf: Vec<bool> = keep.iter().map(|&k| p.keyframes[k]).collect();
                        let (tvv, tva) = forward(&xs, &ts, &kf, &r.pos);
                        for (j, &k) in keep.iter().enumerate() {
                            let wgt = r.plan.weights[j];
                            for c in 0..lc {
                                acc[k * lc + c] += tvv[j * lc + c] * wgt;
                            }
                        }
                        let nt = runs.len() as f32;
                        for (o, v) in acc_a.iter_mut().zip(&tva) {
                            *o += v / nt;
                        }
                    }
                    (acc, acc_a)
                }
            };
            // x0 with each token's own σ, blended to the clean latents.
            let mut den = vec![0f32; n * lc];
            for r in 0..n {
                let m = p.mask[r];
                let pts = tv[r] / TIMESTEP_SCALE;
                for j in r * lc..(r + 1) * lc {
                    let d = x[j] - vv[j] * pts;
                    den[j] = d * (1.0 - m) + p.clean[j] * m;
                }
            }
            match sampler {
                Sampler::Euler => {
                    for (xj, dj) in x.iter_mut().zip(&den) {
                        let v = (*xj - dj) / sigma;
                        *xj += (sigma_next - sigma) * v;
                    }
                }
                Sampler::Ancestral { eta } => {
                    // The scheduler re-derives x0 from the velocity.
                    let x0: Vec<f32> = x
                        .iter()
                        .zip(&den)
                        .map(|(xj, dj)| xj - sigma * ((xj - dj) / sigma))
                        .collect();
                    match dfr::ancestral_coefficients(sigma, sigma_next, eta) {
                        None => x = x0,
                        Some((ratio, a, c)) => {
                            let z = if c > 0.0 || eta > 0.0 {
                                Some(noise.ancestral(n * lc)?)
                            } else {
                                None
                            };
                            for (j, xj) in x.iter_mut().enumerate() {
                                let y = ratio * *xj + (1.0 - ratio) * x0[j];
                                *xj = match &z {
                                    Some(z) => a * y + z[j] * c,
                                    None => a * y,
                                };
                            }
                        }
                    }
                    // Ancestral noise touches every token: re-apply the blend.
                    for r in 0..n {
                        let m = p.mask[r];
                        for j in r * lc..(r + 1) * lc {
                            x[j] = x[j] * (1.0 - m) + p.clean[j] * m;
                        }
                    }
                }
            }
            if !freeze_audio {
                for (xj, vj) in xa.iter_mut().zip(&va) {
                    let d = *xj - vj * sigma;
                    let v = (*xj - d) / sigma;
                    *xj += (sigma_next - sigma) * v;
                }
            }
            on_step();
        }
        Ok((x, xa))
    }

    /// `LTX2DFRPipeline.__call__` with `output_type="latent"` on this
    /// pipeline's DiT.
    pub fn dfr_pass(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        pass: &DfrPass<'_>,
        noise: &mut Noise,
        on_step: &mut dyn FnMut(),
    ) -> Result<DfrOutput> {
        self.dfr_pass_with(be, &self.dit, ctx, pass, noise, on_step)
    }

    /// [`Self::dfr_pass`] on another DiT (stage 2's IC-LoRA detailer).
    pub fn dfr_pass_with(
        &self,
        be: &B,
        dit: &LtxDit<B>,
        ctx: &TextContext<B>,
        pass: &DfrPass<'_>,
        noise: &mut Noise,
        on_step: &mut dyn FnMut(),
    ) -> Result<DfrOutput> {
        let cfg = &dit.cfg;
        geometry_check(pass.width, pass.height, self.scr())?;
        if cfg.patch_size != 1 || cfg.patch_size_t != 1 {
            return Err(Error::Config(
                "DFR is ported for patch size 1 (LTX-2.5)".into(),
            ));
        }
        if pass.generate_slots && !cfg.use_keyframes_abs_pos_embedding {
            return Err(Error::Config(
                "DFR generates keyframe slots, which requires a transformer whose config sets `use_keyframes_abs_pos_embedding` (LTX-2.5 and later)".into(),
            ));
        }
        if !pass.generate_slots && pass.keyframes.is_some() {
            return Err(Error::Config(
                "`keyframes` seeds generated slots; set `generate_slots` or omit it".into(),
            ));
        }
        if pass.sigmas.is_empty() {
            return Err(Error::Config("empty sigma schedule".into()));
        }
        let tcr = self.tcr();
        let canvas = dfr::resolve_canvas(pass.num_frames, tcr)?;
        let slot_positions: Vec<usize> = match pass.generate_slots {
            true => pass
                .keyframe_positions
                .map(|p| p.to_vec())
                .unwrap_or(canvas.positions.clone()),
            false => Vec::new(),
        };
        if let Some(k) = pass.keyframes
            && k.f != slot_positions.len()
        {
            return Err(Error::Geometry(format!(
                "{} slot initials for {} slots",
                k.f,
                slot_positions.len()
            )));
        }
        let pinned: Vec<(usize, Latent, f32)> = match pass.guidance_keyframes {
            None => Vec::new(),
            Some((l, pos, strength)) => {
                if l.f != pos.len() {
                    return Err(Error::Geometry(format!(
                        "{} guidance keyframes at {} positions",
                        l.f,
                        pos.len()
                    )));
                }
                pos.iter()
                    .enumerate()
                    .map(|(i, &p)| (p, l.frames(i..i + 1), strength))
                    .collect()
            }
        };
        let la = cfg.audio_in_channels;
        let alps = cfg.audio_sampling_rate as f64
            / cfg.audio_hop_length as f64
            / cfg.audio_scale_factor as f64;
        let audio_frames =
            round_half_even(canvas.frames as f64 / pass.frame_rate as f64 * alps) as usize;
        let fps = dfr::conditioning_fps(pass.frame_rate);
        let noise_scale = pass.noise_scale.unwrap_or(pass.sigmas[0]);

        let conds = self.dfr_encode_conditions(
            be,
            pass.conditions,
            pass.width,
            pass.height,
            canvas.frames,
        )?;
        let prep = self.dfr_prepare(
            dit,
            &PrepareArgs {
                conditions: &conds,
                keyframes: &pinned,
                slot_positions: &slot_positions,
                slot_initial: pass.keyframes,
                reference: pass.reference,
                width: pass.width,
                height: pass.height,
                num_frames: canvas.frames,
                fps,
                noise_scale,
                latents: pass.latents,
            },
            noise,
        )?;
        let (lh, lw) = (pass.height / self.scr(), pass.width / self.scr());
        let lf = (canvas.frames - 1) / tcr + 1;
        let plan = match pass.video_tiles {
            Some(t) => Some(dfr::video_tile_plan(t, &prep.coords, lf, lh, lw)?),
            None => None,
        };
        let xa = match pass.audio {
            None => noise.normal(audio_frames * la)?,
            Some(a) => {
                if a.len() % la != 0 || a.is_empty() {
                    return Err(Error::Geometry(
                        "supplied audio is not [frames, audio_in_channels]".into(),
                    ));
                }
                let ns = if pass.freeze_audio { 0.0 } else { noise_scale };
                let z = noise.normal(a.len())?;
                z.iter()
                    .zip(a)
                    .map(|(z, l)| ns * z + (1.0 - ns) * l)
                    .collect()
            }
        };
        let (x, xa) = self.dfr_denoise(
            be,
            dit,
            ctx,
            &prep,
            pass.sigmas,
            xa,
            pass.freeze_audio,
            plan.as_deref(),
            Sampler::Euler,
            noise,
            on_step,
        )?;
        let lc = cfg.in_channels;
        let nb = lf * lh * lw;
        let video = Latent::unpack(&x[..nb * lc], lc, lf, lh, lw);
        let (keyframes, positions) = match (&prep.slots, pass.guidance_keyframes) {
            (Some(r), _) if !slot_positions.is_empty() => (
                Some(Latent::unpack(
                    &x[r.start * lc..r.end * lc],
                    lc,
                    slot_positions.len(),
                    lh,
                    lw,
                )),
                Some(slot_positions),
            ),
            (_, Some((l, pos, _))) => (Some(l.clone()), Some(pos.to_vec())),
            _ => (None, None),
        };
        let audio_frames = xa.len() / la;
        Ok(DfrOutput {
            video,
            keyframes,
            keyframe_positions: positions,
            audio: xa,
            audio_frames,
            canvas_frames: canvas.frames,
            requested_frames: pass.num_frames,
            frame_rate: pass.frame_rate,
        })
    }

    /// One temporal refine round (`LTX2DFRTemporalRefinePipeline.__call__`,
    /// `output_type="latent"`): `up` is the ×2 temporal latent upsampler.
    pub fn dfr_temporal_round(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        up: &dyn LatentResample<B>,
        r: &TemporalRound<'_>,
        noise: &mut Noise,
        on_step: &mut dyn FnMut(),
    ) -> Result<DfrOutput> {
        let dit = &self.dit;
        let cfg = &dit.cfg;
        if !cfg.use_keyframes_abs_pos_embedding {
            return Err(Error::Config(
                "Temporal DFR invents mid-segment keyframe slots, which requires `use_keyframes_abs_pos_embedding` (LTX-2.5 and later)".into(),
            ));
        }
        if r.round_index < 1 {
            return Err(Error::Config(format!(
                "`round_index` must be >= 1, got {}",
                r.round_index
            )));
        }
        if r.eta.is_nan() || r.eta <= 0.0 {
            return Err(Error::Config(format!(
                "Temporal refine needs a stochastic step, got eta={}",
                r.eta
            )));
        }
        if r.sigmas.is_empty() {
            return Err(Error::Config("empty sigma schedule".into()));
        }
        if r.keyframes.f != r.keyframe_positions.len() {
            return Err(Error::Geometry(format!(
                "{} carry keyframes at {} positions",
                r.keyframes.f,
                r.keyframe_positions.len()
            )));
        }
        geometry_check(r.width, r.height, self.scr())?;
        let tcr = self.tcr();
        let (lc, la) = (cfg.in_channels, cfg.audio_in_channels);
        let (lh, lw) = (r.height / self.scr(), r.width / self.scr());
        let noise_scale = r.noise_scale.unwrap_or(r.sigmas[0]);
        let source_seconds = r
            .source_seconds
            .unwrap_or(r.num_frames as f64 / r.frame_rate as f64);
        let cond_frames = r.condition_num_frames.unwrap_or(r.num_frames);
        let alps = cfg.audio_sampling_rate as f64
            / cfg.audio_hop_length as f64
            / cfg.audio_scale_factor as f64;

        let video = self.dfr_resample(be, up, r.latents)?;
        let canvas_frames = 2 * (r.num_frames - 1) + 1;
        let want_lf = (canvas_frames - 1) / tcr + 1;
        if video.f != want_lf || video.h != lh || video.w != lw {
            return Err(Error::Geometry(format!(
                "the temporal upsampler gave [{}, {}, {}, {}], the round needs {want_lf} frames of {lh}x{lw}",
                video.c, video.f, video.h, video.w
            )));
        }
        let playback = 2.0 * r.frame_rate;
        let fps = dfr::conditioning_fps(playback);
        let seams: Vec<usize> = r.keyframe_positions.iter().map(|p| 2 * p).collect();
        let tiles = dfr::temporal_tile_plan(&seams, canvas_frames, 1 << r.round_index, tcr)?;
        let pixel_scale = 1usize << r.round_index;
        let conds = self.dfr_encode_conditions(be, r.conditions, r.width, r.height, cond_frames)?;
        let seam_index: BTreeMap<usize, usize> =
            seams.iter().enumerate().map(|(i, &s)| (s, i)).collect();

        let mut tile_latents = Vec::new();
        let mut slot_positions: Vec<usize> = Vec::new();
        let mut slot_latents: Vec<Latent> = Vec::new();
        for (ti, tile) in tiles.iter().enumerate() {
            let iv = tile.interval;
            let tile_frames = (iv.len() - 1) * tcr + 1;
            let tv = video.frames(iv.start..iv.end);
            let tile_conds: Vec<EncodedCondition> = conds
                .iter()
                .filter(|c| {
                    (tile.pixel_start..=tile.pixel_end).contains(&(c.pixel_index * pixel_scale))
                })
                .map(|c| EncodedCondition {
                    pixel_index: c.pixel_index * pixel_scale - tile.pixel_start,
                    ..c.clone()
                })
                .collect();
            let anchors: Vec<(usize, Latent, f32)> = tile
                .anchors
                .iter()
                .map(|p| {
                    let i = seam_index[p];
                    (
                        p - tile.pixel_start,
                        r.keyframes.frames(i..i + 1),
                        dfr::ANCHOR_KEYFRAME_STRENGTH,
                    )
                })
                .collect();
            let tile_slots: Vec<usize> = tile.slots.iter().map(|p| p - tile.pixel_start).collect();
            let initials = if tile_slots.is_empty() {
                None
            } else {
                let parts: Vec<Latent> = tile_slots
                    .iter()
                    .map(|&p| {
                        let i = (round_half_even(p as f64 / tcr as f64) as usize).min(tv.f - 1);
                        tv.frames(i..i + 1)
                    })
                    .collect();
                Some(Latent::cat_frames(&parts)?)
            };
            let prep = self.dfr_prepare(
                dit,
                &PrepareArgs {
                    conditions: &tile_conds,
                    keyframes: &anchors,
                    slot_positions: &tile_slots,
                    slot_initial: initials.as_ref(),
                    reference: None,
                    width: r.width,
                    height: r.height,
                    num_frames: tile_frames,
                    fps,
                    noise_scale,
                    latents: Some(&tv),
                },
                noise,
            )?;
            noise.begin_ancestral(1000 * r.round_index as u64 + ti as u64);
            let (window, _) = dfr::audio_window_for_tile(
                r.audio,
                la,
                tile.pixel_start,
                tile_frames,
                playback,
                source_seconds,
                fps,
                alps,
            );
            let (x, _) = self.dfr_denoise(
                be,
                dit,
                ctx,
                &prep,
                r.sigmas,
                window,
                true,
                None,
                Sampler::Ancestral { eta: r.eta },
                noise,
                on_step,
            )?;
            let nb = tv.f * lh * lw;
            tile_latents.push(Latent::unpack(&x[..nb * lc], lc, tv.f, lh, lw));
            if let Some(sr) = &prep.slots {
                slot_positions.extend(&tile.slots);
                slot_latents.push(Latent::unpack(
                    &x[sr.start * lc..sr.end * lc],
                    lc,
                    tile_slots.len(),
                    lh,
                    lw,
                ));
            }
        }
        let parts: Vec<Latent> = tile_latents
            .iter()
            .zip(&tiles)
            .map(|(l, t)| l.frames(t.interval.left_ramp..l.f))
            .collect();
        let stitched = Latent::cat_frames(&parts)?;
        if stitched.f != want_lf {
            return Err(Error::Geometry(format!(
                "Stitched round {} has T={} latent frames, expected {want_lf}",
                r.round_index, stitched.f
            )));
        }
        let mut carry: BTreeMap<usize, Latent> = seams
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, r.keyframes.frames(i..i + 1)))
            .collect();
        if !slot_latents.is_empty() {
            let all = Latent::cat_frames(&slot_latents)?;
            let mut first: BTreeMap<usize, usize> = BTreeMap::new();
            for (i, &p) in slot_positions.iter().enumerate() {
                first.entry(p).or_insert(i);
            }
            for (p, i) in first {
                carry.insert(p, all.frames(i..i + 1));
            }
        }
        let positions: Vec<usize> = carry.keys().copied().collect();
        let bag: Vec<Latent> = carry.into_values().collect();
        Ok(DfrOutput {
            video: stitched,
            keyframes: Some(Latent::cat_frames(&bag)?),
            keyframe_positions: Some(positions),
            audio: r.audio.to_vec(),
            audio_frames: r.audio.len() / la,
            canvas_frames,
            requested_frames: canvas_frames,
            frame_rate: playback,
        })
    }

    /// `rebuild_epilogue_keyframes`: each carry keyframe plane decoded as
    /// its own one-frame clip, mapped to 8 bits (`round` half to even),
    /// stretched ×2 with Pillow's LANCZOS ([`dfr::pil_lanczos_rgb8`]),
    /// re-encoded and normalised: `[c, K, 2h, 2w]`.
    pub fn dfr_rebuild_epilogue_keyframes(&self, be: &B, keyframes: &Latent) -> Result<Latent> {
        let mut planes = Vec::with_capacity(keyframes.f);
        for i in 0..keyframes.f {
            let mut z = keyframes.frames(i..i + 1);
            self.dfr_denormalize(&mut z);
            let px = self.vae.decode(
                be,
                &Vol {
                    buf: be.upload(&z.data),
                    c: z.c,
                    t: 1,
                    h: z.h,
                    w: z.w,
                },
            )?;
            let (h, w) = (px.h, px.w);
            let v = be.download(&px.buf);
            // `[3, 1, h, w]` → u8 `[h][w][3]`.
            let mut rgb = vec![0u8; h * w * 3];
            for c in 0..3 {
                for p in 0..h * w {
                    let x = ((v[c * h * w + p].clamp(-1.0, 1.0) + 1.0) * 127.5).round_ties_even();
                    rgb[p * 3 + c] = x as u8;
                }
            }
            let up = dfr::pil_lanczos_rgb8(&rgb, w, h, 2 * w, 2 * h);
            let (h2, w2) = (2 * h, 2 * w);
            let mut x = vec![0f32; 3 * h2 * w2];
            for p in 0..h2 * w2 {
                for c in 0..3 {
                    x[c * h2 * w2 + p] = up[p * 3 + c] as f32 / 127.5 - 1.0;
                }
            }
            let e = self.vae.encode(
                be,
                &Vol {
                    buf: be.upload(&x),
                    c: 3,
                    t: 1,
                    h: h2,
                    w: w2,
                },
            )?;
            let n = e.c * e.t * e.h * e.w;
            planes.push(Latent::new(
                e.c,
                e.t,
                e.h,
                e.w,
                be.download(&e.buf)[..n].to_vec(),
            )?);
        }
        let mut out = Latent::cat_frames(&planes)?;
        self.dfr_normalize(&mut out, self.vae.cfg.scaling_factor);
        Ok(out)
    }

    /// The decoded output of a pass or round (`output_type` other than
    /// latent): the canvas trimmed to `frames` pixel frames, VAE-decoded
    /// (`[3, F, H, W]` in about `[-1, 1]`), and the audio through the audio
    /// VAE and vocoder, trimmed to `round(frames / fps · rate)` samples.
    pub fn dfr_decode(
        &self,
        be: &B,
        out: &DfrOutput,
        frames: usize,
        audio: bool,
    ) -> Result<(Vol<B>, Option<(Audio, usize)>)> {
        let keep = dfr::trim_latent_frames(frames, self.tcr()).min(out.video.f);
        let mut z = out.video.frames(0..keep);
        self.dfr_denormalize(&mut z);
        let px = self.vae.decode(
            be,
            &Vol {
                buf: be.upload(&z.data),
                c: z.c,
                t: z.f,
                h: z.h,
                w: z.w,
            },
        )?;
        let a = match (audio, self.audio_vae.as_ref(), self.vocoder.as_ref()) {
            (true, Some(avae), Some(voc)) => {
                let (mel, mf) = avae.decode_packed(be, &be.upload(&out.audio), out.audio_frames);
                let (wave, ns) = voc.forward(be, &mel, mf);
                let ch = voc.cfg.vocoder.out_channels;
                let rate = voc.cfg.output_sampling_rate;
                let keep = ns.min(round_half_even(
                    frames as f64 / out.frame_rate as f64 * rate as f64,
                ) as usize);
                let w = be.download(&wave);
                let mut data = Vec::with_capacity(ch * keep);
                for c in 0..ch {
                    data.extend_from_slice(&w[c * ns..c * ns + keep]);
                }
                Some((Audio::new(ch, data), rate))
            }
            _ => None,
        };
        Ok((px, a))
    }

    /// The composed recipe of diffusers' LTX-2 docs ("Diffusion Fidelity
    /// Rendering"): stage 1 at half the canvas with slots, ×2 spatial
    /// upsample of the video and of the slots, stage 2 at the full canvas
    /// with the stage-1 latent as reference (on the [`Detailer`] when given,
    /// else this pipeline's DiT; the epilogue too), `temporal_rounds`
    /// rounds (each needs `temporal`), the optional tiled epilogue at twice
    /// the canvas, then the decode trimmed to the request (frames `2^r ×`).
    /// The audio is stage 1's throughout.
    #[allow(clippy::too_many_arguments)]
    pub fn dfr_generate(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        spatial: &dyn LatentResample<B>,
        temporal: Option<&dyn LatentResample<B>>,
        detailer: Option<&Detailer<'_, B>>,
        recipe: &DfrRecipe<'_>,
        noise: &mut Noise,
        on_stage: &mut dyn FnMut(&str),
        on_step: &mut dyn FnMut(),
    ) -> Result<DfrVideo> {
        let out = self.dfr_compose(
            be, ctx, spatial, temporal, detailer, recipe, noise, on_stage, on_step,
        )?;
        on_stage("decode");
        let (px, audio) = self.dfr_decode(be, &out, out.requested_frames, true)?;
        let n = px.c * px.t * px.h * px.w;
        let frames = to_frames(&be.download(&px.buf)[..n], px.t, px.h, px.w);
        let (audio, sample_rate) = match audio {
            Some((a, r)) => (Some(a), r),
            None => (None, 0),
        };
        Ok(DfrVideo {
            frames,
            audio,
            sample_rate,
            fps: out.frame_rate,
        })
    }

    /// [`Self::dfr_generate`] up to the decode: the last pass's latents
    /// with stage 1's audio, `requested_frames` the request carried through
    /// the rounds (`2^r·(n − 1) + 1`) and `frame_rate` the playback fps.
    #[allow(clippy::too_many_arguments)]
    pub fn dfr_compose(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        spatial: &dyn LatentResample<B>,
        temporal: Option<&dyn LatentResample<B>>,
        detailer: Option<&Detailer<'_, B>>,
        recipe: &DfrRecipe<'_>,
        noise: &mut Noise,
        on_stage: &mut dyn FnMut(&str),
        on_step: &mut dyn FnMut(),
    ) -> Result<DfrOutput> {
        let (w, h) = (recipe.width, recipe.height);
        let dit2 = detailer.map_or(&self.dit, |d| d.dit);
        let ctx2 = detailer.and_then(|d| d.ctx).unwrap_or(ctx);
        geometry_check(w, h, 2 * self.scr())?;
        if recipe.epilogue {
            geometry_check(2 * w, 2 * h, 4 * self.scr())?;
        }
        if recipe.temporal_rounds > 0 && temporal.is_none() {
            return Err(Error::Config(
                "temporal refine rounds need the ×2 temporal latent upsampler".into(),
            ));
        }
        on_stage("stage 1");
        let mut p1 = DfrPass::new(w / 2, h / 2, recipe.num_frames, recipe.frame_rate);
        p1.conditions = recipe.conditions;
        p1.sigmas = recipe.stage1_sigmas;
        let s1 = self.dfr_pass(be, ctx, &p1, noise, on_step)?;
        on_stage("spatial upsample");
        let up_video = self.dfr_resample(be, spatial, &s1.video)?;
        let up_keys = match &s1.keyframes {
            Some(k) => Some(self.dfr_resample(be, spatial, k)?),
            None => None,
        };
        on_stage("stage 2");
        let mut p2 = DfrPass::new(w, h, recipe.num_frames, recipe.frame_rate);
        p2.conditions = recipe.conditions;
        p2.latents = Some(&up_video);
        p2.audio = Some(&s1.audio);
        p2.keyframes = up_keys.as_ref();
        p2.keyframe_positions = s1.keyframe_positions.as_deref();
        p2.reference = Some((&s1.video, 2));
        p2.sigmas = recipe.stage2_sigmas;
        p2.noise_scale = Some(recipe.stage2_sigmas[0]);
        let mut cur = self.dfr_pass_with(
            be,
            dit2,
            ctx2,
            &p2,
            noise,
            on_step,
        )?;
        let tcr = self.tcr();
        let mut fps = recipe.frame_rate;
        let mut requested = recipe.num_frames;
        let source_seconds = cur.canvas_frames as f64 / fps as f64;
        let mut last_seams = cur.keyframe_positions.clone().unwrap_or_default();
        for round in 1..=recipe.temporal_rounds {
            on_stage(&format!("temporal round {round}"));
            let keys = cur
                .keyframes
                .clone()
                .ok_or_else(|| Error::Config("no carry keyframes".into()))?;
            let positions = cur.keyframe_positions.clone().unwrap_or_default();
            let canvas = (cur.video.f - 1) * tcr + 1;
            let tr = TemporalRound {
                latents: &cur.video,
                keyframes: &keys,
                keyframe_positions: &positions,
                audio: &s1.audio,
                conditions: recipe.conditions,
                width: w,
                height: h,
                num_frames: canvas,
                frame_rate: fps,
                source_seconds: Some(source_seconds),
                condition_num_frames: Some(recipe.num_frames),
                round_index: round,
                sigmas: recipe.temporal_sigmas,
                noise_scale: None,
                eta: recipe.eta,
            };
            last_seams = positions.clone();
            cur =
                self.dfr_temporal_round(be, ctx, temporal.expect("checked"), &tr, noise, on_step)?;
            fps *= 2.0;
            requested = 2 * (requested - 1) + 1;
        }
        if recipe.epilogue {
            on_stage("epilogue");
            let refined = (cur.video.f - 1) * tcr + 1;
            let up = self.dfr_resample(be, spatial, &cur.video)?;
            let keys = cur
                .keyframes
                .clone()
                .ok_or_else(|| Error::Config("no carry keyframes".into()))?;
            let positions = cur.keyframe_positions.clone().unwrap_or_default();
            let rebuilt = self.dfr_rebuild_epilogue_keyframes(be, &keys)?;
            let rounds = recipe.temporal_rounds;
            let seams: Vec<usize> = if rounds > 0 {
                last_seams
                    .iter()
                    .map(|p| dfr::pixel_to_latent_index(2 * p, tcr))
                    .collect::<Result<_>>()?
            } else {
                Vec::new()
            };
            let tiles = dfr::epilogue_tiles((up.f, up.h, up.w), 1 << rounds, &seams)?;
            let mut pe = DfrPass::new(2 * w, 2 * h, refined, fps);
            pe.conditions = recipe.conditions;
            pe.latents = Some(&up);
            pe.audio = Some(&s1.audio);
            pe.generate_slots = false;
            pe.guidance_keyframes = Some((&rebuilt, &positions, dfr::EPILOGUE_KEYFRAME_STRENGTH));
            pe.reference = Some((&cur.video, 2));
            pe.sigmas = recipe.stage2_sigmas;
            pe.noise_scale = Some(recipe.stage2_sigmas[0]);
            pe.freeze_audio = true;
            pe.video_tiles = Some(&tiles);
            cur = self.dfr_pass_with(
                be,
                dit2,
                ctx2,
                &pe,
                noise,
                on_step,
            )?;
        }
        // The shipped audio is stage 1's.
        let mut out = cur;
        out.audio = s1.audio.clone();
        out.audio_frames = s1.audio_frames;
        out.frame_rate = fps;
        out.requested_frames = requested;
        Ok(out)
    }
}

/// A stand-in ×2 temporal latent upsampler for tests and the synthetic CLI
/// path until the real `LTX2LatentUpsamplerModel(temporal_upsample=True)`
/// is wired in: `[c, F, H, W]` → `[c, 2F − 1, H, W]`, the input frames at
/// even indices and the mean of their neighbours between (on the host).
pub struct InterpolateTemporal;

impl<B: Backend> LatentResample<B> for InterpolateTemporal {
    fn resample(&self, be: &B, x: &Vol<B>) -> Result<Vol<B>> {
        let (c, f, hw) = (x.c, x.t, x.h * x.w);
        if f == 0 {
            return Err(Error::Geometry("temporal upsample of no frames".into()));
        }
        let v = be.download(&x.buf);
        let t = 2 * f - 1;
        let mut y = vec![0f32; c * t * hw];
        for ch in 0..c {
            for j in 0..t {
                let a = &v[(ch * f + j / 2) * hw..][..hw];
                let out = &mut y[(ch * t + j) * hw..][..hw];
                if j % 2 == 0 {
                    out.copy_from_slice(a);
                } else {
                    let b = &v[(ch * f + j / 2 + 1) * hw..][..hw];
                    for ((o, p), q) in out.iter_mut().zip(a).zip(b) {
                        *o = 0.5 * (p + q);
                    }
                }
            }
        }
        Ok(Vol { buf: be.upload(&y), c, t, h: x.h, w: x.w })
    }
}
