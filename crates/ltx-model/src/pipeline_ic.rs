//! The in-context LoRA pipelines of diffusers 0.43.0 on any [`Backend`]:
//!
//! * [`Pipeline::denoise_ic`] is `LTX2InContextPipeline.__call__`
//!   (`pipeline_ltx2_ic_lora.py`): `LTX2ConditionPipeline` plus reference
//!   videos (`LTX2ReferenceCondition`) VAE-encoded and appended after any
//!   keyframe tokens, with their own positions (the reference's latent grid,
//!   spatial axes × `reference_downscale_factor`), conditioning mask =
//!   strength (re-pinned every step through the x0 blend), the optional
//!   self-attention mask (`conditioning_attention_strength` < 1 or a pixel
//!   mask; [`ltx_core::ic`], run by [`Backend::attention_grouped`]) and
//!   `motion_speed` (positions at `frame_rate / motion_speed`, the audio
//!   duration at `frame_rate`).
//! * [`Pipeline::denoise_hdr`] is `LTX2HDRPipeline.__call__`
//!   (`pipeline_ltx2_hdr_lora.py`): scene embeddings instead of a prompt
//!   (`connector_video_embeds` / `connector_audio_embeds`, no connectors
//!   run), references resized keeping the aspect and reflect-padded
//!   (`LTX2VideoHDRProcessor._resize_and_reflect_pad_video`), no frame
//!   conditions, no attention mask, `use_cross_timestep` off by default,
//!   video-only guidance and audio latents frozen at their noise draw (the
//!   audio scheduler steps zeros and its result is discarded); the decode
//!   goes through [`hdr_linear`] (LogC3 decompression to linear light).
//!
//! Reference pixels: a reference already at the reference canvas (the case
//! the fixtures cover, and diffusers' PIL path then resizes nothing) is
//! only normalised. Any other size is resized here with bilinear filtering
//! (IC: cover + centre crop; HDR: first floored to multiples of 32, as
//! `VaeImageProcessor.get_default_height_width` does), where diffusers' PIL
//! path uses PIL's (Lanczos / antialiased bilinear) filters: close, not
//! bit-exact.

use crate::connectors::TextContext;
use crate::dit::{DitInputs, VideoSelfMask};
use crate::pipeline::{
    Denoised, FrameCondition, GuidanceScales, Pipeline, Timings, concat_coords, condition_pixels,
    keyframe_coords, rescale_cfg,
};
use crate::vae::Vol;
use ltx_core::{
    Backend, Error, Result,
    chain::Frames,
    ic,
    plan::{Condition, ConditionPlan, Geometry, round_half_even},
    rng::Rng,
    schedule::{Schedule, TIMESTEP_SCALE},
};

/// A reference video (`LTX2ReferenceCondition` / `LTX2HDRReferenceCondition`).
pub struct Reference {
    pub frames: Frames,
    /// The reference tokens' conditioning mask: 1 keeps them clean.
    pub strength: f32,
}

/// A pixel-space attention mask `(F, H, W)` in `[0, 1]`
/// (`conditioning_attention_mask` without its two leading unit axes).
pub struct PixelMask {
    pub f: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

/// `LTX2InContextPipeline.__call__`'s arguments beyond the prompt.
pub struct IcRequest<'a, B: Backend> {
    /// Canvas at the playback `frame_rate`.
    pub geometry: Geometry,
    pub schedule: Schedule,
    pub seed: u64,
    pub conditions: Vec<FrameCondition>,
    pub references: Vec<Reference>,
    /// `reference_downscale_factor` (the LoRA's `reference_downscale_factor`
    /// metadata).
    pub downscale: usize,
    /// `conditioning_attention_strength`.
    pub attention_strength: f32,
    /// `conditioning_attention_mask`.
    pub attention_mask: Option<PixelMask>,
    /// `motion_speed`: positions use `frame_rate / motion_speed`.
    pub motion_speed: f32,
    pub audio: bool,
    /// `use_cross_timestep` (the pipeline's default: true).
    pub use_cross_timestep: bool,
    /// Replaces the [`Rng`] draws: packed video `[tokens, in_channels]`
    /// (keyframe and reference tokens included) and packed audio.
    pub noise: Option<(Vec<f32>, Vec<f32>)>,
    pub guidance: Option<GuidanceScales>,
    /// The negative prompt's context (CFG).
    pub negative: Option<&'a TextContext<B>>,
}

/// `LTX2HDRPipeline.__call__`'s arguments.
pub struct HdrRequest {
    pub geometry: Geometry,
    pub schedule: Schedule,
    pub seed: u64,
    pub references: Vec<Reference>,
    pub downscale: usize,
    /// `use_cross_timestep` (the pipeline's default: false).
    pub use_cross_timestep: bool,
    pub noise: Option<(Vec<f32>, Vec<f32>)>,
    /// Video guidance (the audio fields are ignored). CFG needs a negative
    /// prompt, which the scene-embedding path does not have: refused.
    pub guidance: Option<GuidanceScales>,
}

/// The scene-embedding file's context (`video_context` `[S, video inner]`,
/// `audio_context` `[S, audio inner]`), as the connectors' output.
pub fn scene_context<B: Backend>(
    be: &B,
    video: &[f32],
    audio: &[f32],
    rows: usize,
) -> TextContext<B> {
    TextContext {
        video: be.upload(video),
        audio: be.upload(audio),
        seq_len: rows,
        mask: vec![1.0; rows],
    }
}

/// u8 frames at `w × h` exactly → `[3, keep, h, w]` in `[-1, 1]` as
/// `pil_to_numpy` (`/ 255`) + `normalize` (`2x − 1`).
fn normalized(f: &Frames, keep: usize) -> Vec<f32> {
    let (h, w) = (f.h, f.w);
    let mut out = vec![0f32; 3 * keep * h * w];
    for t in 0..keep {
        let fr = f.frame(t);
        for p in 0..h * w {
            for c in 0..3 {
                out[(c * keep + t) * h * w + p] = (fr[p * 3 + c] as f32 / 255.0) * 2.0 - 1.0;
            }
        }
    }
    out
}

/// The IC reference pixels at `w × h`: `preprocess_video(…, resize_mode =
/// "crop")` trimmed to `keep` frames.
pub fn ic_reference_pixels(f: &Frames, w: usize, h: usize, keep: usize) -> Vec<f32> {
    if f.w == w && f.h == h {
        normalized(f, keep)
    } else {
        condition_pixels(f, w, h, keep)
    }
}

/// Bilinear (`align_corners=False`, no antialias, as `F.interpolate`) of
/// `[3, t, sh, sw]` to `[3, t, nh, nw]`.
fn bilinear(x: &[f32], t: usize, sh: usize, sw: usize, nh: usize, nw: usize) -> Vec<f32> {
    let coord = |o: usize, n: usize, s: usize| {
        let x = ((o as f32 + 0.5) * (s as f32 / n as f32) - 0.5).max(0.0);
        let x0 = (x.floor() as usize).min(s - 1);
        let x1 = (x0 + 1).min(s - 1);
        (x0, x1, x - x0 as f32)
    };
    let mut out = vec![0f32; 3 * t * nh * nw];
    for ct in 0..3 * t {
        let src = &x[ct * sh * sw..][..sh * sw];
        let dst = &mut out[ct * nh * nw..][..nh * nw];
        for y in 0..nh {
            let (y0, y1, wy) = coord(y, nh, sh);
            for xx in 0..nw {
                let (x0, x1, wx) = coord(xx, nw, sw);
                let top = src[y0 * sw + x0] * (1.0 - wx) + src[y0 * sw + x1] * wx;
                let bot = src[y1 * sw + x0] * (1.0 - wx) + src[y1 * sw + x1] * wx;
                dst[y * nw + xx] = top * (1.0 - wy) + bot * wy;
            }
        }
    }
    out
}

/// The HDR reference pixels at `w × h`: `preprocess_reference_video_hdr`
/// (`preprocess_video` at the source size floored to multiples of 32, then
/// `_resize_and_reflect_pad_video`), trimmed to `keep` frames.
pub fn hdr_reference_pixels(f: &Frames, w: usize, h: usize, keep: usize) -> Result<Vec<f32>> {
    let (mut sh, mut sw) = (f.h - f.h % 32, f.w - f.w % 32);
    if sh == 0 || sw == 0 {
        return Err(Error::Geometry(format!(
            "a {}x{} reference is under 32 pixels",
            f.w, f.h
        )));
    }
    let mut x = normalized(f, keep);
    if (sh, sw) != (f.h, f.w) {
        x = bilinear(&x, keep, f.h, f.w, sh, sw);
    }
    if !(h >= sh && w >= sw) {
        // Python floats: `scale = min(h / sh, w / sw)`, `round(src · scale)`.
        let scale = (h as f64 / sh as f64).min(w as f64 / sw as f64);
        let (nh, nw) = (
            round_half_even(sh as f64 * scale) as usize,
            round_half_even(sw as f64 * scale) as usize,
        );
        x = bilinear(&x, keep, sh, sw, nh, nw);
        (sh, sw) = (nh, nw);
    }
    let (pb, pr) = (h - sh, w - sw);
    if pb == 0 && pr == 0 {
        return Ok(x);
    }
    let reflect = pb < sh && pr < sw;
    let idx = |i: usize, n: usize| -> usize {
        if i < n {
            i
        } else if reflect {
            2 * (n - 1) - i
        } else {
            n - 1
        }
    };
    let mut out = vec![0f32; 3 * keep * h * w];
    for ct in 0..3 * keep {
        for y in 0..h {
            for xx in 0..w {
                out[(ct * h + y) * w + xx] = x[(ct * sh + idx(y, sh)) * sw + idx(xx, sw)];
            }
        }
    }
    Ok(out)
}

/// `_downsample_mask_to_latent`: area interpolation per frame to
/// `lh × lw`, then the causal temporal step (frame 0 kept, the rest
/// averaged in groups of `(F − 1) / (lf − 1)`), flattened `(f, h, w)`.
pub fn downsample_mask(m: &PixelMask, lf: usize, lh: usize, lw: usize) -> Result<Vec<f32>> {
    // `adaptive_avg_pool2d`: bin i spans [⌊i·S/n⌋, ⌈(i+1)·S/n⌉).
    let bins = |n: usize, s: usize| -> Vec<(usize, usize)> {
        (0..n)
            .map(|i| (i * s / n, ((i + 1) * s).div_ceil(n)))
            .collect()
    };
    let (by, bx) = (bins(lh, m.h), bins(lw, m.w));
    let mut spatial = vec![0f32; m.f * lh * lw];
    for t in 0..m.f {
        let fr = &m.data[t * m.h * m.w..][..m.h * m.w];
        for (y, &(y0, y1)) in by.iter().enumerate() {
            for (x, &(x0, x1)) in bx.iter().enumerate() {
                let mut s = 0f32;
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        s += fr[yy * m.w + xx];
                    }
                }
                spatial[(t * lh + y) * lw + x] = s / ((y1 - y0) * (x1 - x0)) as f32;
            }
        }
    }
    let per = lh * lw;
    let mut out = spatial[..per].to_vec();
    if m.f > 1 && lf > 1 {
        if (m.f - 1) % (lf - 1) != 0 {
            return Err(Error::Geometry(format!(
                "a {}-frame attention mask does not fold into {lf} latent frames",
                m.f
            )));
        }
        let g = (m.f - 1) / (lf - 1);
        for k in 0..lf - 1 {
            for p in 0..per {
                let s: f32 = (0..g).map(|j| spatial[(1 + k * g + j) * per + p]).sum();
                out.push(s / g as f32);
            }
        }
    } else {
        // Only the first frame survives: `lf` latent frames need `lf` rows.
        if lf != 1 {
            return Err(Error::Geometry(
                "a one-frame attention mask for a multi-frame reference".into(),
            ));
        }
    }
    Ok(out)
}

/// `postprocess_hdr_video` without the permute: decoded `[-1, 1]` →
/// `clamp(x/2 + 0.5, 0, 1)` → LogC3 (ARRI EI 800) decompression, linear
/// light in `[−0.0173, ~55]`.
pub fn hdr_linear(x: f32) -> f32 {
    const A: f32 = 5.555556;
    const B: f32 = 0.052272;
    const C: f32 = 0.247190;
    const D: f32 = 0.385537;
    const E: f32 = 5.367655;
    const F: f32 = 0.092809;
    const CUT: f32 = 0.010591;
    let v = (x * 0.5 + 0.5).clamp(0.0, 1.0);
    // torch: `E · CUT + F` in Python floats, compared against f32 values.
    let cut_log = (E as f64 * CUT as f64 + F as f64) as f32;
    if v >= cut_log {
        (10f32.powf((v - D) / C) - B) / A
    } else {
        (v - F) / E
    }
}

/// Decoded `[3, F, H, W]` → linear HDR `[F, H, W, 3]` (`output_type="pt"`).
pub fn hdr_frames(x: &[f32], f: usize, h: usize, w: usize) -> Vec<f32> {
    let px = h * w;
    let mut out = vec![0f32; x.len()];
    for t in 0..f {
        for p in 0..px {
            for c in 0..3 {
                out[(t * px + p) * 3 + c] = hdr_linear(x[(c * f + t) * px + p]);
            }
        }
    }
    out
}

/// The sRGB preview of linear HDR (`export_utils.encode_hdr_tensor_to_mp4`'s
/// tone step): clip to `[0, 1]`, sRGB OETF, `·255 + 0.5` truncated.
pub fn hdr_to_srgb8(lin: &[f32]) -> Vec<u8> {
    lin.iter()
        .map(|&v| {
            let x = v.clamp(0.0, 1.0);
            let s = if x <= 0.0031308 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
            (s * 255.0 + 0.5) as u8
        })
        .collect()
}

/// Reference preprocessing of the two pipelines.
#[derive(Clone, Copy, PartialEq)]
enum Prep {
    Crop,
    ReflectPad,
}

/// One clip's packed sequence and everything the loop needs.
struct Prepared<B: Backend> {
    clean: Vec<f32>,
    mask: Vec<f32>,
    coords: Vec<f32>,
    base_tokens: usize,
    self_mask: Option<VideoSelfMask<B>>,
    latent: (usize, usize, usize),
}

/// The loop's settings.
struct Loop<'a, B: Backend> {
    schedule: &'a Schedule,
    use_cross_timestep: bool,
    guidance: Option<&'a GuidanceScales>,
    negative: Option<&'a TextContext<B>>,
    /// The HDR pipeline: video-only guidance, audio frozen at its noise.
    frozen_audio: bool,
}

impl<B: Backend> Pipeline<B> {
    fn encode_pixels(
        &self,
        be: &B,
        px: &[f32],
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, (usize, usize, usize))> {
        let lc = self.dit.cfg.in_channels;
        let x = Vol {
            buf: be.upload(px),
            c: 3,
            t,
            h,
            w,
        };
        let z = self.vae.encode(be, &x)?;
        let inner = z.t * z.h * z.w;
        self.vae.normalize(be, &z.buf, inner);
        let rows = be.alloc(inner * lc);
        be.patchify(&z.buf, lc, z.t, z.h, z.w, (1, 1, 1), &rows, 0);
        let mut rows = be.download(&rows);
        rows.truncate(inner * lc);
        Ok((rows, (z.t, z.h, z.w)))
    }

    /// `prepare_latents` of either pipeline: frame conditions (IC), then
    /// the references, their positions, masks and attention groups.
    #[allow(clippy::too_many_arguments)]
    fn prepare_refs(
        &self,
        be: &B,
        g: &Geometry,
        conditions: &[FrameCondition],
        refs: &[Reference],
        downscale: usize,
        attention: Option<(f32, Option<&PixelMask>)>,
        cond_fps: f32,
        prep: Prep,
        timings: &mut Timings,
    ) -> Result<Prepared<B>> {
        let cfg = &self.dit.cfg;
        let lc = cfg.in_channels;
        if self.vae.cfg.latent_channels != lc {
            return Err(Error::Config(
                "VAE latent channels differ from the DiT's".into(),
            ));
        }
        let (sr, tr) = (self.vae.cfg.spatial_ratio(), self.vae.cfg.temporal_ratio());
        let (lf, lh, lw) = ((g.frames - 1) / tr + 1, g.height / sr, g.width / sr);
        if downscale == 0 || g.width % downscale != 0 || g.height % downscale != 0 {
            return Err(Error::Geometry(format!(
                "{}x{} is not divisible by reference_downscale_factor {downscale}",
                g.width, g.height
            )));
        }
        let (rh, rw) = (g.height / downscale, g.width / downscale);
        if rh % sr != 0 || rw % sr != 0 {
            return Err(Error::Geometry(format!(
                "the {rw}x{rh} reference canvas is not a multiple of the VAE's {sr}"
            )));
        }
        let plan = ConditionPlan::new(
            g,
            &conditions
                .iter()
                .map(|c| Condition {
                    frames: c.frames.t,
                    index: c.index,
                    strength: c.strength,
                })
                .collect::<Vec<_>>(),
        )?;
        let t0 = std::time::Instant::now();
        let prefix = plan.tokens();
        let mut clean = vec![0f32; prefix * lc];
        let mut placed = plan.conditions.iter();
        for c in conditions {
            let idx = if c.index < 0 {
                c.index.rem_euclid(lf as isize) as usize
            } else {
                c.index as usize
            };
            if idx >= lf {
                continue;
            }
            let p = placed.next().expect("one placement per kept condition");
            let px = condition_pixels(&c.frames, g.width, g.height, p.pixel_frames);
            let (rows, _) = self.encode_pixels(be, &px, p.pixel_frames, g.height, g.width)?;
            clean[p.token_offset * lc..(p.token_offset + p.tokens) * lc]
                .copy_from_slice(&rows[..p.tokens * lc]);
        }
        let mut mask = plan.mask.clone();
        let mut coords = cfg.video_coords(lf, lh, lw, cond_fps);
        for p in plan.conditions.iter().filter(|p| p.latent_index > 0) {
            coords = concat_coords(
                &coords,
                &keyframe_coords(p, lh, lw, cfg.vae_scale_factors, cond_fps),
            );
        }
        let mut groups: Vec<u32> = (0..prefix)
            .map(|r| {
                if r < plan.base_tokens {
                    ic::NOISY
                } else {
                    ic::PREFIX
                }
            })
            .collect();
        let mut weights = vec![1f32; prefix];
        let mut ref_counts = Vec::new();
        for (ri, r) in refs.iter().enumerate() {
            let keep = r.frames.t.min(g.frames);
            if keep == 0 || (keep - 1) % tr != 0 {
                return Err(Error::Geometry(format!(
                    "reference {ri}: {keep} frames (trimmed to the clip's {}); must be {tr}k + 1",
                    g.frames
                )));
            }
            let px = match prep {
                Prep::Crop => ic_reference_pixels(&r.frames, rw, rh, keep),
                Prep::ReflectPad => hdr_reference_pixels(&r.frames, rw, rh, keep)?,
            };
            let (rows, (rf, rlh, rlw)) = self.encode_pixels(be, &px, keep, rh, rw)?;
            let n = rf * rlh * rlw;
            ref_counts.push(n);
            clean.extend_from_slice(&rows);
            let mut rc = cfg.video_coords(rf, rlh, rlw, cond_fps);
            if downscale != 1 {
                for v in &mut rc[2 * n..] {
                    *v *= downscale as f32;
                }
            }
            coords = concat_coords(&coords, &rc);
            if let Some((strength, pm)) = attention {
                let w = match pm {
                    Some(m) => downsample_mask(m, rf, rlh, rlw)?,
                    None => vec![1.0; n],
                };
                weights.extend(w.iter().map(|v| v * strength));
                groups.extend(std::iter::repeat_n(ic::REF0 + ri as u32, n));
            }
        }
        // Reference strengths: the IC pipeline gives each reference its own
        // token count; the HDR pipeline splits the total evenly.
        let total: usize = ref_counts.iter().sum();
        for (ri, r) in refs.iter().enumerate() {
            let n = match prep {
                Prep::Crop => ref_counts[ri],
                Prep::ReflectPad => total / refs.len(),
            };
            mask.extend(std::iter::repeat_n(r.strength, n));
        }
        if mask.len() != prefix + total {
            return Err(Error::Config(
                "references of different lengths: the HDR pipeline's even strength split does not cover them".into(),
            ));
        }
        timings.encode_s = t0.elapsed().as_secs_f64();
        let self_mask = attention
            .filter(|_| !refs.is_empty())
            .map(|_| VideoSelfMask::new(be, &groups, &weights));
        Ok(Prepared {
            clean,
            mask,
            coords,
            base_tokens: plan.base_tokens,
            self_mask,
            latent: (lf, lh, lw),
        })
    }

    /// `LTX2InContextPipeline.__call__` up to the decode.
    pub fn denoise_ic(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        req: &IcRequest<'_, B>,
        timings: &mut Timings,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Denoised> {
        if !(req.motion_speed > 0.0) {
            return Err(Error::Config(format!(
                "motion_speed {} must be positive",
                req.motion_speed
            )));
        }
        if !(0.0..=1.0).contains(&req.attention_strength) {
            return Err(Error::Config(
                "conditioning_attention_strength must lie in [0, 1]".into(),
            ));
        }
        let cond_fps = req.geometry.fps / req.motion_speed;
        let attention = (req.attention_strength < 1.0 || req.attention_mask.is_some())
            .then_some((req.attention_strength, req.attention_mask.as_ref()));
        let p = self.prepare_refs(
            be,
            &req.geometry,
            &req.conditions,
            &req.references,
            req.downscale,
            attention,
            cond_fps,
            Prep::Crop,
            timings,
        )?;
        let mut rng = Rng::new(req.seed);
        self.run_loop(
            be,
            ctx,
            &req.geometry,
            p,
            req.noise.as_ref(),
            &mut rng,
            &Loop {
                schedule: &req.schedule,
                use_cross_timestep: req.use_cross_timestep,
                guidance: req.guidance.as_ref(),
                negative: req.negative,
                frozen_audio: false,
            },
            timings,
            on_step,
        )
    }

    /// `LTX2HDRPipeline.__call__` up to the decode; `scene` is the
    /// scene-embedding context ([`scene_context`]).
    pub fn denoise_hdr(
        &self,
        be: &B,
        scene: &TextContext<B>,
        req: &HdrRequest,
        timings: &mut Timings,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Denoised> {
        if req.guidance.as_ref().is_some_and(|g| g.cfg > 1.0) {
            return Err(Error::Config(
                "CFG needs a negative prompt; the HDR pipeline's scene embeddings have none".into(),
            ));
        }
        // Video-only guidance: neutral audio scales.
        let guidance = req.guidance.clone().map(|g| GuidanceScales {
            audio_cfg: 1.0,
            audio_stg: 0.0,
            audio_modality: 1.0,
            audio_rescale: 0.0,
            ..g
        });
        let p = self.prepare_refs(
            be,
            &req.geometry,
            &[],
            &req.references,
            req.downscale,
            None,
            req.geometry.fps,
            Prep::ReflectPad,
            timings,
        )?;
        let mut rng = Rng::new(req.seed);
        self.run_loop(
            be,
            scene,
            &req.geometry,
            p,
            req.noise.as_ref(),
            &mut rng,
            &Loop {
                schedule: &req.schedule,
                use_cross_timestep: req.use_cross_timestep,
                guidance: guidance.as_ref(),
                negative: None,
                frozen_audio: true,
            },
            timings,
            on_step,
        )
    }

    /// The linear HDR frames of an HDR clip, `[F, H, W, 3]`.
    pub fn decode_hdr(&self, be: &B, d: &Denoised) -> Result<(Vec<f32>, (usize, usize, usize))> {
        let px = self.decode_video(be, d)?;
        let x = be.download(&px.buf);
        Ok((
            hdr_frames(&x[..3 * px.t * px.h * px.w], px.t, px.h, px.w),
            (px.t, px.h, px.w),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_loop(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        g: &Geometry,
        p: Prepared<B>,
        noise: Option<&(Vec<f32>, Vec<f32>)>,
        rng: &mut Rng,
        lp: &Loop<'_, B>,
        timings: &mut Timings,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Denoised> {
        let cfg = &self.dit.cfg;
        let lc = cfg.in_channels;
        let n = p.mask.len();
        let (na, la) = (g.audio_frames(), cfg.audio_in_channels);
        let (noise, audio_noise) = match noise {
            Some((v, a)) => {
                if v.len() != n * lc || a.len() != na * la {
                    return Err(Error::Config(format!(
                        "supplied noise has the wrong shape: {} / {} for {n}×{lc} / {na}×{la}",
                        v.len(),
                        a.len()
                    )));
                }
                (v.clone(), a.clone())
            }
            None => (rng.normal(n * lc), rng.normal(na * la)),
        };
        let sigma0 = lp.schedule.sigmas[0];
        let mut x: Vec<f32> = (0..n * lc)
            .map(|i| {
                let s = (1.0 - p.mask[i / lc]) * sigma0;
                noise[i] * s + p.clean[i] * (1.0 - s)
            })
            .collect();
        let mut xa = audio_noise;
        let pos = self.dit.positions(be, &p.coords, &cfg.audio_coords(na));
        let guidance = lp.guidance.filter(|g| g.active());
        if let Some(gs) = guidance {
            if gs.do_cfg() && lp.negative.is_none() {
                return Err(Error::Config(
                    "CFG needs the negative prompt's context".into(),
                ));
            }
            if gs.do_stg() && gs.stg_blocks.is_empty() {
                return Err(Error::Config(
                    "STG needs spatio-temporal guidance blocks".into(),
                ));
            }
            if let Some(&b) = gs.stg_blocks.iter().find(|&&b| b >= cfg.layers) {
                return Err(Error::Config(format!(
                    "STG block {b} of a {}-block DiT",
                    cfg.layers
                )));
            }
        }
        let steps = lp.schedule.steps();
        for i in 0..steps {
            let ts = std::time::Instant::now();
            let (s, s_next) = lp.schedule.step(i);
            let t = s * TIMESTEP_SCALE;
            let tv: Vec<f32> = p.mask.iter().map(|m| t * (1.0 - m)).collect();
            let (v_buf, a_buf) = (be.upload(&x), be.upload(&xa));
            let forward = |c: &TextContext<B>, isolate: bool, stg: &[usize]| {
                let (vv, va) = self.dit.forward_masked(
                    be,
                    &DitInputs {
                        video: &v_buf,
                        audio: &a_buf,
                        ctx_video: &c.video,
                        ctx_audio: &c.audio,
                        text_rows: c.seq_len,
                        audio_text_rows: c.seq_len,
                        video_timestep: &tv,
                        audio_timestep: &[t],
                        sigma: t,
                        audio_sigma: t,
                        use_cross_timestep: lp.use_cross_timestep,
                        isolate_modalities: isolate,
                        keyframes: None,
                        stg_blocks: stg,
                        pos: &pos,
                    },
                    p.self_mask.as_ref(),
                );
                let (mut vv, mut va) = (be.download(&vv), be.download(&va));
                vv.truncate(n * lc);
                va.truncate(na * la);
                (vv, va)
            };
            let x0 = |x: &[f32], v: &[f32]| {
                x.iter()
                    .zip(v)
                    .map(|(xj, vj)| xj - vj * s)
                    .collect::<Vec<f32>>()
            };
            let (vv, va) = forward(ctx, false, &[]);
            let mut gv = x0(&x, &vv);
            let mut ga = x0(&xa, &va);
            if let Some(gs) = guidance {
                let (pv, pa) = (gv.clone(), ga.clone());
                let mut terms: Vec<(Vec<f32>, Vec<f32>, f32, f32)> = Vec::new();
                if gs.do_cfg() {
                    let (uv, ua) = forward(lp.negative.expect("checked"), false, &[]);
                    terms.push((x0(&x, &uv), x0(&xa, &ua), gs.cfg - 1.0, gs.audio_cfg - 1.0));
                }
                if gs.do_stg() {
                    let (sv, sa) = forward(ctx, false, &gs.stg_blocks);
                    terms.push((x0(&x, &sv), x0(&xa, &sa), gs.stg, gs.audio_stg));
                }
                if gs.do_modality() {
                    let (mv, ma) = forward(ctx, true, &[]);
                    terms.push((
                        x0(&x, &mv),
                        x0(&xa, &ma),
                        gs.modality - 1.0,
                        gs.audio_modality - 1.0,
                    ));
                }
                for (uv, ua, kv, ka) in &terms {
                    for ((o, pp), u) in gv.iter_mut().zip(&pv).zip(uv) {
                        *o += kv * (pp - u);
                    }
                    for ((o, pp), u) in ga.iter_mut().zip(&pa).zip(ua) {
                        *o += ka * (pp - u);
                    }
                }
                if gs.rescale > 0.0 {
                    rescale_cfg(&mut gv, &pv, gs.rescale);
                }
                if gs.audio_rescale > 0.0 {
                    rescale_cfg(&mut ga, &pa, gs.audio_rescale);
                }
            }
            // The conditioning blend in x0 space, back to velocities, Euler.
            for r in 0..n {
                let m = p.mask[r];
                for j in r * lc..(r + 1) * lc {
                    let x0 = gv[j] * (1.0 - m) + p.clean[j] * m;
                    let v = (x[j] - x0) / s;
                    x[j] += (s_next - s) * v;
                }
            }
            if !lp.frozen_audio {
                if guidance.is_some() {
                    for (xj, x0) in xa.iter_mut().zip(&ga) {
                        let v = (*xj - x0) / s;
                        *xj += (s_next - s) * v;
                    }
                } else {
                    for (xj, vj) in xa.iter_mut().zip(&va) {
                        *xj += (s_next - s) * vj;
                    }
                }
            }
            timings.steps_s.push(ts.elapsed().as_secs_f64());
            on_step(i + 1, steps);
        }
        Ok(Denoised {
            latents: x,
            audio: xa,
            latent: p.latent,
            base_tokens: p.base_tokens,
            audio_frames: na,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logc3_matches_the_reference_constants() {
        // `x = 2v − 1` for LogC3 value v.
        let at = |v: f32| hdr_linear(2.0 * v - 1.0);
        assert!((at(0.0) - (-0.092809 / 5.367655)).abs() < 1e-7);
        // v = D: 10^0 = 1 → (1 − B) / A.
        assert!((at(0.385537) - (1.0 - 0.052272) / 5.555556).abs() < 1e-6);
        assert!(at(1.0) > 55.0 && at(1.0) < 55.2);
    }

    #[test]
    fn mask_area_and_causal_time() {
        // 9 frames of 4×4 down to 2 latent frames of 2×2: frame 0 alone,
        // frames 1..9 averaged.
        let mut data = vec![0f32; 9 * 16];
        for t in 0..9 {
            for p in 0..16 {
                data[t * 16 + p] = t as f32 + if p % 4 < 2 { 0.0 } else { 0.5 };
            }
        }
        let m = PixelMask {
            f: 9,
            h: 4,
            w: 4,
            data,
        };
        let out = downsample_mask(&m, 2, 2, 2).unwrap();
        assert_eq!(out.len(), 8);
        assert_eq!(&out[..4], &[0.0, 0.5, 0.0, 0.5]);
        assert_eq!(&out[4..], &[4.5, 5.0, 4.5, 5.0]);
    }

    #[test]
    fn hdr_pad_modes() {
        // 32×32 into 64×64: no resize, pad 32 = the size → replicate.
        let f = Frames::new(
            1,
            32,
            32,
            (0..32 * 32 * 3).map(|i| (i % 251) as u8).collect(),
        );
        let x = hdr_reference_pixels(&f, 64, 64, 1).unwrap();
        let src = normalized(&f, 1);
        assert_eq!(x[63], src[31]);
        assert_eq!(x[63 * 64], src[31 * 32]);
        // 64 wide into 96: pad 32 < 64 → reflect (column 64 mirrors 62).
        let f = Frames::new(
            1,
            64,
            64,
            (0..64 * 64 * 3).map(|i| (i % 253) as u8).collect(),
        );
        let x = hdr_reference_pixels(&f, 96, 64, 1).unwrap();
        let src = normalized(&f, 1);
        assert_eq!(x[64], src[62]);
    }
}
