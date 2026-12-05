//! `LTX2LatentUpsamplePipeline`'s latent post-processing (diffusers 0.43.0
//! `pipelines/ltx2/pipeline_ltx2_latent_upsample.py`), after the upsampler:
//!
//! - AdaIN (`adain_factor > 0`, `adain_filter_latent`): each channel of the
//!   upsampled latents is moved to the mean and standard deviation of the
//!   same channel of the upsampler's *input* (unbiased std over `F × H × W`,
//!   `torch.std_mean`), then `lerp(upsampled, matched, factor)`;
//! - the tone map (`tone_map_compression_ratio > 0`, `tone_map_latents`):
//!   `x · (1 − 0.8·s·σ(4·s·(|x| − 1)))`, `s = 0.75 · ratio`
//!   ([`Backend::tone_map`]).
//!
//! Both work on denormalised latents (the upsampler's own space) and are off
//! by default, as in diffusers. The pipeline's `decode_timestep` /
//! `decode_noise_scale` act only on a VAE with `timestep_conditioning`;
//! LTX-2.5's has none, so they are not ported.

use ltx_core::{Error, Result, backend::Backend};

use crate::latent_upsampler::LatentUpsampler;
use crate::vae::Vol;

/// `LTX2LatentUpsamplePipeline.__call__`'s latent options.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct UpsampleOptions {
    /// AdaIN blend factor (diffusers: `[-10, 10]`, applied only when > 0).
    pub adain_factor: f32,
    /// Tone-map strength in `[0, 1]` (applied when > 0).
    pub tone_map_compression_ratio: f32,
}

impl UpsampleOptions {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// `check_inputs`'s rule.
    pub fn validate(&self) -> Result<()> {
        if !(0.0..=1.0).contains(&self.tone_map_compression_ratio) {
            return Err(Error::Config(format!(
                "tone_map_compression_ratio {} is outside [0, 1]",
                self.tone_map_compression_ratio
            )));
        }
        if !self.adain_factor.is_finite() {
            return Err(Error::Config("adain_factor is not finite".into()));
        }
        Ok(())
    }
}

/// Per-channel `(mean, unbiased std)` over `[c, inner]` (host, f64), as
/// `torch.std_mean(x[c], dim=None)`.
pub fn channel_std_mean(x: &[f32], c: usize, inner: usize) -> Vec<(f64, f64)> {
    (0..c)
        .map(|ci| {
            let v = &x[ci * inner..][..inner];
            let mean = v.iter().map(|&a| a as f64).sum::<f64>() / inner as f64;
            let ss = v.iter().map(|&a| (a as f64 - mean).powi(2)).sum::<f64>();
            let var = if inner > 1 {
                ss / (inner - 1) as f64
            } else {
                f64::NAN
            };
            (mean, var.sqrt())
        })
        .collect()
}

/// `adain_filter_latent(latents, reference, factor)` → a new buffer shaped
/// like `latents`. The statistics are taken on the host (one download of
/// each volume); the blend is one [`Backend::channel_affine`]:
/// `lerp(x, (x − μᵢ)/σᵢ·σᵣ + μᵣ, f) = x·(1 − f + f·σᵣ/σᵢ) + f·(μᵣ − μᵢ·σᵣ/σᵢ)`.
pub fn adain_filter<B: Backend>(
    be: &B,
    latents: &Vol<B>,
    reference: &Vol<B>,
    factor: f32,
) -> Result<Vol<B>> {
    if latents.c != reference.c {
        return Err(Error::Config(format!(
            "AdaIN: {} channels against a {}-channel reference",
            latents.c, reference.c
        )));
    }
    let c = latents.c;
    let (ni, nr) = (
        latents.t * latents.h * latents.w,
        reference.t * reference.h * reference.w,
    );
    let si = channel_std_mean(&be.download(&latents.buf)[..c * ni], c, ni);
    let sr = channel_std_mean(&be.download(&reference.buf)[..c * nr], c, nr);
    let f = factor as f64;
    let (mut scale, mut shift) = (Vec::with_capacity(c), Vec::with_capacity(c));
    for ((im, isd), (rm, rsd)) in si.iter().zip(&sr) {
        let a = rsd / isd;
        scale.push((1.0 - f + f * a) as f32);
        shift.push((f * (rm - im * a)) as f32);
    }
    let out = be.alloc(c * ni);
    // Activation buffers, not tables: `channel_affine` reads its scale and
    // shift in the backend's activation precision.
    be.channel_affine(
        &latents.buf,
        c,
        ni,
        &be.upload(&scale),
        Some(&be.upload(&shift)),
        &out,
    );
    Ok(Vol {
        buf: out,
        c,
        t: latents.t,
        h: latents.h,
        w: latents.w,
    })
}

/// The upsampler, then the options, on denormalised latents `x`: the latent
/// half of `LTX2LatentUpsamplePipeline.__call__` (`output_type="latent"`).
pub fn upsample<B: Backend>(
    be: &B,
    up: &LatentUpsampler<B>,
    x: &Vol<B>,
    opts: &UpsampleOptions,
) -> Result<Vol<B>> {
    opts.validate()?;
    let y = up.forward(be, x)?;
    let y = if opts.adain_factor > 0.0 {
        adain_filter(be, &y, x, opts.adain_factor)?
    } else {
        y
    };
    if opts.tone_map_compression_ratio > 0.0 {
        be.tone_map(&y.buf, y.len(), opts.tone_map_compression_ratio);
    }
    Ok(y)
}
