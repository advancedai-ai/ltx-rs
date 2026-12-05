//! `LTX2VideoDiffusionDecodePipeline` (diffusers 0.43.0
//! `pipelines/ltx2/pipeline_ltx2_diffusion_decode.py`): decodes LTX-2
//! latents with the [`DiffusionDecoder`].
//!
//! `denormalize` (default true) applies `latents · std / scaling + mean`
//! with the VAE's statistics when a VAE is loaded, else the decoder's own
//! `latents_mean` / `latents_std` buffers (the real checkpoint carries the
//! VAE's values); latents from an LTX-2 pipeline's `output_type="latent"`
//! (and [`crate::pipeline::Denoised`] after
//! [`crate::vae::VideoVae::denormalize`]) are already denormalised: pass
//! `denormalize = false`. The decoder samples its own pixel noise
//! (`randn_tensor` with the caller's generator); here it comes from
//! [`Rng`] seeded with [`DecodeOptions::seed`], or is supplied (parity).
//! The untiled decode only (`enable_tiling` is off by default).

use ltx_core::{Error, Result, backend::Backend, chain::Frames, rng::Rng};

use crate::{diffusion_decoder::DiffusionDecoder, pipeline::to_frames, vae::Vol};

#[derive(Debug, Clone)]
pub struct DecodeOptions {
    /// Apply the latent statistics first (the pipeline's `denormalize`).
    pub denormalize: bool,
    /// Stage-5 steps; `None` = the decoder config's (1 for LTX-2.5).
    pub steps: Option<usize>,
    /// Seed of the pixel noise.
    pub seed: u64,
    /// Replaces the [`Rng`] draw: `[3, F, H, W]` pixel noise.
    pub noise: Option<Vec<f32>>,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            denormalize: true,
            steps: None,
            seed: 0,
            noise: None,
        }
    }
}

/// Latent statistics `(mean, std, scaling_factor)`.
pub type LatentStats<'a> = (&'a [f32], &'a [f32], f32);

/// Decodes `latents` `[C, F, H, W]` to pixels `[3, F', H', W']` in about
/// [−1, 1]; `vae_stats` are the VAE's statistics when one is loaded.
pub fn decode<B: Backend>(
    be: &B,
    dec: &DiffusionDecoder<B>,
    vae_stats: Option<LatentStats<'_>>,
    latents: &Vol<B>,
    opts: &DecodeOptions,
) -> Result<Vol<B>> {
    let (f, h, w) = dec.cfg.pixel_dims(latents.t, latents.h, latents.w);
    let n = dec.cfg.out_channels * f * h * w;
    let noise = match &opts.noise {
        Some(x) if x.len() == n => x.clone(),
        Some(_) => {
            return Err(Error::Config(
                "diffusion decode: supplied noise has the wrong size".into(),
            ));
        }
        None => Rng::new(opts.seed).normal(n),
    };
    if !opts.denormalize {
        return dec.decode(be, latents, &noise, opts.steps);
    }
    let (mean, std, sf) =
        vae_stats.unwrap_or((&dec.latents_mean, &dec.latents_std, dec.cfg.scaling_factor));
    let c = latents.c;
    if mean.len() != c || std.len() != c {
        return Err(Error::Config(
            "diffusion decode: latent statistics of the wrong width".into(),
        ));
    }
    let scale = be.upload(&std.iter().map(|s| s / sf).collect::<Vec<_>>());
    let shift = be.upload(mean);
    let z = be.alloc(latents.len());
    be.channel_affine(
        &latents.buf,
        c,
        latents.t * latents.h * latents.w,
        &scale,
        Some(&shift),
        &z,
    );
    dec.decode(
        be,
        &Vol {
            buf: z,
            c,
            t: latents.t,
            h: latents.h,
            w: latents.w,
        },
        &noise,
        opts.steps,
    )
}

/// [`decode`] then `postprocess_video`: 8-bit RGB frames.
pub fn decode_frames<B: Backend>(
    be: &B,
    dec: &DiffusionDecoder<B>,
    vae_stats: Option<LatentStats<'_>>,
    latents: &Vol<B>,
    opts: &DecodeOptions,
) -> Result<Frames> {
    let px = decode(be, dec, vae_stats, latents, opts)?;
    Ok(to_frames(&be.download(&px.buf), px.t, px.h, px.w))
}
