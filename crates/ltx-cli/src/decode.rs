//! LTX-2.5's diffusion video decoder from the CLI: `ltx decode` (a
//! `LTX_DUMP` file's final latents, decoded without the DiT) and `ltx
//! generate --diffusion-decode` (the clip's latents decoded by it instead of
//! the VAE decoder); plus the latent-upsample options of `--two-stage`.

use crate::BackendKind;
use crate::run::{RunArgs, write_outputs};
use anyhow::{Context, Result, bail};
use ltx_core::{
    Backend,
    weights::{SafetensorsDir, Synthetic, WeightSource},
};
use ltx_model::{
    diffusion_decoder::{DiffusionDecoder, DiffusionDecoderConfig},
    pipeline::{Denoised, Pipeline, to_frames},
    pipeline_decode::{self, DecodeOptions},
    pipeline_upsample::UpsampleOptions,
    vae::{VaeConfig, VideoVae, Vol},
};
use std::path::{Path, PathBuf};

/// `generate` flags of the diffusion decoder and of the two-stage
/// recipe's latent upsample.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct DecoderArgs {
    /// Decode the video with the diffusion decoder (`diffusion_decoder/`,
    /// `LTX2VideoDiffusionDecodePipeline`) instead of the VAE decoder.
    #[arg(long)]
    pub diffusion_decode: bool,
    /// The diffusion decoder's directory (default
    /// `<model-dir>/diffusion_decoder`).
    #[arg(long)]
    pub diffusion_decoder: Option<PathBuf>,
    /// Its denoising steps (default the config's: 1, x0).
    #[arg(long)]
    pub decode_steps: Option<usize>,
    /// Seed of its pixel noise (default `--seed`).
    #[arg(long)]
    pub decode_seed: Option<u64>,
    /// `--two-stage`: the latent-upsample pipeline's `adain_factor`
    /// (0 = off, the default).
    #[arg(long, default_value_t = 0.0)]
    pub adain_factor: f32,
    /// `--two-stage`: its `tone_map_compression_ratio` (0 = off).
    #[arg(long, default_value_t = 0.0)]
    pub tone_map: f32,
}

impl DecoderArgs {
    pub fn upsample_options(&self) -> Result<UpsampleOptions> {
        let o = UpsampleOptions {
            adain_factor: self.adain_factor,
            tone_map_compression_ratio: self.tone_map,
        };
        o.validate()?;
        Ok(o)
    }
}

/// The tiny decoder on synthetic weights (patch 4: the 32× spatial / 8×
/// temporal mapping of the tiny VAE, so a synthetic clip keeps its canvas).
fn synthetic_config() -> DiffusionDecoderConfig {
    DiffusionDecoderConfig {
        patch: 4,
        ..DiffusionDecoderConfig::tiny()
    }
}

pub fn load_decoder<B: Backend>(
    be: &B,
    dir: Option<&Path>,
    synthetic: bool,
) -> Result<DiffusionDecoder<B>> {
    if synthetic {
        return Ok(DiffusionDecoder::load(
            be,
            synthetic_config(),
            &Synthetic { seed: 13 },
        )?);
    }
    let dir =
        dir.context("the diffusion decoder needs --diffusion-decoder <dir> or --model-dir")?;
    let t0 = std::time::Instant::now();
    let cfg = std::fs::read_to_string(dir.join("config.json"))
        .with_context(|| format!("{}/config.json", dir.display()))?;
    let cfg = DiffusionDecoderConfig::from_json(&serde_json::from_str(&cfg)?)?;
    let src = SafetensorsDir::open(dir).with_context(|| format!("open {}", dir.display()))?;
    let dec = DiffusionDecoder::load(be, cfg, &src)?;
    eprintln!(
        "diffusion decoder ({}) loaded in {:.1}s",
        dir.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(dec)
}

/// A denoised clip's video through the diffusion decoder (latents are
/// normalised: the VAE's statistics denormalise them, as the LTX-2
/// pipelines' `output_type="latent"` path does before handing them over).
pub fn decode_denoised<B: Backend>(
    be: &B,
    p: &Pipeline<B>,
    dec: &DiffusionDecoder<B>,
    d: &Denoised,
    opts: &DecodeOptions,
) -> Result<ltx_core::chain::Frames> {
    let lc = p.dit.cfg.in_channels;
    let (lf, lh, lw) = d.latent;
    let rows = be.upload(&d.latents[..d.base_tokens * lc]);
    let z = be.alloc(lc * d.base_tokens);
    be.unpatchify(&rows, 0, lc, 0, lc, lf, lh, lw, (1, 1, 1), &z);
    let v = &p.vae;
    let stats = Some((
        &v.latents_mean[..],
        &v.latents_std[..],
        v.cfg.scaling_factor,
    ));
    let lat = Vol {
        buf: z,
        c: lc,
        t: lf,
        h: lh,
        w: lw,
    };
    Ok(pipeline_decode::decode_frames(
        be,
        dec,
        stats,
        &lat,
        &DecodeOptions {
            denormalize: true,
            ..opts.clone()
        },
    )?)
}

impl DecoderArgs {
    pub fn options(&self, seed: u64) -> DecodeOptions {
        DecodeOptions {
            denormalize: true,
            steps: self.decode_steps,
            seed: self.decode_seed.unwrap_or(seed),
            noise: None,
        }
    }

    pub fn load<B: Backend>(&self, be: &B, run: &RunArgs) -> Result<DiffusionDecoder<B>> {
        let dir = self
            .diffusion_decoder
            .clone()
            .or_else(|| {
                crate::models::component_dir(
                    run.model_dir.as_deref(),
                    run.extras_dir.as_deref(),
                    "diffusion_decoder",
                )
            })
            .or_else(|| run.model_dir.as_ref().map(|m| m.join("diffusion_decoder")));
        load_decoder(be, dir.as_deref(), run.synthetic)
    }
}

/// `ltx decode`: an `LTX_DUMP` file's final video latents through the
/// diffusion decoder (no DiT, no text encoder).
#[derive(clap::Args, Clone, Debug)]
pub struct DecodeArgs {
    #[arg(long, value_enum, default_value = "auto")]
    pub backend: BackendKind,
    /// The dump (`LTX_DUMP=<file> ltx generate …`): `final_video` + the
    /// `latent` dims; its latents are normalised.
    #[arg(long)]
    pub dump: PathBuf,
    /// The diffusion decoder's directory (`diffusion_decoder/`).
    #[arg(long, required_unless_present = "synthetic")]
    pub decoder: Option<PathBuf>,
    /// The tiny decoder on synthetic weights (a dump of `generate
    /// --synthetic`).
    #[arg(long)]
    pub synthetic: bool,
    /// The VAE whose statistics denormalise the latents (the pipeline's
    /// `vae`); default the decoder's own `latents_mean` / `latents_std`.
    #[arg(long)]
    pub vae: Option<PathBuf>,
    /// The latents are already denormalised.
    #[arg(long)]
    pub no_denormalize: bool,
    #[arg(long)]
    pub steps: Option<usize>,
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    #[arg(long, default_value_t = 24.0)]
    pub fps: f32,
    /// Writes `<out>.y4m`.
    #[arg(long, default_value = "decoded")]
    pub out: PathBuf,
}

pub fn decode_dump<B: Backend>(be: &B, a: &DecodeArgs) -> Result<()> {
    let d = SafetensorsDir::open(&a.dump).with_context(|| format!("open {}", a.dump.display()))?;
    let lat: Vec<usize> = d
        .metadata("latent")
        .context("dump without latent dims")?
        .split(',')
        .map(|v| v.parse())
        .collect::<std::result::Result<_, _>>()?;
    let [lf, lh, lw] = lat[..] else {
        bail!("dump latent dims: {lat:?}")
    };
    let s = d.shape("final_video")?;
    let lc = s[1];
    let dec = load_decoder(be, a.decoder.as_deref(), a.synthetic)?;
    let vae = match &a.vae {
        Some(dir) => {
            let cfg = VaeConfig::from_json(&std::fs::read_to_string(dir.join("config.json"))?)?;
            Some(VideoVae::load(
                be,
                cfg,
                &SafetensorsDir::open(dir)?,
                false,
                false,
            )?)
        }
        None => None,
    };
    let rows = be.upload(&d.get("final_video", &s)?[..lf * lh * lw * lc]);
    let z = be.alloc(lc * lf * lh * lw);
    be.unpatchify(&rows, 0, lc, 0, lc, lf, lh, lw, (1, 1, 1), &z);
    let stats = vae.as_ref().map(|v| {
        (
            &v.latents_mean[..],
            &v.latents_std[..],
            v.cfg.scaling_factor,
        )
    });
    let opts = DecodeOptions {
        denormalize: !a.no_denormalize,
        steps: a.steps,
        seed: a.seed,
        noise: None,
    };
    be.sync();
    let t0 = std::time::Instant::now();
    let px = pipeline_decode::decode(
        be,
        &dec,
        stats,
        &Vol {
            buf: z,
            c: lc,
            t: lf,
            h: lh,
            w: lw,
        },
        &opts,
    )?;
    be.sync();
    eprintln!(
        "{}: diffusion decode {:.2}s -> {:?}",
        be.name(),
        t0.elapsed().as_secs_f64(),
        [px.c, px.t, px.h, px.w]
    );
    let frames = to_frames(&be.download(&px.buf), px.t, px.h, px.w);
    write_outputs(&a.out, &frames, a.fps, None, 0)
}
