//! `ltx dfr`: LTX-2.5's Diffusion Fidelity Rendering recipe (diffusers'
//! `LTX2DFRPipeline` + `LTX2DFRTemporalRefinePipeline` as the LTX-2 docs
//! compose them): stage 1 at half the canvas with keyframe slots, the ×2
//! spatial latent upsampler, stage 2 at the full canvas against the stage-1
//! reference, `--rounds` temporal refine rounds (each doubles frames and
//! fps), an optional `--epilogue` at twice the canvas, then the decode.

use crate::media;
use crate::run::{RunArgs, write_outputs};
use anyhow::{Context, Result, bail};
use ltx_core::{Backend, dfr, schedule};
use ltx_model::pipeline::FrameCondition;
use ltx_model::pipeline_dfr::{DfrRecipe, InterpolateTemporal, LatentResample, Noise};
use std::path::PathBuf;

#[derive(clap::Args, Clone)]
pub struct DfrArgs {
    #[command(flatten)]
    pub run: RunArgs,
    /// Condition frames: an image, a .y4m, or a directory of images
    /// (repeat the flag; `--cond-index` / `--cond-strength` pair up in order).
    #[arg(long)]
    pub cond: Vec<PathBuf>,
    /// Latent index of each condition (0 = the first frames, −1 the last).
    #[arg(long, allow_negative_numbers = true)]
    pub cond_index: Vec<isize>,
    #[arg(long)]
    pub cond_strength: Vec<f32>,
    /// Temporal refine rounds (each 2× frames and fps); needs the ×2
    /// temporal latent upsampler.
    #[arg(long, default_value_t = 0)]
    pub rounds: usize,
    /// A third, tiled spatial pass at twice the canvas (multiples of 128).
    #[arg(long)]
    pub epilogue: bool,
    /// Stand in a frame-interpolating stub for the temporal latent upsampler
    /// (not ported yet): exercises the rounds, not the model's output.
    #[arg(long)]
    pub temporal_stub: bool,
    /// Stage 1's ladder (distilled | stage2 | N).
    #[arg(long, default_value = "distilled")]
    pub stage1_sigmas: String,
    /// Stage 2's and the epilogue's ladder.
    #[arg(long, default_value = "stage2")]
    pub stage2_sigmas: String,
    /// The refine rounds' ladder (temporal = TEMPORAL_ROUND, or as above).
    #[arg(long, default_value = "temporal")]
    pub temporal_sigmas: String,
    /// The rounds' ancestral eta (> 0).
    #[arg(long, default_value_t = dfr::TEMPORAL_ANCESTRAL_ETA)]
    pub eta: f32,
}

fn ladder(s: &str) -> Result<Vec<f32>> {
    Ok(match s {
        "temporal" => schedule::TEMPORAL_ROUND.to_vec(),
        other => {
            let mut v = crate::parse_sigmas(other, 0)?.sigmas;
            // `Schedule` keeps the terminal 0; a DFR pass takes the ladder without it.
            if v.last() == Some(&0.0) {
                v.pop();
            }
            v
        }
    })
}

pub fn run<B: Backend>(be: &B, d: &DfrArgs) -> Result<()> {
    let a = &d.run;
    if a.transformer_dir.is_some() || a.steps.is_some() || a.sigmas.is_some() {
        bail!("dfr runs the distilled transformer on its own ladders (--stage1-sigmas / --stage2-sigmas / --temporal-sigmas)");
    }
    if a.guidance_scale.is_some() || a.stg_scale.is_some() || a.modality_scale.is_some() || a.audio_guidance_scale.is_some() {
        bail!("dfr's distilled passes run without guidance");
    }
    let (w, h, frames) = match a.synthetic {
        true => (a.width.unwrap_or(128), a.height.unwrap_or(128), a.frames.unwrap_or(41)),
        false => (a.width.unwrap_or(1216), a.height.unwrap_or(704), a.frames.unwrap_or(121)),
    };
    let temporal: Option<&dyn LatentResample<B>> = match (d.rounds, d.temporal_stub) {
        (0, _) => None,
        (_, true) => {
            eprintln!("temporal rounds use the interpolating stub, not the temporal latent upsampler");
            Some(&InterpolateTemporal)
        }
        (_, false) => bail!(
            "--rounds needs the ×2 temporal latent upsampler, which is not ported yet; --temporal-stub runs the path with a frame-interpolating stand-in"
        ),
    };
    let mut conditions = Vec::new();
    for (i, p) in d.cond.iter().enumerate() {
        let (imgs, _) = media::read_frames(p).with_context(|| format!("--cond {}", p.display()))?;
        conditions.push(FrameCondition {
            frames: media::to_frames(&imgs)?,
            index: d.cond_index.get(i).copied().unwrap_or(if i == 0 { 0 } else { -1 }),
            strength: d.cond_strength.get(i).copied().unwrap_or(1.0),
        });
    }
    let (s1, s2, st) = (ladder(&d.stage1_sigmas)?, ladder(&d.stage2_sigmas)?, ladder(&d.temporal_sigmas)?);
    let canvas = dfr::resolve_canvas(frames, 8)?;
    eprintln!(
        "dfr: stage 1 {}x{}, stage 2 {w}x{h}{}; {frames} frames on a {}-frame canvas, slots at {:?}; {} round(s) -> {} frames at {} fps",
        w / 2,
        h / 2,
        if d.epilogue { format!(", epilogue {}x{}", 2 * w, 2 * h) } else { String::new() },
        canvas.frames,
        canvas.positions,
        d.rounds,
        ((frames - 1) << d.rounds) + 1,
        a.fps * (1u32 << d.rounds) as f32,
    );
    let m = a.load_with(be, true, true)?;
    let up = m.upsampler.as_ref().context("latent upsampler not loaded")?;
    let t0 = std::time::Instant::now();
    let ctx = m.text.encode(be, &a.prompt)?;
    eprintln!("prompt encoded in {:.2}s", t0.elapsed().as_secs_f64());
    let recipe = DfrRecipe {
        width: w,
        height: h,
        num_frames: frames,
        frame_rate: a.fps,
        conditions: &conditions,
        temporal_rounds: d.rounds,
        epilogue: d.epilogue,
        stage1_sigmas: &s1,
        stage2_sigmas: &s2,
        temporal_sigmas: &st,
        eta: d.eta,
    };
    let mut noise = Noise::seeded(a.seed);
    let mut stage_t = std::time::Instant::now();
    let mut steps = 0usize;
    let out = m.pipeline.dfr_generate(
        be,
        &ctx,
        up,
        temporal,
        None,
        &recipe,
        &mut noise,
        &mut |s| {
            eprintln!("\n{s} (previous stage {:.1}s)", stage_t.elapsed().as_secs_f64());
            stage_t = std::time::Instant::now();
        },
        &mut || {
            steps += 1;
            eprint!("\rstep {steps}");
        },
    )?;
    eprintln!("total {:.1}s, {steps} DiT steps", t0.elapsed().as_secs_f64());
    let audio = if a.no_audio { None } else { out.audio.as_ref() };
    write_outputs(&a.out, &out.frames, out.fps, audio, out.sample_rate)
}
