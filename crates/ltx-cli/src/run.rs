//! `ltx generate` and `ltx chain`.

use crate::media;
use crate::models::{self, LoadArgs, Loaded};
use crate::{BackendKind, parse_sigmas};
use anyhow::{Context, Result, bail};
use ltx_core::{
    Backend,
    chain::{ChainConfig, ChainStats, Clip, ClipModel, Clock, Frames, run_chain},
    plan::Geometry,
    quant::WeightQuant,
    stitch::{Audio, ClipAudioStitcher},
};
use ltx_model::{
    connectors::TextContext,
    pipeline::{FrameCondition, Request, Stage2, Timings, two_stage_half},
};
use std::path::{Path, PathBuf};

#[derive(clap::Args, Clone)]
pub struct RunArgs {
    #[arg(long)]
    pub prompt: String,
    #[arg(long, value_enum, default_value = "auto")]
    pub backend: BackendKind,
    /// The `Lightricks/LTX-2.5-Diffusers` download (transformer/, vae/,
    /// audio_vae/, vocoder/, connectors/, text_encoder/, tokenizer/).
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    /// The tiny configs on synthetic weights: the whole path, no download,
    /// noise for output.
    #[arg(long)]
    pub synthetic: bool,
    /// native | int8 | int4 | mxfp8 for the DiT's block linears.
    #[arg(long, default_value = "native")]
    pub weights: String,
    #[arg(long)]
    pub width: Option<usize>,
    #[arg(long)]
    pub height: Option<usize>,
    /// Pixel frames, 8k + 1.
    #[arg(long)]
    pub frames: Option<usize>,
    #[arg(long, default_value_t = 24.0)]
    pub fps: f32,
    #[arg(long, default_value = "distilled")]
    pub sigmas: String,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Video only.
    #[arg(long)]
    pub no_audio: bool,
    /// Writes `<out>.y4m` and `<out>.wav`.
    #[arg(long, default_value = "out")]
    pub out: PathBuf,
}

impl RunArgs {
    /// The recipe's 832×480×121, or a canvas the tiny VAE can hold.
    fn geometry(&self) -> Result<Geometry> {
        self.geometry_for(false)
    }

    /// With `two_stage`, the model card's two-stage canvas 896×512 (stage 1
    /// at 448×256), or 128×128 on the tiny stack.
    fn geometry_for(&self, two_stage: bool) -> Result<Geometry> {
        let (w, h, f) = match (self.synthetic, two_stage) {
            (true, false) => (64, 64, 17),
            (true, true) => (128, 128, 17),
            (false, false) => (832, 480, 121),
            (false, true) => (896, 512, 121),
        };
        Ok(Geometry::new(
            self.width.unwrap_or(w),
            self.height.unwrap_or(h),
            self.frames.unwrap_or(f),
            self.fps,
        )?)
    }

    fn load<B: Backend>(&self, be: &B, encoder: bool) -> Result<Loaded<B>> {
        self.load_with(be, encoder, false)
    }

    fn load_with<B: Backend>(&self, be: &B, encoder: bool, upsampler: bool) -> Result<Loaded<B>> {
        let quant = match self.weights.as_str() {
            "native" => WeightQuant::Native,
            other => other.parse().map_err(|e| anyhow::anyhow!("--weights {other}: {e}"))?,
        };
        models::load(
            be,
            &LoadArgs {
                model_dir: self.model_dir.clone(),
                synthetic: self.synthetic,
                quant,
                audio: !self.no_audio,
                encoder,
                upsampler,
            },
        )
    }
}

fn path_with(out: &Path, ext: &str) -> PathBuf {
    let mut p = out.as_os_str().to_owned();
    p.push(ext);
    PathBuf::from(p)
}

fn write_outputs(out: &Path, frames: &Frames, fps: f32, audio: Option<&Audio>, rate: usize) -> Result<()> {
    let y = path_with(out, ".y4m");
    media::write_y4m(&y, frames.t, frames.w, frames.h, &frames.data, fps.round() as u32)?;
    eprintln!("wrote {} ({} frames {}x{})", y.display(), frames.t, frames.w, frames.h);
    if let Some(a) = audio {
        let w = path_with(out, ".wav");
        media::write_audio(&w, a, rate as u32)?;
        eprintln!("wrote {} ({:.2} s at {rate} Hz)", w.display(), a.samples() as f64 / rate as f64);
    }
    Ok(())
}

fn report(t: &Timings) {
    let denoise: f64 = t.steps_s.iter().sum();
    eprintln!(
        "condition encode {:.2}s, denoise {:.2}s ({} steps, {:.2}s/step), decode {:.2}s, audio {:.2}s",
        t.encode_s,
        denoise,
        t.steps_s.len(),
        denoise / t.steps_s.len().max(1) as f64,
        t.decode_s,
        t.audio_s
    );
    if t.upsample_s > 0.0 {
        eprintln!("latent upsample {:.2}s", t.upsample_s);
    }
}

/// The model card's two-stage recipe: stage 1 at half the canvas with
/// `--sigmas`, the ×2 latent upsampler, stage 2 at the full canvas with
/// `stage2_sigmas` (default the card's STAGE_2 tail).
pub fn generate_two_stage<B: Backend>(be: &B, a: &RunArgs, stage2_sigmas: &str) -> Result<()> {
    let g = a.geometry_for(true)?;
    let half = two_stage_half(&g)?;
    eprintln!(
        "two-stage: stage 1 at {}x{}, stage 2 at {}x{}",
        half.width, half.height, g.width, g.height
    );
    let m = a.load_with(be, false, true)?;
    let up = m.upsampler.as_ref().context("latent upsampler not loaded")?;
    let t0 = std::time::Instant::now();
    let ctx = m.text.encode(be, &a.prompt)?;
    eprintln!("prompt encoded in {:.2}s", t0.elapsed().as_secs_f64());
    let req = Request {
        geometry: g,
        schedule: parse_sigmas(&a.sigmas)?,
        seed: a.seed,
        conditions: vec![],
        audio: !a.no_audio,
        noise: None,
    };
    let stage2 = Stage2 {
        schedule: parse_sigmas(stage2_sigmas)?,
        noise: None,
    };
    let mut t = Timings::default();
    let out = m
        .pipeline
        .generate_two_stage(be, &ctx, up, &req, &stage2, &mut t, &mut |i, n| eprint!("\rstep {i}/{n}"))?;
    eprintln!();
    report(&t);
    write_outputs(&a.out, &out.frames, g.fps, out.audio.as_ref(), out.sample_rate)
}

pub fn generate<B: Backend>(be: &B, a: &RunArgs, cond: Option<&Path>, index: isize, strength: f32) -> Result<()> {
    let g = a.geometry()?;
    let conditions = match cond {
        Some(p) => {
            let (imgs, _) = media::read_frames(p)?;
            vec![FrameCondition {
                frames: media::to_frames(&imgs)?,
                index,
                strength,
            }]
        }
        None => vec![],
    };
    let m = a.load(be, !conditions.is_empty())?;
    let t0 = std::time::Instant::now();
    let ctx = m.text.encode(be, &a.prompt)?;
    eprintln!("prompt encoded in {:.2}s", t0.elapsed().as_secs_f64());
    let req = Request {
        geometry: g,
        schedule: parse_sigmas(&a.sigmas)?,
        seed: a.seed,
        conditions,
        audio: !a.no_audio,
        noise: None,
    };
    let mut t = Timings::default();
    let out = m.pipeline.generate(be, &ctx, &req, &mut t, &mut |i, n| eprint!("\rstep {i}/{n}"))?;
    eprintln!();
    report(&t);
    write_outputs(&a.out, &out.frames, g.fps, out.audio.as_ref(), out.sample_rate)
}

/// A clip model over the loaded pipeline; prompts are encoded once each.
struct PipelineClips<'a, B: Backend> {
    be: &'a B,
    m: &'a Loaded<B>,
    a: &'a RunArgs,
    g: Geometry,
    overlap: usize,
    cache: Vec<(String, TextContext<B>)>,
    sample_rate: usize,
}

impl<B: Backend> ClipModel for PipelineClips<'_, B> {
    fn generate(&mut self, prompt: &str, cond: Option<&Frames>, clip: usize) -> ltx_core::Result<Clip> {
        if !self.cache.iter().any(|(p, _)| p == prompt) {
            let ctx = self
                .m
                .text
                .encode(self.be, prompt)
                .map_err(|e| ltx_core::Error::Msg(format!("{e:#}")))?;
            self.cache.push((prompt.to_string(), ctx));
        }
        let ctx = &self.cache.iter().find(|(p, _)| p == prompt).expect("cached").1;
        let req = Request {
            geometry: self.g,
            schedule: parse_sigmas(&self.a.sigmas).map_err(|e| ltx_core::Error::Msg(format!("{e:#}")))?,
            // strobe: LTX25_SEED + clip index.
            seed: self.a.seed + clip as u64,
            conditions: cond
                .map(|f| FrameCondition {
                    frames: f.clone(),
                    index: 0,
                    strength: 1.0,
                })
                .into_iter()
                .collect(),
            audio: !self.a.no_audio,
            noise: None,
        };
        debug_assert!(cond.is_none_or(|f| f.t == self.overlap));
        let mut t = Timings::default();
        let out = self.m.pipeline.generate(self.be, ctx, &req, &mut t, &mut |_, _| {})?;
        eprint!("clip {clip}: ");
        report(&t);
        self.sample_rate = out.sample_rate;
        Ok(Clip {
            frames: out.frames,
            audio: out.audio,
        })
    }
}

/// Offline: real time for the stats, never a pacing wait.
struct NoWait(std::time::Instant);

impl Clock for NoWait {
    fn now(&mut self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }
    fn sleep(&mut self, _: f64) {}
}

pub fn chain<B: Backend>(be: &B, a: &RunArgs, clips: usize, overlap: usize, next: &[String]) -> Result<()> {
    let g = a.geometry()?;
    if overlap >= g.frames {
        bail!("--overlap {overlap} must be shorter than the clip ({} frames)", g.frames);
    }
    if !a.no_audio && g.frames < 2 * overlap {
        bail!(
            "a {}-frame clip is shorter than two {overlap}-frame overlaps: the audio seams cannot stay in sync (use more --frames or --no-audio)",
            g.frames
        );
    }
    let m = a.load(be, true)?;
    let mut model = PipelineClips {
        be,
        m: &m,
        a,
        g,
        overlap,
        cache: vec![],
        sample_rate: 0,
    };
    let fps = g.fps.round() as usize;
    let sr = if a.synthetic { 48_000 } else { ltx_core::plan::AUDIO_SAMPLE_RATE };
    let mut stitcher = (!a.no_audio)
        .then(|| ClipAudioStitcher::new(sr, fps, overlap))
        .transpose()
        .context("audio stitcher")?;
    let mut chunks = Vec::new();
    let mut stats = ChainStats::default();
    let prompts: Vec<String> = std::iter::once(a.prompt.clone()).chain(next.iter().cloned()).collect();
    let mut k = 0usize;
    let done = std::cell::Cell::new(0usize);
    let cfg = ChainConfig {
        overlap_frames: overlap,
        frame_rate: g.fps as f64,
        lead_s: f64::INFINITY,
    };
    run_chain(
        &mut model,
        &mut || {
            let p = prompts[k.min(prompts.len() - 1)].clone();
            k += 1;
            p
        },
        &mut |c| {
            done.set(done.get() + 1);
            chunks.push(c)
        },
        &mut || done.get() >= clips,
        &cfg,
        &mut stats,
        &mut NoWait(std::time::Instant::now()),
        stitcher.as_mut(),
    )?;
    // One video, one soundtrack (+ the stitcher's held-back tail).
    let (h, w) = (chunks[0].frames.h, chunks[0].frames.w);
    let mut data = Vec::new();
    for c in &chunks {
        data.extend_from_slice(&c.frames.data);
    }
    let frames = Frames::new(data.len() / (h * w * 3), h, w, data);
    let mut audio: Option<Audio> = None;
    for c in &chunks {
        if let Some(x) = &c.audio {
            audio = Some(match audio {
                Some(acc) => acc.concat(x),
                None => x.clone(),
            });
        }
    }
    if let (Some(acc), Some(st)) = (audio.as_mut(), stitcher.as_mut())
        && let Some(tail) = st.flush()
    {
        *acc = acc.concat(&tail);
    }
    let new = g.frames - overlap;
    eprintln!(
        "{} clips, {} frames ({:.2} s); steady RTF {:?}",
        stats.clips,
        stats.frames_emitted,
        stats.frames_emitted as f64 / g.fps as f64,
        stats.steady_rtf(new, g.fps as f64, false)
    );
    write_outputs(&a.out, &frames, g.fps, audio.as_ref(), model.sample_rate.max(1))
}
