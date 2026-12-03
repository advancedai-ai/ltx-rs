//! `ltx`: LTX-2.5 on CPU, WebGPU or CUDA.

use anyhow::{Context, Result, anyhow, bail};
use clap::{Parser, Subcommand, ValueEnum};
use ltx_core::{
    Backend,
    plan::{Condition, ConditionPlan, Geometry},
    schedule::{self, Schedule},
};
use std::path::{Path, PathBuf};

#[allow(dead_code)]
mod media;
mod models;
mod run;

#[derive(Parser)]
#[command(name = "ltx", about = "LTX-2.5 video + audio generation on CPU, WebGPU or CUDA")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Debug)]
pub(crate) enum BackendKind {
    /// CUDA when built in and a device is present, else WebGPU, else the CPU.
    Auto,
    Cpu,
    Wgpu,
    Cuda,
}

#[derive(Subcommand)]
enum Cmd {
    /// Every op (and the tiny models) on a backend against the CPU reference.
    Check {
        #[arg(long, value_enum, default_value = "auto")]
        backend: BackendKind,
        /// Op cases only (fast).
        #[arg(long)]
        ops: bool,
        /// Write the results as JSON.
        #[arg(long)]
        report: Option<PathBuf>,
        /// Run WebGPU on a software adapter (lavapipe) anyway.
        #[arg(long)]
        allow_software: bool,
    },
    /// What a request becomes: latent shapes, token counts, audio length,
    /// the sigma ladder and, for a chain, the continuation's conditioning.
    Plan {
        #[arg(long, default_value_t = 832)]
        width: usize,
        #[arg(long, default_value_t = 480)]
        height: usize,
        /// Pixel frames, 8k + 1.
        #[arg(long, default_value_t = 121)]
        frames: usize,
        #[arg(long, default_value_t = 24.0)]
        fps: f32,
        /// Frames a chained continuation is conditioned on (8k + 1; 0 = a
        /// first clip).
        #[arg(long, default_value_t = 0)]
        overlap: usize,
        /// distilled | stage2 | N (the linspace ladder of N steps).
        #[arg(long, default_value = "distilled")]
        sigmas: String,
        #[arg(long)]
        json: bool,
    },
    /// One clip from a prompt (optionally conditioned on frames).
    Generate {
        #[command(flatten)]
        run: run::RunArgs,
        /// Condition frames: an image, a .y4m, or a directory of images.
        #[arg(long)]
        cond: Option<PathBuf>,
        /// Latent index of the condition (0 = the first frames).
        #[arg(long, default_value_t = 0, allow_negative_numbers = true)]
        cond_index: isize,
        #[arg(long, default_value_t = 1.0)]
        cond_strength: f32,
        /// The model card's two-stage recipe: stage 1 at half the width and
        /// height (each half a multiple of 32; default canvas 896×512),
        /// `latent_upsampler/` ×2, then `--stage2-sigmas` at the full canvas.
        #[arg(long)]
        two_stage: bool,
        /// Stage 2's ladder (distilled | stage2 | N).
        #[arg(long, default_value = "stage2")]
        stage2_sigmas: String,
    },
    /// strobe's chained stream offline: back-to-back clips, each after the
    /// first conditioned on the previous clip's last `--overlap` frames,
    /// stitched into one video with level-matched, crossfaded audio.
    Chain {
        #[command(flatten)]
        run: run::RunArgs,
        #[arg(long, default_value_t = 3)]
        clips: usize,
        /// 8k + 1 frames of overlap.
        #[arg(long, default_value_t = 9)]
        overlap: usize,
        /// Prompts for later clips, applied at the clip boundary (repeat the
        /// flag; the last one holds).
        #[arg(long = "next-prompt")]
        next_prompts: Vec<String>,
    },
}

/// Run `body` with the selected backend; an explicit choice never falls back.
macro_rules! with_backend {
    ($kind:expr, |$be:ident| $body:expr) => {{
        match resolve($kind) {
            BackendKind::Auto => unreachable!(),
            BackendKind::Cpu => {
                let $be = ltx_cpu::Cpu;
                $body
            }
            BackendKind::Wgpu => {
                #[cfg(feature = "wgpu")]
                {
                    let $be = ltx_wgpu::Wgpu::new().map_err(|e| anyhow!("{e}"))?;
                    if $be.is_software() && !allow_software() {
                        bail!(
                            "WebGPU found only a software rasterizer ({}): the GPU's Vulkan/DX12/Metal driver did not load. \
                             Fix the driver, or set LTX_ALLOW_SOFTWARE=1 to run on the CPU rasterizer anyway",
                            $be.adapter_info().name
                        );
                    }
                    $body
                }
                #[cfg(not(feature = "wgpu"))]
                {
                    bail!("built without WebGPU: cargo build --release --features wgpu")
                }
            }
            BackendKind::Cuda => {
                #[cfg(any(feature = "cuda", feature = "cuda-13"))]
                {
                    let $be = ltx_cuda::Cuda::new(0).map_err(|e| anyhow!("{e}"))?;
                    $body
                }
                #[cfg(not(any(feature = "cuda", feature = "cuda-13")))]
                {
                    bail!("built without CUDA: cargo build --release --features cuda")
                }
            }
        }
    }};
}

static ALLOW_SW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
fn allow_software() -> bool {
    std::env::var("LTX_ALLOW_SOFTWARE").is_ok_and(|v| v == "1")
        || ALLOW_SW.load(std::sync::atomic::Ordering::Relaxed)
}

/// `auto`: the first backend that initialises of CUDA (if built in),
/// WebGPU (if built in), the CPU.
fn resolve(kind: BackendKind) -> BackendKind {
    if kind != BackendKind::Auto {
        return kind;
    }
    #[cfg(any(feature = "cuda", feature = "cuda-13"))]
    if ltx_cuda::Cuda::new(0).is_ok() {
        return BackendKind::Cuda;
    }
    #[cfg(feature = "wgpu")]
    if ltx_wgpu::Wgpu::new().is_ok_and(|w| !w.is_software() || allow_software()) {
        return BackendKind::Wgpu;
    }
    BackendKind::Cpu
}

fn check<B: Backend>(be: &B, kind: BackendKind, ops_only: bool, report: Option<&Path>) -> Result<()> {
    println!("{}", be.name());
    // bf16 activations on CUDA: ~3 significant digits per op; f16 weight
    // storage on WebGPU: ~3 digits in the partial sums.
    let tol = match kind {
        BackendKind::Cuda => 3e-2,
        BackendKind::Wgpu => 1e-2,
        _ => 2e-3,
    };
    let res = if ops_only {
        ltx_model::check::run_ops(be, tol)
    } else {
        ltx_model::check::run_all(be, tol)
    };
    let mut bad = 0;
    for r in &res {
        println!("{:<52} rel {:.2e}  {}", r.name, r.rel_err, if r.ok { "ok" } else { "FAIL" });
        bad += (!r.ok) as usize;
    }
    if let Some(p) = report {
        let cases: Vec<_> = res
            .iter()
            .map(|r| serde_json::json!({"name": r.name, "rel_err": r.rel_err, "ok": r.ok}))
            .collect();
        let v = serde_json::json!({
            "backend": be.name(), "tolerance": tol, "passed": res.len() - bad,
            "total": res.len(), "cases": cases,
        });
        std::fs::write(p, serde_json::to_vec_pretty(&v)?).with_context(|| format!("write {}", p.display()))?;
    }
    if bad > 0 {
        bail!("{bad} of {} checks failed (tolerance {tol:e})", res.len());
    }
    println!("all {} checks pass (tolerance {tol:e})", res.len());
    Ok(())
}

pub(crate) fn parse_sigmas(s: &str) -> Result<Schedule> {
    Ok(match s {
        "distilled" => Schedule::distilled(),
        "stage2" => Schedule::from_sigmas(&schedule::STAGE_2)?,
        n => Schedule::linear(n.parse().map_err(|_| anyhow!("--sigmas: distilled | stage2 | N, got {n}"))?)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan(width: usize, height: usize, frames: usize, fps: f32, overlap: usize, sigmas: &str, json: bool) -> Result<()> {
    let g = Geometry::new(width, height, frames, fps)?;
    let sched = parse_sigmas(sigmas)?;
    let conds: Vec<Condition> = if overlap > 0 {
        vec![Condition {
            frames: overlap,
            index: 0,
            strength: 1.0,
        }]
    } else {
        vec![]
    };
    let cp = ConditionPlan::new(&g, &conds)?;
    let (lf, lh, lw) = g.latent();
    let clean = cp.mask.iter().filter(|&&m| m == 1.0).count();
    let new_frames = frames - cp.conditions.first().map_or(0, |c| c.pixel_frames);
    if json {
        let v = serde_json::json!({
            "geometry": {"width": width, "height": height, "frames": frames, "fps": fps,
                          "duration_s": g.duration_s()},
            "video_latent": [128, lf, lh, lw],
            "video_tokens": cp.tokens(),
            "clean_tokens": clean,
            "audio_latent": [8, g.audio_frames(), 16],
            "audio_tokens": g.audio_frames(),
            "audio_samples_48k": g.audio_frames() as f64 / 25.0 * 48000.0,
            "sigmas": sched.sigmas,
            "new_frames": new_frames,
        });
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(());
    }
    println!("canvas         {width}x{height}, {frames} frames at {fps} fps ({:.3} s)", g.duration_s());
    println!("video latent   [128, {lf}, {lh}, {lw}] -> {} tokens", g.video_tokens());
    if let Some(c) = cp.conditions.first() {
        println!(
            "condition      {} frames at latent 0 -> {} latent frames, {clean} clean tokens (timestep 0)",
            c.pixel_frames, c.latent_frames
        );
    }
    println!("new frames     {new_frames}");
    println!("audio latent   [8, {}, 16] -> {} tokens of 128", g.audio_frames(), g.audio_frames());
    println!("sigmas         {:?} ({} steps)", sched.sigmas, sched.steps());
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Check {
            backend,
            ops,
            report,
            allow_software,
        } => {
            ALLOW_SW.store(allow_software, std::sync::atomic::Ordering::Relaxed);
            let kind = resolve(backend);
            with_backend!(kind, |be| check(&be, kind, ops, report.as_deref()))
        }
        Cmd::Plan {
            width,
            height,
            frames,
            fps,
            overlap,
            sigmas,
            json,
        } => plan(width, height, frames, fps, overlap, &sigmas, json),
        Cmd::Generate {
            run,
            cond,
            cond_index,
            cond_strength,
            two_stage,
            stage2_sigmas,
        } => {
            let kind = resolve(run.backend);
            if two_stage {
                if cond.is_some() {
                    bail!("--two-stage takes no --cond (frame conditions are not ported for it)");
                }
                with_backend!(kind, |be| run::generate_two_stage(&be, &run, &stage2_sigmas))
            } else {
                with_backend!(kind, |be| run::generate(&be, &run, cond.as_deref(), cond_index, cond_strength))
            }
        }
        Cmd::Chain {
            run,
            clips,
            overlap,
            next_prompts,
        } => {
            let kind = resolve(run.backend);
            with_backend!(kind, |be| run::chain(&be, &run, clips, overlap, &next_prompts))
        }
    }
}
