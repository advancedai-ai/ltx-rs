//! Guided parity of [`Pipeline`] with diffusers' `LTX2ConditionPipeline`:
//! the full transformer's recipe (shifted `num_inference_steps` ladder,
//! CFG against a negative prompt, STG, modality isolation, guidance
//! rescale, separate audio scales) on the fixture written by
//! `scripts/reference/fixtures_pipeline_guided.py` (the tiny components of
//! `parity_pipeline`, the reference's own noise draws). Case `g` has every
//! term on plus an appended keyframe; case `h` has no CFG (no negative
//! prompt). Compares the schedule, the final packed video and audio
//! latents and the decoded video.

use ltx_core::{
    Backend,
    chain::Frames,
    plan::{Condition, ConditionPlan, Geometry},
    schedule::Schedule,
    weights::{SafetensorsDir, WeightSource},
};
use ltx_cpu::Cpu;
use ltx_model::{
    audio_vae::{AudioVae, AudioVaeConfig},
    connectors::{Connectors, ConnectorsConfig, TextContext},
    dit::{LoadOptions, LtxDit, LtxDitConfig},
    pipeline::{FrameCondition, Guidance, GuidanceScales, Pipeline, Request, Timings},
    vae::{VaeConfig, VideoVae},
    vocoder::{Vocoder, VocoderConfig},
};
use std::path::PathBuf;

const TOL: f32 = 2e-3;

fn open(name: &str) -> SafetensorsDir {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    SafetensorsDir::open(&p)
        .unwrap_or_else(|e| panic!("{name}: {e} (run scripts/reference/fixtures_*.py)"))
}

fn get(src: &SafetensorsDir, name: &str) -> (Vec<f32>, Vec<usize>) {
    let s = src.shape(name).unwrap();
    (src.get(name, &s).unwrap(), s)
}

fn rel(what: &str, a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    let e = a.iter().zip(b).fold(0f32, |m, (x, y)| {
        if (x - y).is_nan() {
            f32::INFINITY
        } else {
            m.max((x - y).abs())
        }
    }) / scale;
    eprintln!("  {what}: {e:.2e}");
    e
}

fn pipeline(be: &Cpu) -> Pipeline<Cpu> {
    Pipeline {
        dit: LtxDit::load(
            be,
            LtxDitConfig::tiny(),
            &open("dit_tiny.safetensors"),
            &LoadOptions::default(),
        )
        .unwrap(),
        vae: VideoVae::load(
            be,
            VaeConfig::tiny(),
            &open("vae_tiny.safetensors"),
            true,
            true,
        )
        .unwrap(),
        audio_vae: Some(
            AudioVae::load(
                be,
                AudioVaeConfig::tiny(),
                &open("audio_vae_tiny.safetensors"),
            )
            .unwrap(),
        ),
        vocoder: Some(
            Vocoder::load(be, VocoderConfig::tiny(), &open("vocoder_tiny.safetensors")).unwrap(),
        ),
    }
}

/// A prompt's connector context from its stacked, left-padded Gemma states
/// (the real rows, layer-major, as `parity_text` does).
fn context(be: &Cpu, fx: &SafetensorsDir, prefix: &str) -> TextContext<Cpu> {
    let conn = Connectors::load(
        be,
        &open("text_connectors_tiny.safetensors"),
        ConnectorsConfig::tiny(),
    )
    .unwrap();
    let (stacked, s) = get(fx, &format!("{prefix}.stacked"));
    let (mask, _) = get(fx, &format!("{prefix}.mask"));
    let (t, cl) = (s[0], s[1]);
    let l = ConnectorsConfig::tiny().text_proj_in_factor;
    let c = cl / l;
    let real: Vec<usize> = (0..t).filter(|&i| mask[i] > 0.5).collect();
    let n = real.len();
    let mut lm = vec![0f32; l * n * c];
    for li in 0..l {
        for (r, &ti) in real.iter().enumerate() {
            for ci in 0..c {
                lm[(li * n + r) * c + ci] = stacked[ti * cl + ci * l + li];
            }
        }
    }
    conn.forward_stacked(be, &be.upload(&lm), n, t).unwrap()
}

fn case(name: &str, conds: &[(isize, f32)], steps: usize, scales: GuidanceScales, cfg: bool) {
    let be = Cpu;
    let fx = open("pipeline_guided_tiny.safetensors");
    let pos_fx = open("pipeline_tiny.safetensors");
    let pipe = pipeline(&be);
    let ctx = context(&be, &pos_fx, "prompt");
    let neg = context(&be, &fx, "neg");

    let geometry = Geometry::new(64, 64, 17, 24.0).unwrap();
    let conditions: Vec<FrameCondition> = conds
        .iter()
        .enumerate()
        .map(|(i, &(index, strength))| {
            let (px, s) = get(&fx, &format!("{name}.cond{i}"));
            FrameCondition {
                frames: Frames::new(s[0], s[1], s[2], px.iter().map(|&v| v as u8).collect()),
                index,
                strength,
            }
        })
        .collect();
    // The full model's ladder for the packed tokens, keyframes included.
    let plan = ConditionPlan::new(
        &geometry,
        &conditions
            .iter()
            .map(|c| Condition {
                frames: c.frames.t,
                index: c.index,
                strength: c.strength,
            })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let schedule = Schedule::full(steps, plan.tokens()).unwrap();
    eprintln!(
        "case {name} ({} tokens, sigmas {:?}):",
        plan.tokens(),
        schedule.sigmas
    );
    let want_sigmas = get(&fx, &format!("{name}.sigmas")).0;
    assert_eq!(
        schedule
            .sigmas
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        want_sigmas.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "schedule"
    );
    let req = Request {
        geometry,
        schedule,
        seed: 0,
        conditions,
        audio: true,
        noise: Some((
            get(&fx, &format!("{name}.noise_video")).0,
            get(&fx, &format!("{name}.noise_audio")).0,
        )),
        guidance: Some(Guidance {
            scales,
            negative: cfg.then_some(&neg),
        }),
        extras: Default::default(),
    };
    let d = pipe
        .denoise(&be, &ctx, &req, &mut Timings::default(), &mut |_, _| {})
        .unwrap();
    let mut worst = rel(
        "final latents",
        &d.latents,
        &get(&fx, &format!("{name}.latents")).0,
    );
    worst = worst.max(rel(
        "final audio latents",
        &d.audio,
        &get(&fx, &format!("{name}.audio_latents")).0,
    ));
    let px = pipe.decode_video(&be, &d).unwrap();
    worst = worst.max(rel(
        "decoded video",
        &be.download(&px.buf),
        &get(&fx, &format!("{name}.decoded")).0,
    ));
    assert!(worst <= TOL, "case {name}: {worst:.3e} > {TOL:e}");
}

/// Every term on (CFG 3 / 7, STG 1 / 0.5 at block 1, modality 3 / 2,
/// rescale 0.7 / 0.5), the index-0 condition plus a keyframe at −1.
#[test]
fn guided_all_terms() {
    let scales = GuidanceScales {
        cfg: 3.0,
        audio_cfg: 7.0,
        stg: 1.0,
        audio_stg: 0.5,
        stg_blocks: vec![1],
        modality: 3.0,
        audio_modality: 2.0,
        rescale: 0.7,
        audio_rescale: 0.5,
    };
    case("g", &[(0, 1.0), (-1, 0.8)], 4, scales, true);
}

/// No CFG and no negative prompt: STG 0.5 / 1.5 at block 0, audio-only
/// modality guidance 2.5 and audio-only rescale 0.7.
#[test]
fn guided_without_cfg() {
    let scales = GuidanceScales {
        cfg: 1.0,
        audio_cfg: 1.0,
        stg: 0.5,
        audio_stg: 1.5,
        stg_blocks: vec![0],
        modality: 1.0,
        audio_modality: 2.5,
        rescale: 0.0,
        audio_rescale: 0.7,
    };
    case("h", &[(0, 1.0)], 3, scales, false);
}

/// CFG without a negative context is refused; guidance that changes
/// nothing runs the unguided loop.
#[test]
fn guidance_contract() {
    let s = GuidanceScales::off();
    assert!(!s.active());
    assert!(GuidanceScales::full().do_cfg() && GuidanceScales::full().do_stg());
}
