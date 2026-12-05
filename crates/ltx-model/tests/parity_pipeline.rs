//! End-to-end parity of [`Pipeline`] with diffusers' `LTX2ConditionPipeline`
//! (guidance off, explicit sigmas) on the fixture written by
//! `scripts/reference/fixtures_pipeline.py`: the tiny connectors, DiT, video
//! VAE, audio VAE and vocoder (weights from their own fixtures), the
//! reference's own noise draws, and frame conditions at index 0 (case `a`)
//! plus two appended keyframe conditions with a noise scale below 1 (case
//! `b`). Compares the final packed latents, the decoded frames (before and
//! after the `[0, 1]` map and clamp) and the waveform.

use ltx_core::{
    Backend,
    chain::Frames,
    plan::Geometry,
    schedule::Schedule,
    weights::{SafetensorsDir, WeightSource},
};
use ltx_cpu::Cpu;
use ltx_model::{
    audio_vae::{AudioVae, AudioVaeConfig},
    connectors::{Connectors, ConnectorsConfig},
    dit::{LoadOptions, LtxDit, LtxDitConfig},
    pipeline::{FrameCondition, Pipeline, Request, Timings},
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

fn case(name: &str, conds: &[(isize, f32)], sigmas: &[f32]) {
    let be = Cpu;
    let fx = open("pipeline_tiny.safetensors");
    let pipe = pipeline(&be);

    // The prompt: the connectors get the real (unpadded) rows of the stacked
    // states, layer-major, as `parity_text` does.
    let conn = Connectors::load(
        &be,
        &open("text_connectors_tiny.safetensors"),
        ConnectorsConfig::tiny(),
    )
    .unwrap();
    let (stacked, s) = get(&fx, "prompt.stacked");
    let (mask, _) = get(&fx, "prompt.mask");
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
    let ctx = conn.forward_stacked(&be, &be.upload(&lm), n, t).unwrap();

    let conditions = conds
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
    let req = Request {
        geometry: Geometry::new(64, 64, 17, 24.0).unwrap(),
        schedule: Schedule::from_sigmas(sigmas).unwrap(),
        seed: 0,
        conditions,
        audio: true,
        noise: Some((
            get(&fx, &format!("{name}.noise_video")).0,
            get(&fx, &format!("{name}.noise_audio")).0,
        )),
        guidance: None,
        extras: Default::default(),
    };
    eprintln!("case {name}:");
    let mut timings = Timings::default();
    let d = pipe
        .denoise(&be, &ctx, &req, &mut timings, &mut |_, _| {})
        .unwrap();
    let mut worst = rel(
        "final latents",
        &d.latents,
        &get(&fx, &format!("{name}.latents")).0,
    );

    let px = pipe.decode_video(&be, &d).unwrap();
    let px = be.download(&px.buf);
    let want = get(&fx, &format!("{name}.decoded")).0;
    worst = worst.max(rel("decoded video", &px, &want));
    // The pipeline's output_type "np" frames: `clamp(x / 2 + 0.5, 0, 1)`.
    let map = |v: &[f32]| {
        v.iter()
            .map(|x| (x * 0.5 + 0.5).clamp(0.0, 1.0))
            .collect::<Vec<_>>()
    };
    worst = worst.max(rel("frames in [0, 1]", &map(&px), &map(&want)));

    let (audio, rate) = pipe.decode_audio(&be, &d).unwrap();
    assert_eq!(rate, 48_000);
    let (wave, ws) = get(&fx, &format!("{name}.audio"));
    assert_eq!(
        (audio.channels, audio.data.len()),
        (ws[0], wave.len()),
        "waveform shape"
    );
    worst = worst.max(rel("waveform", &audio.data, &wave));

    // `generate` gives the same frames through its u8 conversion.
    let out = pipe
        .generate(&be, &ctx, &req, &mut Timings::default(), &mut |_, _| {})
        .unwrap();
    let mut off = 0usize;
    for (i, &v) in out.frames.data.iter().enumerate() {
        // `[F, H, W, 3]` u8 vs the reference `[3, F, H, W]` mapped to u8.
        let hw = 64 * 64;
        let (pix, ch) = (i / 3, i % 3);
        let (f, p) = (pix / hw, pix % hw);
        let r = ((want[(ch * 17 + f) * hw + p] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        off = off.max((v as i32 - r as i32).unsigned_abs() as usize);
    }
    eprintln!("  u8 frames: max {off} level(s) off");
    assert!(off <= 1, "u8 frames {off} levels off");
    assert!(worst <= TOL, "case {name}: {worst:.3e} > {TOL:e}");
}

/// One 9-frame condition at latent index 0 (strobe's continuation), σ0 = 1.
#[test]
fn pipeline_first_frames() {
    case("a", &[(0, 1.0)], &[1.0, 0.9875, 0.725, 0.421875]);
}

/// The index-0 condition plus keyframes at index 1 (two latent frames) and
/// −1 (trimmed to one pixel frame), strengths below 1, σ0 = 0.975.
#[test]
fn pipeline_keyframes() {
    case(
        "b",
        &[(0, 1.0), (1, 0.9), (-1, 0.7)],
        &[0.975, 0.909375, 0.725, 0.421875],
    );
}
