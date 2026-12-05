//! The two-stage recipe of [`Pipeline::generate_two_stage`] against
//! diffusers (`LTX2Pipeline` + `LTX2LatentUpsamplePipeline`, composed as
//! strobe's `ltx25_eval.py` `two_stage` arm does) on the fixture written by
//! `scripts/reference/fixtures_two_stage.py`, with the reference's own
//! noise draws.

use ltx_core::{
    Backend,
    plan::Geometry,
    schedule::Schedule,
    weights::{SafetensorsDir, WeightSource},
};
use ltx_cpu::Cpu;
use ltx_model::{
    audio_vae::{AudioVae, AudioVaeConfig},
    connectors::{Connectors, ConnectorsConfig},
    dit::{LoadOptions, LtxDit, LtxDitConfig},
    latent_upsampler::{LatentUpsampler, LatentUpsamplerConfig},
    pipeline::{Denoised, Pipeline, Request, Stage2, Timings},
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

/// The tiny connectors' context for the fixture's prompt (as parity_pipeline).
fn context(be: &Cpu, fx: &SafetensorsDir) -> ltx_model::connectors::TextContext<Cpu> {
    let conn = Connectors::load(
        be,
        &open("text_connectors_tiny.safetensors"),
        ConnectorsConfig::tiny(),
    )
    .unwrap();
    let (stacked, s) = get(fx, "prompt.stacked");
    let (mask, _) = get(fx, "prompt.mask");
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

const S1: [f32; 4] = [1.0, 0.9875, 0.725, 0.421875];

/// The two-stage recipe (`LTX2Pipeline` at half the canvas → the latent
/// upsampler → `LTX2Pipeline` from the re-noised upsampled latents and the
/// carried audio latents, strobe's `two_stage` arm) against the fixture of
/// `scripts/reference/fixtures_two_stage.py`, stage by stage and end to end.
#[test]
fn two_stage_matches_diffusers() {
    let be = Cpu;
    let fx = open("two_stage_tiny.safetensors");
    let pipe = pipeline(&be);
    let up = LatentUpsampler::load(
        &be,
        LatentUpsamplerConfig::tiny(),
        &open("latent_upsampler_tiny.safetensors"),
    )
    .unwrap();
    let ctx = context(&be, &fx);
    let g = Geometry::new(128, 64, 17, 24.0).unwrap();
    let noise1 = (get(&fx, "s1.noise_video").0, get(&fx, "s1.noise_audio").0);
    let mut worst = 0f32;

    // Stage 1 alone (the single-stage pipeline at the half canvas).
    let half = ltx_model::pipeline::two_stage_half(&g).unwrap();
    assert_eq!((half.width, half.height), (64, 32));
    let r1 = Request {
        geometry: half,
        schedule: Schedule::from_sigmas(&S1).unwrap(),
        seed: 0,
        conditions: Vec::new(),
        audio: true,
        noise: Some(noise1.clone()),
        guidance: None,
        extras: Default::default(),
    };
    let d1 = pipe
        .denoise(&be, &ctx, &r1, &mut Timings::default(), &mut |_, _| {})
        .unwrap();
    worst = worst.max(rel(
        "stage 1 latents",
        &d1.latents,
        &get(&fx, "s1.latents").0,
    ));

    // The upsample of the reference's own stage-1 latents.
    let d_ref = Denoised {
        latents: get(&fx, "s1.latents").0,
        audio: d1.audio.clone(),
        latent: (3, 1, 2),
        base_tokens: 6,
        audio_frames: d1.audio_frames,
    };
    let upd = pipe.upsample_latents(&be, &up, &d_ref).unwrap();
    worst = worst.max(rel(
        "upsampled latents (normalised, packed)",
        &upd,
        &get(&fx, "up.packed").0,
    ));

    // End to end.
    let req = Request {
        geometry: g,
        noise: Some(noise1),
        guidance: None,
        extras: Default::default(),
        ..r1
    };
    let stage2 = Stage2 {
        schedule: Schedule::from_sigmas(&ltx_core::schedule::STAGE_2).unwrap(),
        noise: Some((get(&fx, "s2.noise_video").0, get(&fx, "s2.noise_audio").0)),
    };
    let mut steps = Vec::new();
    let d = pipe
        .denoise_two_stage(
            &be,
            &ctx,
            &up,
            &req,
            &stage2,
            &mut Timings::default(),
            &mut |i, n| steps.push((i, n)),
        )
        .unwrap();
    assert_eq!(steps, (1..=7).map(|i| (i, 7)).collect::<Vec<_>>());
    assert_eq!(d.latent, (3, 2, 4));
    worst = worst.max(rel(
        "stage 2 latents",
        &d.latents,
        &get(&fx, "s2.latents").0,
    ));

    let px = be.download(&pipe.decode_video(&be, &d).unwrap().buf);
    worst = worst.max(rel("decoded video", &px, &get(&fx, "decoded").0));
    let (audio, _) = pipe.decode_audio(&be, &d).unwrap();
    worst = worst.max(rel("waveform", &audio.data, &get(&fx, "audio").0));

    // generate_two_stage: the same clip, u8 frames at the full canvas.
    let out = pipe
        .generate_two_stage(
            &be,
            &ctx,
            &up,
            &req,
            &stage2,
            &mut Timings::default(),
            &mut |_, _| {},
        )
        .unwrap();
    assert_eq!((out.frames.t, out.frames.h, out.frames.w), (17, 64, 128));
    assert!(out.audio.is_some());
    assert!(worst <= TOL, "{worst:.3e} > {TOL:e}");
}

/// Half canvases off the 32-pixel grid are refused.
#[test]
fn two_stage_needs_a_64_pixel_grid() {
    assert!(
        ltx_model::pipeline::two_stage_half(&Geometry::new(832, 480, 121, 24.0).unwrap()).is_err()
    );
    let h =
        ltx_model::pipeline::two_stage_half(&Geometry::new(896, 512, 121, 24.0).unwrap()).unwrap();
    assert_eq!((h.width, h.height), (448, 256));
}
