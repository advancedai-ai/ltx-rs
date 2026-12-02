//! Parity of the audio VAE decoder and the vocoder (+ BWE) with diffusers
//! 0.43.0 on the fixtures written by `scripts/reference/fixtures_audio.py`.

use ltx_core::Backend;
use ltx_core::weights::{SafetensorsDir, WeightSource};
use ltx_cpu::Cpu;
use ltx_model::{
    audio_vae::{AudioVae, AudioVaeConfig},
    vocoder::{Vocoder, VocoderConfig},
};
use std::path::PathBuf;

fn fixture(name: &str) -> SafetensorsDir {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    SafetensorsDir::open(&p).expect("fixture opens (run scripts/reference/fixtures_audio.py)")
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "lengths differ");
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

fn check(name: &str, got: &[f32], want: &[f32]) {
    let e = rel(got, want);
    eprintln!("{name}: max rel {e:.2e}");
    assert!(e <= 2e-3, "{name}: {e}");
}

#[test]
fn audio_vae_decoder() {
    let src = fixture("audio_vae_tiny.safetensors");
    let be = Cpu;
    let cfg = AudioVaeConfig::tiny();
    let vae = AudioVae::load(&be, cfg.clone(), &src).unwrap();
    let frames = 7;
    let packed = src
        .get("input.packed", &[frames, cfg.packed_dim()])
        .unwrap();
    let z = vae.unpack(&be, &be.upload(&packed), frames);
    let want_z = src
        .get(
            "output.latents",
            &[cfg.latent_channels, frames, cfg.latent_mel()],
        )
        .unwrap();
    check(
        "audio latents (denormalised, unpacked)",
        &be.download(&z),
        &want_z,
    );
    let (mel, t) = vae.decode(&be, &z, frames);
    assert_eq!(t, 25);
    let want = src.get("output.mel", &[2, t, cfg.mel_bins]).unwrap();
    check("audio VAE mel", &be.download(&mel)[..want.len()], &want);
}

#[test]
fn vocoder_with_bwe() {
    let src = fixture("vocoder_tiny.safetensors");
    let be = Cpu;
    let cfg = VocoderConfig::tiny();
    let voc = Vocoder::load(&be, cfg.clone(), &src).unwrap();
    let frames = 25;
    let mel = be.upload(&src.get("input.mel", &[2, frames, 16]).unwrap());
    let (w1, n) = voc.stage1(&be, &mel, frames);
    assert_eq!(n, 250);
    check(
        "vocoder stage 1 (16 kHz)",
        &be.download(&w1)[..2 * n],
        &src.get("output.stage1", &[2, n]).unwrap(),
    );
    // Log-mel of the reference's padded stage-1 waveform (250 → 252).
    let ref1 = src.get("output.stage1", &[2, n]).unwrap();
    let np = 252;
    let mut padded = vec![0.0; 2 * np];
    for c in 0..2 {
        padded[c * np..c * np + n].copy_from_slice(&ref1[c * n..(c + 1) * n]);
    }
    let (lm, mf) = voc.log_mel(&be, &be.upload(&padded), np);
    assert_eq!(mf, 21);
    let want_lm = src.get("output.log_mel", &[2, 16, mf]).unwrap();
    check("BWE log-mel", &be.download(&lm)[..want_lm.len()], &want_lm);
    let (res, rn) = voc.bwe.forward(&be, &be.upload(&want_lm), mf);
    check(
        "BWE generator",
        &be.download(&res)[..2 * rn],
        &src.get("output.bwe_residual", &[2, rn]).unwrap(),
    );
    let (out, on) = voc.forward(&be, &mel, frames);
    assert_eq!(on, 750);
    check(
        "vocoder + BWE waveform (48 kHz)",
        &be.download(&out)[..2 * on],
        &src.get("output.waveform", &[2, on]).unwrap(),
    );
}
