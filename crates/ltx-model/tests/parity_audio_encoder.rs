//! Parity of the audio VAE encoder and its mel front end (resample, STFT,
//! Slaney mel, log) with diffusers 0.43.0 + torchaudio on the fixture
//! written by `scripts/reference/fixtures_audio_encoder.py`.

use ltx_core::Backend;
use ltx_core::weights::{SafetensorsDir, WeightSource};
use ltx_cpu::Cpu;
use ltx_model::{
    audio_mel,
    audio_vae::{AudioEncoder, AudioVaeConfig, encoded_frames},
};
use std::path::PathBuf;

fn fixture() -> SafetensorsDir {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/audio_encoder_tiny.safetensors");
    SafetensorsDir::open(&p)
        .expect("fixture opens (run scripts/reference/fixtures_audio_encoder.py)")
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
fn resample_and_mel() {
    let src = fixture();
    let n = 8820;
    let wave = src.get("input.wave", &[2, n]).unwrap();
    let want_rs = src.get("output.resampled", &[2, 6400]).unwrap();
    let mut got_rs = Vec::new();
    for c in 0..2 {
        got_rs.extend(audio_mel::resample(&wave[c * n..(c + 1) * n], 22050, 16000));
    }
    check("resample 22.05 -> 16 kHz", &got_rs, &want_rs);
    let chans = [wave[..n].to_vec(), wave[n..].to_vec()];
    let (mel, t) = audio_mel::waveform_to_mel(&chans, 22050, 16000, 160, 16);
    assert_eq!(t, 41);
    check(
        "log-mel",
        &mel,
        &src.get("output.mel", &[2, 41, 16]).unwrap(),
    );
    // Mono at the VAE's rate: duplicated, not resampled.
    let mono = src.get("input.wave16", &[4000]).unwrap();
    let (mel16, t16) = audio_mel::waveform_to_mel(&[mono], 16000, 16000, 160, 16);
    assert_eq!(t16, 26);
    check(
        "log-mel (mono 16 kHz)",
        &mel16,
        &src.get("output.mel16", &[2, 26, 16]).unwrap(),
    );
}

#[test]
fn audio_vae_encoder() {
    let src = fixture();
    let be = Cpu;
    let cfg = AudioVaeConfig::tiny();
    let enc = AudioEncoder::load(&be, cfg.clone(), &src).unwrap();
    let t = 41;
    let l = encoded_frames(t);
    assert_eq!(l, 11);
    let mel = be.upload(&src.get("output.mel", &[2, t, 16]).unwrap());
    let (mom, l2) = enc.moments(&be, &mel, t).unwrap();
    assert_eq!(l2, l);
    let want = src.get("output.moments", &[8, l, 4]).unwrap();
    check("encoder moments", &be.download(&mom)[..want.len()], &want);
    let (z, _) = enc.encode(&be, &mel, t).unwrap();
    check(
        "latents (mode)",
        &z,
        &src.get("output.latents", &[4, l, 4]).unwrap(),
    );
    let packed = enc.pack_normalize(&z, l);
    check(
        "packed, normalised",
        &packed,
        &src.get("output.packed", &[l, 16]).unwrap(),
    );
}
