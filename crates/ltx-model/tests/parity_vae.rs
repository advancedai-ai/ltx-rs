//! The LTX-2 video VAE against diffusers' `AutoencoderKLLTX2Video` on the
//! fixture written by `scripts/reference/fixtures_vae.py` (tiny config,
//! random weights, f32 on CPU). Skips with a message when the fixture is
//! absent.

use ltx_core::{
    Backend,
    weights::{SafetensorsDir, WeightSource, missing},
};
use ltx_cpu::Cpu;
use ltx_model::vae::{VaeConfig, VideoVae, Vol};
use std::path::PathBuf;

fn fixture() -> Option<SafetensorsDir> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/vae_tiny.safetensors");
    if !p.is_file() {
        eprintln!(
            "skipped: {} is absent (run scripts/reference/fixtures_vae.py)",
            p.display()
        );
        return None;
    }
    Some(SafetensorsDir::open(&p).expect("fixture opens"))
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

const TOL: f32 = 2e-3;

fn vol(be: &Cpu, src: &SafetensorsDir, name: &str, s: [usize; 4]) -> Vol<Cpu> {
    Vol {
        buf: be.upload(&src.get(name, &s).unwrap()),
        c: s[0],
        t: s[1],
        h: s[2],
        w: s[3],
    }
}

fn check(be: &Cpu, src: &SafetensorsDir, name: &str, v: &Vol<Cpu>) -> f32 {
    let want = src.get(name, &[v.c, v.t, v.h, v.w]).unwrap();
    let e = rel(&be.download(&v.buf), &want);
    eprintln!("{name}: [{}, {}, {}, {}] rel {e:.2e}", v.c, v.t, v.h, v.w);
    e
}

#[test]
fn manifest_matches_the_fixture() {
    let Some(src) = fixture() else { return };
    let m = VaeConfig::tiny().manifest().unwrap();
    assert!(
        missing(&src, &m).is_empty(),
        "missing: {:?}",
        missing(&src, &m)
    );
    for (k, s) in &m {
        src.get(k, s).unwrap_or_else(|e| panic!("{k}: {e}"));
    }
    let weights = src
        .names()
        .filter(|n| !n.starts_with("input.") && !n.starts_with("expected."))
        .count();
    assert_eq!(
        weights,
        m.len(),
        "the fixture holds keys the manifest does not list"
    );
}

#[test]
fn decoder_matches_diffusers() {
    let Some(src) = fixture() else { return };
    let be = Cpu;
    let vae = VideoVae::load(&be, VaeConfig::tiny(), &src, false, true).unwrap();
    let z = vol(&be, &src, "input.latent", [16, 2, 2, 2]);
    let mut worst = 0f32;
    let out = vae
        .decode_tapped(&be, &z, &mut |name, v| {
            worst = worst.max(check(&be, &src, &format!("expected.dec.{name}"), v));
        })
        .unwrap();
    assert_eq!((out.c, out.t, out.h, out.w), (3, 9, 64, 64));
    assert_eq!(vae.frames_for(2), 9);
    let e = check(&be, &src, "expected.frames", &out);
    assert!(
        worst <= TOL && e <= TOL,
        "stages {worst:.2e}, frames {e:.2e}"
    );
}

#[test]
fn encoder_matches_diffusers() {
    let Some(src) = fixture() else { return };
    let be = Cpu;
    let vae = VideoVae::load(&be, VaeConfig::tiny(), &src, true, false).unwrap();
    let x = vol(&be, &src, "input.pixels", [3, 9, 64, 64]);
    let mut worst = 0f32;
    let mean = vae
        .encode_tapped(&be, &x, &mut |name, v| {
            worst = worst.max(check(&be, &src, &format!("expected.enc.{name}"), v));
        })
        .unwrap();
    let e = check(&be, &src, "expected.mean", &mean);
    vae.normalize(&be, &mean.buf, mean.t * mean.h * mean.w);
    let en = check(&be, &src, "expected.mean_normalized", &mean);
    assert!(
        worst <= TOL && e <= TOL && en <= TOL,
        "stages {worst:.2e}, mean {e:.2e}, normalized {en:.2e}"
    );
}

#[test]
fn latent_denormalization_matches_the_pipeline() {
    let Some(src) = fixture() else { return };
    let be = Cpu;
    let vae = VideoVae::load(&be, VaeConfig::tiny(), &src, false, false).unwrap();
    let z = vol(&be, &src, "input.latent", [16, 2, 2, 2]);
    vae.denormalize(&be, &z.buf, 8);
    assert!(check(&be, &src, "expected.latent_denormalized", &z) <= 1e-5);
}

/// The released checkpoint's keys and shapes (the safetensors header of
/// `Lightricks/LTX-2.5-Diffusers` `vae/diffusion_pytorch_model.safetensors`,
/// 170 bf16 tensors, 726,106,225 parameters, `latents_mean` / `latents_std`
/// included) against `VaeConfig::ltx25().manifest()`.
#[test]
fn ltx25_manifest_matches_the_released_checkpoint() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/vae_ltx25_shapes.json");
    let text = std::fs::read_to_string(p).unwrap();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    let want: std::collections::BTreeMap<String, Vec<usize>> = v
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, s)| {
            (
                k.clone(),
                s.as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d.as_u64().unwrap() as usize)
                    .collect(),
            )
        })
        .collect();
    let got: std::collections::BTreeMap<String, Vec<usize>> =
        VaeConfig::ltx25().manifest().unwrap().into_iter().collect();
    assert_eq!(got, want);
}
