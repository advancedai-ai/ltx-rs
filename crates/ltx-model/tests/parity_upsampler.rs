//! LTX-2.5's latent upsampler against diffusers' `LTX2LatentUpsamplerModel`
//! on the fixture written by `scripts/reference/fixtures_upsampler.py` (tiny
//! config, random weights, f32 on CPU), and its manifest against the
//! released checkpoint's safetensors header.

use ltx_core::{
    Backend,
    weights::{SafetensorsDir, WeightSource, missing},
};
use ltx_cpu::Cpu;
use ltx_model::latent_upsampler::{LatentUpsampler, LatentUpsamplerConfig};
use ltx_model::vae::Vol;
use std::path::PathBuf;

fn fixture() -> Option<SafetensorsDir> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/latent_upsampler_tiny.safetensors");
    if !p.is_file() {
        eprintln!(
            "skipped: {} is absent (run scripts/reference/fixtures_upsampler.py)",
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

#[test]
fn manifest_matches_the_fixture() {
    let Some(src) = fixture() else { return };
    let m = LatentUpsamplerConfig::tiny().manifest();
    assert!(
        missing(&src, &m).is_empty(),
        "missing: {:?}",
        missing(&src, &m)
    );
    let weights = src
        .names()
        .filter(|n| !n.starts_with("input.") && !n.starts_with("expected."))
        .count();
    assert_eq!(
        weights,
        m.len(),
        "the fixture has keys the manifest does not list"
    );
}

/// `Lightricks/LTX-2.5-Diffusers` `latent_upsampler/diffusion_pytorch_model.safetensors`
/// (74 bf16 tensors, 497,867,904 parameters; header fetched with a Range
/// request, 2026-12-03) against `LatentUpsamplerConfig::ltx25().manifest()`.
#[test]
fn ltx25_manifest_matches_the_released_checkpoint() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/latent_upsampler_ltx25_shapes.json");
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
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
    let got: std::collections::BTreeMap<String, Vec<usize>> = LatentUpsamplerConfig::ltx25()
        .manifest()
        .into_iter()
        .collect();
    assert_eq!(got, want);
    let cfg: serde_json::Value = serde_json::from_str(
        r#"{"_class_name": "LTX2LatentUpsamplerModel", "dims": 3, "in_channels": 128, "mid_channels": 1024,
            "num_blocks_per_stage": 4, "rational_spatial_scale": 2.0, "spatial_upsample": true,
            "temporal_upsample": false, "use_rational_resampler": false}"#,
    )
    .unwrap();
    assert_eq!(
        LatentUpsamplerConfig::from_json(&cfg).unwrap(),
        LatentUpsamplerConfig::ltx25()
    );
}

#[test]
fn upsampler_matches_diffusers() {
    let Some(src) = fixture() else { return };
    let be = Cpu;
    let cfg = LatentUpsamplerConfig::tiny();
    let up = LatentUpsampler::load(&be, cfg.clone(), &src).unwrap();
    let (c, t, h, w) = (16, 3, 4, 5);
    let x = Vol {
        buf: be.upload(&src.get("input.x", &[c, t, h, w]).unwrap()),
        c,
        t,
        h,
        w,
    };
    let pre = up.pre(&be, &x);
    let e_pre = rel(
        &be.download(&pre.buf),
        &src.get("expected.pre", &[cfg.mid_channels, t, h, w])
            .unwrap(),
    );
    let y = up.forward(&be, &x).unwrap();
    assert_eq!((y.c, y.t, y.h, y.w), (c, t, 2 * h, 2 * w));
    let e = rel(
        &be.download(&y.buf),
        &src.get("expected.out", &[c, t, 2 * h, 2 * w]).unwrap(),
    );
    eprintln!("pre rel {e_pre:.2e}, out rel {e:.2e}");
    assert!(e_pre <= TOL && e <= TOL, "pre {e_pre}, out {e}");
}
