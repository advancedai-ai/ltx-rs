//! The other modes of LTX-2.5's latent upsampler (temporal ×2,
//! spatio-temporal ×2, the rational resampler, `dims = 2`) against
//! diffusers' `LTX2LatentUpsamplerModel` on the fixtures written by
//! `scripts/reference/fixtures_upsampler_modes.py` (tiny configs, random
//! weights, f32 on CPU), and the temporal upsampler's manifest against the
//! released checkpoint's safetensors header.

use ltx_core::{
    Backend,
    weights::{SafetensorsDir, WeightSource, missing},
};
use ltx_cpu::Cpu;
use ltx_model::latent_upsampler::{LatentUpsampler, LatentUpsamplerConfig, UpsampleMode};
use ltx_model::vae::Vol;
use std::path::PathBuf;

fn fixture(name: &str) -> Option<SafetensorsDir> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "tests/fixtures/latent_upsampler_{name}_tiny.safetensors"
    ));
    if !p.is_file() {
        eprintln!(
            "skipped: {} is absent (run scripts/reference/fixtures_upsampler_modes.py)",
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

fn check(name: &str, mode: UpsampleMode, dims: usize) {
    let Some(src) = fixture(name) else { return };
    let cfg = LatentUpsamplerConfig::tiny_with(mode, dims);
    let m = cfg.manifest();
    assert!(
        missing(&src, &m).is_empty(),
        "{name} missing: {:?}",
        missing(&src, &m)
    );
    let weights = src
        .names()
        .filter(|n| !n.starts_with("input.") && !n.starts_with("expected."))
        .count();
    assert_eq!(
        weights,
        m.len(),
        "{name}: the fixture has keys the manifest does not list"
    );
    let be = Cpu;
    let up = LatentUpsampler::load(&be, cfg.clone(), &src).unwrap();
    let s = src.shape("input.x").unwrap();
    let (c, t, h, w) = (s[0], s[1], s[2], s[3]);
    let x = Vol {
        buf: be.upload(&src.get("input.x", &s).unwrap()),
        c,
        t,
        h,
        w,
    };
    let (ot, oh, ow) = mode.out_dims(t, h, w);
    let u = up.upsample(&be, &up.pre(&be, &x));
    let e_up = rel(
        &be.download(&u.buf)[..u.len()],
        &src.get("expected.up", &[cfg.mid_channels, ot, oh, ow])
            .unwrap(),
    );
    let y = up.forward(&be, &x).unwrap();
    assert_eq!((y.c, y.t, y.h, y.w), (c, ot, oh, ow), "{name}");
    let e = rel(
        &be.download(&y.buf)[..y.len()],
        &src.get("expected.out", &[c, ot, oh, ow]).unwrap(),
    );
    eprintln!("{name}: up rel {e_up:.2e}, out rel {e:.2e}");
    assert!(e_up <= TOL && e <= TOL, "{name}: up {e_up}, out {e}");
}

#[test]
fn temporal_matches_diffusers() {
    check("temporal", UpsampleMode::Temporal, 3);
}

#[test]
fn spatiotemporal_matches_diffusers() {
    check("spatiotemporal", UpsampleMode::SpatioTemporal, 3);
}

#[test]
fn rational_resampler_matches_diffusers() {
    check("rational15", UpsampleMode::rational(1.5).unwrap(), 3);
    check("rational2", UpsampleMode::rational(2.0).unwrap(), 3);
}

#[test]
fn dims2_matches_diffusers() {
    check("dims2", UpsampleMode::Spatial, 2);
    check(
        "dims2_rational075",
        UpsampleMode::rational(0.75).unwrap(),
        2,
    );
}

/// `Lightricks/LTX-2.5-Diffusers` (426936f)
/// `temporal_latent_upsampler/diffusion_pytorch_model.safetensors` (72 bf16
/// tensors, 130,968,192 parameters; header fetched with a Range request,
/// 2026-12-04) against `LatentUpsamplerConfig::ltx25_temporal().manifest()`,
/// and its `config.json` through `from_json`.
#[test]
fn ltx25_temporal_manifest_matches_the_released_checkpoint() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/latent_upsampler_temporal_ltx25_shapes.json");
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
    let got: std::collections::BTreeMap<String, Vec<usize>> =
        LatentUpsamplerConfig::ltx25_temporal()
            .manifest()
            .into_iter()
            .collect();
    assert_eq!(got, want);
    let cfg: serde_json::Value = serde_json::from_str(
        r#"{"_class_name": "LTX2LatentUpsamplerModel", "dims": 3, "in_channels": 128, "mid_channels": 512,
            "num_blocks_per_stage": 4, "rational_spatial_scale": 2.0, "spatial_upsample": false,
            "temporal_upsample": true, "use_rational_resampler": true}"#,
    )
    .unwrap();
    assert_eq!(
        LatentUpsamplerConfig::from_json(&cfg).unwrap(),
        LatentUpsamplerConfig::ltx25_temporal()
    );
}

#[test]
fn from_json_modes() {
    let j = |s: &str| LatentUpsamplerConfig::from_json(&serde_json::from_str(s).unwrap());
    assert_eq!(j(r#"{"spatial_upsample": true, "use_rational_resampler": true, "rational_spatial_scale": 1.5}"#).unwrap().mode,
        UpsampleMode::Rational { num: 3, den: 2 });
    assert_eq!(
        j(r#"{"spatial_upsample": true, "temporal_upsample": true}"#)
            .unwrap()
            .mode,
        UpsampleMode::SpatioTemporal
    );
    assert!(j(r#"{"spatial_upsample": true, "use_rational_resampler": true, "rational_spatial_scale": 3.0}"#).is_err());
    assert!(j(r#"{"spatial_upsample": false, "temporal_upsample": false}"#).is_err());
    assert!(j(r#"{"dims": 2, "spatial_upsample": false, "temporal_upsample": true}"#).is_err());
}
