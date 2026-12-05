//! `LTX2LatentUpsamplePipeline`'s AdaIN and tone map against diffusers on
//! the fixture written by `scripts/reference/fixtures_upsample_pipeline.py`
//! (the pipeline itself, `output_type="latent"`, on the tiny ×2 upsampler
//! of `latent_upsampler_tiny.safetensors`).

use ltx_core::{
    Backend,
    weights::{SafetensorsDir, WeightSource},
};
use ltx_cpu::Cpu;
use ltx_model::latent_upsampler::{LatentUpsampler, LatentUpsamplerConfig};
use ltx_model::pipeline_upsample::{UpsampleOptions, upsample};
use ltx_model::vae::Vol;
use std::path::PathBuf;

fn open(name: &str) -> Option<SafetensorsDir> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    if !p.is_file() {
        eprintln!("skipped: {} is absent", p.display());
        return None;
    }
    Some(SafetensorsDir::open(&p).expect("fixture opens"))
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

#[test]
fn adain_and_tone_map_match_diffusers() {
    let (Some(w), Some(f)) = (
        open("latent_upsampler_tiny.safetensors"),
        open("upsample_pipeline_tiny.safetensors"),
    ) else {
        return;
    };
    let be = Cpu;
    let up = LatentUpsampler::load(&be, LatentUpsamplerConfig::tiny(), &w).unwrap();
    let (c, t, h, wd) = (16, 3, 4, 5);
    let x = f.get("input.x", &[c, t, h, wd]).unwrap();
    for (name, adain, tone) in [("adain", 0.7, 0.0), ("tone", 0.0, 0.6), ("both", 1.0, 1.0)] {
        let opts = UpsampleOptions {
            adain_factor: adain,
            tone_map_compression_ratio: tone,
        };
        let v = Vol {
            buf: be.upload(&x),
            c,
            t,
            h,
            w: wd,
        };
        let y = upsample(&be, &up, &v, &opts).unwrap();
        let want = f
            .get(&format!("expected.{name}"), &[c, t, 2 * h, 2 * wd])
            .unwrap();
        let e = rel(&be.download(&y.buf)[..y.len()], &want);
        eprintln!("{name}: rel {e:.2e}");
        assert!(e <= 2e-3, "{name}: {e}");
    }
    assert!(
        UpsampleOptions {
            adain_factor: 0.0,
            tone_map_compression_ratio: 1.5
        }
        .validate()
        .is_err()
    );
}
