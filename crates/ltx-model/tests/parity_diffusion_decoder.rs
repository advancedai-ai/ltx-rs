//! LTX-2.5's diffusion video decoder (`LTX2VideoDiffusionDecoderModel`) and
//! its pipeline (`LTX2VideoDiffusionDecodePipeline`) against diffusers
//! 0.43.0 on the fixtures of `scripts/reference/fixtures_diffusion_decoder.py`
//! (tiny config, random weights, f32 on CPU, the reference's noise
//! replayed), and the manifest against the released checkpoint's header.

use ltx_core::{
    Backend,
    weights::{SafetensorsDir, WeightSource, missing},
};
use ltx_cpu::Cpu;
use ltx_model::diffusion_decoder::{DiffusionDecoder, DiffusionDecoderConfig, rope_split};
use ltx_model::pipeline_decode::{DecodeOptions, decode};
use ltx_model::vae::Vol;
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fixture(name: &str) -> Option<SafetensorsDir> {
    let p = dir().join(name);
    if !p.is_file() {
        eprintln!(
            "skipped: {} is absent (run scripts/reference/fixtures_diffusion_decoder.py)",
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

fn latent(be: &Cpu, src: &SafetensorsDir) -> Vol<Cpu> {
    let s = src.shape("input.latent").unwrap();
    Vol {
        buf: be.upload(&src.get("input.latent", &s).unwrap()),
        c: s[0],
        t: s[1],
        h: s[2],
        w: s[3],
    }
}

#[test]
fn diffusion_decoder_matches_diffusers() {
    let Some(src) = fixture("diffusion_decoder_tiny.safetensors") else {
        return;
    };
    let cfg = DiffusionDecoderConfig::tiny();
    let m = cfg.manifest();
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
    let be = Cpu;
    let dec = DiffusionDecoder::load(&be, cfg.clone(), &src).unwrap();
    let z = latent(&be, &src);
    let (ctx, grid) = dec.context(&be, &z).unwrap();
    assert_eq!(grid, (9, 24, 24));
    let c5 = *cfg.stage_channels.last().unwrap();
    let rows = grid.0 * grid.1 * grid.2;
    let e_ctx = rel(
        &be.download(&ctx)[..rows * c5],
        &src.get("expected.context", &[rows, c5]).unwrap(),
    );
    let (f, h, w) = cfg.pixel_dims(z.t, z.h, z.w);
    assert_eq!((f, h, w), (9, 48, 48));
    let noise = src.get("input.noise", &[3, f, h, w]).unwrap();
    let mut errs = vec![("context", e_ctx)];
    for (name, steps) in [("x0", 1), ("steps2", 2)] {
        let y = dec.decode(&be, &z, &noise, Some(steps)).unwrap();
        assert_eq!((y.c, y.t, y.h, y.w), (3, f, h, w));
        let e = rel(
            &be.download(&y.buf)[..y.len()],
            &src.get(&format!("expected.{name}"), &[3, f, h, w]).unwrap(),
        );
        errs.push((name, e));
    }
    eprintln!("diffusion decoder max rel: {errs:?}");
    for (n, e) in errs {
        assert!(e < TOL, "{n}: {e}");
    }
}

#[test]
fn diffusion_decode_pipeline_matches_diffusers() {
    let (Some(wsrc), Some(src)) = (
        fixture("diffusion_decoder_tiny.safetensors"),
        fixture("diffusion_decode_pipeline_tiny.safetensors"),
    ) else {
        return;
    };
    let be = Cpu;
    let dec = DiffusionDecoder::load(&be, DiffusionDecoderConfig::tiny(), &wsrc).unwrap();
    let z = latent(&be, &src);
    let (f, h, w) = dec.cfg.pixel_dims(z.t, z.h, z.w);
    let opts = DecodeOptions {
        noise: Some(src.get("input.noise", &[3, f, h, w]).unwrap()),
        ..Default::default()
    };
    let px = decode(&be, &dec, None, &z, &opts).unwrap();
    // `postprocess_video`: [−1, 1] → [0, 1], clamped.
    let got: Vec<f32> = be.download(&px.buf)[..px.len()]
        .iter()
        .map(|v| (v * 0.5 + 0.5).clamp(0.0, 1.0))
        .collect();
    let e = rel(&got, &src.get("expected.video", &[3, f, h, w]).unwrap());
    eprintln!("diffusion decode pipeline max rel: {e:e}");
    assert!(e < TOL, "{e}");
}

#[test]
fn rope_split_matches_the_reference() {
    assert_eq!(rope_split(64), (16, 24, 24));
    assert_eq!(rope_split(16), (4, 6, 6));
    assert_eq!(rope_split(8), (0, 4, 4));
}

/// The real `diffusion_decoder/` config and safetensors header (fetched by
/// HTTP range at 426936f8b22dc28e4def61e515478b0b7e4a53cc): every key and
/// shape the model reads, nothing else stored.
#[test]
fn manifest_matches_the_released_header() {
    let d = dir();
    let (Ok(cfg), Ok(hdr)) = (
        std::fs::read_to_string(d.join("diffusion_decoder_ltx25_config.json")),
        std::fs::read_to_string(d.join("diffusion_decoder_ltx25_shapes.json")),
    ) else {
        eprintln!("skipped: the released config / shapes are absent");
        return;
    };
    let cfg = DiffusionDecoderConfig::from_json(&serde_json::from_str(&cfg).unwrap()).unwrap();
    assert_eq!(cfg, DiffusionDecoderConfig::ltx25());
    let shapes: std::collections::BTreeMap<String, Vec<usize>> =
        serde_json::from_str(&hdr).unwrap();
    let m: std::collections::BTreeMap<String, Vec<usize>> = cfg.manifest().into_iter().collect();
    assert_eq!(m, shapes);
    assert_eq!(cfg.grids(16, 15, 26).last(), Some(&(121, 120, 208)));
    assert_eq!(cfg.pixel_dims(16, 15, 26), (121, 480, 832));
}
