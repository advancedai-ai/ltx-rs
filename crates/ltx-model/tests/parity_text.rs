//! Parity of the text connectors with diffusers' `LTX2TextConnectors`, on the
//! fixture from `scripts/reference/fixtures_text.py` (skipped when absent).
//! The Rust side gets only the real (unpadded) rows of each hidden state.

use ltx_core::{
    Backend,
    weights::{SafetensorsDir, WeightSource},
};
use ltx_cpu::Cpu;
use ltx_model::connectors::{Connectors, ConnectorsConfig};
use std::path::PathBuf;

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    a.iter()
        .zip(b)
        .fold(0f32, |m, (x, y)| if (x - y).is_nan() { f32::INFINITY } else { m.max((x - y).abs()) })
        / scale
}

#[test]
fn parity_text_connectors() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/text_connectors_tiny.safetensors");
    if !p.is_file() {
        eprintln!("skipped: {} is absent (run scripts/reference/fixtures_text.py)", p.display());
        return;
    }
    let src = SafetensorsDir::open(&p).unwrap();
    let cfg = ConnectorsConfig::tiny();
    let be = Cpu;
    let conn = Connectors::load(&be, &src, cfg).unwrap();
    let (b, t, c, l) = (2, 16, cfg.caption_channels, cfg.text_proj_in_factor);
    let stacked = src.get("input.stacked", &[b, t, c * l]).unwrap();
    let mask = src.get("input.mask", &[b, t]).unwrap();
    let video = src.get("expected.video", &[b, t, 64]).unwrap();
    let audio = src.get("expected.audio", &[b, t, 32]).unwrap();
    let emask = src.get("expected.mask", &[b, t]).unwrap();
    let mut worst = 0f32;
    for bi in 0..b {
        let real: Vec<usize> = (0..t).filter(|&i| mask[bi * t + i] > 0.5).collect();
        let n = real.len();
        // Layer-major [L, n, C] from the fixture's `c·L + l` features.
        let mut lm = vec![0f32; l * n * c];
        for li in 0..l {
            for (r, &ti) in real.iter().enumerate() {
                for ci in 0..c {
                    lm[(li * n + r) * c + ci] = stacked[(bi * t + ti) * c * l + ci * l + li];
                }
            }
        }
        let ctx = conn
            .forward_stacked(&be, &be.upload(&lm), n, t)
            .unwrap();
        let ev = rel(&be.download(&ctx.video), &video[bi * t * 64..][..t * 64]);
        let ea = rel(&be.download(&ctx.audio), &audio[bi * t * 32..][..t * 32]);
        assert_eq!(ctx.mask, emask[bi * t..][..t].to_vec(), "mask, prompt {bi}");
        eprintln!("prompt {bi} (n = {n}): video {ev:.2e}, audio {ea:.2e}");
        worst = worst.max(ev).max(ea);
    }
    assert!(worst <= 2e-3, "connectors parity {worst:.3e} > 2e-3");
}
