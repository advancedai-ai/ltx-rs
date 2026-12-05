//! Parity of the Gemma 4 text encoder with transformers on the fixture from
//! `scripts/reference/fixtures_text.py` (skipped when absent): every hidden
//! state at the real-token rows, computed without the padding, and the whole
//! prompt path (token ids → Gemma → connectors) against diffusers'
//! connectors fixture, which was fed the same Gemma's stacked states.

use ltx_core::{
    Backend,
    quant::WeightQuant,
    weights::{SafetensorsDir, WeightSource},
};
use ltx_cpu::Cpu;
use ltx_model::connectors::{Connectors, ConnectorsConfig};
use ltx_text::{Gemma, GemmaConfig};
use std::path::PathBuf;

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    a.iter().zip(b).fold(0f32, |m, (x, y)| {
        if (x - y).is_nan() {
            f32::INFINITY
        } else {
            m.max((x - y).abs())
        }
    }) / scale
}

fn fixture(rel_path: &str) -> Option<SafetensorsDir> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel_path);
    if !p.is_file() {
        eprintln!(
            "skipped: {} is absent (run scripts/reference/fixtures_text.py)",
            p.display()
        );
        return None;
    }
    Some(SafetensorsDir::open(&p).unwrap())
}

const T: usize = 16;

/// Per prompt: (real ids, start row).
fn prompts(src: &SafetensorsDir) -> Vec<(Vec<u32>, usize)> {
    let ids = src.get("input.ids", &[2, T]).unwrap();
    let mask = src.get("input.mask", &[2, T]).unwrap();
    (0..2)
        .map(|b| {
            let start = (0..T).find(|&i| mask[b * T + i] > 0.5).unwrap();
            ((start..T).map(|i| ids[b * T + i] as u32).collect(), start)
        })
        .collect()
}

#[test]
fn parity_text_gemma() {
    let Some(src) = fixture("tests/fixtures/text_gemma_tiny.safetensors") else {
        return;
    };
    let cfg = GemmaConfig::tiny();
    let be = Cpu;
    let h = cfg.hidden;
    let mut worst = 0f32;
    for resident in [true, false] {
        let g = Gemma::load(&be, &src, cfg.clone(), WeightQuant::Native, resident).unwrap();
        for (b, (ids, start)) in prompts(&src).into_iter().enumerate() {
            let n = ids.len();
            let mut got: Vec<Vec<f32>> = Vec::new();
            let mut sink = |_l: usize, buf: &<Cpu as Backend>::Buf| {
                got.push(be.download(buf)[..n * h].to_vec());
                Ok(())
            };
            if resident {
                g.encode(&be, &ids, start, &mut sink).unwrap();
            } else {
                g.encode_streamed(&be, &src, &ids, start, &mut sink)
                    .unwrap();
            }
            assert_eq!(got.len(), cfg.states());
            for (l, gl) in got.iter().enumerate() {
                let want = src
                    .get(&format!("expected.hidden.{l}"), &[2, T, h])
                    .unwrap();
                let e = rel(gl, &want[(b * T + start) * h..][..n * h]);
                eprintln!("resident {resident} prompt {b} (n = {n}) state {l}: {e:.2e}");
                worst = worst.max(e);
            }
        }
    }
    assert!(worst <= 2e-3, "Gemma parity {worst:.3e} > 2e-3");
}

#[test]
fn parity_text_prompt_path() {
    let (Some(gsrc), Some(csrc)) = (
        fixture("tests/fixtures/text_gemma_tiny.safetensors"),
        fixture("../ltx-model/tests/fixtures/text_connectors_tiny.safetensors"),
    ) else {
        return;
    };
    let be = Cpu;
    let g = Gemma::load(&be, &gsrc, GemmaConfig::tiny(), WeightQuant::Native, true).unwrap();
    let conn = Connectors::load(&be, &csrc, ConnectorsConfig::tiny()).unwrap();
    let video = csrc.get("expected.video", &[2, T, 64]).unwrap();
    let audio = csrc.get("expected.audio", &[2, T, 32]).unwrap();
    let mut worst = 0f32;
    for (b, (ids, _)) in prompts(&gsrc).into_iter().enumerate() {
        let ctx = ltx_text::encode_ids(&be, &g, &conn, &ids, T).unwrap();
        let ev = rel(&be.download(&ctx.video), &video[b * T * 64..][..T * 64]);
        let ea = rel(&be.download(&ctx.audio), &audio[b * T * 32..][..T * 32]);
        eprintln!("prompt {b}: video {ev:.2e}, audio {ea:.2e}");
        assert_eq!(ctx.mask, vec![1.0; T]);
        worst = worst.max(ev).max(ea);
    }
    assert!(worst <= 2e-3, "prompt path parity {worst:.3e} > 2e-3");
}
