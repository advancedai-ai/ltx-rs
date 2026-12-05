//! LTX-2.5's duration head against diffusers' `LTX2DurationHead` on the
//! fixture written by `scripts/reference/fixtures_duration_head.py` (tiny
//! config fed by the tiny connectors' outputs, f32 on CPU), the exact
//! `predict_num_frames` arithmetic, and the manifest against the released
//! checkpoint's safetensors header.

use ltx_core::{
    Backend,
    weights::{SafetensorsDir, WeightSource, missing},
};
use ltx_cpu::Cpu;
use ltx_model::duration_head::{DurationBounds, DurationHead, DurationHeadConfig, snap_frames};
use std::path::PathBuf;

fn fixture() -> Option<SafetensorsDir> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/duration_head_tiny.safetensors");
    if !p.is_file() {
        eprintln!(
            "skipped: {} is absent (run scripts/reference/fixtures_duration_head.py)",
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
    let m = DurationHeadConfig::tiny().manifest();
    assert!(
        missing(&src, &m).is_empty(),
        "missing: {:?}",
        missing(&src, &m)
    );
    let weights = src
        .names()
        .filter(|n| {
            !n.starts_with("input.") && !n.starts_with("expected.") && !n.starts_with("rounding.")
        })
        .count();
    assert_eq!(
        weights,
        m.len(),
        "the fixture has keys the manifest does not list"
    );
}

/// `Lightricks/LTX-2.5-Diffusers` `duration_head/diffusion_pytorch_model.safetensors`
/// @ 426936f (19 bf16 tensors; header fetched with a Range request,
/// 2026-12-04) against `DurationHeadConfig::ltx25().manifest()`, and the
/// released `config.json`.
#[test]
fn ltx25_manifest_matches_the_released_checkpoint() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/duration_head_ltx25_shapes.json");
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
        DurationHeadConfig::ltx25().manifest().into_iter().collect();
    assert_eq!(got, want);
    let cfg: serde_json::Value = serde_json::from_str(
        r#"{"_class_name": "LTX2DurationHead", "_diffusers_version": "0.40.0.dev0",
            "audio_cross_attention_dim": 2048, "mlp_hidden_dim": 256, "num_pooler_heads": 4,
            "num_queries": 1, "pooler_hidden_dim": 256, "video_cross_attention_dim": 4096}"#,
    )
    .unwrap();
    assert_eq!(
        DurationHeadConfig::from_json(&cfg).unwrap(),
        DurationHeadConfig::ltx25()
    );
}

#[test]
fn duration_head_matches_diffusers() {
    let Some(src) = fixture() else { return };
    let be = Cpu;
    let cfg = DurationHeadConfig::tiny();
    let head = DurationHead::load(&be, &src, cfg.clone()).unwrap();
    let (n, dv, da) = (16, cfg.video_dim, cfg.audio_dim);
    let video = src.get("input.video", &[2, n, dv]).unwrap();
    let audio = src.get("input.audio", &[2, n, da]).unwrap();
    let want = src.get("expected.seconds", &[2]).unwrap();
    let want_v = src.get("expected.seconds_video", &[2]).unwrap();
    let want_a = src.get("expected.seconds_audio", &[2]).unwrap();
    let pooled = src
        .get("expected.pooled", &[2, cfg.queries * cfg.hidden])
        .unwrap();
    let frames = src.get("expected.frames", &[2]).unwrap();
    let w = cfg.queries * cfg.hidden;
    let mut worst = 0f32;
    for i in 0..2 {
        let v = be.upload(&video[i * n * dv..][..n * dv]);
        let a = be.upload(&audio[i * n * da..][..n * da]);
        let (p, s) = head
            .forward_pooled(&be, Some((&v, n)), Some((&a, n)))
            .unwrap();
        let sv = head.seconds(&be, Some((&v, n)), None).unwrap();
        let sa = head.seconds(&be, None, Some((&a, n))).unwrap();
        let ep = rel(&p, &pooled[i * w..][..w]);
        let es = ((s - want[i]) / want[i]).abs();
        let ev = ((sv - want_v[i]) / want_v[i]).abs();
        let ea = ((sa - want_a[i]) / want_a[i]).abs();
        eprintln!(
            "prompt {i}: pooled {ep:.2e}, seconds {s} vs {} ({es:.2e}), video {ev:.2e}, audio {ea:.2e}",
            want[i]
        );
        worst = worst.max(ep).max(es).max(ev).max(ea);
        let snapped = snap_frames(s as f64, &DurationBounds::new(24.0, 8));
        assert_eq!(snapped.frames, frames[i] as usize);
    }
    assert!(worst <= TOL, "worst {worst}");
    assert!(head.seconds(&be, None, None).is_err());
}

#[test]
fn snap_frames_matches_predict_num_frames() {
    let Some(src) = fixture() else { return };
    let names: Vec<&str> = src.names().collect();
    assert!(names.contains(&"rounding.frames"));
    // f64 tensors: read raw so no value is rounded through f32.
    let raw = |k: &str| -> Vec<f64> {
        let (dt, _, b) = src.raw(k).unwrap();
        assert_eq!(dt, safetensors::Dtype::F64);
        b.chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let (s, fps, lo, hi, want) = (
        raw("rounding.seconds"),
        raw("rounding.fps"),
        raw("rounding.min"),
        raw("rounding.max"),
        raw("rounding.frames"),
    );
    for i in 0..s.len() {
        let b = DurationBounds {
            fps: fps[i],
            ratio: 8,
            min_seconds: lo[i],
            max_seconds: hi[i],
        };
        // The reference reads the prediction back from an f32 tensor.
        let got = snap_frames(s[i] as f32 as f64, &b);
        assert_eq!(
            got.frames, want[i] as usize,
            "case {i}: {} s at {} fps in [{}, {}]",
            s[i], fps[i], lo[i], hi[i]
        );
    }
    assert!(
        DurationBounds {
            min_seconds: 2.0,
            max_seconds: 2.0,
            ..DurationBounds::new(24.0, 8)
        }
        .validate()
        .is_err()
    );
}
