//! The LTX-2.5 DiT against diffusers' `LTX2VideoTransformer3DModel` on the
//! tiny fixture written by `scripts/reference/fixtures_dit.py`: RoPE tables,
//! block 0, and the full forward with `use_cross_timestep` on and off and
//! with `isolate_modalities`, and the STG pass (perturbed self-attention in
//! block 1, and in both blocks).

use ltx_core::Backend;
use ltx_core::weights::{SafetensorsDir, WeightSource};
use ltx_cpu::Cpu;
use ltx_model::dit::{DitInputs, LoadOptions, LtxDit, LtxDitConfig};
use std::path::PathBuf;

const F: usize = 3;
const H: usize = 4;
const W: usize = 5;
const NA: usize = 7;
const LT: usize = 8;
const TOL: f32 = 2e-3;

fn fixture() -> SafetensorsDir {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dit_tiny.safetensors");
    SafetensorsDir::open(&p).expect("fixture (run scripts/reference/fixtures_dit.py)")
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

fn get(src: &SafetensorsDir, name: &str) -> Vec<f32> {
    let s = src.shape(name).unwrap();
    src.get(name, &s).unwrap()
}

/// The reference tables are `[heads, rows, half]`; ours `[rows, heads, half]`.
fn to_row_major(t: &[f32], heads: usize, rows: usize) -> Vec<f32> {
    let half = t.len() / (heads * rows);
    let mut o = vec![0f32; t.len()];
    for h in 0..heads {
        for r in 0..rows {
            o[(r * heads + h) * half..][..half]
                .copy_from_slice(&t[(h * rows + r) * half..][..half]);
        }
    }
    o
}

#[test]
fn rope_tables_match() {
    let src = fixture();
    let cfg = LtxDitConfig::tiny();
    let vc = cfg.video_coords(F, H, W, 24.0);
    let ac = cfg.audio_coords(NA);
    let [v, a, cv, ca] = cfg.rope_tables(&vc, &ac);
    let nv = F * H * W;
    for (name, (c, s), heads, rows) in [
        ("video", v, cfg.heads, nv),
        ("audio", a, cfg.audio_heads, NA),
        ("cross_video", cv, cfg.heads, nv),
        ("cross_audio", ca, cfg.audio_heads, NA),
    ] {
        let wc = to_row_major(&get(&src, &format!("out.rope_{name}_cos")), heads, rows);
        let ws = to_row_major(&get(&src, &format!("out.rope_{name}_sin")), heads, rows);
        let (ec, es) = (rel(&c, &wc), rel(&s, &ws));
        eprintln!("rope {name}: cos {ec:.2e} sin {es:.2e}");
        assert!(ec < 1e-5 && es < 1e-5, "rope {name}: {ec} {es}");
    }
}

struct Run {
    video: Vec<f32>,
    audio: Vec<f32>,
}

fn run(src: &SafetensorsDir, cross: bool, iso: bool, layers: Option<usize>) -> Run {
    run_stg(src, cross, iso, layers, &[])
}

fn run_stg(
    src: &SafetensorsDir,
    cross: bool,
    iso: bool,
    layers: Option<usize>,
    stg: &[usize],
) -> Run {
    let be = Cpu;
    let cfg = LtxDitConfig::tiny();
    let dit = LtxDit::load(&be, cfg.clone(), src, &LoadOptions::default()).unwrap();
    let nv = F * H * W;
    let pos = dit.positions(&be, &cfg.video_coords(F, H, W, 24.0), &cfg.audio_coords(NA));
    let video = be.upload(&get(src, "in.video"));
    let audio = be.upload(&get(src, "in.audio"));
    let cv = be.upload(&get(src, "in.ctx_video"));
    let ca = be.upload(&get(src, "in.ctx_audio"));
    let tv = get(src, "in.t_video");
    let ta = get(src, "in.t_audio");
    let sigma = get(src, "in.sigma")[0];
    let kf: Vec<bool> = get(src, "in.keyframes").iter().map(|&v| v > 0.0).collect();
    assert_eq!(tv.len(), nv);
    let inp = DitInputs {
        video: &video,
        audio: &audio,
        ctx_video: &cv,
        ctx_audio: &ca,
        text_rows: LT,
        audio_text_rows: LT,
        video_timestep: &tv,
        audio_timestep: &ta,
        sigma,
        audio_sigma: ta[0],
        use_cross_timestep: cross,
        isolate_modalities: iso,
        keyframes: Some(&kf),
        stg_blocks: stg,
        pos: &pos,
    };
    match layers {
        Some(l) => {
            let (v, a, _) = dit.forward_blocks(&be, &inp, l);
            Run {
                video: be.download(&v),
                audio: be.download(&a),
            }
        }
        None => {
            let (v, a) = dit.forward(&be, &inp);
            Run {
                video: be.download(&v),
                audio: be.download(&a),
            }
        }
    }
}

fn check(src: &SafetensorsDir, r: Run, tag: &str) {
    let (ev, ea) = (
        rel(&r.video, &get(src, &format!("out.{tag}video"))),
        rel(&r.audio, &get(src, &format!("out.{tag}audio"))),
    );
    eprintln!("{tag}: video {ev:.2e} audio {ea:.2e}");
    assert!(ev <= TOL && ea <= TOL, "{tag}: video {ev} audio {ea}");
}

fn check_suffix(src: &SafetensorsDir, r: Run, suffix: &str) {
    let (ev, ea) = (
        rel(&r.video, &get(src, &format!("out.video{suffix}"))),
        rel(&r.audio, &get(src, &format!("out.audio{suffix}"))),
    );
    eprintln!("forward{suffix}: video {ev:.2e} audio {ea:.2e}");
    assert!(
        ev <= TOL && ea <= TOL,
        "forward{suffix}: video {ev} audio {ea}"
    );
}

#[test]
fn block0_matches() {
    let src = fixture();
    let r = run(&src, true, false, Some(1));
    check(&src, r, "block0_");
}

#[test]
fn forward_matches() {
    let src = fixture();
    check_suffix(&src, run(&src, true, false, None), "");
}

#[test]
fn forward_without_cross_timestep_matches() {
    let src = fixture();
    check_suffix(&src, run(&src, false, false, None), "_nocross");
}

#[test]
fn forward_isolated_matches() {
    let src = fixture();
    check_suffix(&src, run(&src, true, true, None), "_iso");
}

#[test]
fn forward_stg_block1_matches() {
    let src = fixture();
    check_suffix(&src, run_stg(&src, true, false, None, &[1]), "_stg1");
}

#[test]
fn forward_stg_both_blocks_matches() {
    let src = fixture();
    check_suffix(&src, run_stg(&src, true, false, None, &[0, 1]), "_stg01");
}
