//! The I2V side of LTX-2.5's prompt enhancer against torch 2.15 /
//! torchvision 0.29.2 / Pillow 13.0 / transformers 5.25.0 / diffusers 0.43.0
//! (`scripts/reference/fixtures_enhancer_vision.py`): the two bicubic
//! resizes (PIL for diffusers' prep, torchvision uint8 antialias for the
//! processor) byte-exact, the processor's sizes / patches / positions, the
//! vision tower's pooled and embedded features at 2e-3, greedy generation
//! from an image + text prompt (ids exact, logits at 2e-3), the released
//! manifest, and the real processor's I2V token ids.

use ltx_core::weights::{SafetensorsDir, WeightSource};
use ltx_cpu::Cpu;
use ltx_text::decoder::{Decoder, DecoderConfig};
use ltx_text::enhance::{self, GenerationConfig};
use ltx_text::image::{self, ImageProcessor, Resampler, Rgb8};
use ltx_text::vision::{self, VisionConfig, VisionTower};
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fixture() -> SafetensorsDir {
    SafetensorsDir::open(&dir().join("enhancer_vision_tiny.safetensors")).expect("fixture opens")
}

fn ints(src: &SafetensorsDir, k: &str) -> Vec<i64> {
    let (dt, _, b) = src.raw(k).unwrap();
    assert_eq!(dt, safetensors::Dtype::I64, "{k}");
    b.chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn img(src: &SafetensorsDir, k: &str) -> Rgb8 {
    let (dt, shape, b) = src.raw(k).unwrap();
    assert_eq!(dt, safetensors::Dtype::U8, "{k}");
    Rgb8 {
        height: shape[0],
        width: shape[1],
        data: b.to_vec(),
    }
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

fn diff(a: &Rgb8, b: &Rgb8) -> (usize, i32) {
    assert_eq!((a.width, a.height), (b.width, b.height));
    a.data.iter().zip(&b.data).fold((0, 0), |(n, m), (&x, &y)| {
        let d = (x as i32 - y as i32).abs();
        (n + (d > 0) as usize, m.max(d))
    })
}

#[test]
fn bicubic_resizes_match_pil_and_torchvision() {
    let src = fixture();
    let names: Vec<String> = src.names().map(String::from).collect();
    let mut cases = 0;
    for k in &names {
        let (r, rest) = if let Some(r) = k.strip_prefix("pil.") {
            (Resampler::Pil, r)
        } else if let Some(r) = k.strip_prefix("tv.") {
            (Resampler::Torch, r)
        } else {
            continue;
        };
        let (name, size) = rest.split_once('.').unwrap();
        let (h, w) = size.split_once('x').unwrap();
        let input = img(&src, &format!("resize.{name}"));
        let got = image::resize(&input, w.parse().unwrap(), h.parse().unwrap(), r);
        let (n, m) = diff(&got, &img(&src, k));
        eprintln!("{k}: {n} values differ, max {m}");
        assert_eq!(n, 0, "{k}: {n} values differ (max {m})");
        cases += 1;
    }
    assert_eq!(cases, 16);
    for name in ["a", "b"] {
        let got = image::prepare_enhance_image(&img(&src, &format!("resize.{name}")), 50);
        assert_eq!(
            diff(&got, &img(&src, &format!("prep.{name}"))).0,
            0,
            "prep.{name}"
        );
    }
}

#[test]
fn processor_sizes_and_patches_match() {
    let src = fixture();
    let s = ints(&src, "sizes");
    for c in s.chunks(4) {
        let got = image::aspect_ratio_preserving_size(c[0] as usize, c[1] as usize, 16, 280 * 9, 3)
            .unwrap();
        assert_eq!(got, (c[2] as usize, c[3] as usize), "{c:?}");
    }
    let p = ImageProcessor {
        patch: 4,
        max_soft_tokens: 70,
        pooling: 3,
    };
    let r = p.resize(&img(&src, "vision.image")).unwrap();
    assert_eq!(diff(&r, &img(&src, "vision.resized")), (0, 0));
    let patches = p.patchify(&r);
    let want = src
        .get("vision.pixel_values", &[patches.len(), 48])
        .unwrap();
    assert_eq!(patches.pixels, want);
    let pos = ints(&src, "vision.positions");
    let got: Vec<i64> = patches
        .positions
        .iter()
        .flat_map(|&(x, y)| [x as i64, y as i64])
        .collect();
    assert_eq!(got, pos);
    assert_eq!(p.soft_tokens(&patches), 60);
}

#[test]
fn vision_tower_matches_transformers() {
    let src = fixture();
    let be = Cpu;
    let cfg = VisionConfig::tiny();
    let t = VisionTower::load(&be, &src, cfg.clone()).unwrap();
    let p = ImageProcessor {
        patch: 4,
        max_soft_tokens: 70,
        pooling: 3,
    }
    .process(&img(&src, "vision.image"))
    .unwrap();
    let out = t.forward(&be, &p).unwrap();
    assert_eq!(out.tokens, 60);
    let pooled = src.get("vision.pooled", &[60, cfg.hidden]).unwrap();
    let embedded = src.get("vision.embedded", &[60, cfg.text_hidden]).unwrap();
    let (rp, re) = (rel(&out.pooled, &pooled), rel(&out.embedded, &embedded));
    eprintln!("pooled rel {rp:.2e}, embedded rel {re:.2e}");
    assert!(rp <= 2e-3 && re <= 2e-3);
    // Every manifest key is in the fixture.
    let m = vision::manifest(&cfg);
    assert!(ltx_core::weights::missing(&src, &m).is_empty());
}

#[test]
fn greedy_generation_from_an_image_matches_transformers() {
    let src = fixture();
    let be = Cpu;
    let dcfg = DecoderConfig::tiny();
    let vocab = dcfg.vocab;
    let dec = Decoder::load(&be, &src, dcfg, ltx_core::quant::WeightQuant::Native).unwrap();
    let tower = VisionTower::load(&be, &src, VisionConfig::tiny()).unwrap();
    let p = ImageProcessor {
        patch: 4,
        max_soft_tokens: 70,
        pooling: 3,
    }
    .process(&img(&src, "vision.image"))
    .unwrap();
    let feats = tower.forward(&be, &p).unwrap();
    let ids: Vec<u32> = ints(&src, "gen.input_ids")
        .iter()
        .map(|&v| v as u32)
        .collect();
    let pads = ints(&src, "gen.attention_mask")
        .iter()
        .take_while(|&&m| m == 0)
        .count();
    let want: Vec<u32> = ints(&src, "gen.generated")
        .iter()
        .map(|&v| v as u32)
        .collect();
    let logits = src.get("gen.logits", &[want.len(), vocab]).unwrap();
    let (e, ple) = enhance::multimodal_embeds(&dec, &ids[pads..], 297, &feats.embedded).unwrap();
    let g = GenerationConfig {
        max_new_tokens: want.len(),
        eos: vec![],
        ..GenerationConfig::ltx25()
    };
    let (got, steps) = enhance::generate_logits(
        &be,
        &dec,
        &ids,
        pads,
        Some((&e, &ple)),
        &g,
        true,
        &mut |_| {},
    )
    .unwrap();
    let worst = steps.iter().enumerate().fold(0f32, |m, (i, s)| {
        m.max(rel(s, &logits[i * vocab..][..vocab]))
    });
    eprintln!(
        "image + text ({} tokens): logits rel {worst:.2e}, ids {got:?}",
        ids.len() - pads
    );
    assert_eq!(got, want);
    assert!(worst <= 2e-3, "logits rel {worst}");
    // The image matters: text-only placeholders give other logits.
    let zeros = vec![0f32; feats.embedded.len()];
    let (e0, _) = enhance::multimodal_embeds(&dec, &ids[pads..], 297, &zeros).unwrap();
    let (_, s0) = enhance::generate_logits(
        &be,
        &dec,
        &ids,
        pads,
        Some((&e0, &ple)),
        &g,
        true,
        &mut |_| {},
    )
    .unwrap();
    assert!(rel(&s0[0], &logits[..vocab]) > 1e-2);
}

/// The released `prompt_enhancer/` @ 426936f: `config.json` parses to the
/// built-in config and the manifest is exactly the vision tower +
/// embed_vision keys of the shard headers (Range requests).
#[test]
fn vision_manifest_matches_the_released_checkpoint() {
    let cfg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir().join("enhancer_e2b_config.json")).unwrap(),
    )
    .unwrap();
    let vc = VisionConfig::from_json(&cfg).unwrap();
    assert_eq!(vc, VisionConfig::ltx25_enhancer());
    assert_eq!(
        ImageProcessor::from_json(&serde_json::json!({})).unwrap(),
        ImageProcessor::gemma4()
    );
    let shapes: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir().join("enhancer_e2b_vision_shapes.json")).unwrap(),
    )
    .unwrap();
    let shapes = shapes.as_object().unwrap();
    let m = vision::manifest(&vc);
    for (k, s) in &m {
        let got = shapes
            .get(k)
            .unwrap_or_else(|| panic!("{k} is not in the checkpoint"));
        let got: Vec<usize> = got["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(&got, s, "{k}");
    }
    assert_eq!(
        m.len(),
        shapes.len(),
        "checkpoint vision keys the manifest does not list"
    );
}

/// The real processor's I2V ids for an 832×480 frame (896×516 after
/// diffusers' prep, 1056×576 in the processor: 2376 patches, 264 soft
/// tokens). Needs the real tokenizer (`LTX_TOKENIZER`, skipped when absent).
#[test]
fn i2v_tokens_match_the_processor() {
    let s: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir().join("enhancer_vision_strings.json")).unwrap(),
    )
    .unwrap();
    let frame = Rgb8 {
        width: 832,
        height: 480,
        data: vec![128; 832 * 480 * 3],
    };
    let prepared = image::prepare_enhance_image(&frame, enhance::ENHANCE_IMAGE_LONG_SIDE);
    assert_eq!(
        [prepared.width as u64, prepared.height as u64],
        [
            s["prepared"][0].as_u64().unwrap(),
            s["prepared"][1].as_u64().unwrap()
        ]
    );
    let patches = ImageProcessor::gemma4().process(&prepared).unwrap();
    assert_eq!(patches.len() as u64, s["pixel_rows"].as_u64().unwrap());
    let p = std::env::var_os("LTX_TOKENIZER")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/claude-0/hf-ltx/tokenizer/tokenizer.json"));
    if !p.is_file() {
        eprintln!("skipped: {} is absent (set LTX_TOKENIZER)", p.display());
        return;
    }
    let tok = ltx_text::Tokenizer::from_file(&p).unwrap();
    let text = enhance::chat_template(
        enhance::LTX2_5_I2V_SYSTEM_PROMPT,
        &enhance::user_message(s["prompt"].as_str().unwrap(), true),
        true,
    );
    let text = enhance::expand_image_token(&text, ImageProcessor::gemma4().soft_tokens(&patches));
    let (ids, pads) = enhance::pad_to_alignment(&tok.encode_raw(&text).unwrap(), 0, 8);
    let want: Vec<u32> = s["input_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(ids, want);
    let mask: Vec<u64> = s["attention_mask"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(mask.iter().take_while(|&&m| m == 0).count(), pads);
}
