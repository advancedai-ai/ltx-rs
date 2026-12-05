//! LTX-2.5's prompt enhancer against transformers 5.25.0 /
//! diffusers 0.43.0 (`scripts/reference/fixtures_enhancer.py`): the Gemma 4
//! E2B-style decoder's greedy generation (token ids exact, every step's
//! logits at 2e-3) on a tiny random model, the sampler's filters, and the
//! string side of `enhance_prompt` (template, tokens, decode, cleaning).

use ltx_core::{
    quant::WeightQuant,
    rng::Rng,
    weights::{SafetensorsDir, WeightSource, missing},
};
use ltx_cpu::Cpu;
use ltx_text::decoder::{Decoder, DecoderConfig, manifest};
use ltx_text::enhance::{self, GenerationConfig};
use std::path::PathBuf;

fn fixture() -> Option<SafetensorsDir> {
    let p =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/enhancer_tiny.safetensors");
    if !p.is_file() {
        eprintln!(
            "skipped: {} is absent (run scripts/reference/fixtures_enhancer.py)",
            p.display()
        );
        return None;
    }
    Some(SafetensorsDir::open(&p).expect("fixture opens"))
}

fn ints(src: &SafetensorsDir, k: &str) -> Vec<i64> {
    let (dt, _, b) = src.raw(k).unwrap();
    assert_eq!(dt, safetensors::Dtype::I64, "{k}");
    b.chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b
        .iter()
        .filter(|v| v.is_finite())
        .fold(0f32, |m, v| m.max(v.abs()))
        + 1e-6;
    a.iter().zip(b).fold(0f32, |m, (x, y)| {
        if x.is_infinite() && y.is_infinite() && x.signum() == y.signum() {
            m
        } else {
            m.max((x - y).abs())
        }
    }) / scale
}

#[test]
fn manifest_matches_the_fixture() {
    let Some(src) = fixture() else { return };
    let m = manifest(&DecoderConfig::tiny());
    assert!(
        missing(&src, &m).is_empty(),
        "missing: {:?}",
        missing(&src, &m)
    );
    let weights = src
        .names()
        .filter(|n| !n.starts_with("case") && !n.starts_with("sampler."))
        .count();
    assert_eq!(
        weights,
        m.len(),
        "the fixture has keys the manifest does not list"
    );
}

#[test]
fn greedy_generation_matches_transformers() {
    let Some(src) = fixture() else { return };
    let be = Cpu;
    let cfg = DecoderConfig::tiny();
    let vocab = cfg.vocab;
    let dec = Decoder::load(&be, &src, cfg, WeightQuant::Native).unwrap();
    for c in 0..3 {
        let ids: Vec<u32> = ints(&src, &format!("case{c}.input_ids"))
            .iter()
            .map(|&v| v as u32)
            .collect();
        let mask = ints(&src, &format!("case{c}.attention_mask"));
        let pads = mask.iter().take_while(|&&m| m == 0).count();
        let ngram = ints(&src, &format!("case{c}.ngram"))[0] as usize;
        let want: Vec<u32> = ints(&src, &format!("case{c}.generated"))
            .iter()
            .map(|&v| v as u32)
            .collect();
        let logits = src
            .get(&format!("case{c}.logits"), &[want.len(), vocab])
            .unwrap();
        let g = GenerationConfig {
            max_new_tokens: want.len(),
            do_sample: false,
            no_repeat_ngram: ngram,
            eos: vec![],
            ..GenerationConfig::ltx25()
        };
        let (got, steps) =
            enhance::generate_logits(&be, &dec, &ids, pads, None, &g, true, &mut |_| {}).unwrap();
        let mut worst = 0f32;
        for (i, s) in steps.iter().enumerate() {
            worst = worst.max(rel(s, &logits[i * vocab..][..vocab]));
        }
        eprintln!(
            "case {c} ({} prompt tokens, ngram {ngram}): logits rel {worst:.2e}, ids {got:?}",
            ids.len() - pads
        );
        assert_eq!(got, want, "case {c}");
        assert!(worst <= 2e-3, "case {c}: logits rel {worst}");

        // Stopping: an EOS id ends the sequence on (and including) it.
        let stop = want[5];
        let first = want.iter().position(|&t| t == stop).unwrap();
        let (got, _) = enhance::generate(
            &be,
            &dec,
            &ids,
            pads,
            None,
            &GenerationConfig {
                eos: vec![stop],
                ..g.clone()
            },
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(got, &want[..=first]);
    }
}

#[test]
fn sampler_filters_match_transformers() {
    let Some(src) = fixture() else { return };
    let v = 300;
    let scores = src.get("sampler.scores", &[4, v]).unwrap();
    let check = |name: &str, f: &dyn Fn(&mut [f32]), rows: &[f32]| {
        let want = src.get(name, &[4, v]).unwrap();
        for r in 0..4 {
            let mut s = rows[r * v..][..v].to_vec();
            f(&mut s);
            let w = &want[r * v..][..v];
            for j in 0..v {
                assert_eq!(
                    s[j].is_finite(),
                    w[j].is_finite(),
                    "{name} row {r} token {j}: {} vs {}",
                    s[j],
                    w[j]
                );
            }
            assert!(rel(&s, w) < 1e-6, "{name} row {r}");
        }
    };
    check(
        "sampler.temperature",
        &|s| enhance::temperature(s, 0.7),
        &scores,
    );
    check("sampler.top_k", &|s| enhance::top_k(s, 64), &scores);
    let row0: Vec<f32> = (0..4).flat_map(|_| scores[..v].to_vec()).collect();
    check("sampler.top_k_ties", &|s| enhance::top_k(s, 5), &row0);
    check("sampler.top_p", &|s| enhance::top_p(s, 0.95), &scores);
    check("sampler.top_p_small", &|s| enhance::top_p(s, 0.1), &scores);
    check(
        "sampler.chain",
        &|s| {
            enhance::temperature(s, 1.3);
            enhance::top_k(s, 64);
            enhance::top_p(s, 0.9);
        },
        &scores,
    );
}

/// Draws follow the filtered distribution and never leave its support.
#[test]
fn sampling_draws_from_the_filtered_distribution() {
    let scores: Vec<f32> = vec![2.0, 1.0, 0.5, -1.0, 3.0, f32::NEG_INFINITY];
    let mut rng = Rng::new(10);
    let n = 200_000;
    let mut count = [0usize; 6];
    for _ in 0..n {
        count[enhance::sample(&scores, &mut rng) as usize] += 1;
    }
    let z: f64 = scores
        .iter()
        .filter(|s| s.is_finite())
        .map(|s| (*s as f64).exp())
        .sum();
    for (i, &s) in scores.iter().enumerate() {
        let p = if s.is_finite() {
            (s as f64).exp() / z
        } else {
            0.0
        };
        let got = count[i] as f64 / n as f64;
        assert!((got - p).abs() < 5e-3, "token {i}: {got} vs {p}");
    }
    // The whole step with top-k 2: only the two best tokens come out.
    let cfg = GenerationConfig {
        do_sample: true,
        top_k: Some(2),
        top_p: None,
        no_repeat_ngram: 0,
        ..GenerationConfig::ltx25()
    };
    for _ in 0..1000 {
        let t = enhance::next_token(&mut scores.clone(), &[], &cfg, &mut rng);
        assert!(t == 0 || t == 4);
    }
}

#[test]
fn no_repeat_ngram_bans() {
    // History 1 2 3 1 2: the 3-gram (1, 2, 3) bans 3 after "1 2".
    assert_eq!(enhance::banned_ngram_tokens(&[1, 2, 3, 1, 2], 3), vec![3]);
    assert_eq!(enhance::banned_ngram_tokens(&[1, 2, 3, 1, 2], 2), vec![3]);
    assert_eq!(enhance::banned_ngram_tokens(&[1, 2], 3), Vec::<u32>::new());
    assert_eq!(enhance::banned_ngram_tokens(&[5, 5, 5], 2), vec![5]);
}

fn strings() -> serde_json::Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/enhancer_strings.json");
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

#[test]
fn templates_and_cleaning_match_diffusers() {
    let s = strings();
    assert_eq!(
        s["t2v_system_prompt"].as_str().unwrap(),
        enhance::LTX2_5_T2V_SYSTEM_PROMPT
    );
    assert_eq!(
        s["i2v_system_prompt"].as_str().unwrap(),
        enhance::LTX2_5_I2V_SYSTEM_PROMPT
    );
    for c in s["t2v"].as_array().unwrap() {
        let p = c["prompt"].as_str().unwrap();
        let t = enhance::chat_template(
            enhance::LTX2_5_T2V_SYSTEM_PROMPT,
            &enhance::user_message(p, false),
            false,
        );
        assert_eq!(t, c["template"].as_str().unwrap());
    }
    for c in s["i2v"].as_array().unwrap() {
        let p = c["prompt"].as_str().unwrap();
        let t = enhance::chat_template(
            enhance::LTX2_5_I2V_SYSTEM_PROMPT,
            &enhance::user_message(p, true),
            true,
        );
        assert_eq!(t, c["template"].as_str().unwrap());
    }
    for c in s["cleans"]
        .as_array()
        .unwrap()
        .iter()
        .chain(s["decodes"].as_array().unwrap())
    {
        let text = c
            .get("text")
            .or(c.get("decoded"))
            .unwrap()
            .as_str()
            .unwrap();
        assert_eq!(
            enhance::clean_response(text),
            c["cleaned"].as_str().unwrap(),
            "{text:?}"
        );
    }
    assert_eq!(
        enhance::pad_to_alignment(&[7, 8, 9], 0, 8),
        (vec![0, 0, 0, 0, 0, 7, 8, 9], 5)
    );
    assert_eq!(enhance::pad_to_alignment(&[1; 8], 0, 8).1, 0);
}

/// The real tokenizer (`processor/tokenizer.json`, 32 MB, not committed;
/// `LTX_TOKENIZER`, skipped when absent): template ids (padded) and decodes.
#[test]
fn tokens_match_transformers() {
    let p = std::env::var_os("LTX_TOKENIZER")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/claude-0/hf-ltx/tokenizer/tokenizer.json"));
    if !p.is_file() {
        eprintln!("skipped: {} is absent (set LTX_TOKENIZER)", p.display());
        return;
    }
    let tok = ltx_text::Tokenizer::from_file(&p).unwrap();
    let s = strings();
    for c in s["t2v"].as_array().unwrap() {
        let ids = tok.encode_raw(c["template"].as_str().unwrap()).unwrap();
        let (ids, _) = enhance::pad_to_alignment(&ids, 0, 8);
        let want: Vec<u32> = c["input_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(ids, want);
    }
    for c in s["decodes"].as_array().unwrap() {
        let ids: Vec<u32> = c["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(
            tok.decode(&ids, true).unwrap(),
            c["decoded"].as_str().unwrap()
        );
    }
    let sp = &s["special"];
    assert_eq!(
        tok.token_id(enhance::IMAGE_TOKEN),
        sp["image"].as_u64().map(|v| v as u32)
    );
}

/// The released `prompt_enhancer/` (`Lightricks/LTX-2.5-Diffusers` @
/// 426936f): its `config.json` parses to the built-in E2B config, and the
/// text path's manifest is exactly the `model.language_model.*` keys and
/// shapes of the three shards' safetensors headers (fetched by Range
/// request; the towers are not part of the text path).
#[test]
fn manifest_matches_the_released_checkpoint() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let cfg_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("enhancer_e2b_config.json")).unwrap(),
    )
    .unwrap();
    let cfg = DecoderConfig::from_json(&cfg_json).unwrap();
    assert_eq!(cfg, DecoderConfig::ltx25_enhancer());
    let shapes: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("enhancer_e2b_text_shapes.json")).unwrap(),
    )
    .unwrap();
    let shapes = shapes.as_object().unwrap();
    let m = manifest(&cfg);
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
        // `layer_scalar` is stored as [1].
        assert_eq!(&got, s, "{k}");
    }
    let listed: std::collections::HashSet<&str> = m.iter().map(|(k, _)| k.as_str()).collect();
    let extra: Vec<&String> = shapes
        .keys()
        .filter(|k| !listed.contains(k.as_str()))
        .collect();
    assert!(
        extra.is_empty(),
        "checkpoint keys the manifest does not list: {extra:?}"
    );
}
