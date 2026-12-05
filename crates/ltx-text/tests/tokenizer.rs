//! The real `tokenizer/tokenizer.json` of `Lightricks/LTX-2.5-Diffusers`
//! (32 MB, not committed) against transformers 5.25.0's `GemmaTokenizer` as
//! the pipeline calls it (strip, `add_special_tokens=True`, left padding to
//! 1024; the ids below are the unpadded ones). Set `LTX_TOKENIZER` to the file;
//! skipped when it is absent.

use ltx_text::Tokenizer;
use std::path::PathBuf;

#[test]
fn tokenizer_matches_transformers() {
    let p = std::env::var_os("LTX_TOKENIZER")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/claude-0/hf-ltx/tokenizer/tokenizer.json"));
    if !p.is_file() {
        eprintln!("skipped: {} is absent (set LTX_TOKENIZER)", p.display());
        return;
    }
    let tok = Tokenizer::from_file(&p).unwrap();
    let cases: [(&str, &[u32]); 3] = [
        (
            "  A red fox runs through fresh snow at dawn, cinematic, 35mm film grain.  ",
            &[
                236776, 2604, 37423, 8784, 1343, 5756, 7613, 657, 38306, 236764, 60420, 236764,
                236743, 236800, 236810, 3951, 4103, 11261, 236761,
            ],
        ),
        (
            "Zwei Katzen 🐱 spielen im Garten — «très» naïve!\nNew line\ttab",
            &[
                236953, 14902, 169156, 236743, 248039, 75429, 757, 82902, 2192, 2789, 1168, 4548,
                237167, 120362, 236888, 107, 4199, 1757, 255968, 4823,
            ],
        ),
        ("", &[]),
    ];
    for (prompt, want) in cases {
        assert_eq!(tok.encode(prompt, 1024).unwrap(), want, "{prompt:?}");
    }
    // Right truncation at max_length, no BOS.
    assert_eq!(tok.encode(cases[0].0, 4).unwrap(), &cases[0].1[..4]);
}

/// Every key of `gemma::manifest(GemmaConfig::ltx25())` is in the real
/// checkpoint's `text_encoder/model.safetensors.index.json` (66 KB; set
/// `LTX_TEXT_ENCODER_INDEX`; skipped when absent), and nothing of the text
/// path is left out.
#[test]
fn gemma_manifest_matches_the_released_index() {
    let p = std::env::var_os("LTX_TEXT_ENCODER_INDEX")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from("/tmp/claude-0/hf-ltx/text_encoder/model.safetensors.index.json")
        });
    let Ok(text) = std::fs::read_to_string(&p) else {
        eprintln!("skipped: {} is absent", p.display());
        return;
    };
    let m = ltx_text::gemma::manifest(&ltx_text::GemmaConfig::ltx25());
    for (name, _) in &m {
        assert!(
            text.contains(&format!("\"{name}\"")),
            "`{name}` not in the index"
        );
    }
    let lm_keys = text.matches("\"model.language_model.").count();
    assert_eq!(
        lm_keys,
        m.len(),
        "the index has text-path keys the manifest lacks"
    );
}
