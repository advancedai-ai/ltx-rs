//! `--enhance-prompt`: diffusers' `LTX2ConditionPipeline.enhance_prompt`
//! with the dedicated `prompt_enhancer/` (Gemma 4 E2B, text path) and
//! `processor/`'s tokenizer, run before anything else loads and dropped
//! before the pipeline loads.
//!
//! With a frame condition (`generate --cond`) the enhancement is I2V, as
//! diffusers hands the enhancer the first condition image: the frame through
//! diffusers' 896 prep, Gemma 4's image processor and vision tower, and the
//! I2V system prompt.

use anyhow::{Context, Result, bail};
use ltx_core::{Backend, quant::WeightQuant, weights::SafetensorsDir, weights::Synthetic};
use ltx_text::{
    decoder::{Decoder, DecoderConfig},
    enhance::{self, Enhancer, GenerationConfig, ImageSide},
    image::{self, ImageProcessor, Rgb8},
    tokenizer::Tokenizer,
    vision::{VisionConfig, VisionTower},
};
use std::path::Path;

#[derive(clap::Args, Clone, Debug)]
pub struct EnhanceArgs {
    /// Most new tokens of the enhancer (diffusers' `prompt_max_new_tokens`,
    /// default 600).
    #[arg(long, default_value_t = 600)]
    pub enhance_max_tokens: usize,
    /// The enhancer's system prompt (default diffusers'
    /// `LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT`, or the I2V one with `--cond`).
    #[arg(long)]
    pub enhance_system_prompt: Option<String>,
    /// Sample with the checkpoint's own settings (temperature / top-k /
    /// top-p from `generation_config.json`) instead of the pipeline's greedy
    /// decoding. Draws do not match torch's generator.
    #[arg(long)]
    pub enhance_sample: bool,
    /// The sampler's seed (diffusers' `prompt_enhancement_seed`, 10).
    #[arg(long, default_value_t = 10)]
    pub enhance_seed: u64,
}

/// The generation settings: `GEMMA4_PROMPT_ENHANCEMENT_CONFIG` with the
/// checkpoint's EOS ids (and, with `--enhance-sample`, its sampling
/// defaults) from `generation_config.json` when present.
fn generation(a: &EnhanceArgs, gen_json: Option<&serde_json::Value>) -> GenerationConfig {
    let mut g = GenerationConfig {
        max_new_tokens: a.enhance_max_tokens,
        seed: a.enhance_seed,
        ..GenerationConfig::ltx25()
    };
    if let Some(v) = gen_json {
        match v.get("eos_token_id") {
            Some(serde_json::Value::Array(ids)) => {
                g.eos = ids
                    .iter()
                    .filter_map(|x| x.as_u64())
                    .map(|x| x as u32)
                    .collect()
            }
            Some(x) if x.is_u64() => g.eos = vec![x.as_u64().unwrap() as u32],
            _ => {}
        }
        if a.enhance_sample {
            if let Some(t) = v.get("temperature").and_then(|x| x.as_f64()) {
                g.temperature = t as f32;
            }
            g.top_k = v
                .get("top_k")
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .or(g.top_k);
            g.top_p = v
                .get("top_p")
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .or(g.top_p);
        }
    }
    if a.enhance_sample {
        g.do_sample = true;
    }
    g
}

/// Byte ids in the tiny vocabulary for the synthetic decoder, with an
/// image's placeholders expanded around the tiny image token.
fn synthetic_ids(text: &str, vocab: u32, image: Option<usize>) -> Vec<u32> {
    let bytes = |t: &str| {
        t.bytes()
            .map(|b| b as u32 % (vocab - 3))
            .collect::<Vec<u32>>()
    };
    match (image, text.split_once(enhance::IMAGE_TOKEN)) {
        (Some(n), Some((pre, post))) => {
            let mut ids = bytes(pre);
            ids.push(vocab - 2);
            ids.extend(std::iter::repeat_n(vocab - 3, n));
            ids.push(vocab - 1);
            ids.extend(bytes(post));
            ids
        }
        _ => bytes(text),
    }
}

/// Enhances each prompt in turn (one decoder load); with `image`, the first
/// prompt's enhancement is I2V (diffusers' I2V system prompt unless one is
/// given).
pub fn enhance_prompts<B: Backend>(
    be: &B,
    model_dir: Option<&Path>,
    extras_dir: Option<&Path>,
    synthetic: bool,
    a: &EnhanceArgs,
    prompts: &[String],
    image: Option<&Rgb8>,
) -> Result<Vec<String>> {
    let t0 = std::time::Instant::now();
    let mut out = Vec::with_capacity(prompts.len());
    if synthetic {
        // The tiny decoder (and an unclipped tiny vision tower) on synthetic
        // weights over byte ids: the whole generation path, letters for
        // output.
        let cfg = DecoderConfig::tiny();
        let vocab = cfg.vocab as u32;
        let s = Synthetic { seed: 11 };
        let dec = Decoder::load(be, &s, cfg, WeightQuant::Native)?;
        let g = GenerationConfig {
            max_new_tokens: a.enhance_max_tokens.min(16),
            eos: vec![],
            ..generation(a, None)
        };
        for (i, p) in prompts.iter().enumerate() {
            let img = image.filter(|_| i == 0);
            let (ids, embeds) = match img {
                Some(im) => {
                    let vc = VisionConfig {
                        clipped: false,
                        ..VisionConfig::tiny()
                    };
                    let tower = VisionTower::load(be, &s, vc)?;
                    let proc = ImageProcessor {
                        patch: 4,
                        max_soft_tokens: 70,
                        pooling: 3,
                    };
                    let patches = proc.process(&image::prepare_enhance_image(im, 64))?;
                    let feats = tower.forward(be, &patches)?;
                    let system = a
                        .enhance_system_prompt
                        .as_deref()
                        .unwrap_or(enhance::LTX2_5_I2V_SYSTEM_PROMPT);
                    let text =
                        enhance::chat_template(system, &enhance::user_message(p, true), true);
                    let ids = synthetic_ids(&text, vocab, Some(feats.tokens));
                    let (e, ple) =
                        enhance::multimodal_embeds(&dec, &ids, vocab - 3, &feats.embedded)?;
                    (ids, Some((e, ple)))
                }
                None => {
                    let system = a
                        .enhance_system_prompt
                        .as_deref()
                        .unwrap_or(enhance::LTX2_5_T2V_SYSTEM_PROMPT);
                    let text =
                        enhance::chat_template(system, &enhance::user_message(p, false), false);
                    (synthetic_ids(&text, vocab, None), None)
                }
            };
            let (ids, pads) = enhance::pad_to_alignment(&ids, 0, 8);
            let emb = embeds.as_ref().map(|(e, p)| (&e[..], &p[..]));
            let (new, _) = enhance::generate(be, &dec, &ids, pads, emb, &g, &mut |_| {})?;
            let words: String = new
                .iter()
                .map(|&t| (b'a' + (t % 26) as u8) as char)
                .collect();
            out.push(format!("{p} {words}"));
        }
    } else {
        let root = model_dir.context("--enhance-prompt needs --model-dir (or --synthetic)")?;
        let Some(pe) = crate::models::component_dir(Some(root), extras_dir, "prompt_enhancer")
        else {
            bail!(
                "--enhance-prompt: no prompt_enhancer/ under {} or the extras tree (--extras-dir; LTX-2.5's dedicated enhancer)",
                root.display()
            );
        };
        let read =
            |p: &Path| std::fs::read_to_string(p).with_context(|| format!("read {}", p.display()));
        let cfg_json: serde_json::Value = serde_json::from_str(&read(&pe.join("config.json"))?)
            .context("prompt_enhancer/config.json")?;
        let gen_path = pe.join("generation_config.json");
        let gen_json: Option<serde_json::Value> = match gen_path.is_file() {
            true => {
                Some(serde_json::from_str(&read(&gen_path)?).context("generation_config.json")?)
            }
            false => None,
        };
        let cfg = DecoderConfig::from_json(&cfg_json)?;
        let tok = ["processor", "tokenizer"]
            .iter()
            .filter_map(|d| crate::models::component_dir(Some(root), extras_dir, d))
            .map(|d| d.join("tokenizer.json"))
            .find(|p| p.is_file())
            .context("no processor/tokenizer.json (or tokenizer/tokenizer.json)")?;
        let tokenizer =
            Tokenizer::from_file(&tok).with_context(|| format!("tokenizer {}", tok.display()))?;
        let open = || SafetensorsDir::open(&pe).with_context(|| format!("open {}", pe.display()));
        let decoder = Decoder::open(be, open()?, cfg, WeightQuant::Native)?;
        let image_side = match image {
            Some(_) => {
                let vc = VisionConfig::from_json(&cfg_json)?;
                let tower = VisionTower::load(be, &open()?, vc)?;
                let pc = crate::models::component_dir(Some(root), extras_dir, "processor")
                    .map(|d| d.join("processor_config.json"))
                    .filter(|p| p.is_file());
                let processor = if let Some(pc) = pc {
                    let v: serde_json::Value =
                        serde_json::from_str(&read(&pc)?).context("processor_config.json")?;
                    ImageProcessor::from_json(&v)?
                } else {
                    ImageProcessor::gemma4()
                };
                let image_id = cfg_json
                    .get("image_token_id")
                    .and_then(|x| x.as_u64())
                    .map(|x| x as u32)
                    .or_else(|| tokenizer.token_id(enhance::IMAGE_TOKEN))
                    .context("no image token id")?;
                Some(ImageSide {
                    processor,
                    tower,
                    image_id,
                })
            }
            None => None,
        };
        eprintln!(
            "prompt enhancer loaded in {:.1}s",
            t0.elapsed().as_secs_f64()
        );
        let e = Enhancer {
            tokenizer,
            decoder,
            image: image_side,
        };
        let g = generation(a, gen_json.as_ref());
        for (i, p) in prompts.iter().enumerate() {
            let t = std::time::Instant::now();
            let sys = a.enhance_system_prompt.as_deref();
            out.push(match image.filter(|_| i == 0) {
                Some(im) => e.enhance_image(be, p, im, sys, &g)?,
                None => e.enhance(be, p, sys, &g)?,
            });
            eprintln!("prompt enhanced in {:.1}s", t.elapsed().as_secs_f64());
        }
    }
    for (p, e) in prompts.iter().zip(&out) {
        eprintln!("prompt: {p}");
        println!("enhanced prompt: {e}");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_follows_the_checkpoint_file() {
        let a = EnhanceArgs {
            enhance_max_tokens: 600,
            enhance_system_prompt: None,
            enhance_sample: false,
            enhance_seed: 10,
        };
        let v: serde_json::Value = serde_json::from_str(
            r#"{"do_sample": true, "eos_token_id": [1, 106, 50], "pad_token_id": 0, "temperature": 1.0, "top_k": 64, "top_p": 0.95}"#,
        )
        .unwrap();
        let g = generation(&a, Some(&v));
        assert_eq!(g, GenerationConfig::ltx25());
        let s = generation(
            &EnhanceArgs {
                enhance_sample: true,
                ..a
            },
            Some(&v),
        );
        assert!(s.do_sample && s.top_k == Some(64) && s.top_p == Some(0.95));
    }
}
