//! LTX-2.5's prompt enhancer: diffusers 0.43.0 `LTX2Pipeline.enhance_prompt`
//! with the dedicated `prompt_enhancer/` (Gemma 4 E2B, [`crate::decoder`])
//! and `processor/` (Gemma 4's chat template + the tokenizer, the same
//! `tokenizer.json` as the text encoder's).
//!
//! The flow: messages `[system, user "user prompt: {prompt}"]` (I2V: user
//! `[image, "User Raw Input Prompt: {prompt}."]`) → the chat template with
//! the generation prompt → tokens (the template carries `<bos>`) → left
//! padding with `<pad>` to a multiple of 8 (`_pad_inputs_for_attention_
//! alignment`; the pads are masked, so only the n-gram rule sees them) →
//! `generate` with `GEMMA4_PROMPT_ENHANCEMENT_CONFIG` (greedy,
//! `no_repeat_ngram_size=5`, 600 new tokens, seed 10, EOS ids `[1, 106, 50]`
//! from the checkpoint's `generation_config.json`) → decode the new tokens
//! with `skip_special_tokens=True` → [`clean_response`].
//!
//! Sampling (`do_sample`, the checkpoint's own defaults: temperature 1,
//! top-k 64, top-p 0.95) runs transformers' warpers in its order
//! (temperature, top-k, top-p) and draws from [`ltx_core::rng::Rng`]: the
//! filters match transformers', the draws cannot match torch's generator.

use ltx_core::{Error, Result, backend::Backend, rng::Rng};

use crate::decoder::{Decoder, KvCache};
use crate::image::{ImageProcessor, Patches, Rgb8, prepare_enhance_image};
use crate::tokenizer::Tokenizer;
use crate::vision::VisionTower;

/// diffusers `LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT`.
pub const LTX2_5_T2V_SYSTEM_PROMPT: &str = include_str!("prompts/ltx2_5_t2v.txt");
/// diffusers `LTX2_5_I2V_DEFAULT_SYSTEM_PROMPT`.
pub const LTX2_5_I2V_SYSTEM_PROMPT: &str = include_str!("prompts/ltx2_5_i2v.txt");

/// The image placeholder of the chat template (`<|image|>`).
pub const IMAGE_TOKEN: &str = "<|image|>";

/// Gemma 4's chat template (`processor/chat_template.jinja`) for the two
/// message lists `enhance_prompt` builds, with `add_generation_prompt`:
/// the template trims each message's text.
pub fn chat_template(system: &str, user: &str, image: bool) -> String {
    format!(
        "<bos><|turn>system\n{}<turn|>\n<|turn>user\n{}{}<turn|>\n<|turn>model\n",
        system.trim(),
        if image { IMAGE_TOKEN } else { "" },
        user.trim()
    )
}

/// The user message of a T2V (`image` false) or I2V enhancement.
pub fn user_message(prompt: &str, image: bool) -> String {
    if image {
        format!("User Raw Input Prompt: {prompt}.")
    } else {
        format!("user prompt: {prompt}")
    }
}

/// `_pad_inputs_for_attention_alignment`: left pads to a multiple of
/// `alignment`, and how many.
pub fn pad_to_alignment(ids: &[u32], pad: u32, alignment: usize) -> (Vec<u32>, usize) {
    let n = ids.len().div_ceil(alignment) * alignment;
    let p = n - ids.len();
    let mut out = vec![pad; p];
    out.extend_from_slice(ids);
    (out, p)
}

/// diffusers `clean_response` (from ltx-pipelines): typographic quotes,
/// dashes and spaces to ASCII, then drop everything before the first
/// letter.
pub fn clean_response(text: &str) -> String {
    let t: String = text
        .chars()
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' | '\u{2032}' => '\'',
            '\u{201c}' | '\u{201d}' => '"',
            '\u{2014}' | '\u{2013}' | '\u{2212}' => '-',
            '\u{00a0}' => ' ',
            c => c,
        })
        .collect();
    match t.char_indices().find(|(_, c)| c.is_alphabetic()) {
        Some((i, _)) => t[i..].to_string(),
        None => t,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    /// `no_repeat_ngram_size` (0: off).
    pub no_repeat_ngram: usize,
    pub eos: Vec<u32>,
    pub seed: u64,
}

impl GenerationConfig {
    /// `GEMMA4_PROMPT_ENHANCEMENT_CONFIG` over the checkpoint's
    /// `generation_config.json`: greedy (`do_sample=False` overrides the
    /// file's sampling, whose top-k / top-p are then unused),
    /// `no_repeat_ngram_size=5`, 600 new tokens, seed 10.
    pub fn ltx25() -> Self {
        Self {
            max_new_tokens: 600,
            do_sample: false,
            temperature: 1.0,
            top_k: Some(64),
            top_p: Some(0.95),
            no_repeat_ngram: 5,
            eos: vec![1, 106, 50],
            seed: 10,
        }
    }
}

/// `NoRepeatNGramLogitsProcessor`: tokens that would complete an n-gram
/// already in `history` (prompt, pads included, and the generated tokens).
pub fn banned_ngram_tokens(history: &[u32], n: usize) -> Vec<u32> {
    if n == 0 || history.len() + 1 < n {
        return vec![];
    }
    let prefix = &history[history.len() + 1 - n..];
    let mut out = Vec::new();
    for w in history.windows(n) {
        if &w[..n - 1] == prefix && !out.contains(&w[n - 1]) {
            out.push(w[n - 1]);
        }
    }
    out
}

/// `TemperatureLogitsWarper`.
pub fn temperature(scores: &mut [f32], t: f32) {
    for s in scores {
        *s /= t;
    }
}

/// `TopKLogitsWarper` (min_tokens_to_keep 1): scores below the k-th
/// largest become −∞ (ties at the boundary stay).
pub fn top_k(scores: &mut [f32], k: usize) {
    let k = k.clamp(1, scores.len());
    let mut sorted: Vec<f32> = scores.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let kth = sorted[k - 1];
    for s in scores {
        if *s < kth {
            *s = f32::NEG_INFINITY;
        }
    }
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let m = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let e: Vec<f32> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

/// `TopPLogitsWarper` (min_tokens_to_keep 1): sort ascending, remove the
/// tokens whose cumulative probability is ≤ `1 − p`, always keep the most
/// likely.
pub fn top_p(scores: &mut [f32], p: f32) {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let sorted: Vec<f32> = idx.iter().map(|&i| scores[i]).collect();
    let probs = softmax(&sorted);
    let mut cum = 0f32;
    let last = idx.len() - 1;
    for (j, &i) in idx.iter().enumerate() {
        cum += probs[j];
        if cum <= 1.0 - p && j != last {
            scores[i] = f32::NEG_INFINITY;
        }
    }
}

/// The first index of the maximum (`torch.argmax`).
pub fn argmax(scores: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &s) in scores.iter().enumerate() {
        if s > scores[best] {
            best = i;
        }
    }
    best as u32
}

/// One draw from `softmax(scores)`.
pub fn sample(scores: &[f32], rng: &mut Rng) -> u32 {
    let p = softmax(scores);
    let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let mut c = 0f64;
    let mut pick = argmax(scores);
    for (i, &q) in p.iter().enumerate() {
        if q > 0.0 {
            c += q as f64;
            pick = i as u32;
            if u < c {
                break;
            }
        }
    }
    pick
}

/// The next token from one step's logits.
pub fn next_token(
    logits: &mut [f32],
    history: &[u32],
    cfg: &GenerationConfig,
    rng: &mut Rng,
) -> u32 {
    for t in banned_ngram_tokens(history, cfg.no_repeat_ngram) {
        logits[t as usize] = f32::NEG_INFINITY;
    }
    if !cfg.do_sample {
        return argmax(logits);
    }
    if cfg.temperature != 1.0 {
        temperature(logits, cfg.temperature);
    }
    if let Some(k) = cfg.top_k
        && k > 0
    {
        top_k(logits, k);
    }
    if let Some(p) = cfg.top_p
        && p < 1.0
    {
        top_p(logits, p);
    }
    sample(logits, rng)
}

/// `generate` on one sequence: `ids` (left pads first, `pads` of them;
/// pads are masked out, so the model never sees them) → the new tokens,
/// the stopping EOS included. `embeds` replaces the model's input
/// embeddings of the real tokens (soft image tokens), with `ple_ids` for
/// the per-layer table. `on_token` sees each new token.
#[allow(clippy::too_many_arguments)]
pub fn generate<B: Backend>(
    be: &B,
    dec: &Decoder<B>,
    ids: &[u32],
    pads: usize,
    embeds: Option<(&[f32], &[u32])>,
    cfg: &GenerationConfig,
    on_token: &mut dyn FnMut(u32),
) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
    generate_logits(be, dec, ids, pads, embeds, cfg, false, on_token)
}

/// [`generate`], also returning every step's raw logits when `keep`.
#[allow(clippy::too_many_arguments)]
pub fn generate_logits<B: Backend>(
    be: &B,
    dec: &Decoder<B>,
    ids: &[u32],
    pads: usize,
    embeds: Option<(&[f32], &[u32])>,
    cfg: &GenerationConfig,
    keep: bool,
    on_token: &mut dyn FnMut(u32),
) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
    let real = &ids[pads..];
    if real.is_empty() {
        return Err(Error::Msg("generate: empty prompt".into()));
    }
    let mut cache: KvCache<B> = dec.new_cache(be, real.len() + cfg.max_new_tokens);
    let mut history = ids.to_vec();
    let mut out = Vec::new();
    let mut all = Vec::new();
    let mut rng = Rng::new(cfg.seed);
    if cfg.max_new_tokens == 0 {
        return Ok((out, all));
    }
    let mut logits = match embeds {
        Some((e, ple)) => dec.forward_embeds(be, &mut cache, e, ple)?,
        None => dec.forward(be, &mut cache, real)?,
    };
    loop {
        if keep {
            all.push(logits.clone());
        }
        let t = next_token(&mut logits, &history, cfg, &mut rng);
        out.push(t);
        history.push(t);
        on_token(t);
        if cfg.eos.contains(&t) || out.len() >= cfg.max_new_tokens {
            break;
        }
        logits = dec.forward(be, &mut cache, &[t])?;
    }
    Ok((out, all))
}

/// `<|image>` and `<image|>`, around the expanded placeholders.
pub const BOI_TOKEN: &str = "<|image>";
pub const EOI_TOKEN: &str = "<image|>";

/// The processor's `replace_image_token`: each `<|image|>` of `text`
/// becomes `<|image>` + `<|image|>` × `soft_tokens` + `<image|>`.
pub fn expand_image_token(text: &str, soft_tokens: usize) -> String {
    text.replace(
        IMAGE_TOKEN,
        &format!("{BOI_TOKEN}{}{EOI_TOKEN}", IMAGE_TOKEN.repeat(soft_tokens)),
    )
}

/// Input embeddings of the real (unpadded) `ids` with the rows of
/// `image_id` replaced by `features` `[k, hidden]` in order, and the
/// per-layer ids (placeholders as `<pad>`), as `Gemma4Model.forward` builds
/// them.
pub fn multimodal_embeds<B: Backend>(
    dec: &Decoder<B>,
    ids: &[u32],
    image_id: u32,
    features: &[f32],
) -> Result<(Vec<f32>, Vec<u32>)> {
    let h = dec.cfg.hidden;
    let n_img = ids.iter().filter(|&&t| t == image_id).count();
    if n_img * h != features.len() {
        return Err(Error::Msg(format!(
            "image features and image tokens do not match: {n_img} tokens, {} features",
            features.len() / h.max(1)
        )));
    }
    let pad = dec.cfg.pad_id;
    let ple: Vec<u32> = ids
        .iter()
        .map(|&t| if t == image_id { pad } else { t })
        .collect();
    let mut e = dec.embed(&ple)?;
    let mut k = 0;
    for (r, &t) in ids.iter().enumerate() {
        if t == image_id {
            e[r * h..][..h].copy_from_slice(&features[k * h..][..h]);
            k += 1;
        }
    }
    Ok((e, ple))
}

/// The image side: processor settings, the vision tower and the
/// placeholder's id.
pub struct ImageSide<B: Backend> {
    pub processor: ImageProcessor,
    pub tower: VisionTower<B>,
    pub image_id: u32,
}

/// The text side of `enhance_prompt` around a decoder, with the image side
/// for I2V.
pub struct Enhancer<B: Backend> {
    pub tokenizer: Tokenizer,
    pub decoder: Decoder<B>,
    pub image: Option<ImageSide<B>>,
}

/// diffusers' `_ENHANCE_IMAGE_LONG_SIDE`.
pub const ENHANCE_IMAGE_LONG_SIDE: usize = 896;

impl<B: Backend> Enhancer<B> {
    /// T2V enhancement of `prompt` with `system` (default: the LTX-2.5 T2V
    /// system prompt).
    pub fn enhance(
        &self,
        be: &B,
        prompt: &str,
        system: Option<&str>,
        cfg: &GenerationConfig,
    ) -> Result<String> {
        let system = system.unwrap_or(LTX2_5_T2V_SYSTEM_PROMPT);
        let text = chat_template(system, &user_message(prompt, false), false);
        let ids = self.tokenizer.encode_raw(&text)?;
        let (ids, pads) = pad_to_alignment(&ids, self.decoder.cfg.pad_id, 8);
        let (new, _) = generate(be, &self.decoder, &ids, pads, None, cfg, &mut |_| {})?;
        Ok(clean_response(&self.tokenizer.decode(&new, true)?))
    }

    /// The token ids (padded, and how many pads) and the processed image of
    /// an I2V enhancement: diffusers' 896 long-side prep, the processor, the
    /// template with the placeholders expanded.
    pub fn i2v_inputs(
        &self,
        prompt: &str,
        image: &Rgb8,
        system: Option<&str>,
    ) -> Result<(Vec<u32>, usize, Patches)> {
        let side = self
            .image
            .as_ref()
            .ok_or_else(|| Error::Msg("I2V enhancement needs the vision tower".into()))?;
        let prepared = prepare_enhance_image(image, ENHANCE_IMAGE_LONG_SIDE);
        let patches = side.processor.process(&prepared)?;
        let system = system.unwrap_or(LTX2_5_I2V_SYSTEM_PROMPT);
        let text = chat_template(system, &user_message(prompt, true), true);
        let text = expand_image_token(&text, side.processor.soft_tokens(&patches));
        let ids = self.tokenizer.encode_raw(&text)?;
        let (ids, pads) = pad_to_alignment(&ids, self.decoder.cfg.pad_id, 8);
        Ok((ids, pads, patches))
    }

    /// I2V enhancement: the condition frame through the vision tower, its
    /// soft tokens in place of the placeholders, `system` defaulting to the
    /// LTX-2.5 I2V system prompt.
    pub fn enhance_image(
        &self,
        be: &B,
        prompt: &str,
        image: &Rgb8,
        system: Option<&str>,
        cfg: &GenerationConfig,
    ) -> Result<String> {
        let (ids, pads, patches) = self.i2v_inputs(prompt, image, system)?;
        let side = self.image.as_ref().expect("checked");
        let feats = side.tower.forward(be, &patches)?;
        let (e, ple) =
            multimodal_embeds(&self.decoder, &ids[pads..], side.image_id, &feats.embedded)?;
        let (new, _) = generate(
            be,
            &self.decoder,
            &ids,
            pads,
            Some((&e, &ple)),
            cfg,
            &mut |_| {},
        )?;
        Ok(clean_response(&self.tokenizer.decode(&new, true)?))
    }
}
