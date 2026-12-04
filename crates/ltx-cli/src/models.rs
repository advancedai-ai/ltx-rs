//! Loading the whole LTX-2.5 stack: from a `Lightricks/LTX-2.5-Diffusers`
//! download, or the tiny configs on synthetic weights (`--synthetic`: the
//! same code path end to end, no download, random output).

use anyhow::{Context, Result, bail};
use ltx_core::{
    Backend,
    quant::WeightQuant,
    weights::{SafetensorsDir, Synthetic},
};
use ltx_model::{
    audio_vae::{AudioVae, AudioVaeConfig},
    connectors::{Connectors, ConnectorsConfig, TextContext},
    dit::{LoadOptions, LtxDit, LtxDitConfig},
    duration_head::{DurationHead, DurationHeadConfig},
    latent_upsampler::{LatentUpsampler, LatentUpsamplerConfig},
    pipeline::Pipeline,
    vae::{VaeConfig, VideoVae},
    vocoder::{Vocoder, VocoderConfig},
};
use ltx_text::{
    gemma::{Gemma, GemmaConfig},
    tokenizer::Tokenizer,
};
use std::path::{Path, PathBuf};

/// `max_sequence_length` of the pipelines.
pub const MAX_TEXT: usize = 1024;

pub struct Text<B: Backend> {
    tokenizer: Option<Tokenizer>,
    gemma: Gemma<B>,
    /// The text encoder's shards when its layers are read per prompt.
    layers: Option<SafetensorsDir>,
    connectors: Connectors<B>,
    max_len: usize,
}

impl<B: Backend> Text<B> {
    pub fn encode(&self, be: &B, prompt: &str) -> Result<TextContext<B>> {
        let ids = match &self.tokenizer {
            Some(t) => t.encode(prompt, self.max_len)?,
            // Synthetic: bytes as ids in the tiny vocabulary.
            None => prompt
                .trim()
                .bytes()
                .take(self.max_len)
                .map(|b| b as u32 % self.gemma.cfg.vocab as u32)
                .collect(),
        };
        let layers = self.layers.as_ref().map(|d| d as &dyn ltx_core::weights::WeightSource);
        Ok(ltx_text::encode_ids_from(be, &self.gemma, layers, &self.connectors, &ids, self.max_len)?)
    }
}

fn dir(root: &Path, sub: &str) -> Result<SafetensorsDir> {
    let p = root.join(sub);
    SafetensorsDir::open(&p).with_context(|| format!("open {}", p.display()))
}

fn json(root: &Path, sub: &str) -> Result<String> {
    json_in(&root.join(sub))
}

fn json_in(d: &Path) -> Result<String> {
    let p = d.join("config.json");
    std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))
}

pub struct Loaded<B: Backend> {
    pub pipeline: Pipeline<B>,
    pub text: Text<B>,
    /// `latent_upsampler/` (the two-stage recipe), when asked for.
    pub upsampler: Option<LatentUpsampler<B>>,
    /// `duration_head/` when the checkpoint has one (LTX-2.5): picks the
    /// frame count when none is given.
    pub duration: Option<DurationHead<B>>,
}

pub struct LoadArgs {
    pub model_dir: Option<PathBuf>,
    pub synthetic: bool,
    pub quant: WeightQuant,
    pub audio: bool,
    /// Load the VAE encoder (frame conditions, chains).
    pub encoder: bool,
    /// Load the ×2 latent upsampler (`generate --two-stage`).
    pub upsampler: bool,
    /// The DiT's directory (`config.json` + weights) instead of
    /// `<model_dir>/transformer`, e.g. `<model_dir>/transformer_full`.
    pub transformer_dir: Option<PathBuf>,
    /// LoRAs merged into the DiT and the text connectors at load (LTX
    /// original-format or Diffusers PEFT files) at their strengths.
    pub lora: Vec<(PathBuf, f32)>,
}

/// The `component` halves of `--lora` files.
fn adapters(lora: &[(PathBuf, f32)], component: &str) -> Result<Vec<ltx_core::lora::Adapter>> {
    let mut out = Vec::new();
    for (p, s) in lora {
        let original = SafetensorsDir::open(p)
            .with_context(|| format!("LoRA {}", p.display()))?
            .names()
            .any(|n| ltx_core::lora::ltx_original_to_diffusers(n).is_some());
        let a = match (original, component) {
            (true, _) => ltx_core::lora::Adapter::open_ltx_file(p, component, *s),
            // A Diffusers / PEFT file (`transformer.…`): the DiT half only.
            (false, "transformer") => ltx_core::lora::Adapter::open_with(p, None, None, *s),
            (false, _) => continue,
        }
        .with_context(|| format!("LoRA {}", p.display()))?;
        if !a.is_empty() {
            out.push(a);
        }
    }
    Ok(out)
}

/// `src` with `adapters` merged in, checking every LoRA module was used.
fn with_lora<T>(
    src: &dyn ltx_core::weights::WeightSource,
    adapters: &[ltx_core::lora::Adapter],
    what: &str,
    load: impl FnOnce(&dyn ltx_core::weights::WeightSource) -> ltx_core::Result<T>,
) -> Result<T> {
    if adapters.is_empty() {
        return Ok(load(src)?);
    }
    let m = ltx_core::lora::Merged::new(src, adapters);
    let out = load(&m)?;
    let unused = m.unused();
    if !unused.is_empty() {
        bail!("{what}: {} LoRA modules match nothing, first `{}`", unused.len(), unused[0]);
    }
    Ok(out)
}

pub fn load<B: Backend>(be: &B, a: &LoadArgs) -> Result<Loaded<B>> {
    if a.synthetic {
        if a.transformer_dir.is_some() {
            bail!("--transformer-dir loads real weights; --synthetic has none");
        }
        let s = Synthetic { seed: 7 };
        let (dl, cl) = (adapters(&a.lora, "transformer")?, adapters(&a.lora, "connectors")?);
        let dit = with_lora(&s, &dl, "transformer", |w| {
            LtxDit::load(be, LtxDitConfig::tiny(), w, &LoadOptions { quant: a.quant })
        })?;
        let vae = VideoVae::load(be, VaeConfig::tiny(), &s, a.encoder, true)?;
        let (audio_vae, vocoder) = if a.audio {
            (
                Some(AudioVae::load(be, AudioVaeConfig::tiny(), &s)?),
                Some(Vocoder::load(be, VocoderConfig::tiny(), &s)?),
            )
        } else {
            (None, None)
        };
        let gemma = Gemma::load(be, &s, GemmaConfig::tiny(), WeightQuant::Native, true)?;
        let connectors = with_lora(&s, &cl, "connectors", |w| Connectors::load(be, w, ConnectorsConfig::tiny()))?;
        let upsampler = match a.upsampler {
            true => Some(LatentUpsampler::load(be, LatentUpsamplerConfig::tiny(), &s)?),
            false => None,
        };
        return Ok(Loaded {
            upsampler,
            duration: None,
            pipeline: Pipeline {
                dit,
                vae,
                audio_vae,
                vocoder,
            },
            text: Text {
                tokenizer: None,
                gemma,
                layers: None,
                connectors,
                max_len: 16,
            },
        });
    }
    let Some(root) = a.model_dir.as_deref() else {
        bail!("--model-dir <Lightricks/LTX-2.5-Diffusers download> or --synthetic");
    };
    let t0 = std::time::Instant::now();
    let tdir = a.transformer_dir.clone().unwrap_or_else(|| root.join("transformer"));
    let (dl, cl) = (adapters(&a.lora, "transformer")?, adapters(&a.lora, "connectors")?);
    let dit_cfg = LtxDitConfig::from_json(&json_in(&tdir)?)?;
    let dit = with_lora(
        &SafetensorsDir::open(&tdir).with_context(|| format!("open {}", tdir.display()))?,
        &dl,
        "transformer",
        |w| LtxDit::load(be, dit_cfg, w, &LoadOptions { quant: a.quant }),
    )?;
    eprintln!("transformer ({}) loaded in {:.1}s", tdir.display(), t0.elapsed().as_secs_f64());
    let vae = VideoVae::load(
        be,
        VaeConfig::from_json(&json(root, "vae")?)?,
        &dir(root, "vae")?,
        a.encoder,
        true,
    )?;
    let (audio_vae, vocoder) = if a.audio {
        (
            Some(AudioVae::load(be, AudioVaeConfig::ltx25(), &dir(root, "audio_vae")?)?),
            Some(Vocoder::load(be, VocoderConfig::ltx25(), &dir(root, "vocoder")?)?),
        )
    } else {
        (None, None)
    };
    let te = dir(root, "text_encoder")?;
    // Layers are read per prompt unless LTX_TEXT_RESIDENT=1 (23.9 GB in bf16).
    // Resident when the device has room for the layers plus a reserve for
    // activations and the VAE decode (`auto`, as h3-rs's encoder placement);
    // else read per prompt (35 s per prompt on an RTX PRO 6000 from NVMe).
    // `LTX_TEXT_RESIDENT=1 | 0` forces it.
    let need: u64 = te
        .files()
        .iter()
        .filter_map(|f| std::fs::metadata(f).ok().map(|m| m.len()))
        .sum();
    let reserve = 16u64 << 30;
    let resident = match std::env::var("LTX_TEXT_RESIDENT").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => be.memory_free().is_some_and(|free| free as u64 >= need + reserve),
    };
    eprintln!(
        "text encoder: {} ({:.1} GB; device free {})",
        if resident { "resident" } else { "streamed per prompt" },
        need as f64 / 1e9,
        be.memory_free().map_or("unknown".into(), |f| format!("{:.1} GB", f as f64 / 1e9))
    );
    let gemma = Gemma::open(be, &te, GemmaConfig::ltx25(), WeightQuant::Native, resident)?;
    let connectors = with_lora(&dir(root, "connectors")?, &cl, "connectors", |w| {
        Connectors::load(be, w, ConnectorsConfig::ltx25())
    })?;
    let upsampler = match a.upsampler {
        true => {
            let cfg: serde_json::Value = serde_json::from_str(&json(root, "latent_upsampler")?)
                .context("latent_upsampler/config.json")?;
            Some(LatentUpsampler::load(
                be,
                LatentUpsamplerConfig::from_json(&cfg)?,
                &dir(root, "latent_upsampler")?,
            )?)
        }
        false => None,
    };
    let duration = if root.join("duration_head").is_dir() {
        let cfg: serde_json::Value =
            serde_json::from_str(&json(root, "duration_head")?).context("duration_head/config.json")?;
        Some(DurationHead::load(be, &dir(root, "duration_head")?, DurationHeadConfig::from_json(&cfg)?)?)
    } else {
        None
    };
    let tok = root.join("tokenizer").join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tok).with_context(|| format!("tokenizer {}", tok.display()))?;
    eprintln!("all components loaded in {:.1}s", t0.elapsed().as_secs_f64());
    Ok(Loaded {
        upsampler,
        duration,
        pipeline: Pipeline {
            dit,
            vae,
            audio_vae,
            vocoder,
        },
        text: Text {
            tokenizer: Some(tokenizer),
            gemma,
            layers: (!resident).then_some(te),
            connectors,
            max_len: MAX_TEXT,
        },
    })
}
