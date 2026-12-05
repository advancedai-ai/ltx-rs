//! Gemma 4 as a causal LM with a KV cache: transformers'
//! `Gemma4ForConditionalGeneration` text path as LTX-2.5's `prompt_enhancer/`
//! (`google/gemma-4-E2B-it`'s architecture) runs it in `generate`.
//!
//! The E2B text stack differs from the text encoder's ([`crate::gemma`]):
//!
//! - **Per-layer embeddings (PLE).** A second table `[vocab, L·P]` (P = 256)
//!   scaled by `√P` gives every token a P-wide input per layer, added to
//!   `per_layer_projection_norm(per_layer_model_projection(embeds) ·
//!   hidden^−½)` (the norm per P-chunk) and scaled by `2^−½`. After each
//!   layer's MLP: `h += post_per_layer_input_norm(per_layer_projection(
//!   gelu_tanh(per_layer_input_gate(h)) · ple_l))`, then `h *= layer_scalar`.
//! - **KV sharing.** The last `num_kv_shared_layers` layers compute no K/V:
//!   each reads the cache of the last earlier layer of its kind (sliding or
//!   full). Those layers' MLPs are twice as wide (`use_double_wide_mlp`).
//!   Since they write nothing, a prefill runs them on its last row only (as
//!   transformers' `_maybe_slice_kv_shared_inputs` does).
//! - **Heads.** Sliding layers: head_dim 256, θ = 1e4, window 512; full
//!   layers (`per_layer_config`): head_dim 512, proportional RoPE (θ = 1e6
//!   on the first quarter of the rotate-half pairs). One KV head on both.
//!   q / k RMSNorm (weighted), v RMSNorm (no weight), attention scale 1
//!   (folded into `q_norm` as `·√head_dim`).
//! - **Logits.** `lm_head` is the embedding table (tied); `final_logit_
//!   softcapping` 30: `tanh(x / 30) · 30`, applied on the host.
//!
//! The cache keeps every position (`[kv_heads, capacity, head_dim]` per
//! producing layer); a sliding layer attends to its last `window` keys
//! (`q − k < window`, transformers' sliding mask). The backend's attention
//! has no window, so a prefill longer than the window runs the queries past
//! it one at a time; decoding is one query anyway.

use std::sync::Arc;

use ltx_core::{
    Error, Result,
    backend::{Act, Backend, Gate, HeadNorm, Modulation, Rope},
    quant::WeightQuant,
    weights::{Manifest, SafetensorsDir, WeightSource, bytes_to_f32},
};
use ltx_model::linear::{self, Linear, Shapes};

use crate::gemma::rope_tables;

/// One decoder layer's attention shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerSpec {
    pub full: bool,
    pub head_dim: usize,
    pub kv_heads: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecoderConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub layers: Vec<LayerSpec>,
    pub sliding_window: usize,
    pub local_theta: f64,
    pub global_theta: f64,
    pub global_partial_rotary: f64,
    pub vocab: usize,
    pub eps: f32,
    pub pad_id: u32,
    /// `hidden_size_per_layer_input` (0: no PLE).
    pub ple: usize,
    pub ple_vocab: usize,
    pub kv_shared: usize,
    pub double_wide_mlp: bool,
    /// Full layers read V from the k projection (`attention_k_eq_v`).
    pub k_eq_v: bool,
    pub softcap: Option<f32>,
}

impl DecoderConfig {
    /// `prompt_enhancer/config.json` `text_config` of
    /// `Lightricks/LTX-2.5-Diffusers` @ 426936f (`google/gemma-4-E2B-it`).
    pub fn ltx25_enhancer() -> Self {
        let v: serde_json::Value = serde_json::from_str(E2B_TEXT_CONFIG).expect("built-in config");
        Self::from_json(&v).expect("built-in config")
    }

    /// The parity fixture's (`scripts/reference/fixtures_enhancer.py`).
    pub fn tiny() -> Self {
        let full = [false, true, false, true, false, true, true];
        Self {
            hidden: 64,
            intermediate: 128,
            heads: 4,
            layers: full
                .iter()
                .map(|&f| LayerSpec {
                    full: f,
                    head_dim: if f { 32 } else { 16 },
                    kv_heads: 2,
                })
                .collect(),
            sliding_window: 8,
            local_theta: 1e4,
            global_theta: 1e6,
            global_partial_rotary: 0.25,
            vocab: 300,
            eps: 1e-6,
            pad_id: 0,
            ple: 16,
            ple_vocab: 300,
            kv_shared: 3,
            double_wide_mlp: true,
            k_eq_v: false,
            softcap: Some(5.0),
        }
    }

    /// From a transformers `Gemma4TextConfig` (`text_config` of the
    /// checkpoint's `config.json`, or the whole file). Refuses MoE and
    /// bidirectional variants.
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let v = v.get("text_config").unwrap_or(v);
        let bad = |m: String| Error::Config(format!("Gemma 4 decoder: {m}"));
        let u = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
        let need = |k: &str| u(k).ok_or_else(|| bad(format!("`{k}` missing")));
        let f = |k: &str, d: f64| v.get(k).and_then(|x| x.as_f64()).unwrap_or(d);
        let bo = |k: &str| v.get(k).and_then(|x| x.as_bool()).unwrap_or(false);
        if bo("enable_moe_block") {
            return Err(bad("MoE blocks are not ported".into()));
        }
        if v.get("use_bidirectional_attention")
            .is_some_and(|x| !x.is_null())
        {
            return Err(bad("bidirectional attention is not ported".into()));
        }
        let n = need("num_hidden_layers")?;
        let types: Vec<bool> = match v.get("layer_types").and_then(|x| x.as_array()) {
            Some(a) => a
                .iter()
                .map(|t| t.as_str() == Some("full_attention"))
                .collect(),
            None => (0..n).map(|i| (i + 1) % 6 == 0).collect(),
        };
        if types.len() != n {
            return Err(bad(format!("{} layer_types for {n} layers", types.len())));
        }
        let head_dim = u("head_dim").unwrap_or(256);
        let kv = u("num_key_value_heads").unwrap_or(4);
        let k_eq_v = bo("attention_k_eq_v");
        let global_hd = u("global_head_dim").unwrap_or(512);
        let global_kv = if k_eq_v {
            u("num_global_key_value_heads").unwrap_or(kv)
        } else {
            kv
        };
        let mut layers: Vec<LayerSpec> = types
            .iter()
            .map(|&full| LayerSpec {
                full,
                head_dim: if full { global_hd } else { head_dim },
                kv_heads: if full { global_kv } else { kv },
            })
            .collect();
        // `per_layer_config` (as saved: string keys, a layer index or a type).
        if let Some(p) = v.get("per_layer_config").and_then(|x| x.as_object()) {
            for (l, spec) in layers.iter_mut().enumerate() {
                spec.head_dim = if spec.full { head_dim } else { spec.head_dim };
                spec.kv_heads = kv;
                let ty = if spec.full {
                    "full_attention"
                } else {
                    "sliding_attention"
                };
                for (k, o) in p {
                    let hit = k.parse::<usize>().ok() == Some(l) || k == ty;
                    if !hit {
                        continue;
                    }
                    if let Some(h) = o.get("head_dim").and_then(|x| x.as_u64()) {
                        spec.head_dim = h as usize;
                    }
                    if let Some(h) = o.get("num_key_value_heads").and_then(|x| x.as_u64()) {
                        spec.kv_heads = h as usize;
                    }
                }
            }
        }
        let rope = v.get("rope_parameters");
        let theta = |ty: &str, d: f64| {
            rope.and_then(|r| r.get(ty))
                .and_then(|r| r.get("rope_theta"))
                .and_then(|x| x.as_f64())
                .unwrap_or(d)
        };
        let partial = rope
            .and_then(|r| r.get("full_attention"))
            .and_then(|r| r.get("partial_rotary_factor"))
            .and_then(|x| x.as_f64())
            .unwrap_or(0.25);
        if let Some(t) = rope
            .and_then(|r| r.get("full_attention"))
            .and_then(|r| r.get("rope_type"))
            .and_then(|x| x.as_str())
            && t != "proportional"
        {
            return Err(bad(format!("full-attention rope_type {t} is not ported")));
        }
        let ple = u("hidden_size_per_layer_input").unwrap_or(0);
        let cfg = Self {
            hidden: need("hidden_size")?,
            intermediate: need("intermediate_size")?,
            heads: need("num_attention_heads")?,
            layers,
            sliding_window: u("sliding_window").unwrap_or(512),
            local_theta: theta("sliding_attention", 1e4),
            global_theta: theta("full_attention", 1e6),
            global_partial_rotary: partial,
            vocab: need("vocab_size")?,
            eps: f("rms_norm_eps", 1e-6) as f32,
            pad_id: u("pad_token_id").unwrap_or(0) as u32,
            ple,
            ple_vocab: u("vocab_size_per_layer_input").unwrap_or(262_144),
            kv_shared: u("num_kv_shared_layers").unwrap_or(0),
            double_wide_mlp: bo("use_double_wide_mlp"),
            k_eq_v,
            softcap: v
                .get("final_logit_softcapping")
                .and_then(|x| x.as_f64())
                .map(|x| x as f32),
        };
        cfg.kv_source(n.saturating_sub(1))?;
        Ok(cfg)
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn first_shared(&self) -> usize {
        self.n_layers() - self.kv_shared.min(self.n_layers())
    }

    pub fn is_shared(&self, l: usize) -> bool {
        l >= self.first_shared()
    }

    /// The layer whose cache layer `l` attends (itself unless shared: the
    /// last earlier non-shared layer of its kind).
    pub fn kv_source(&self, l: usize) -> Result<usize> {
        if !self.is_shared(l) {
            return Ok(l);
        }
        let full = self.layers[l].full;
        (0..self.first_shared())
            .rev()
            .find(|&i| self.layers[i].full == full)
            .ok_or_else(|| {
                Error::Config(format!(
                    "Gemma 4 decoder: shared layer {l} has no producer of its kind"
                ))
            })
    }

    pub fn intermediate(&self, l: usize) -> usize {
        self.intermediate
            * if self.double_wide_mlp && self.is_shared(l) {
                2
            } else {
                1
            }
    }

    /// `(has k_proj, has v_proj)`.
    fn kv_proj(&self, l: usize) -> (bool, bool) {
        if self.is_shared(l) {
            (false, false)
        } else {
            (true, !(self.k_eq_v && self.layers[l].full))
        }
    }
}

const LM: &str = "model.language_model";

/// Every key and shape of the text path (vision / audio towers excluded).
pub fn manifest(cfg: &DecoderConfig) -> Manifest {
    let h = cfg.hidden;
    let nl = cfg.n_layers();
    let mut m: Manifest = vec![
        (format!("{LM}.embed_tokens.weight"), vec![cfg.vocab, h]),
        (format!("{LM}.norm.weight"), vec![h]),
    ];
    if cfg.ple > 0 {
        m.push((
            format!("{LM}.embed_tokens_per_layer.weight"),
            vec![cfg.ple_vocab, nl * cfg.ple],
        ));
        m.push((
            format!("{LM}.per_layer_model_projection.weight"),
            vec![nl * cfg.ple, h],
        ));
        m.push((
            format!("{LM}.per_layer_projection_norm.weight"),
            vec![cfg.ple],
        ));
    }
    for l in 0..nl {
        let p = format!("{LM}.layers.{l}");
        let s = cfg.layers[l];
        let (hk, hv) = cfg.kv_proj(l);
        m.push((format!("{p}.layer_scalar"), vec![1]));
        for n in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            m.push((format!("{p}.{n}.weight"), vec![h]));
        }
        m.push((
            format!("{p}.self_attn.q_proj.weight"),
            vec![cfg.heads * s.head_dim, h],
        ));
        m.push((format!("{p}.self_attn.q_norm.weight"), vec![s.head_dim]));
        if hk {
            m.push((
                format!("{p}.self_attn.k_proj.weight"),
                vec![s.kv_heads * s.head_dim, h],
            ));
            m.push((format!("{p}.self_attn.k_norm.weight"), vec![s.head_dim]));
        }
        if hv {
            m.push((
                format!("{p}.self_attn.v_proj.weight"),
                vec![s.kv_heads * s.head_dim, h],
            ));
        }
        m.push((
            format!("{p}.self_attn.o_proj.weight"),
            vec![h, cfg.heads * s.head_dim],
        ));
        let i = cfg.intermediate(l);
        m.push((format!("{p}.mlp.gate_proj.weight"), vec![i, h]));
        m.push((format!("{p}.mlp.up_proj.weight"), vec![i, h]));
        m.push((format!("{p}.mlp.down_proj.weight"), vec![h, i]));
        if cfg.ple > 0 {
            m.push((format!("{p}.per_layer_input_gate.weight"), vec![cfg.ple, h]));
            m.push((format!("{p}.per_layer_projection.weight"), vec![h, cfg.ple]));
            m.push((format!("{p}.post_per_layer_input_norm.weight"), vec![h]));
        }
    }
    m
}

/// A host embedding table: f32 rows, or bf16 rows read in place from the
/// checkpoint's map.
enum Table {
    F32(Vec<f32>),
    Mapped {
        _dir: Arc<SafetensorsDir>,
        /// Into `_dir`'s map, which lives (and does not move) as long as the Arc.
        ptr: *const u8,
        len: usize,
        dtype: safetensors::Dtype,
    },
}

// SAFETY: `ptr` points into a read-only memory map owned by `_dir`.
unsafe impl Send for Table {}
unsafe impl Sync for Table {}

impl Table {
    fn from_source(src: &dyn WeightSource, name: &str, rows: usize, cols: usize) -> Result<Self> {
        Ok(Table::F32(src.get(name, &[rows, cols])?))
    }

    fn mapped(dir: &Arc<SafetensorsDir>, name: &str, rows: usize, cols: usize) -> Result<Self> {
        let (dt, shape, bytes) = dir.raw(name)?;
        if shape != [rows, cols] {
            return Err(Error::Weights(format!(
                "`{name}` is {shape:?}, expected [{rows}, {cols}]"
            )));
        }
        Ok(Table::Mapped {
            _dir: dir.clone(),
            ptr: bytes.as_ptr(),
            len: bytes.len(),
            dtype: dt,
        })
    }

    /// Row `r` (`cols` wide) times `scale`, appended to `out`.
    fn row(&self, r: usize, cols: usize, scale: f32, out: &mut Vec<f32>) -> Result<()> {
        match self {
            Table::F32(t) => out.extend(t[r * cols..][..cols].iter().map(|v| v * scale)),
            Table::Mapped {
                ptr, len, dtype, ..
            } => {
                // SAFETY: see `Table`.
                let bytes = unsafe { std::slice::from_raw_parts(*ptr, *len) };
                let es = match dtype {
                    safetensors::Dtype::BF16 | safetensors::Dtype::F16 => 2,
                    safetensors::Dtype::F32 => 4,
                    d => return Err(Error::Weights(format!("embedding table dtype {d:?}"))),
                };
                let b = &bytes[r * cols * es..][..cols * es];
                if *dtype == safetensors::Dtype::BF16 {
                    out.extend(b.chunks_exact(2).map(|c| {
                        f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) * scale
                    }));
                } else {
                    out.extend(
                        bytes_to_f32(*dtype, b, "embedding row")?
                            .iter()
                            .map(|v| v * scale),
                    );
                }
            }
        }
        Ok(())
    }

    fn is_bf16(&self) -> bool {
        matches!(
            self,
            Table::Mapped {
                dtype: safetensors::Dtype::BF16,
                ..
            }
        )
    }

    /// The whole table as a device weight (the tied `lm_head`).
    fn weight<B: Backend>(&self, be: &B, rows: usize, cols: usize) -> Result<B::Weight> {
        Ok(match self {
            Table::F32(t) => be.weight(t, rows, cols),
            Table::Mapped {
                ptr, len, dtype, ..
            } => {
                let bytes = unsafe { std::slice::from_raw_parts(*ptr, *len) };
                if *dtype == safetensors::Dtype::BF16 {
                    let bits: Vec<u16> = bytes
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    be.weight_bf16(&bits, rows, cols)
                } else {
                    be.weight(&bytes_to_f32(*dtype, bytes, "lm_head")?, rows, cols)
                }
            }
        })
    }
}

struct Layer<B: Backend> {
    in_ln: B::Buf,
    post_attn_ln: B::Buf,
    pre_ff_ln: B::Buf,
    post_ff_ln: B::Buf,
    /// `[q | k | v]` (only q on shared layers; no v on k_eq_v full layers).
    qkv: Linear<B>,
    o: Linear<B>,
    /// `q_norm · √head_dim`.
    q_norm: B::Buf,
    k_norm: Option<B::Buf>,
    gate: Linear<B>,
    up: Linear<B>,
    down: Linear<B>,
    ple_gate: Option<Linear<B>>,
    ple_proj: Option<Linear<B>>,
    ple_ln: Option<B::Buf>,
    scalar: f32,
}

impl<B: Backend> Layer<B> {
    fn load(
        be: &B,
        src: &dyn WeightSource,
        shapes: &Shapes,
        cfg: &DecoderConfig,
        l: usize,
        quant: WeightQuant,
    ) -> Result<Self> {
        let p = format!("{LM}.layers.{l}");
        let s = cfg.layers[l];
        let (hk, hv) = cfg.kv_proj(l);
        let h = cfg.hidden;
        let v = |n: &str, d: usize| linear::vector(be, src, &format!("{p}.{n}.weight"), d);
        let (q, k, vv) = (
            format!("{p}.self_attn.q_proj"),
            format!("{p}.self_attn.k_proj"),
            format!("{p}.self_attn.v_proj"),
        );
        let mut keys = vec![q.as_str()];
        if hk {
            keys.push(k.as_str());
        }
        if hv {
            keys.push(vv.as_str());
        }
        let lin = |keys: &[&str]| linear::load(be, src, shapes, keys, false, quant, &[]);
        let sq = (s.head_dim as f32).sqrt();
        let q_norm: Vec<f32> = src
            .get(&format!("{p}.self_attn.q_norm.weight"), &[s.head_dim])?
            .iter()
            .map(|w| w * sq)
            .collect();
        let ple = cfg.ple > 0;
        Ok(Self {
            in_ln: v("input_layernorm", h)?,
            post_attn_ln: v("post_attention_layernorm", h)?,
            pre_ff_ln: v("pre_feedforward_layernorm", h)?,
            post_ff_ln: v("post_feedforward_layernorm", h)?,
            qkv: lin(&keys)?,
            o: lin(&[&format!("{p}.self_attn.o_proj")])?,
            q_norm: be.upload(&q_norm),
            k_norm: if hk {
                Some(v("self_attn.k_norm", s.head_dim)?)
            } else {
                None
            },
            gate: lin(&[&format!("{p}.mlp.gate_proj")])?,
            up: lin(&[&format!("{p}.mlp.up_proj")])?,
            down: lin(&[&format!("{p}.mlp.down_proj")])?,
            ple_gate: if ple {
                Some(lin(&[&format!("{p}.per_layer_input_gate")])?)
            } else {
                None
            },
            ple_proj: if ple {
                Some(lin(&[&format!("{p}.per_layer_projection")])?)
            } else {
                None
            },
            ple_ln: if ple {
                Some(v("post_per_layer_input_norm", h)?)
            } else {
                None
            },
            scalar: src.get(&format!("{p}.layer_scalar"), &[1])?[0],
        })
    }
}

/// The KV cache of one sequence: `[kv_heads, capacity, head_dim]` per
/// producing layer.
pub struct KvCache<B: Backend> {
    k: Vec<Option<B::Buf>>,
    v: Vec<Option<B::Buf>>,
    pub capacity: usize,
    /// Positions written.
    pub len: usize,
}

pub struct Decoder<B: Backend> {
    pub cfg: DecoderConfig,
    embed: Table,
    embed_scale: f32,
    ple_table: Option<Table>,
    /// `per_layer_model_projection · hidden^−½` (scale folded into the weight).
    ple_model_proj: Option<Linear<B>>,
    ple_norm: Option<B::Buf>,
    norm: B::Buf,
    lm_head: B::Weight,
    layers: Vec<Layer<B>>,
}

fn bf16_round(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}

impl<B: Backend> Decoder<B> {
    fn check(src: &dyn WeightSource, cfg: &DecoderConfig) -> Result<Shapes> {
        let m = manifest(cfg);
        let missing = ltx_core::weights::missing(src, &m);
        if !missing.is_empty() {
            return Err(Error::Weights(format!(
                "Gemma 4 decoder: missing {} keys, first `{}`",
                missing.len(),
                missing[0]
            )));
        }
        Ok(m.into_iter().collect())
    }

    /// From any source (tables read as f32).
    pub fn load(
        be: &B,
        src: &dyn WeightSource,
        cfg: DecoderConfig,
        quant: WeightQuant,
    ) -> Result<Self> {
        let embed = Table::from_source(
            src,
            &format!("{LM}.embed_tokens.weight"),
            cfg.vocab,
            cfg.hidden,
        )?;
        let ple = if cfg.ple > 0 {
            Some(Table::from_source(
                src,
                &format!("{LM}.embed_tokens_per_layer.weight"),
                cfg.ple_vocab,
                cfg.n_layers() * cfg.ple,
            )?)
        } else {
            None
        };
        Self::build(be, src, cfg, quant, embed, ple)
    }

    /// From the checkpoint's `prompt_enhancer/` shards: both embedding
    /// tables stay in the map (bf16; the PLE table is 4.7 GB) and are read
    /// a row per token.
    pub fn open(
        be: &B,
        dir: SafetensorsDir,
        cfg: DecoderConfig,
        quant: WeightQuant,
    ) -> Result<Self> {
        let dir = Arc::new(dir);
        let embed = Table::mapped(
            &dir,
            &format!("{LM}.embed_tokens.weight"),
            cfg.vocab,
            cfg.hidden,
        )?;
        let ple = if cfg.ple > 0 {
            Some(Table::mapped(
                &dir,
                &format!("{LM}.embed_tokens_per_layer.weight"),
                cfg.ple_vocab,
                cfg.n_layers() * cfg.ple,
            )?)
        } else {
            None
        };
        Self::build(be, dir.as_ref(), cfg, quant, embed, ple)
    }

    fn build(
        be: &B,
        src: &dyn WeightSource,
        cfg: DecoderConfig,
        quant: WeightQuant,
        embed: Table,
        ple_table: Option<Table>,
    ) -> Result<Self> {
        let shapes = Self::check(src, &cfg)?;
        let scale = (cfg.hidden as f32).sqrt();
        // transformers multiplies by the scale cast to the table's dtype.
        let embed_scale = if embed.is_bf16() {
            bf16_round(scale)
        } else {
            scale
        };
        let (ple_model_proj, ple_norm) = if cfg.ple > 0 {
            let rows = cfg.n_layers() * cfg.ple;
            let s = (cfg.hidden as f32).powf(-0.5);
            let w: Vec<f32> = src
                .get(
                    &format!("{LM}.per_layer_model_projection.weight"),
                    &[rows, cfg.hidden],
                )?
                .iter()
                .map(|x| x * s)
                .collect();
            (
                Some(Linear {
                    w: be.weight(&w, rows, cfg.hidden),
                    b: None,
                    rows,
                    cols: cfg.hidden,
                    lora: None,
                }),
                Some(linear::vector(
                    be,
                    src,
                    &format!("{LM}.per_layer_projection_norm.weight"),
                    cfg.ple,
                )?),
            )
        } else {
            (None, None)
        };
        let layers = (0..cfg.n_layers())
            .map(|l| Layer::load(be, src, &shapes, &cfg, l, quant))
            .collect::<Result<_>>()?;
        Ok(Self {
            lm_head: embed.weight(be, cfg.vocab, cfg.hidden)?,
            norm: linear::vector(be, src, &format!("{LM}.norm.weight"), cfg.hidden)?,
            embed,
            embed_scale,
            ple_table,
            ple_model_proj,
            ple_norm,
            layers,
            cfg,
        })
    }

    pub fn new_cache(&self, be: &B, capacity: usize) -> KvCache<B> {
        let mut k = Vec::new();
        let mut v = Vec::new();
        for (l, s) in self.cfg.layers.iter().enumerate() {
            let own = !self.cfg.is_shared(l);
            k.push(own.then(|| be.alloc(s.kv_heads * capacity * s.head_dim)));
            v.push(own.then(|| be.alloc(s.kv_heads * capacity * s.head_dim)));
        }
        KvCache {
            k,
            v,
            capacity,
            len: 0,
        }
    }

    /// Scaled embedding rows of `ids`, `[n, hidden]` (host).
    pub fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(ids.len() * self.cfg.hidden);
        for &id in ids {
            if id as usize >= self.cfg.vocab {
                return Err(Error::Msg(format!(
                    "token id {id} ≥ vocab {}",
                    self.cfg.vocab
                )));
            }
            self.embed
                .row(id as usize, self.cfg.hidden, self.embed_scale, &mut out)?;
        }
        Ok(out)
    }

    /// Run `ids` at the next positions of `cache` and return the last row's
    /// logits (soft-capped), `[vocab]`.
    pub fn forward(&self, be: &B, cache: &mut KvCache<B>, ids: &[u32]) -> Result<Vec<f32>> {
        let h = self.embed(ids)?;
        self.forward_embeds(be, cache, &h, ids)
    }

    /// [`Decoder::forward`] from given input embeddings `[n, hidden]` (host;
    /// multimodal soft tokens in place of their placeholders) with
    /// `ple_ids` for the per-layer table (placeholders as `<pad>`).
    pub fn forward_embeds(
        &self,
        be: &B,
        cache: &mut KvCache<B>,
        embeds: &[f32],
        ple_ids: &[u32],
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let n = ple_ids.len();
        let hdim = cfg.hidden;
        if n == 0 || embeds.len() != n * hdim {
            return Err(Error::Msg(format!(
                "decoder: {} embedding values for {n} tokens",
                embeds.len()
            )));
        }
        let p0 = cache.len;
        if p0 + n > cache.capacity {
            return Err(Error::Msg(format!(
                "decoder: {} positions exceed the cache's {}",
                p0 + n,
                cache.capacity
            )));
        }
        let nl = cfg.n_layers();
        let eps = cfg.eps;
        let h = be.upload(embeds);

        // Per-layer inputs, [L, n, P].
        let pli = if let (Some(table), Some(proj), Some(norm)) =
            (&self.ple_table, &self.ple_model_proj, &self.ple_norm)
        {
            let (pd, pw) = (cfg.ple, nl * cfg.ple);
            let t = be.alloc(n * pw);
            proj.apply(be, &h, 0, n, &t, 0, None);
            let out = be.alloc(n * pw);
            be.head_split(
                &t,
                n,
                pw,
                0,
                nl,
                pd,
                Some(HeadNorm { w: Some(norm), eps }),
                None,
                &out,
            );
            let mut rows = Vec::with_capacity(n * pw);
            let ps = (pd as f32).sqrt();
            for &id in ple_ids {
                if id as usize >= cfg.ple_vocab {
                    return Err(Error::Msg(format!(
                        "token id {id} ≥ per-layer vocab {}",
                        cfg.ple_vocab
                    )));
                }
                table.row(id as usize, pw, ps, &mut rows)?;
            }
            // [n, L, P] → [L, n, P].
            let mut tr = vec![0f32; n * pw];
            for r in 0..n {
                for l in 0..nl {
                    tr[(l * n + r) * pd..][..pd].copy_from_slice(&rows[r * pw + l * pd..][..pd]);
                }
            }
            let tok = be.upload(&tr);
            let s = std::f32::consts::FRAC_1_SQRT_2;
            be.axpby(&out, 0, s, &tok, 0, s, n * pw);
            Some(out)
        } else {
            None
        };

        // RoPE tables for the n positions (and the last one alone).
        let hd_l = cfg
            .layers
            .iter()
            .find(|s| !s.full)
            .map_or(1, |s| s.head_dim);
        let hd_g = cfg.layers.iter().find(|s| s.full).map_or(1, |s| s.head_dim);
        let rot_g = (cfg.global_partial_rotary * hd_g as f64 / 2.0) as usize;
        let tables = |rows: usize, pos: usize| {
            let (lc, ls) = rope_tables(rows, pos, hd_l, cfg.local_theta, hd_l / 2);
            let (gc, gs) = rope_tables(rows, pos, hd_g, cfg.global_theta, rot_g);
            [
                be.upload_table(&lc),
                be.upload_table(&ls),
                be.upload_table(&gc),
                be.upload_table(&gs),
            ]
        };
        let all = tables(n, p0);
        let last = if n > 1 {
            Some(tables(1, p0 + n - 1))
        } else {
            None
        };

        let maxhd = cfg.layers.iter().map(|s| s.head_dim).max().unwrap_or(1);
        let maxkv = cfg.layers.iter().map(|s| s.kv_heads).max().unwrap_or(1);
        let maxi = (0..nl).map(|l| cfg.intermediate(l)).max().unwrap_or(1);
        let qkv_w = cfg.heads * maxhd + 2 * maxkv * maxhd;
        let normed = be.alloc(n * hdim);
        let a = be.alloc(n * hdim);
        let a2 = be.alloc(n * hdim);
        let qkv = be.alloc(n * qkv_w);
        let qh = be.alloc(n * cfg.heads * maxhd);
        let (kh, vh) = (be.alloc(n * maxkv * maxhd), be.alloc(n * maxkv * maxhd));
        let o = be.alloc(n * cfg.heads * maxhd);
        let (g, u, m) = (be.alloc(n * maxi), be.alloc(n * maxi), be.alloc(n * maxi));
        // Attention scratch: gathered keys / values, one query, one output row.
        let span = (p0 + n).min(cache.capacity);
        let (kg, vg) = (
            be.alloc(maxkv * span * maxhd),
            be.alloc(maxkv * span * maxhd),
        );
        let q1 = be.alloc(cfg.heads * maxhd);
        let o1 = be.alloc(cfg.heads * maxhd);
        let (pg, pl, pm) = (
            be.alloc(n * cfg.ple.max(1)),
            be.alloc(n * cfg.ple.max(1)),
            be.alloc(n * cfg.ple.max(1)),
        );

        let mut hcur = h;
        let mut cur = n;
        let mut tab = &all;
        for l in 0..nl {
            if cfg.is_shared(l) && cur > 1 {
                // Shared layers write no cache: only the last row matters.
                let h1 = be.alloc(hdim);
                be.copy(&hcur, (cur - 1) * hdim, &h1, 0, hdim);
                hcur = h1;
                cur = 1;
                tab = last.as_ref().expect("n > 1");
            }
            let row0 = p0 + n - cur;
            let lay = &self.layers[l];
            let s = cfg.layers[l];
            let (hd, kvh) = (s.head_dim, s.kv_heads);
            let (cos, sin) = if s.full {
                (&tab[2], &tab[3])
            } else {
                (&tab[0], &tab[1])
            };
            let width = lay.qkv.rows;
            be.rms_norm(
                &hcur,
                cur,
                hdim,
                Some(&lay.in_ln),
                Modulation::None,
                eps,
                &normed,
            );
            lay.qkv.apply(be, &normed, 0, cur, &qkv, 0, None);
            let rope = || Rope { cos, sin, rot: hd };
            be.head_split(
                &qkv,
                cur,
                width,
                0,
                cfg.heads,
                hd,
                Some(HeadNorm {
                    w: Some(&lay.q_norm),
                    eps,
                }),
                Some(rope()),
                &qh,
            );
            if let Some(kn) = &lay.k_norm {
                let kcol = cfg.heads * hd;
                be.head_split(
                    &qkv,
                    cur,
                    width,
                    kcol,
                    kvh,
                    hd,
                    Some(HeadNorm { w: Some(kn), eps }),
                    Some(rope()),
                    &kh,
                );
                let vcol = if cfg.kv_proj(l).1 {
                    kcol + kvh * hd
                } else {
                    kcol
                };
                be.head_split(
                    &qkv,
                    cur,
                    width,
                    vcol,
                    kvh,
                    hd,
                    Some(HeadNorm { w: None, eps }),
                    None,
                    &vh,
                );
                let (ck, cv) = (
                    cache.k[l].as_ref().expect("own cache"),
                    cache.v[l].as_ref().expect("own cache"),
                );
                for hh in 0..kvh {
                    be.copy(
                        &kh,
                        hh * cur * hd,
                        ck,
                        (hh * cache.capacity + row0) * hd,
                        cur * hd,
                    );
                    be.copy(
                        &vh,
                        hh * cur * hd,
                        cv,
                        (hh * cache.capacity + row0) * hd,
                        cur * hd,
                    );
                }
            }
            let src = cfg.kv_source(l)?;
            let (ck, cv) = (
                cache.k[src].as_ref().expect("own cache"),
                cache.v[src].as_ref().expect("own cache"),
            );
            let cap = cache.capacity;
            // Keys [start, start + len) of every KV head → kg / vg.
            let gather = |start: usize, len: usize| {
                for hh in 0..kvh {
                    be.copy(ck, (hh * cap + start) * hd, &kg, hh * len * hd, len * hd);
                    be.copy(cv, (hh * cap + start) * hd, &vg, hh * len * hd, len * hd);
                }
            };
            let total = row0 + cur;
            let window = (!s.full).then_some(cfg.sliding_window);
            match window {
                Some(w) if total > w => {
                    // Queries before the window's edge see every earlier key.
                    let split = w.saturating_sub(row0).min(cur);
                    if split > 0 {
                        let qs = be.alloc(cfg.heads * split * hd);
                        for hh in 0..cfg.heads {
                            be.copy(&qh, hh * cur * hd, &qs, hh * split * hd, split * hd);
                        }
                        gather(0, row0 + split);
                        let os = be.alloc(split * cfg.heads * hd);
                        be.attention(
                            &qs,
                            &kg,
                            &vg,
                            cfg.heads,
                            kvh,
                            split,
                            row0 + split,
                            hd,
                            true,
                            &os,
                        );
                        be.copy(&os, 0, &o, 0, split * cfg.heads * hd);
                    }
                    for r in split..cur {
                        let pos = row0 + r;
                        for hh in 0..cfg.heads {
                            be.copy(&qh, (hh * cur + r) * hd, &q1, hh * hd, hd);
                        }
                        gather(pos + 1 - w, w);
                        be.attention(&q1, &kg, &vg, cfg.heads, kvh, 1, w, hd, false, &o1);
                        be.copy(&o1, 0, &o, r * cfg.heads * hd, cfg.heads * hd);
                    }
                }
                _ => {
                    gather(0, total);
                    be.attention(&qh, &kg, &vg, cfg.heads, kvh, cur, total, hd, true, &o);
                }
            }
            lay.o.apply(be, &o, 0, cur, &a, 0, None);
            be.rms_norm(
                &a,
                cur,
                hdim,
                Some(&lay.post_attn_ln),
                Modulation::None,
                eps,
                &a2,
            );
            be.residual_rms_norm(
                &hcur,
                &a2,
                cur,
                hdim,
                Gate::None,
                Some(&lay.pre_ff_ln),
                Modulation::None,
                eps,
                &normed,
            );
            let i = cfg.intermediate(l);
            be.linear(&normed, 0, cur, &lay.gate.w, None, Act::GeluTanh, &g, 0);
            lay.up.apply(be, &normed, 0, cur, &u, 0, None);
            be.channel_affine(&g, cur * i, 1, &u, None, &m);
            lay.down.apply(be, &m, 0, cur, &a, 0, None);
            be.rms_norm(
                &a,
                cur,
                hdim,
                Some(&lay.post_ff_ln),
                Modulation::None,
                eps,
                &a2,
            );
            if let (Some(pli), Some(gate), Some(proj), Some(ln)) =
                (&pli, &lay.ple_gate, &lay.ple_proj, &lay.ple_ln)
            {
                be.gate_residual(&hcur, &a2, cur, hdim, Gate::None);
                let pd = cfg.ple;
                be.linear(&hcur, 0, cur, &gate.w, None, Act::GeluTanh, &pg, 0);
                be.copy(pli, (l * n + (n - cur)) * pd, &pl, 0, cur * pd);
                be.channel_affine(&pg, cur * pd, 1, &pl, None, &pm);
                proj.apply(be, &pm, 0, cur, &a, 0, None);
                be.rms_norm(&a, cur, hdim, Some(ln), Modulation::None, eps, &a2);
            }
            // h = (h + x) · layer_scalar.
            be.axpby(&hcur, 0, lay.scalar, &a2, 0, lay.scalar, cur * hdim);
        }
        cache.len = p0 + n;
        let hl = if cur > 1 {
            let h1 = be.alloc(hdim);
            be.copy(&hcur, (cur - 1) * hdim, &h1, 0, hdim);
            h1
        } else {
            hcur
        };
        let hn = be.alloc(hdim);
        be.rms_norm(&hl, 1, hdim, Some(&self.norm), Modulation::None, eps, &hn);
        let logits = be.alloc(cfg.vocab);
        be.linear(&hn, 0, 1, &self.lm_head, None, Act::None, &logits, 0);
        let mut out = be.download(&logits);
        if let Some(c) = cfg.softcap {
            for x in &mut out {
                *x = (*x / c).tanh() * c;
            }
        }
        Ok(out)
    }
}

/// `google/gemma-4-E2B-it`'s `text_config` as `Lightricks/LTX-2.5-Diffusers`
/// @ 426936f ships it in `prompt_enhancer/config.json`.
pub const E2B_TEXT_CONFIG: &str = r#"{
  "attention_bias": false, "attention_k_eq_v": false, "bos_token_id": 2, "enable_moe_block": false,
  "eos_token_id": 1, "final_logit_softcapping": 30.0, "head_dim": 256,
  "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 1536, "hidden_size_per_layer_input": 256,
  "intermediate_size": 6144,
  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    "full_attention"],
  "max_position_embeddings": 131072, "model_type": "gemma4_text", "num_attention_heads": 8,
  "num_hidden_layers": 35, "num_key_value_heads": 1, "num_kv_shared_layers": 20, "pad_token_id": 0,
  "per_layer_config": {"04": {"head_dim": 512}, "09": {"head_dim": 512}, "14": {"head_dim": 512},
    "19": {"head_dim": 512}, "24": {"head_dim": 512}, "29": {"head_dim": 512}, "34": {"head_dim": 512}},
  "rms_norm_eps": 1e-06,
  "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0,
    "rope_type": "proportional"}, "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
  "sliding_window": 512, "tie_word_embeddings": true, "use_bidirectional_attention": null,
  "use_cache": true, "use_double_wide_mlp": true, "vocab_size": 262144,
  "vocab_size_per_layer_input": 262144
}"#;
