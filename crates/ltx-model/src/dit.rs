//! The LTX-2.5 audio-video DiT (diffusers `LTX2VideoTransformer3DModel`),
//! written once against [`Backend`].
//!
//! One forward takes the packed video latent rows `[Nv, in_channels]` and
//! audio rows `[Na, audio_in_channels]`, the connectors' video / audio
//! contexts `[Lt, cross_attention_dim]` / `[Lt, audio_cross_attention_dim]`,
//! per-token timesteps (conditioning rows carry 0) and returns the velocity
//! rows of both modalities. Batch 1, guidance off (the distilled recipe).
//!
//! AdaLN: every distinct timestep of a modality is one entry of a
//! [`ModTable`]; each row reads its entry through an index buffer. The
//! global embedders (`time_embed`, the a2v / v2a scale-shift and gate
//! embedders, the prompt AdaLN) run on the device for the distinct values
//! only; the per-layer `*scale_shift_table`s are added on the host and the
//! tables uploaded per layer.
//!
//! Not supported (guidance-only or unused by the released recipe): STG /
//! perturbed attention (`spatio_temporal_guidance_blocks`), self-attention
//! masks, the text attention mask (the connectors' learnable registers make
//! it all ones), `use_prompt_embeddings` (LTX-2.0's caption projection) and
//! the interleaved RoPE.

use crate::dit_rope;
use crate::linear::{self, Linear, Shapes};
use ltx_core::{
    Error, Result,
    backend::{Act, Backend, Gate, ModRef, ModTable, Modulation},
    quant::WeightQuant,
    weights::{Manifest, WeightSource},
};

/// `LTX2VideoTransformer3DModel`'s config (the keys this port reads).
#[derive(Debug, Clone, PartialEq)]
pub struct LtxDitConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub patch_size: usize,
    pub patch_size_t: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub cross_attention_dim: usize,
    pub vae_scale_factors: [usize; 3],
    pub pos_embed_max_pos: usize,
    pub base_height: usize,
    pub base_width: usize,
    pub gated_attn: bool,
    pub cross_attn_mod: bool,
    pub audio_in_channels: usize,
    pub audio_out_channels: usize,
    pub audio_patch_size_t: usize,
    pub audio_heads: usize,
    pub audio_head_dim: usize,
    pub audio_cross_attention_dim: usize,
    pub audio_scale_factor: usize,
    pub audio_pos_embed_max_pos: usize,
    pub audio_sampling_rate: usize,
    pub audio_hop_length: usize,
    pub audio_gated_attn: bool,
    pub audio_cross_attn_mod: bool,
    pub layers: usize,
    pub norm_eps: f32,
    pub attention_bias: bool,
    pub attention_out_bias: bool,
    pub rope_theta: f64,
    pub rope_double_precision: bool,
    pub causal_offset: usize,
    pub timestep_scale_multiplier: f32,
    pub cross_attn_timestep_scale_multiplier: f32,
    pub ff_bias: bool,
    pub audio_ff_bias: bool,
    pub use_prompt_adaln_single: bool,
    pub use_keyframes_abs_pos_embedding: bool,
    /// `perturbed_attn`: the self-attentions run `LTX2PerturbedAttnProcessor`,
    /// so STG blocks ([`DitInputs::stg_blocks`]) take effect; without it
    /// diffusers ignores them, and so does this port.
    pub perturbed_attn: bool,
}

impl LtxDitConfig {
    /// `Lightricks/LTX-2.5-Diffusers` `transformer/config.json`.
    pub fn ltx25() -> Self {
        Self {
            in_channels: 128,
            out_channels: 128,
            patch_size: 1,
            patch_size_t: 1,
            heads: 32,
            head_dim: 128,
            cross_attention_dim: 4096,
            vae_scale_factors: [8, 32, 32],
            pos_embed_max_pos: 20,
            base_height: 2048,
            base_width: 2048,
            gated_attn: true,
            cross_attn_mod: true,
            audio_in_channels: 128,
            audio_out_channels: 128,
            audio_patch_size_t: 1,
            audio_heads: 32,
            audio_head_dim: 64,
            audio_cross_attention_dim: 2048,
            audio_scale_factor: 4,
            audio_pos_embed_max_pos: 20,
            audio_sampling_rate: 16000,
            audio_hop_length: 160,
            audio_gated_attn: true,
            audio_cross_attn_mod: true,
            layers: 48,
            norm_eps: 1e-6,
            attention_bias: true,
            attention_out_bias: true,
            rope_theta: 10000.0,
            rope_double_precision: true,
            causal_offset: 1,
            timestep_scale_multiplier: 1000.0,
            cross_attn_timestep_scale_multiplier: 1000.0,
            ff_bias: false,
            audio_ff_bias: true,
            use_prompt_adaln_single: true,
            use_keyframes_abs_pos_embedding: true,
            perturbed_attn: true,
        }
    }

    /// The parity fixture's (`scripts/reference/fixtures_dit.py`): video 2×32,
    /// audio 2×16, 16 latent channels each, 2 layers, every LTX-2.5 flag on.
    pub fn tiny() -> Self {
        Self {
            in_channels: 16,
            out_channels: 16,
            heads: 2,
            head_dim: 32,
            cross_attention_dim: 64,
            audio_in_channels: 16,
            audio_out_channels: 16,
            audio_heads: 2,
            audio_head_dim: 16,
            audio_cross_attention_dim: 32,
            layers: 2,
            ..Self::ltx25()
        }
    }

    /// From a diffusers `config.json`; refuses the features this port does
    /// not implement.
    pub fn from_json(text: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| Error::Config(format!("transformer config: {e}")))?;
        let d = Self::ltx25();
        let u = |k: &str, def: usize| {
            v.get(k)
                .and_then(|x| x.as_u64())
                .map_or(def, |x| x as usize)
        };
        let f = |k: &str, def: f64| v.get(k).and_then(|x| x.as_f64()).unwrap_or(def);
        let b = |k: &str, def: bool| v.get(k).and_then(|x| x.as_bool()).unwrap_or(def);
        let s = |k: &str| v.get(k).and_then(|x| x.as_str()).map(str::to_string);
        for (k, want) in [
            ("rope_type", "split"),
            ("qk_norm", "rms_norm_across_heads"),
            ("activation_fn", "gelu-approximate"),
        ] {
            if let Some(got) = s(k)
                && got != want
            {
                return Err(Error::Config(format!(
                    "{k} = {got:?} is not supported (only {want:?})"
                )));
            }
        }
        if b("use_prompt_embeddings", false) {
            return Err(Error::Config(
                "use_prompt_embeddings (LTX-2.0's caption projection) is not supported".into(),
            ));
        }
        if b("norm_elementwise_affine", false) {
            return Err(Error::Config(
                "norm_elementwise_affine = true is not supported".into(),
            ));
        }
        if u("audio_patch_size", 1) != 1 {
            return Err(Error::Config(
                "audio_patch_size != 1 is not supported".into(),
            ));
        }
        let vsf = v
            .get("vae_scale_factors")
            .and_then(|x| x.as_array())
            .map(|a| {
                let g = |i: usize| a.get(i).and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                [g(0), g(1), g(2)]
            })
            .unwrap_or(d.vae_scale_factors);
        let in_channels = u("in_channels", d.in_channels);
        let audio_in_channels = u("audio_in_channels", d.audio_in_channels);
        let out = |k: &str, def: usize| match v.get(k) {
            Some(serde_json::Value::Null) | None => def,
            Some(x) => x.as_u64().map_or(def, |x| x as usize),
        };
        let c = Self {
            in_channels,
            out_channels: out("out_channels", in_channels),
            patch_size: u("patch_size", d.patch_size),
            patch_size_t: u("patch_size_t", d.patch_size_t),
            heads: u("num_attention_heads", d.heads),
            head_dim: u("attention_head_dim", d.head_dim),
            cross_attention_dim: u("cross_attention_dim", d.cross_attention_dim),
            vae_scale_factors: vsf,
            pos_embed_max_pos: u("pos_embed_max_pos", d.pos_embed_max_pos),
            base_height: u("base_height", d.base_height),
            base_width: u("base_width", d.base_width),
            gated_attn: b("gated_attn", false),
            cross_attn_mod: b("cross_attn_mod", false),
            audio_in_channels,
            audio_out_channels: out("audio_out_channels", audio_in_channels),
            audio_patch_size_t: u("audio_patch_size_t", d.audio_patch_size_t),
            audio_heads: u("audio_num_attention_heads", d.audio_heads),
            audio_head_dim: u("audio_attention_head_dim", d.audio_head_dim),
            audio_cross_attention_dim: u("audio_cross_attention_dim", d.audio_cross_attention_dim),
            audio_scale_factor: u("audio_scale_factor", d.audio_scale_factor),
            audio_pos_embed_max_pos: u("audio_pos_embed_max_pos", d.audio_pos_embed_max_pos),
            audio_sampling_rate: u("audio_sampling_rate", d.audio_sampling_rate),
            audio_hop_length: u("audio_hop_length", d.audio_hop_length),
            audio_gated_attn: b("audio_gated_attn", false),
            audio_cross_attn_mod: b("audio_cross_attn_mod", false),
            layers: u("num_layers", d.layers),
            norm_eps: f("norm_eps", d.norm_eps as f64) as f32,
            attention_bias: b("attention_bias", true),
            attention_out_bias: b("attention_out_bias", true),
            rope_theta: f("rope_theta", d.rope_theta),
            rope_double_precision: b("rope_double_precision", true),
            causal_offset: u("causal_offset", d.causal_offset),
            timestep_scale_multiplier: f("timestep_scale_multiplier", 1000.0) as f32,
            cross_attn_timestep_scale_multiplier: f("cross_attn_timestep_scale_multiplier", 1000.0)
                as f32,
            ff_bias: b("ff_bias", true),
            audio_ff_bias: b("audio_ff_bias", true),
            use_prompt_adaln_single: b("use_prompt_adaln_single", true),
            use_keyframes_abs_pos_embedding: b("use_keyframes_abs_pos_embedding", false),
            perturbed_attn: b("perturbed_attn", false),
        };
        c.validate()?;
        Ok(c)
    }

    pub fn inner(&self) -> usize {
        self.heads * self.head_dim
    }
    pub fn audio_inner(&self) -> usize {
        self.audio_heads * self.audio_head_dim
    }
    /// Video AdaLN parameters per layer (9 with the text-query modulation).
    pub fn video_mods(&self) -> usize {
        if self.cross_attn_mod { 9 } else { 6 }
    }
    pub fn audio_mods(&self) -> usize {
        if self.audio_cross_attn_mod { 9 } else { 6 }
    }
    /// Whether the text K/V are modulated (`prompt_scale_shift_table`).
    pub fn prompt_modulation(&self) -> bool {
        self.cross_attn_mod || self.audio_cross_attn_mod
    }
    /// Whether that modulation depends on σ (`prompt_adaln`).
    pub fn prompt_adaln(&self) -> bool {
        self.prompt_modulation() && self.use_prompt_adaln_single
    }
    fn cross_max_pos(&self) -> f32 {
        self.pos_embed_max_pos.max(self.audio_pos_embed_max_pos) as f32
    }

    /// The shape constraints this port relies on.
    pub fn validate(&self) -> Result<()> {
        let e = |m: String| Err(Error::Config(m));
        if self.cross_attention_dim != self.inner() && self.prompt_modulation() {
            return e(format!(
                "cross_attention_dim {} must equal the video width {} (prompt modulation)",
                self.cross_attention_dim,
                self.inner()
            ));
        }
        if self.audio_cross_attention_dim != self.audio_inner() && self.prompt_modulation() {
            return e(format!(
                "audio_cross_attention_dim {} must equal the audio width {}",
                self.audio_cross_attention_dim,
                self.audio_inner()
            ));
        }
        // The a2v / v2a RoPE is built with the video head count over
        // `audio_cross_attention_dim` and applied to audio-headed attention.
        if self.heads != self.audio_heads || self.audio_cross_attention_dim != self.audio_inner() {
            return e(format!(
                "cross-modal RoPE needs equal head counts ({} vs {}) and audio_cross_attention_dim = audio width",
                self.heads, self.audio_heads
            ));
        }
        if !self.inner().is_multiple_of(2 * self.heads) || !self.head_dim.is_multiple_of(2) {
            return e("split RoPE needs an even head dim".into());
        }
        Ok(())
    }

    /// Video tokens' patch boundaries for a `frames × height × width` latent
    /// at `fps` ([`dit_rope::video_coords`]).
    pub fn video_coords(&self, frames: usize, height: usize, width: usize, fps: f32) -> Vec<f32> {
        dit_rope::video_coords(
            frames,
            height,
            width,
            self.patch_size_t,
            self.patch_size,
            self.vae_scale_factors,
            self.causal_offset,
            fps,
        )
    }

    /// Audio tokens' boundaries for `frames` latent frames.
    pub fn audio_coords(&self, frames: usize) -> Vec<f32> {
        dit_rope::audio_coords(
            frames,
            self.audio_patch_size_t,
            self.audio_scale_factor,
            self.causal_offset,
            self.audio_hop_length,
            self.audio_sampling_rate,
            0,
        )
    }

    /// Host RoPE tables `[(cos, sin)]` for video self, audio self, a2v/v2a
    /// video side and audio side, each `[rows, heads, half]`.
    pub fn rope_tables(
        &self,
        video_coords: &[f32],
        audio_coords: &[f32],
    ) -> [(Vec<f32>, Vec<f32>); 4] {
        let (th, dp) = (self.rope_theta, self.rope_double_precision);
        let v = dit_rope::split_tables(
            video_coords,
            3,
            &[
                self.pos_embed_max_pos as f32,
                self.base_height as f32,
                self.base_width as f32,
            ],
            self.inner(),
            self.heads,
            th,
            dp,
        );
        let a = dit_rope::split_tables(
            audio_coords,
            1,
            &[self.audio_pos_embed_max_pos as f32],
            self.audio_inner(),
            self.audio_heads,
            th,
            dp,
        );
        let cm = [self.cross_max_pos()];
        let cv = dit_rope::split_tables(
            &dit_rope::temporal(video_coords, 3),
            1,
            &cm,
            self.audio_cross_attention_dim,
            self.heads,
            th,
            dp,
        );
        let ca = dit_rope::split_tables(
            audio_coords,
            1,
            &cm,
            self.audio_cross_attention_dim,
            self.audio_heads,
            th,
            dp,
        );
        [v, a, cv, ca]
    }
}

/// Every Diffusers key (and shape) the DiT reads.
pub fn manifest(cfg: &LtxDitConfig) -> Manifest {
    let (d, a) = (cfg.inner(), cfg.audio_inner());
    let mut m: Manifest = Vec::new();
    let lin = |m: &mut Manifest, k: &str, o: usize, i: usize, bias: bool| {
        m.push((format!("{k}.weight"), vec![o, i]));
        if bias {
            m.push((format!("{k}.bias"), vec![o]));
        }
    };
    lin(&mut m, "proj_in", d, cfg.in_channels, true);
    lin(&mut m, "audio_proj_in", a, cfg.audio_in_channels, true);
    if cfg.use_keyframes_abs_pos_embedding {
        m.push(("keyframes_abs_pos_embedding".into(), vec![1, d]));
    }
    let adaln = |m: &mut Manifest, k: &str, dim: usize, n: usize| {
        lin(
            m,
            &format!("{k}.emb.timestep_embedder.linear_1"),
            dim,
            256,
            true,
        );
        lin(
            m,
            &format!("{k}.emb.timestep_embedder.linear_2"),
            dim,
            dim,
            true,
        );
        lin(m, &format!("{k}.linear"), n * dim, dim, true);
    };
    adaln(&mut m, "time_embed", d, cfg.video_mods());
    adaln(&mut m, "audio_time_embed", a, cfg.audio_mods());
    adaln(&mut m, "av_cross_attn_video_scale_shift", d, 4);
    adaln(&mut m, "av_cross_attn_audio_scale_shift", a, 4);
    adaln(&mut m, "av_cross_attn_video_a2v_gate", d, 1);
    adaln(&mut m, "av_cross_attn_audio_v2a_gate", a, 1);
    if cfg.prompt_adaln() {
        adaln(&mut m, "prompt_adaln", d, 2);
        adaln(&mut m, "audio_prompt_adaln", a, 2);
    }
    m.push(("scale_shift_table".into(), vec![2, d]));
    m.push(("audio_scale_shift_table".into(), vec![2, a]));
    lin(&mut m, "proj_out", cfg.out_channels, d, true);
    lin(&mut m, "audio_proj_out", cfg.audio_out_channels, a, true);
    for l in 0..cfg.layers {
        let p = format!("transformer_blocks.{l}");
        let attn = |m: &mut Manifest,
                    name: &str,
                    q: usize,
                    kv: usize,
                    heads: usize,
                    hd: usize,
                    gated: bool| {
            let k = format!("{p}.{name}");
            let inner = heads * hd;
            lin(m, &format!("{k}.to_q"), inner, q, cfg.attention_bias);
            lin(m, &format!("{k}.to_k"), inner, kv, cfg.attention_bias);
            lin(m, &format!("{k}.to_v"), inner, kv, cfg.attention_bias);
            lin(
                m,
                &format!("{k}.to_out.0"),
                q,
                inner,
                cfg.attention_out_bias,
            );
            m.push((format!("{k}.norm_q.weight"), vec![inner]));
            m.push((format!("{k}.norm_k.weight"), vec![inner]));
            if gated {
                lin(m, &format!("{k}.to_gate_logits"), heads, q, true);
            }
        };
        let (vh, vd, ah, ad) = (cfg.heads, cfg.head_dim, cfg.audio_heads, cfg.audio_head_dim);
        attn(&mut m, "attn1", d, d, vh, vd, cfg.gated_attn);
        attn(&mut m, "audio_attn1", a, a, ah, ad, cfg.audio_gated_attn);
        attn(
            &mut m,
            "attn2",
            d,
            cfg.cross_attention_dim,
            vh,
            vd,
            cfg.gated_attn,
        );
        attn(
            &mut m,
            "audio_attn2",
            a,
            cfg.audio_cross_attention_dim,
            ah,
            ad,
            cfg.audio_gated_attn,
        );
        attn(&mut m, "audio_to_video_attn", d, a, ah, ad, cfg.gated_attn);
        attn(
            &mut m,
            "video_to_audio_attn",
            a,
            d,
            ah,
            ad,
            cfg.audio_gated_attn,
        );
        lin(&mut m, &format!("{p}.ff.net.0.proj"), 4 * d, d, cfg.ff_bias);
        lin(&mut m, &format!("{p}.ff.net.2"), d, 4 * d, cfg.ff_bias);
        lin(
            &mut m,
            &format!("{p}.audio_ff.net.0.proj"),
            4 * a,
            a,
            cfg.audio_ff_bias,
        );
        lin(
            &mut m,
            &format!("{p}.audio_ff.net.2"),
            a,
            4 * a,
            cfg.audio_ff_bias,
        );
        m.push((format!("{p}.scale_shift_table"), vec![cfg.video_mods(), d]));
        m.push((
            format!("{p}.audio_scale_shift_table"),
            vec![cfg.audio_mods(), a],
        ));
        if cfg.prompt_modulation() {
            m.push((format!("{p}.prompt_scale_shift_table"), vec![2, d]));
            m.push((format!("{p}.audio_prompt_scale_shift_table"), vec![2, a]));
        }
        m.push((
            format!("{p}.video_a2v_cross_attn_scale_shift_table"),
            vec![5, d],
        ));
        m.push((
            format!("{p}.audio_a2v_cross_attn_scale_shift_table"),
            vec![5, a],
        ));
    }
    m
}

/// Load options.
/// 8-bit attention for the video self-attention (opt-in; h3-rs's kernels):
/// INT8 Q·Kᵀ (SageAttention's recipe), optionally FP8 P·V as well.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Attn8 {
    #[default]
    Off,
    Qk8,
    Pv8,
}

impl std::str::FromStr for Attn8 {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "off" => Ok(Self::Off),
            "qk8" => Ok(Self::Qk8),
            "pv8" => Ok(Self::Pv8),
            o => Err(format!("{o}: off | qk8 | pv8")),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LoadOptions {
    /// Format of the block linears ([`WeightQuant::for_block`] /
    /// [`WeightQuant::for_key`]).
    pub quant: WeightQuant,
}

/// One `LTX2Attention`.
pub struct Attn<B: Backend> {
    pub q: Linear<B>,
    pub k: Linear<B>,
    pub v: Linear<B>,
    pub out: Linear<B>,
    pub norm_q: B::Buf,
    pub norm_k: B::Buf,
    pub gate: Option<Linear<B>>,
    pub heads: usize,
    pub head_dim: usize,
}

/// `LTX2AdaLayerNormSingle`: timestep → sinusoid(256) → linear-SiLU-linear
/// (`emb`) and `linear(SiLU(emb))` (`n · dim` modulation values).
pub struct AdaLnSingle<B: Backend> {
    l1: Linear<B>,
    l2: Linear<B>,
    lin: Linear<B>,
    dim: usize,
    n: usize,
}

pub struct Block<B: Backend> {
    pub attn1: Attn<B>,
    pub audio_attn1: Attn<B>,
    pub attn2: Attn<B>,
    pub audio_attn2: Attn<B>,
    pub a2v: Attn<B>,
    pub v2a: Attn<B>,
    pub ff: (Linear<B>, Linear<B>),
    pub audio_ff: (Linear<B>, Linear<B>),
    /// Host tables `[n, dim]`.
    sst: Vec<f32>,
    audio_sst: Vec<f32>,
    prompt_sst: Option<Vec<f32>>,
    audio_prompt_sst: Option<Vec<f32>>,
    video_ca_sst: Vec<f32>,
    audio_ca_sst: Vec<f32>,
}

/// RoPE tables on the device for one token layout (built once per
/// generation: they depend on the geometry only).
pub struct Positions<B: Backend> {
    pub video: (B::Buf, B::Buf),
    pub audio: (B::Buf, B::Buf),
    pub cross_video: (B::Buf, B::Buf),
    pub cross_audio: (B::Buf, B::Buf),
    pub video_rows: usize,
    pub audio_rows: usize,
}

/// One forward's inputs (batch 1).
pub struct DitInputs<'a, B: Backend> {
    /// `[Nv, in_channels]`.
    pub video: &'a B::Buf,
    /// `[Na, audio_in_channels]`.
    pub audio: &'a B::Buf,
    /// `[Lt, cross_attention_dim]` (the video connector's output).
    pub ctx_video: &'a B::Buf,
    /// `[Lt_audio, audio_cross_attention_dim]`.
    pub ctx_audio: &'a B::Buf,
    pub text_rows: usize,
    pub audio_text_rows: usize,
    /// Per video row, already scaled (σ · 1000; conditioning rows 0).
    pub video_timestep: &'a [f32],
    /// Per audio row, or one value for every row.
    pub audio_timestep: &'a [f32],
    /// The step's σ · 1000 (prompt AdaLN; audio's a2v / v2a modulation with
    /// `use_cross_timestep`).
    pub sigma: f32,
    pub audio_sigma: f32,
    /// Cross-modal modulation from the other modality's σ (the pipelines'
    /// default, `True`) instead of the rows' own timesteps.
    pub use_cross_timestep: bool,
    /// Skip the a2v / v2a attentions (modality guidance only).
    pub isolate_modalities: bool,
    /// Video rows that get `keyframes_abs_pos_embedding`.
    pub keyframes: Option<&'a [bool]>,
    /// `spatio_temporal_guidance_blocks`: in these blocks the video and
    /// audio self-attentions are perturbed (every row, the pipelines'
    /// `perturbation_mask=None`): the output is the value projection,
    /// gated and projected out, with no attention (`all_perturbed`). Empty
    /// for an ordinary forward; ignored without [`LtxDitConfig::perturbed_attn`].
    pub stg_blocks: &'a [usize],
    pub pos: &'a Positions<B>,
}

/// `video_self_attention_mask` in the per-token form of [`ltx_core::ic`]:
/// one group and one cross-attention weight per video row.
pub struct VideoSelfMask<B: Backend> {
    pub groups: B::Buf,
    pub weights: B::Buf,
    pub rows: usize,
}

impl<B: Backend> VideoSelfMask<B> {
    pub fn new(be: &B, groups: &[u32], weights: &[f32]) -> Self {
        assert_eq!(groups.len(), weights.len());
        Self {
            groups: be.upload_u32(groups),
            weights: be.upload_table(weights),
            rows: groups.len(),
        }
    }
}

pub struct LtxDit<B: Backend> {
    pub cfg: LtxDitConfig,
    /// 8-bit attention on the video self-attention (set after load).
    pub attn8: Attn8,
    proj_in: Linear<B>,
    audio_proj_in: Linear<B>,
    keyframes: Option<Vec<f32>>,
    time_embed: AdaLnSingle<B>,
    audio_time_embed: AdaLnSingle<B>,
    ca_video: AdaLnSingle<B>,
    ca_audio: AdaLnSingle<B>,
    ca_video_gate: AdaLnSingle<B>,
    ca_audio_gate: AdaLnSingle<B>,
    prompt_adaln: Option<(AdaLnSingle<B>, AdaLnSingle<B>)>,
    out_sst: Vec<f32>,
    audio_out_sst: Vec<f32>,
    proj_out: Linear<B>,
    audio_proj_out: Linear<B>,
    pub blocks: Vec<Block<B>>,
}

/// `(entries, index per row)` of the distinct values of `t` (bitwise).
fn distinct(t: &[f32], rows: usize) -> (Vec<f32>, Vec<u32>) {
    let mut e: Vec<f32> = Vec::new();
    let idx = (0..rows)
        .map(|r| {
            let v = if t.len() == 1 { t[0] } else { t[r] };
            match e.iter().position(|x| x.to_bits() == v.to_bits()) {
                Some(i) => i as u32,
                None => {
                    e.push(v);
                    (e.len() - 1) as u32
                }
            }
        })
        .collect();
    (e, idx)
}

/// `Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0)` in f32 as
/// diffusers computes it: `[cos(t·f), sin(t·f)]`, `f_i = exp(−ln(10⁴)·i / 128)`.
pub fn timestep_sinusoid(t: f32) -> Vec<f32> {
    let half = 128;
    let c = -(10000f64.ln()) as f32;
    let mut out = vec![0f32; 2 * half];
    for i in 0..half {
        let e = ((c * i as f32) / half as f32).exp();
        let a = t * e;
        out[i] = a.cos();
        out[half + i] = a.sin();
    }
    out
}

impl<B: Backend> AdaLnSingle<B> {
    fn load(
        be: &B,
        src: &dyn WeightSource,
        shapes: &Shapes,
        key: &str,
        dim: usize,
        n: usize,
    ) -> Result<Self> {
        let l = |k: String| {
            linear::load(
                be,
                src,
                shapes,
                &[k.as_str()],
                true,
                WeightQuant::Native,
                &[],
            )
        };
        Ok(Self {
            l1: l(format!("{key}.emb.timestep_embedder.linear_1"))?,
            l2: l(format!("{key}.emb.timestep_embedder.linear_2"))?,
            lin: l(format!("{key}.linear"))?,
            dim,
            n,
        })
    }

    /// For each timestep: the `n · dim` modulation values and the `dim`
    /// embedding, on the host.
    fn eval(&self, be: &B, ts: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let e = ts.len();
        let sin: Vec<f32> = ts.iter().flat_map(|&t| timestep_sinusoid(t)).collect();
        let x = be.upload(&sin);
        let h = be.alloc(e * self.dim);
        lin(be, &self.l1, &x, e, Act::Silu, &h);
        let emb = be.alloc(e * self.dim);
        lin(be, &self.l2, &h, e, Act::None, &emb);
        let semb = be.alloc(e * self.dim);
        lin(be, &self.l2, &h, e, Act::Silu, &semb);
        let m = be.alloc(e * self.n * self.dim);
        lin(be, &self.lin, &semb, e, Act::None, &m);
        (be.download(&m), be.download(&emb))
    }
}

/// `y = act(x · Wᵀ + b)` for a linear without a LoRA branch.
fn lin<B: Backend>(be: &B, l: &Linear<B>, x: &B::Buf, rows: usize, act: Act, y: &B::Buf) {
    assert!(l.lora.is_none(), "LTX DiT linears carry no LoRA branch yet");
    be.linear(x, 0, rows, &l.w, l.b.as_ref(), act, y, 0);
}

/// Per-layer table `[entries, slots, dim]`: `temb[e][slot·dim + c] + sst[slot][c]`.
fn table(temb: &[f32], entries: usize, sst: &[f32], slots: usize, dim: usize) -> Vec<f32> {
    let mut t = vec![0f32; entries * slots * dim];
    for e in 0..entries {
        for i in 0..slots * dim {
            t[e * slots * dim + i] = temb[e * slots * dim + i] + sst[i];
        }
    }
    t
}

fn md<T>(m: ModTable<'_, T>, scale: usize, shift: usize) -> Modulation<'_, T> {
    Modulation::Table { m, scale, shift }
}

fn gt<T>(m: ModTable<'_, T>, slot: usize) -> Gate<'_, T> {
    Gate::Table(ModRef { table: m, slot })
}

/// Scratch of one forward.
struct Ws<B: Backend> {
    /// Attention scratch, each `max_rows × max_width`.
    tq: B::Buf,
    tk: B::Buf,
    tv: B::Buf,
    qn: B::Buf,
    kn: B::Buf,
    logits: B::Buf,
    ffh: B::Buf,
    ff_rows: usize,
    ones: B::Buf,
}

impl<B: Backend> LtxDit<B> {
    pub fn load(
        be: &B,
        cfg: LtxDitConfig,
        src: &dyn WeightSource,
        opts: &LoadOptions,
    ) -> Result<Self> {
        cfg.validate()?;
        let manifest = manifest(&cfg);
        let missing = ltx_core::weights::missing(src, &manifest);
        if !missing.is_empty() {
            return Err(Error::Weights(format!(
                "LTX DiT: {} keys missing, first {:?}",
                missing.len(),
                &missing[..missing.len().min(5)]
            )));
        }
        let shapes: Shapes = manifest.iter().cloned().collect();
        let (d, a) = (cfg.inner(), cfg.audio_inner());
        let plain = |k: &str, bias: bool| {
            linear::load(be, src, &shapes, &[k], bias, WeightQuant::Native, &[])
        };
        let host = |k: &str| -> Result<Vec<f32>> {
            let s = shapes
                .get(k)
                .ok_or_else(|| Error::Weights(format!("`{k}` is not in the manifest")))?;
            src.get(k, s)
        };
        let mut blocks = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("transformer_blocks.{l}");
            let q = opts.quant.for_block(l, cfg.layers);
            let bl = |k: &str, bias: bool| {
                let key = format!("{p}.{k}");
                linear::load(
                    be,
                    src,
                    &shapes,
                    &[key.as_str()],
                    bias,
                    q.for_key(&key),
                    &[],
                )
            };
            let attn = |name: &str, heads: usize, hd: usize, gated: bool| -> Result<Attn<B>> {
                let inner = heads * hd;
                Ok(Attn {
                    q: bl(&format!("{name}.to_q"), cfg.attention_bias)?,
                    k: bl(&format!("{name}.to_k"), cfg.attention_bias)?,
                    v: bl(&format!("{name}.to_v"), cfg.attention_bias)?,
                    out: bl(&format!("{name}.to_out.0"), cfg.attention_out_bias)?,
                    norm_q: linear::vector(be, src, &format!("{p}.{name}.norm_q.weight"), inner)?,
                    norm_k: linear::vector(be, src, &format!("{p}.{name}.norm_k.weight"), inner)?,
                    gate: if gated {
                        Some(bl(&format!("{name}.to_gate_logits"), true)?)
                    } else {
                        None
                    },
                    heads,
                    head_dim: hd,
                })
            };
            let (vh, vd, ah, ad) = (cfg.heads, cfg.head_dim, cfg.audio_heads, cfg.audio_head_dim);
            blocks.push(Block {
                attn1: attn("attn1", vh, vd, cfg.gated_attn)?,
                audio_attn1: attn("audio_attn1", ah, ad, cfg.audio_gated_attn)?,
                attn2: attn("attn2", vh, vd, cfg.gated_attn)?,
                audio_attn2: attn("audio_attn2", ah, ad, cfg.audio_gated_attn)?,
                a2v: attn("audio_to_video_attn", ah, ad, cfg.gated_attn)?,
                v2a: attn("video_to_audio_attn", ah, ad, cfg.audio_gated_attn)?,
                ff: (
                    bl("ff.net.0.proj", cfg.ff_bias)?,
                    bl("ff.net.2", cfg.ff_bias)?,
                ),
                audio_ff: (
                    bl("audio_ff.net.0.proj", cfg.audio_ff_bias)?,
                    bl("audio_ff.net.2", cfg.audio_ff_bias)?,
                ),
                sst: host(&format!("{p}.scale_shift_table"))?,
                audio_sst: host(&format!("{p}.audio_scale_shift_table"))?,
                prompt_sst: if cfg.prompt_modulation() {
                    Some(host(&format!("{p}.prompt_scale_shift_table"))?)
                } else {
                    None
                },
                audio_prompt_sst: if cfg.prompt_modulation() {
                    Some(host(&format!("{p}.audio_prompt_scale_shift_table"))?)
                } else {
                    None
                },
                video_ca_sst: host(&format!("{p}.video_a2v_cross_attn_scale_shift_table"))?,
                audio_ca_sst: host(&format!("{p}.audio_a2v_cross_attn_scale_shift_table"))?,
            });
        }
        let ada = |k: &str, dim: usize, n: usize| AdaLnSingle::load(be, src, &shapes, k, dim, n);
        Ok(Self {
            attn8: Attn8::Off,
            proj_in: plain("proj_in", true)?,
            audio_proj_in: plain("audio_proj_in", true)?,
            keyframes: if cfg.use_keyframes_abs_pos_embedding {
                Some(host("keyframes_abs_pos_embedding")?)
            } else {
                None
            },
            time_embed: ada("time_embed", d, cfg.video_mods())?,
            audio_time_embed: ada("audio_time_embed", a, cfg.audio_mods())?,
            ca_video: ada("av_cross_attn_video_scale_shift", d, 4)?,
            ca_audio: ada("av_cross_attn_audio_scale_shift", a, 4)?,
            ca_video_gate: ada("av_cross_attn_video_a2v_gate", d, 1)?,
            ca_audio_gate: ada("av_cross_attn_audio_v2a_gate", a, 1)?,
            prompt_adaln: if cfg.prompt_adaln() {
                Some((ada("prompt_adaln", d, 2)?, ada("audio_prompt_adaln", a, 2)?))
            } else {
                None
            },
            out_sst: host("scale_shift_table")?,
            audio_out_sst: host("audio_scale_shift_table")?,
            proj_out: plain("proj_out", true)?,
            audio_proj_out: plain("audio_proj_out", true)?,
            blocks,
            cfg,
        })
    }

    /// Device RoPE tables for `[3][Nv][2]` video and `[Na][2]` audio
    /// boundaries ([`LtxDitConfig::video_coords`] / `audio_coords`; keyframe
    /// tokens append their own boundaries).
    pub fn positions(&self, be: &B, video_coords: &[f32], audio_coords: &[f32]) -> Positions<B> {
        let [v, a, cv, ca] = self.cfg.rope_tables(video_coords, audio_coords);
        let up = |(c, s): (Vec<f32>, Vec<f32>)| (be.upload_table(&c), be.upload_table(&s));
        Positions {
            video: up(v),
            audio: up(a),
            cross_video: up(cv),
            cross_audio: up(ca),
            video_rows: video_coords.len() / 6,
            audio_rows: audio_coords.len() / 2,
        }
    }

    fn workspace(&self, be: &B, nv: usize, na: usize, lt: usize) -> Ws<B> {
        let (d, a) = (self.cfg.inner(), self.cfg.audio_inner());
        let rows = nv.max(na).max(lt);
        let width = d.max(a);
        let n = rows * width;
        let ff_rows = nv
            .max(na)
            .min(4096)
            .min((be.max_buffer_elems() / (4 * width)).max(1));
        let ones = be.alloc(n);
        be.fill(&ones, 0, n, 1.0);
        Ws {
            tq: be.alloc(n),
            tk: be.alloc(n),
            tv: be.alloc(n),
            qn: be.alloc(n),
            kn: be.alloc(n),
            logits: be.alloc(rows * self.cfg.heads.max(self.cfg.audio_heads)),
            ffh: be.alloc(ff_rows * 4 * width),
            ff_rows,
            ones,
        }
    }

    /// `out[nq, query_dim] = LTX2Attention(x, kv)` with the split RoPE on Q / K.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        be: &B,
        at: &Attn<B>,
        x: &B::Buf,
        nq: usize,
        kv: &B::Buf,
        nk: usize,
        rope: Option<(&(B::Buf, B::Buf), &(B::Buf, B::Buf))>,
        ws: &Ws<B>,
        out: &B::Buf,
    ) {
        let (h, hd) = (at.heads, at.head_dim);
        let inner = h * hd;
        let eps = self.cfg.norm_eps;
        // Q: project, RMS across all heads (weighted), split (+ RoPE).
        lin(be, &at.q, x, nq, Act::None, &ws.tq);
        be.rms_norm(
            &ws.tq,
            nq,
            inner,
            Some(&at.norm_q),
            Modulation::None,
            eps,
            &ws.qn,
        );
        lin(be, &at.k, kv, nk, Act::None, &ws.tk);
        be.rms_norm(
            &ws.tk,
            nk,
            inner,
            Some(&at.norm_k),
            Modulation::None,
            eps,
            &ws.kn,
        );
        match rope {
            Some((rq, rk)) => {
                be.head_split_rope_heads(&ws.qn, nq, inner, 0, h, hd, &rq.0, &rq.1, hd, &ws.tq);
                be.head_split_rope_heads(&ws.kn, nk, inner, 0, h, hd, &rk.0, &rk.1, hd, &ws.tk);
            }
            None => {
                be.head_split(&ws.qn, nq, inner, 0, h, hd, None, None, &ws.tq);
                be.head_split(&ws.kn, nk, inner, 0, h, hd, None, None, &ws.tk);
            }
        }
        lin(be, &at.v, kv, nk, Act::None, &ws.tv);
        be.head_split(&ws.tv, nk, inner, 0, h, hd, None, None, &ws.qn);
        // The video self-attention (6240 × 6240 at 832×480) is the only
        // call large enough for the 8-bit kernels to matter.
        match self.attn8 {
            Attn8::Off => be.attention(&ws.tq, &ws.tk, &ws.qn, h, h, nq, nk, hd, false, &ws.kn),
            // The text cross-attention in 8 bits measured no gain (4.28 vs
            // 4.24 s denoise on an RTX PRO 6000, 2026-12-03).
            _ if nq != nk || nq < 1024 => {
                be.attention(&ws.tq, &ws.tk, &ws.qn, h, h, nq, nk, hd, false, &ws.kn)
            }
            a => be.attention_qk8(
                &ws.tq,
                &ws.tk,
                &ws.qn,
                h,
                h,
                nq,
                nk,
                hd,
                false,
                a == Attn8::Pv8,
                &ws.kn,
            ),
        }
        if let Some(g) = &at.gate {
            lin(be, g, x, nq, Act::None, &ws.logits);
            be.head_gate(&ws.kn, nq, h, hd, &ws.logits);
        }
        lin(be, &at.out, &ws.kn, nq, Act::None, out);
    }

    /// The video self-attention under the IC-LoRA reference mask: the
    /// projections, norms and RoPE of [`LtxDit::attention`], then
    /// [`Backend::attention_grouped`] (bf16 / 8-bit attention options do not
    /// apply: the masked call has its own kernel).
    #[allow(clippy::too_many_arguments)]
    fn attention_masked(
        &self,
        be: &B,
        at: &Attn<B>,
        x: &B::Buf,
        n: usize,
        rope: &(B::Buf, B::Buf),
        mask: &VideoSelfMask<B>,
        ws: &Ws<B>,
        out: &B::Buf,
    ) {
        let (h, hd) = (at.heads, at.head_dim);
        let inner = h * hd;
        let eps = self.cfg.norm_eps;
        lin(be, &at.q, x, n, Act::None, &ws.tq);
        be.rms_norm(
            &ws.tq,
            n,
            inner,
            Some(&at.norm_q),
            Modulation::None,
            eps,
            &ws.qn,
        );
        lin(be, &at.k, x, n, Act::None, &ws.tk);
        be.rms_norm(
            &ws.tk,
            n,
            inner,
            Some(&at.norm_k),
            Modulation::None,
            eps,
            &ws.kn,
        );
        be.head_split_rope_heads(&ws.qn, n, inner, 0, h, hd, &rope.0, &rope.1, hd, &ws.tq);
        be.head_split_rope_heads(&ws.kn, n, inner, 0, h, hd, &rope.0, &rope.1, hd, &ws.tk);
        lin(be, &at.v, x, n, Act::None, &ws.tv);
        be.head_split(&ws.tv, n, inner, 0, h, hd, None, None, &ws.qn);
        be.attention_grouped(
            &ws.tq,
            &ws.tk,
            &ws.qn,
            h,
            h,
            n,
            hd,
            &mask.groups,
            &mask.weights,
            &ws.kn,
        );
        if let Some(g) = &at.gate {
            lin(be, g, x, n, Act::None, &ws.logits);
            be.head_gate(&ws.kn, n, h, hd, &ws.logits);
        }
        lin(be, &at.out, &ws.kn, n, Act::None, out);
    }

    /// A perturbed self-attention (`LTX2PerturbedAttnProcessor` with every
    /// row perturbed): `out = to_out(gate(to_v(x)))`, the gate logits still
    /// taken from `x`; no Q / K, no attention.
    fn attention_perturbed(
        &self,
        be: &B,
        at: &Attn<B>,
        x: &B::Buf,
        n: usize,
        ws: &Ws<B>,
        out: &B::Buf,
    ) {
        let (h, hd) = (at.heads, at.head_dim);
        lin(be, &at.v, x, n, Act::None, &ws.kn);
        if let Some(g) = &at.gate {
            lin(be, g, x, n, Act::None, &ws.logits);
            be.head_gate(&ws.kn, n, h, hd, &ws.logits);
        }
        lin(be, &at.out, &ws.kn, n, Act::None, out);
    }

    /// `out = ff(x)` (GELU-tanh MLP, 4× hidden), in row chunks.
    fn ff(
        &self,
        be: &B,
        f: &(Linear<B>, Linear<B>),
        x: &B::Buf,
        rows: usize,
        ws: &Ws<B>,
        out: &B::Buf,
    ) {
        let mut r = 0;
        while r < rows {
            let n = ws.ff_rows.min(rows - r);
            be.linear(x, r, n, &f.0.w, f.0.b.as_ref(), Act::GeluTanh, &ws.ffh, 0);
            be.linear(&ws.ffh, 0, n, &f.1.w, f.1.b.as_ref(), Act::None, out, r);
            r += n;
        }
    }

    /// The hidden states `(video [Nv, D], audio [Na, A])` after the first
    /// `layers` blocks (all of them for the forward).
    pub fn forward_blocks(
        &self,
        be: &B,
        inp: &DitInputs<'_, B>,
        layers: usize,
    ) -> (B::Buf, B::Buf, Tables) {
        self.forward_blocks_masked(be, inp, layers, None)
    }

    /// [`LtxDit::forward_blocks`] with the video self-attention under the
    /// IC-LoRA reference mask (`video_self_attention_mask`), when given.
    pub fn forward_blocks_masked(
        &self,
        be: &B,
        inp: &DitInputs<'_, B>,
        layers: usize,
        mask: Option<&VideoSelfMask<B>>,
    ) -> (B::Buf, B::Buf, Tables) {
        let cfg = &self.cfg;
        if let Some(m) = mask {
            assert_eq!(m.rows, inp.pos.video_rows, "one mask entry per video row");
        }
        let (d, a) = (cfg.inner(), cfg.audio_inner());
        let (nv, na) = (inp.pos.video_rows, inp.pos.audio_rows);
        let (lt, lta) = (inp.text_rows, inp.audio_text_rows);
        assert_eq!(inp.video_timestep.len(), nv, "one video timestep per row");
        assert!(inp.audio_timestep.len() == na || inp.audio_timestep.len() == 1);
        let ws = self.workspace(be, nv, na, lt.max(lta));

        // ---- input projections + keyframe marker
        let hv = be.alloc(nv * d);
        lin(be, &self.proj_in, inp.video, nv, Act::None, &hv);
        let ha = be.alloc(na * a);
        lin(be, &self.audio_proj_in, inp.audio, na, Act::None, &ha);
        if let (Some(kf), Some(mask)) = (&self.keyframes, inp.keyframes) {
            assert_eq!(mask.len(), nv);
            let mut t = vec![0f32; 2 * d];
            t[d..].copy_from_slice(kf);
            let tb = be.upload_table(&t);
            let idx = be.upload_u32(&mask.iter().map(|&m| m as u32).collect::<Vec<_>>());
            let m = ModTable {
                table: &tb,
                idx: &idx,
                slots: 1,
            };
            be.gate_residual(
                &hv,
                &ws.ones,
                nv,
                d,
                Gate::Table(ModRef { table: m, slot: 0 }),
            );
        }

        // ---- timestep tables (global part)
        let tabs = self.tables(be, inp);
        let idx_v = be.upload_u32(&tabs.idx_v);
        let idx_a = be.upload_u32(&tabs.idx_a);
        let idx_cv = be.upload_u32(&tabs.idx_cv);
        let idx_ca = be.upload_u32(&tabs.idx_ca);
        let idx_0 = be.upload_u32(&vec![0u32; lt.max(lta).max(1)]);

        let nvb = be.alloc(nv * d);
        let nab = be.alloc(na * a);
        let nq = be.alloc(nv * d);
        let nkv = be.alloc(nv * d);
        let naq = be.alloc(na * a);
        let nakv = be.alloc(na * a);
        let av = be.alloc(nv * d);
        let aa = be.alloc(na * a);
        let cv = be.alloc(lt * d);
        let ca = be.alloc(lta * a);
        let eps = cfg.norm_eps;
        let (vm, am) = (cfg.video_mods(), cfg.audio_mods());

        for (bi, b) in self.blocks.iter().take(layers).enumerate() {
            let stg = cfg.perturbed_attn && inp.stg_blocks.contains(&bi);
            let vt = be.upload_table(&table(&tabs.temb_v, tabs.ev, &b.sst, vm, d));
            let at = be.upload_table(&table(&tabs.temb_a, tabs.ea, &b.audio_sst, am, a));
            let vca = be.upload_table(&table(&tabs.temb_cv, tabs.ecv, &b.video_ca_sst, 5, d));
            let aca = be.upload_table(&table(&tabs.temb_ca, tabs.eca, &b.audio_ca_sst, 5, a));
            let vt = ModTable {
                table: &vt,
                idx: &idx_v,
                slots: vm,
            };
            let at = ModTable {
                table: &at,
                idx: &idx_a,
                slots: am,
            };
            let vca = ModTable {
                table: &vca,
                idx: &idx_cv,
                slots: 5,
            };
            let aca = ModTable {
                table: &aca,
                idx: &idx_ca,
                slots: 5,
            };

            // 1. self-attention
            be.rms_norm(&hv, nv, d, None, md(vt, 1, 0), eps, &nvb);
            if stg {
                self.attention_perturbed(be, &b.attn1, &nvb, nv, &ws, &av);
            } else if let Some(m) = mask {
                self.attention_masked(be, &b.attn1, &nvb, nv, &inp.pos.video, m, &ws, &av);
            } else {
                self.attention(
                    be,
                    &b.attn1,
                    &nvb,
                    nv,
                    &nvb,
                    nv,
                    Some((&inp.pos.video, &inp.pos.video)),
                    &ws,
                    &av,
                );
            }
            let vq = if cfg.cross_attn_mod {
                md(vt, 7, 6)
            } else {
                Modulation::None
            };
            be.residual_rms_norm(&hv, &av, nv, d, gt(vt, 2), None, vq, eps, &nvb);
            be.rms_norm(&ha, na, a, None, md(at, 1, 0), eps, &nab);
            if stg {
                self.attention_perturbed(be, &b.audio_attn1, &nab, na, &ws, &aa);
            } else {
                self.attention(
                    be,
                    &b.audio_attn1,
                    &nab,
                    na,
                    &nab,
                    na,
                    Some((&inp.pos.audio, &inp.pos.audio)),
                    &ws,
                    &aa,
                );
            }
            let aq = if cfg.audio_cross_attn_mod {
                md(at, 7, 6)
            } else {
                Modulation::None
            };
            be.residual_rms_norm(&ha, &aa, na, a, gt(at, 2), None, aq, eps, &nab);

            // 2. text cross-attention; the context modulated by the prompt table
            let vctx = match &b.prompt_sst {
                Some(sst) => {
                    let pt = match &tabs.temb_p {
                        Some(t) => table(t, 1, sst, 2, d),
                        None => sst.clone(),
                    };
                    let pt = be.upload_table(&pt);
                    let m = ModTable {
                        table: &pt,
                        idx: &idx_0,
                        slots: 2,
                    };
                    be.copy(inp.ctx_video, 0, &cv, 0, lt * d);
                    be.gate_residual(&cv, inp.ctx_video, lt, d, gt(m, 1));
                    be.gate_residual(&cv, &ws.ones, lt, d, gt(m, 0));
                    &cv
                }
                None => inp.ctx_video,
            };
            self.attention(be, &b.attn2, &nvb, nv, vctx, lt, None, &ws, &av);
            let g2 = if cfg.cross_attn_mod {
                gt(vt, 8)
            } else {
                Gate::None
            };
            let actx = match &b.audio_prompt_sst {
                Some(sst) => {
                    let pt = match &tabs.temb_pa {
                        Some(t) => table(t, 1, sst, 2, a),
                        None => sst.clone(),
                    };
                    let pt = be.upload_table(&pt);
                    let m = ModTable {
                        table: &pt,
                        idx: &idx_0,
                        slots: 2,
                    };
                    be.copy(inp.ctx_audio, 0, &ca, 0, lta * a);
                    be.gate_residual(&ca, inp.ctx_audio, lta, a, gt(m, 1));
                    be.gate_residual(&ca, &ws.ones, lta, a, gt(m, 0));
                    &ca
                }
                None => inp.ctx_audio,
            };
            self.attention(be, &b.audio_attn2, &nab, na, actx, lta, None, &ws, &aa);
            let ga2 = if cfg.audio_cross_attn_mod {
                gt(at, 8)
            } else {
                Gate::None
            };

            if inp.isolate_modalities {
                be.gate_residual(&hv, &av, nv, d, g2);
                be.rms_norm(&hv, nv, d, None, md(vt, 4, 3), eps, &nvb);
                be.gate_residual(&ha, &aa, na, a, ga2);
                be.rms_norm(&ha, na, a, None, md(at, 4, 3), eps, &nab);
            } else {
                // 3. a2v (Q video, KV audio) and v2a (Q audio, KV video), both
                // from the states after the text attention.
                be.residual_rms_norm(&hv, &av, nv, d, g2, None, md(vca, 0, 1), eps, &nq);
                be.rms_norm(&hv, nv, d, None, md(vca, 2, 3), eps, &nkv);
                be.residual_rms_norm(&ha, &aa, na, a, ga2, None, md(aca, 2, 3), eps, &naq);
                be.rms_norm(&ha, na, a, None, md(aca, 0, 1), eps, &nakv);
                let (rv, ra) = (&inp.pos.cross_video, &inp.pos.cross_audio);
                self.attention(be, &b.a2v, &nq, nv, &nakv, na, Some((rv, ra)), &ws, &av);
                be.residual_rms_norm(&hv, &av, nv, d, gt(vca, 4), None, md(vt, 4, 3), eps, &nvb);
                self.attention(be, &b.v2a, &naq, na, &nkv, nv, Some((ra, rv)), &ws, &aa);
                be.residual_rms_norm(&ha, &aa, na, a, gt(aca, 4), None, md(at, 4, 3), eps, &nab);
            }

            // 4. feed-forward
            self.ff(be, &b.ff, &nvb, nv, &ws, &av);
            be.gate_residual(&hv, &av, nv, d, gt(vt, 5));
            self.ff(be, &b.audio_ff, &nab, na, &ws, &aa);
            be.gate_residual(&ha, &aa, na, a, gt(at, 5));
        }
        (hv, ha, tabs)
    }

    /// The velocity rows `(video [Nv, out_channels], audio [Na, audio_out_channels])`.
    pub fn forward(&self, be: &B, inp: &DitInputs<'_, B>) -> (B::Buf, B::Buf) {
        self.forward_masked(be, inp, None)
    }

    /// [`LtxDit::forward`] with the IC-LoRA reference mask on the video
    /// self-attention ([`LtxDit::forward_blocks_masked`]).
    pub fn forward_masked(
        &self,
        be: &B,
        inp: &DitInputs<'_, B>,
        mask: Option<&VideoSelfMask<B>>,
    ) -> (B::Buf, B::Buf) {
        let cfg = &self.cfg;
        let (d, a) = (cfg.inner(), cfg.audio_inner());
        let (nv, na) = (inp.pos.video_rows, inp.pos.audio_rows);
        let (hv, ha, tabs) = self.forward_blocks_masked(be, inp, cfg.layers, mask);
        let rows = nv.max(na);
        let ones = be.alloc(rows * d.max(a));
        be.fill(&ones, 0, rows * d.max(a), 1.0);
        let head = |h: &B::Buf,
                    n: usize,
                    dim: usize,
                    emb: &[f32],
                    e: usize,
                    sst: &[f32],
                    idx: &[u32],
                    proj: &Linear<B>,
                    out_ch: usize| {
            // LayerNorm (no affine), then `· (1 + scale) + shift` from
            // `sst + embedded_timestep` (slot 0 shift, 1 scale).
            let normed = be.alloc(n * dim);
            be.layer_norm(h, n, dim, None, None, 1e-6, &normed);
            let mut t = vec![0f32; e * 2 * dim];
            for i in 0..e {
                for s in 0..2 {
                    for c in 0..dim {
                        t[(i * 2 + s) * dim + c] = sst[s * dim + c] + emb[i * dim + c];
                    }
                }
            }
            let tb = be.upload_table(&t);
            let ib = be.upload_u32(idx);
            let m = ModTable {
                table: &tb,
                idx: &ib,
                slots: 2,
            };
            let modded = be.alloc(n * dim);
            be.copy(&normed, 0, &modded, 0, n * dim);
            be.gate_residual(
                &modded,
                &normed,
                n,
                dim,
                Gate::Table(ModRef { table: m, slot: 1 }),
            );
            be.gate_residual(
                &modded,
                &ones,
                n,
                dim,
                Gate::Table(ModRef { table: m, slot: 0 }),
            );
            let out = be.alloc(n * out_ch);
            lin(be, proj, &modded, n, Act::None, &out);
            out
        };
        let vo = head(
            &hv,
            nv,
            d,
            &tabs.emb_v,
            tabs.ev,
            &self.out_sst,
            &tabs.idx_v,
            &self.proj_out,
            cfg.out_channels,
        );
        let ao = head(
            &ha,
            na,
            a,
            &tabs.emb_a,
            tabs.ea,
            &self.audio_out_sst,
            &tabs.idx_a,
            &self.audio_proj_out,
            cfg.audio_out_channels,
        );
        (vo, ao)
    }

    /// The global modulation values of one forward.
    fn tables(&self, be: &B, inp: &DitInputs<'_, B>) -> Tables {
        let cfg = &self.cfg;
        let (nv, na) = (inp.pos.video_rows, inp.pos.audio_rows);
        let (ev, idx_v) = distinct(inp.video_timestep, nv);
        let (ea, idx_a) = distinct(inp.audio_timestep, na);
        let (temb_v, emb_v) = self.time_embed.eval(be, &ev);
        let (temb_a, emb_a) = self.audio_time_embed.eval(be, &ea);
        // a2v / v2a: the other modality's σ, or the rows' own timesteps.
        let (cv_vals, idx_cv) = if inp.use_cross_timestep {
            (vec![inp.audio_sigma], vec![0u32; nv])
        } else {
            (ev.clone(), idx_v.clone())
        };
        let (ca_vals, idx_ca) = if inp.use_cross_timestep {
            (vec![inp.sigma], vec![0u32; na])
        } else {
            (ea.clone(), idx_a.clone())
        };
        let gs = cfg.cross_attn_timestep_scale_multiplier / cfg.timestep_scale_multiplier;
        let five = |ss: &AdaLnSingle<B>, gate: &AdaLnSingle<B>, vals: &[f32], dim: usize| {
            let (s, _) = ss.eval(be, vals);
            let gv: Vec<f32> = vals.iter().map(|&t| t * gs).collect();
            let (g, _) = gate.eval(be, &gv);
            let mut t = vec![0f32; vals.len() * 5 * dim];
            for e in 0..vals.len() {
                t[e * 5 * dim..][..4 * dim].copy_from_slice(&s[e * 4 * dim..][..4 * dim]);
                t[(e * 5 + 4) * dim..][..dim].copy_from_slice(&g[e * dim..][..dim]);
            }
            t
        };
        let temb_cv = five(&self.ca_video, &self.ca_video_gate, &cv_vals, cfg.inner());
        let temb_ca = five(
            &self.ca_audio,
            &self.ca_audio_gate,
            &ca_vals,
            cfg.audio_inner(),
        );
        let (temb_p, temb_pa) = match &self.prompt_adaln {
            Some((p, pa)) => (
                Some(p.eval(be, &[inp.sigma]).0),
                Some(pa.eval(be, &[inp.audio_sigma]).0),
            ),
            None => (None, None),
        };
        Tables {
            ev: ev.len(),
            ea: ea.len(),
            ecv: cv_vals.len(),
            eca: ca_vals.len(),
            temb_v,
            emb_v,
            temb_a,
            emb_a,
            temb_cv,
            temb_ca,
            temb_p,
            temb_pa,
            idx_v,
            idx_a,
            idx_cv,
            idx_ca,
        }
    }
}

/// The global (layer-independent) modulation values of one forward, on the
/// host: `temb_*` are `[entries, n · dim]`, `emb_*` the embeddings the output
/// head reads.
pub struct Tables {
    pub ev: usize,
    pub ea: usize,
    pub ecv: usize,
    pub eca: usize,
    pub temb_v: Vec<f32>,
    pub emb_v: Vec<f32>,
    pub temb_a: Vec<f32>,
    pub emb_a: Vec<f32>,
    pub temb_cv: Vec<f32>,
    pub temb_ca: Vec<f32>,
    pub temb_p: Option<Vec<f32>>,
    pub temb_pa: Option<Vec<f32>>,
    pub idx_v: Vec<u32>,
    pub idx_a: Vec<u32>,
    pub idx_cv: Vec<u32>,
    pub idx_ca: Vec<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_config_parses() {
        let text = r#"{"activation_fn":"gelu-approximate","attention_bias":true,"attention_head_dim":128,
        "attention_out_bias":true,"audio_attention_head_dim":64,"audio_cross_attention_dim":2048,
        "audio_cross_attn_mod":true,"audio_ff_bias":true,"audio_gated_attn":true,"audio_hop_length":160,
        "audio_in_channels":128,"audio_num_attention_heads":32,"audio_out_channels":128,"audio_patch_size":1,
        "audio_patch_size_t":1,"audio_pos_embed_max_pos":20,"audio_sampling_rate":16000,"audio_scale_factor":4,
        "base_height":2048,"base_width":2048,"caption_channels":3840,"causal_offset":1,"cross_attention_dim":4096,
        "cross_attn_mod":true,"cross_attn_timestep_scale_multiplier":1000,"ff_bias":false,"gated_attn":true,
        "in_channels":128,"norm_elementwise_affine":false,"norm_eps":1e-06,"num_attention_heads":32,"num_layers":48,
        "out_channels":128,"patch_size":1,"patch_size_t":1,"perturbed_attn":true,"pos_embed_max_pos":20,
        "qk_norm":"rms_norm_across_heads","rope_double_precision":true,"rope_theta":10000.0,"rope_type":"split",
        "timestep_scale_multiplier":1000,"use_keyframes_abs_pos_embedding":true,"use_prompt_adaln_single":true,
        "use_prompt_embeddings":false,"vae_scale_factors":[8,32,32]}"#;
        assert_eq!(
            LtxDitConfig::from_json(text).unwrap(),
            LtxDitConfig::ltx25()
        );
    }

    #[test]
    fn ltx25_parameter_count() {
        // ~19B in the DiT proper (the 22B release counts the connectors,
        // VAEs and vocoder too).
        let n = ltx_core::weights::manifest_params(&manifest(&LtxDitConfig::ltx25()));
        eprintln!("LTX-2.5 DiT parameters: {n}");
        assert!((18_000_000_000..21_000_000_000).contains(&n), "{n}");
    }
}
