//! Gemma 4's vision tower and `embed_vision` (transformers 5.25.0
//! `Gemma4VisionModel` + `Gemma4MultimodalEmbedder`), the image side of
//! LTX-2.5's I2V prompt enhancement (`prompt_enhancer/`, E2B: 16 layers,
//! hidden 768, 12 heads of 64, patch 16, pooling 3).
//!
//! - **Patch embedding.** `input_proj(2·(pixels − ½))` plus
//!   `table[0][x] + table[1][y]` (the position table `[2, 10240, hidden]`,
//!   gathered on the host).
//! - **Layers.** Gemma-style sandwich norms (weighted RMSNorm before and
//!   after attention and MLP), every linear a *clippable* linear: input
//!   clamped to `[input_min, input_max]`, output to `[output_min,
//!   output_max]` (scalar buffers). Attention is bidirectional with scale 1
//!   (folded into `q_norm` as `·√head_dim`), q / k RMSNorm (weighted), v
//!   RMSNorm (no weight). RoPE is axial: each head's first half rotates
//!   rotate-half by the patch's x, the second half by its y, θ = 100 over
//!   `head_dim / 4` frequencies. MLP `down(gelu_tanh(gate(x)) · up(x))`.
//! - **Pooling.** Mean over each `k × k` block of patches (k = 3), blocks
//!   row-major, then `·√hidden` (f32); `standardize` is off in E2B and not
//!   ported.
//! - **Embedder.** RMSNorm without weight, then `embedding_projection`
//!   to the text width: the soft tokens that replace `<|image|>` rows.
//!
//! Only real patches run: the processor's padding rows are masked as keys
//! and dropped by the pooler, so they change nothing.

use ltx_core::{
    Error, Result,
    backend::{Act, Backend, Gate, HeadNorm, Modulation, Rope},
    quant::WeightQuant,
    weights::{Manifest, WeightSource},
};
use ltx_model::linear::{self, Linear, Shapes};

use crate::image::Patches;

const VT: &str = "model.vision_tower";
const EMBED: &str = "model.embed_vision.embedding_projection";

#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub patch: usize,
    pub pooling: usize,
    pub position_size: usize,
    pub theta: f64,
    pub eps: f32,
    pub clipped: bool,
    /// The text model's width (`embed_vision`'s output).
    pub text_hidden: usize,
}

impl VisionConfig {
    /// `prompt_enhancer/config.json` of `Lightricks/LTX-2.5-Diffusers` @
    /// 426936f.
    pub fn ltx25_enhancer() -> Self {
        Self {
            hidden: 768,
            intermediate: 3072,
            heads: 12,
            head_dim: 64,
            layers: 16,
            patch: 16,
            pooling: 3,
            position_size: 10240,
            theta: 100.0,
            eps: 1e-6,
            clipped: true,
            text_hidden: 1536,
        }
    }

    /// The parity fixture's (`scripts/reference/fixtures_enhancer_vision.py`).
    pub fn tiny() -> Self {
        Self {
            hidden: 32,
            intermediate: 64,
            heads: 2,
            head_dim: 16,
            layers: 2,
            patch: 4,
            pooling: 3,
            position_size: 64,
            theta: 100.0,
            eps: 1e-6,
            clipped: true,
            text_hidden: 64,
        }
    }

    /// From the checkpoint's `config.json` (its `vision_config`, and the
    /// text width from `text_config`).
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let bad = |m: String| Error::Config(format!("Gemma 4 vision tower: {m}"));
        let vc = v
            .get("vision_config")
            .filter(|x| !x.is_null())
            .ok_or_else(|| bad("no `vision_config`".into()))?;
        let tc = v
            .get("text_config")
            .ok_or_else(|| bad("no `text_config`".into()))?;
        let u = |o: &serde_json::Value, k: &str| {
            o.get(k)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or_else(|| bad(format!("`{k}` missing")))
        };
        let b = |k: &str| vc.get(k).and_then(|x| x.as_bool()).unwrap_or(false);
        if b("standardize") {
            return Err(bad("`standardize` is not ported".into()));
        }
        let heads = u(vc, "num_attention_heads")?;
        if u(vc, "num_key_value_heads").unwrap_or(heads) != heads {
            return Err(bad("grouped KV heads are not ported".into()));
        }
        if let Some(a) = vc.get("hidden_activation").and_then(|x| x.as_str())
            && a != "gelu_pytorch_tanh"
        {
            return Err(bad(format!("activation `{a}`")));
        }
        let theta = vc
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .unwrap_or(100.0);
        let hidden = u(vc, "hidden_size")?;
        Ok(Self {
            hidden,
            intermediate: u(vc, "intermediate_size")?,
            heads,
            head_dim: u(vc, "head_dim").unwrap_or(hidden / heads),
            layers: u(vc, "num_hidden_layers")?,
            patch: u(vc, "patch_size")?,
            pooling: u(vc, "pooling_kernel_size")?,
            position_size: u(vc, "position_embedding_size")?,
            theta,
            eps: vc
                .get("rms_norm_eps")
                .and_then(|x| x.as_f64())
                .unwrap_or(1e-6) as f32,
            clipped: b("use_clipped_linears"),
            text_hidden: u(tc, "hidden_size")?,
        })
    }

    fn linears(&self) -> [(&'static str, usize, usize); 7] {
        let (h, q, i) = (self.hidden, self.heads * self.head_dim, self.intermediate);
        [
            ("self_attn.q_proj", q, h),
            ("self_attn.k_proj", q, h),
            ("self_attn.v_proj", q, h),
            ("self_attn.o_proj", h, q),
            ("mlp.gate_proj", i, h),
            ("mlp.up_proj", i, h),
            ("mlp.down_proj", h, i),
        ]
    }
}

/// Every key and shape of the tower and the embedder.
pub fn manifest(cfg: &VisionConfig) -> Manifest {
    let h = cfg.hidden;
    let mut m: Manifest = vec![
        (
            format!("{VT}.patch_embedder.input_proj.weight"),
            vec![h, 3 * cfg.patch * cfg.patch],
        ),
        (
            format!("{VT}.patch_embedder.position_embedding_table"),
            vec![2, cfg.position_size, h],
        ),
        (format!("{EMBED}.weight"), vec![cfg.text_hidden, h]),
    ];
    for l in 0..cfg.layers {
        let p = format!("{VT}.encoder.layers.{l}");
        for n in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            m.push((format!("{p}.{n}.weight"), vec![h]));
        }
        m.push((format!("{p}.self_attn.q_norm.weight"), vec![cfg.head_dim]));
        m.push((format!("{p}.self_attn.k_norm.weight"), vec![cfg.head_dim]));
        for (n, o, i) in cfg.linears() {
            m.push((format!("{p}.{n}.linear.weight"), vec![o, i]));
            if cfg.clipped {
                for b in ["input_min", "input_max", "output_min", "output_max"] {
                    m.push((format!("{p}.{n}.{b}"), vec![]));
                }
            }
        }
    }
    m
}

/// A clippable linear.
struct Clipped<B: Backend> {
    lin: Linear<B>,
    input: Option<(f32, f32)>,
    output: Option<(f32, f32)>,
}

impl<B: Backend> Clipped<B> {
    fn load(
        be: &B,
        src: &dyn WeightSource,
        shapes: &Shapes,
        key: &str,
        clipped: bool,
    ) -> Result<Self> {
        let lin = linear::load(
            be,
            src,
            shapes,
            &[&format!("{key}.linear")],
            false,
            WeightQuant::Native,
            &[],
        )?;
        let bound = |lo: &str, hi: &str| -> Result<Option<(f32, f32)>> {
            if !clipped {
                return Ok(None);
            }
            let (l, h) = (
                src.get(&format!("{key}.{lo}"), &[])?[0],
                src.get(&format!("{key}.{hi}"), &[])?[0],
            );
            if l.is_nan() || h.is_nan() || l > h {
                return Err(Error::Weights(format!("`{key}`: clip range [{l}, {h}]")));
            }
            Ok((l.is_finite() || h.is_finite()).then_some((l, h)))
        };
        Ok(Self {
            lin,
            input: bound("input_min", "input_max")?,
            output: bound("output_min", "output_max")?,
        })
    }

    /// `y = clamp(W · clamp(x))`; `x` is clamped in place.
    fn apply(&self, be: &B, x: &B::Buf, rows: usize, y: &B::Buf) {
        if let Some((lo, hi)) = self.input {
            be.clamp(x, rows * self.lin.cols, lo, hi);
        }
        self.lin.apply(be, x, 0, rows, y, 0, None);
        if let Some((lo, hi)) = self.output {
            be.clamp(y, rows * self.lin.rows, lo, hi);
        }
    }
}

struct Layer<B: Backend> {
    in_ln: B::Buf,
    post_attn_ln: B::Buf,
    pre_ff_ln: B::Buf,
    post_ff_ln: B::Buf,
    /// `q_norm · √head_dim` (attention scale 1).
    q_norm: B::Buf,
    k_norm: B::Buf,
    q: Clipped<B>,
    k: Clipped<B>,
    v: Clipped<B>,
    o: Clipped<B>,
    gate: Clipped<B>,
    up: Clipped<B>,
    down: Clipped<B>,
}

/// The tower's outputs for one image.
#[derive(Debug, Clone)]
pub struct VisionOutput {
    /// Pooled features `[tokens, hidden]` (`Gemma4VisionModel`'s
    /// `last_hidden_state`).
    pub pooled: Vec<f32>,
    /// Soft tokens `[tokens, text_hidden]` (`get_image_features`'s
    /// `pooler_output`).
    pub embedded: Vec<f32>,
    pub tokens: usize,
}

pub struct VisionTower<B: Backend> {
    pub cfg: VisionConfig,
    input_proj: Linear<B>,
    /// `[2, position_size, hidden]` on the host.
    positions: Vec<f32>,
    layers: Vec<Layer<B>>,
    embed: Linear<B>,
}

impl<B: Backend> VisionTower<B> {
    pub fn load(be: &B, src: &dyn WeightSource, cfg: VisionConfig) -> Result<Self> {
        let m = manifest(&cfg);
        let miss = ltx_core::weights::missing(src, &m);
        if !miss.is_empty() {
            return Err(Error::Weights(format!(
                "Gemma 4 vision tower: missing {} keys, first `{}`",
                miss.len(),
                miss[0]
            )));
        }
        let shapes: Shapes = m.into_iter().collect();
        let h = cfg.hidden;
        let lin = |k: &str| linear::load(be, src, &shapes, &[k], false, WeightQuant::Native, &[]);
        let sq = (cfg.head_dim as f32).sqrt();
        let layers = (0..cfg.layers)
            .map(|l| {
                let p = format!("{VT}.encoder.layers.{l}");
                let v = |n: &str, d: usize| linear::vector(be, src, &format!("{p}.{n}.weight"), d);
                let c = |n: &str| Clipped::load(be, src, &shapes, &format!("{p}.{n}"), cfg.clipped);
                let qn: Vec<f32> = src
                    .get(&format!("{p}.self_attn.q_norm.weight"), &[cfg.head_dim])?
                    .iter()
                    .map(|w| w * sq)
                    .collect();
                Ok(Layer {
                    in_ln: v("input_layernorm", h)?,
                    post_attn_ln: v("post_attention_layernorm", h)?,
                    pre_ff_ln: v("pre_feedforward_layernorm", h)?,
                    post_ff_ln: v("post_feedforward_layernorm", h)?,
                    q_norm: be.upload(&qn),
                    k_norm: v("self_attn.k_norm", cfg.head_dim)?,
                    q: c("self_attn.q_proj")?,
                    k: c("self_attn.k_proj")?,
                    v: c("self_attn.v_proj")?,
                    o: c("self_attn.o_proj")?,
                    gate: c("mlp.gate_proj")?,
                    up: c("mlp.up_proj")?,
                    down: c("mlp.down_proj")?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            input_proj: lin(&format!("{VT}.patch_embedder.input_proj"))?,
            positions: src.get(
                &format!("{VT}.patch_embedder.position_embedding_table"),
                &[2, cfg.position_size, h],
            )?,
            layers,
            embed: lin(EMBED)?,
            cfg,
        })
    }

    /// Axial RoPE tables over the `[n, heads, 2, head_dim / 2]` view: half
    /// `0` of every head turns by x, half `1` by y; `[n·heads·2, head_dim/4]`.
    fn rope(&self, pos: &[(usize, usize)]) -> (Vec<f32>, Vec<f32>) {
        let cfg = &self.cfg;
        let nf = cfg.head_dim / 4;
        let spatial = cfg.head_dim / 2;
        let inv: Vec<f32> = (0..nf)
            .map(|i| 1.0 / (cfg.theta as f32).powf((2 * i) as f32 / spatial as f32))
            .collect();
        let mut cos = Vec::with_capacity(pos.len() * cfg.heads * 2 * nf);
        let mut sin = Vec::with_capacity(cos.capacity());
        for &(x, y) in pos {
            for _ in 0..cfg.heads {
                for p in [x, y] {
                    for &f in &inv {
                        let a = p as f32 * f;
                        cos.push(a.cos());
                        sin.push(a.sin());
                    }
                }
            }
        }
        (cos, sin)
    }

    /// The tower and the embedder on one image's patches.
    pub fn forward(&self, be: &B, p: &Patches) -> Result<VisionOutput> {
        let cfg = &self.cfg;
        let (n, hd, heads) = (p.len(), cfg.head_dim, cfg.heads);
        let h = cfg.hidden;
        let k = cfg.pooling;
        let (gw, gh) = p.grid;
        if n == 0 || p.pixels.len() != n * 3 * cfg.patch * cfg.patch || p.patch != cfg.patch {
            return Err(Error::Msg(
                "vision tower: patches do not match the config".into(),
            ));
        }
        if gw % k != 0 || gh % k != 0 || n != gw * gh {
            return Err(Error::Msg(format!(
                "vision tower: a {gw}x{gh} patch grid does not pool by {k}"
            )));
        }
        if !hd.is_multiple_of(4) {
            return Err(Error::Msg(
                "vision tower: head_dim must be a multiple of 4".into(),
            ));
        }
        let eps = cfg.eps;
        // Patch embedding.
        let x: Vec<f32> = p.pixels.iter().map(|v| 2.0 * (v - 0.5)).collect();
        let xb = be.upload(&x);
        let hcur = be.alloc(n * h);
        self.input_proj.apply(be, &xb, 0, n, &hcur, 0, None);
        let mut pe = vec![0f32; n * h];
        for (r, &(px, py)) in p.positions.iter().enumerate() {
            if px >= cfg.position_size || py >= cfg.position_size {
                return Err(Error::Msg(format!(
                    "vision tower: patch ({px}, {py}) beyond the position table"
                )));
            }
            let xe = &self.positions[px * h..][..h];
            let ye = &self.positions[(cfg.position_size + py) * h..][..h];
            for c in 0..h {
                pe[r * h + c] = xe[c] + ye[c];
            }
        }
        let peb = be.upload(&pe);
        be.axpby(&hcur, 0, 1.0, &peb, 0, 1.0, n * h);

        let (cos, sin) = self.rope(&p.positions);
        let (cos, sin) = (be.upload_table(&cos), be.upload_table(&sin));
        let qw = heads * hd;
        let normed = be.alloc(n * h);
        let xin = be.alloc(n * h.max(cfg.intermediate));
        let raw = be.alloc(n * qw);
        let t1 = be.alloc(n * qw);
        let t2 = be.alloc(n * qw);
        let (qh, kh, vh) = (be.alloc(n * qw), be.alloc(n * qw), be.alloc(n * qw));
        let o = be.alloc(n * qw);
        let (a, a2) = (be.alloc(n * h), be.alloc(n * h));
        let i = cfg.intermediate;
        let (g, u, m) = (be.alloc(n * i), be.alloc(n * i), be.alloc(n * i));
        let zeros = be.alloc(n * i);
        be.fill(&zeros, 0, n * i, 0.0);

        // q / k: projection → per-head RMSNorm → axial RoPE → [heads, n, hd].
        let qk = |c: &Clipped<B>, w: &B::Buf, out: &B::Buf| {
            be.copy(&normed, 0, &xin, 0, n * h);
            c.apply(be, &xin, n, &raw);
            be.head_split(
                &raw,
                n * heads,
                hd,
                0,
                1,
                hd,
                Some(HeadNorm { w: Some(w), eps }),
                None,
                &t1,
            );
            be.head_split(
                &t1,
                n * heads * 2,
                hd / 2,
                0,
                1,
                hd / 2,
                None,
                Some(Rope {
                    cos: &cos,
                    sin: &sin,
                    rot: hd / 2,
                }),
                &t2,
            );
            be.head_split(&t2, n, qw, 0, heads, hd, None, None, out);
        };
        for lay in &self.layers {
            be.rms_norm(
                &hcur,
                n,
                h,
                Some(&lay.in_ln),
                Modulation::None,
                eps,
                &normed,
            );
            qk(&lay.q, &lay.q_norm, &qh);
            qk(&lay.k, &lay.k_norm, &kh);
            be.copy(&normed, 0, &xin, 0, n * h);
            lay.v.apply(be, &xin, n, &raw);
            be.head_split(
                &raw,
                n,
                qw,
                0,
                heads,
                hd,
                Some(HeadNorm { w: None, eps }),
                None,
                &vh,
            );
            be.attention(&qh, &kh, &vh, heads, heads, n, n, hd, false, &o);
            lay.o.apply(be, &o, n, &a);
            be.rms_norm(
                &a,
                n,
                h,
                Some(&lay.post_attn_ln),
                Modulation::None,
                eps,
                &a2,
            );
            be.residual_rms_norm(
                &hcur,
                &a2,
                n,
                h,
                Gate::None,
                Some(&lay.pre_ff_ln),
                Modulation::None,
                eps,
                &normed,
            );
            be.copy(&normed, 0, &xin, 0, n * h);
            lay.gate.apply(be, &xin, n, &g);
            be.add_act(&g, &zeros, n * i, Act::GeluTanh);
            be.copy(&normed, 0, &xin, 0, n * h);
            lay.up.apply(be, &xin, n, &u);
            be.channel_affine(&g, n * i, 1, &u, None, &m);
            lay.down.apply(be, &m, n, &a);
            be.rms_norm(&a, n, h, Some(&lay.post_ff_ln), Modulation::None, eps, &a2);
            be.gate_residual(&hcur, &a2, n, h, Gate::None);
        }

        // k×k mean pooling (blocks row-major) and ·√hidden.
        let hs = be.download(&hcur);
        let (bw, bh) = (gw / k, gh / k);
        let tokens = bw * bh;
        let mut pooled = vec![0f32; tokens * h];
        let inv = 1.0 / (k * k) as f32;
        for (r, &(px, py)) in p.positions.iter().enumerate() {
            let t = px / k + bw * (py / k);
            for c in 0..h {
                pooled[t * h + c] += hs[r * h + c] * inv;
            }
        }
        let root = (h as f64).sqrt() as f32;
        for v in &mut pooled {
            *v *= root;
        }

        // embed_vision: RMSNorm (no weight) → projection.
        let pb = be.upload(&pooled);
        let pn = be.alloc(tokens * h);
        be.rms_norm(&pb, tokens, h, None, Modulation::None, eps, &pn);
        let eb = be.alloc(tokens * cfg.text_hidden);
        self.embed.apply(be, &pn, 0, tokens, &eb, 0, None);
        Ok(VisionOutput {
            pooled,
            embedded: be.download(&eb),
            tokens,
        })
    }
}
