//! `LTX2VideoDiffusionDecoderModel` (diffusers 0.43.0
//! `models/autoencoders/ltx2_diffusion_decoder.py`): LTX-2.5's diffusion
//! video decoder, an alternative to the convolutional VAE decoder on the
//! same (denormalised) latent space.
//!
//! Stages 1–4 deterministically upsample the latent into a context volume:
//! two ghost frames (copies of the last latent frame, `(k_t // 2)·2`) are
//! appended, `conv_in` (a linear on channels-last tokens) widens to
//! `stage_channels[0]`, and each stage is `depth` pre-norm neighbourhood
//! attention blocks (`h += attn(rms1(h)); h += swiglu(rms2(h))`) then a
//! pixel-shuffle upsampler (linear to `Π stride · C / reduction` channels
//! in `(c, st, sh, sw)` order, the duplicated leading frame dropped when
//! `st = 2`). After stage 4 the ghost frames' `2 · 8` output frames are
//! cropped. Stage 5 denoises the patchified pixels `x_t` conditioned on the
//! context (`h += context_proj(ctx)` in every block, AdaLN scale / shift
//! from the shared projection of the timestep embedding plus the block's
//! `scale_shift_table`, residuals ungated), then `norm_out`, `conv_out`,
//! unpatchify. LTX-2.5 ships `x0` output and one step: the output *is* the
//! stage-5 prediction on pure noise at `t = 1`; more steps add reverse
//! Euler updates on `linspace(1, 1/n, n)`.
//!
//! Attention: `to_q/k/v` with bias, per-head RMSNorm, the query scaled by
//! `1/√d` (the op's own scale), a 3-D **interleaved-pair** RoPE (head dim
//! split `(d_t, d_hw, d_hw)` over the grid indices), and
//! [`Backend::neighborhood_attention`] over the stage's kernel (NATTEN's
//! `na3d`, which the flex mask of the reference reproduces). The
//! interleaved pairs `(2j, 2j + 1)` are moved to rotate-half positions `(j,
//! j + d/2)` by permuting `to_q` / `to_k`'s output rows and the
//! `norm_q` / `norm_k` weights at load (Q·Kᵀ is invariant under a common
//! permutation, V is untouched), so [`Backend::head_split`] applies the
//! RoPE. Likewise `_patchify`'s `(c, w_off, h_off)` channel order is folded
//! into `conv_in_x_t`'s columns and `conv_out`'s rows so
//! [`Backend::patchify`]'s `(c, h_off, w_off)` serves.
//!
//! Not ported: the tiled decode (`enable_tiling`, off by default).

use ltx_core::{
    Error, Result,
    backend::{Act, Backend, Gate, HeadNorm, ModTable, Modulation, Rope},
    weights::{Manifest, WeightSource},
};

use crate::{dit::timestep_sinusoid, linear::Linear, vae::Vol};

pub const EPS: f32 = 1e-6;
const P: &str = "decoder.";
/// Tokens per SwiGLU tile (`_SWIGLU_TILE_SIZE`): bounds the hidden-width
/// scratch; pointwise, so it changes nothing but memory.
pub const MLP_TILE: usize = 16384;

type K3 = (usize, usize, usize);

#[derive(Debug, Clone, PartialEq)]
pub struct DiffusionDecoderConfig {
    pub latent_channels: usize,
    pub out_channels: usize,
    pub patch: usize,
    pub head_dim: usize,
    /// Five widths: stages 1–4 and the diffusion stage.
    pub stage_channels: Vec<usize>,
    pub stage_depths: Vec<usize>,
    pub stage_kernels: Vec<K3>,
    pub strides: Vec<K3>,
    pub reductions: Vec<usize>,
    pub stage5_kernel: K3,
    pub t_emb_dim: usize,
    pub timestep_scale: f32,
    /// `model_output_type == "x0"` (else `"v"`).
    pub x0: bool,
    pub steps: usize,
    pub temporal_compression: usize,
    pub scaling_factor: f32,
}

impl DiffusionDecoderConfig {
    /// `Lightricks/LTX-2.5-Diffusers` `diffusion_decoder/config.json`.
    pub fn ltx25() -> Self {
        Self {
            latent_channels: 128,
            out_channels: 3,
            patch: 4,
            head_dim: 64,
            stage_channels: vec![2048, 1024, 512, 512, 256],
            stage_depths: vec![4, 6, 4, 2, 8],
            stage_kernels: vec![(3, 7, 7), (3, 7, 7), (3, 5, 5), (3, 5, 5)],
            strides: vec![(1, 2, 2), (2, 1, 1), (2, 2, 2), (2, 2, 2)],
            reductions: vec![2, 2, 1, 2],
            stage5_kernel: (11, 11, 11),
            t_emb_dim: 384,
            timestep_scale: 1000.0,
            x0: true,
            steps: 1,
            temporal_compression: 8,
            scaling_factor: 1.0,
        }
    }

    /// The parity fixture's (`scripts/reference/fixtures_diffusion_decoder.py`).
    pub fn tiny() -> Self {
        Self {
            latent_channels: 16,
            out_channels: 3,
            patch: 2,
            head_dim: 16,
            stage_channels: vec![64, 32, 32, 32, 16],
            stage_depths: vec![1, 2, 1, 1, 2],
            stage_kernels: vec![(3, 3, 3), (3, 5, 5), (3, 5, 5), (3, 5, 5)],
            strides: vec![(1, 2, 2), (2, 1, 1), (2, 2, 2), (2, 2, 2)],
            reductions: vec![2, 1, 1, 2],
            stage5_kernel: (5, 7, 7),
            t_emb_dim: 32,
            timestep_scale: 1000.0,
            x0: true,
            steps: 1,
            temporal_compression: 8,
            scaling_factor: 1.0,
        }
    }

    /// From the diffusers `config.json` (defaults are the class's).
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let d = Self::ltx25();
        let u = |k: &str, d: usize| v.get(k).and_then(|x| x.as_u64()).map_or(d, |x| x as usize);
        let f = |k: &str, d: f32| v.get(k).and_then(|x| x.as_f64()).map_or(d, |x| x as f32);
        let list = |k: &str, d: &Vec<usize>| -> Vec<usize> {
            v.get(k)
                .and_then(|x| x.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64())
                        .map(|x| x as usize)
                        .collect()
                })
                .unwrap_or_else(|| d.clone())
        };
        let k3 = |x: &serde_json::Value| -> Option<K3> {
            let a = x.as_array()?;
            (a.len() == 3).then(|| {
                let g = |i: usize| a[i].as_u64().unwrap_or(0) as usize;
                (g(0), g(1), g(2))
            })
        };
        let k3s = |k: &str, d: &Vec<K3>| -> Result<Vec<K3>> {
            match v.get(k).and_then(|x| x.as_array()) {
                None => Ok(d.clone()),
                Some(a) => a
                    .iter()
                    .map(|x| {
                        k3(x).ok_or_else(|| Error::Config(format!("diffusion decoder: bad `{k}`")))
                    })
                    .collect(),
            }
        };
        let out_type = v
            .get("decoder_model_output_type")
            .and_then(|x| x.as_str())
            .unwrap_or("x0");
        let cfg = Self {
            latent_channels: u("latent_channels", d.latent_channels),
            out_channels: u("out_channels", d.out_channels),
            patch: u("patch_size", d.patch),
            head_dim: u("decoder_head_dim", d.head_dim),
            stage_channels: list("decoder_stage_channels", &d.stage_channels),
            stage_depths: list("decoder_stage_depths", &d.stage_depths),
            stage_kernels: k3s("decoder_stage_kernels", &d.stage_kernels)?,
            strides: k3s("decoder_upsample_strides", &d.strides)?,
            reductions: list("decoder_upsample_channel_reductions", &d.reductions),
            stage5_kernel: match v.get("decoder_stage5_kernel") {
                Some(x) => k3(x)
                    .ok_or_else(|| Error::Config("diffusion decoder: bad stage5 kernel".into()))?,
                None => d.stage5_kernel,
            },
            t_emb_dim: u("decoder_t_emb_dim", d.t_emb_dim),
            timestep_scale: f("decoder_timestep_scale_multiplier", d.timestep_scale),
            x0: match out_type {
                "x0" => true,
                "v" => false,
                o => {
                    return Err(Error::Config(format!(
                        "diffusion decoder: model_output_type {o:?}"
                    )));
                }
            },
            steps: u("decoder_num_inference_steps", d.steps),
            temporal_compression: u("temporal_compression_ratio", d.temporal_compression),
            scaling_factor: f("scaling_factor", d.scaling_factor),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error::Config(format!("diffusion decoder: {m}")));
        let n = self.strides.len();
        if self.stage_channels.len() != n + 1
            || self.stage_depths.len() != n + 1
            || self.stage_kernels.len() != n
            || self.reductions.len() != n
            || n == 0
        {
            return bad("stage lists of inconsistent length".into());
        }
        for i in 0..n {
            if self.stage_channels[i + 1] != self.stage_channels[i] / self.reductions[i] {
                return bad(format!(
                    "stage_channels[{}] != stage_channels[{i}] / reduction",
                    i + 1
                ));
            }
            if self.strides[i].0 > 2 {
                return bad("temporal stride > 2".into());
            }
        }
        if !self.head_dim.is_multiple_of(8)
            || self
                .stage_channels
                .iter()
                .any(|c| !c.is_multiple_of(self.head_dim))
        {
            return bad("channels must be multiples of head_dim, head_dim of 8".into());
        }
        if self.steps == 0 {
            return bad("zero steps".into());
        }
        Ok(())
    }

    /// `(k_t // 2) · 2` ghost frames appended to the latent.
    pub fn pad_frames(&self) -> usize {
        (self.stage_kernels[0].0 / 2) * 2
    }

    /// The `(t, h, w)` token grid entering each of the stages 1–4 and the
    /// diffusion stage, for an `(f, h, w)` latent (five grids).
    pub fn grids(&self, f: usize, h: usize, w: usize) -> Vec<K3> {
        let mut g = (f + self.pad_frames(), h, w);
        let mut out = vec![g];
        for &(st, sh, sw) in &self.strides {
            g = (g.0 * st - usize::from(st == 2), g.1 * sh, g.2 * sw);
            out.push(g);
        }
        let last = out.last_mut().unwrap();
        last.0 -= self.pad_frames() * self.temporal_compression;
        out
    }

    /// Output pixels `(frames, height, width)` for an `(f, h, w)` latent.
    pub fn pixel_dims(&self, f: usize, h: usize, w: usize) -> K3 {
        let g = *self.grids(f, h, w).last().unwrap();
        (g.0, g.1 * self.patch, g.2 * self.patch)
    }

    fn mlp_hidden(dim: usize) -> usize {
        (dim * 4).div_ceil(16) * 16
    }

    /// Every key and shape the model reads (the checkpoint's names).
    pub fn manifest(&self) -> Manifest {
        let mut m = Manifest::new();
        let lin = |m: &mut Manifest, k: &str, o: usize, i: usize, bias: bool| {
            m.push((format!("{P}{k}.weight"), vec![o, i]));
            if bias {
                m.push((format!("{P}{k}.bias"), vec![o]));
            }
        };
        let block = |m: &mut Manifest, k: &str, c: usize| {
            m.push((format!("{P}{k}.norm1.weight"), vec![c]));
            m.push((format!("{P}{k}.norm2.weight"), vec![c]));
            for x in ["to_q", "to_k", "to_v", "to_out.0"] {
                lin(m, &format!("{k}.attn.{x}"), c, c, true);
            }
            m.push((format!("{P}{k}.attn.norm_q.weight"), vec![self.head_dim]));
            m.push((format!("{P}{k}.attn.norm_k.weight"), vec![self.head_dim]));
            let hd = Self::mlp_hidden(c);
            lin(m, &format!("{k}.mlp.w_up"), hd, c, false);
            lin(m, &format!("{k}.mlp.w_gate"), hd, c, false);
            lin(m, &format!("{k}.mlp.w_down"), c, hd, false);
        };
        let ch = &self.stage_channels;
        lin(&mut m, "conv_in", ch[0], self.latent_channels, true);
        for (s, &(st, sh, sw)) in self.strides.iter().enumerate() {
            for b in 0..self.stage_depths[s] {
                block(&mut m, &format!("det_stages.{s}.{b}"), ch[s]);
            }
            lin(
                &mut m,
                &format!("upsamples.{s}.proj"),
                st * sh * sw * ch[s] / self.reductions[s],
                ch[s],
                true,
            );
        }
        let te = self.t_emb_dim;
        lin(
            &mut m,
            "t_embedder.timestep_embedder.linear_1",
            te,
            256,
            true,
        );
        lin(
            &mut m,
            "t_embedder.timestep_embedder.linear_2",
            te,
            te,
            true,
        );
        let c5 = *ch.last().unwrap();
        let px = self.out_channels * self.patch * self.patch;
        lin(&mut m, "conv_in_x_t", c5, px, true);
        lin(&mut m, "shared_adaln.proj", 7 * c5, te, true);
        for b in 0..self.stage_depths[self.strides.len()] {
            let k = format!("diff_blocks.{b}");
            block(&mut m, &k, c5);
            lin(&mut m, &format!("{k}.context_proj"), c5, c5, true);
            m.push((format!("{P}{k}.scale_shift_table"), vec![7, c5]));
        }
        m.push((format!("{P}norm_out.weight"), vec![c5]));
        lin(&mut m, "conv_out", px, c5, true);
        m.push(("latents_mean".into(), vec![self.latent_channels]));
        m.push(("latents_std".into(), vec![self.latent_channels]));
        m
    }
}

/// The 3-D RoPE split of a head: `(d_t, d_hw, d_hw)`
/// (`LTX2VideoVaeRotaryPosEmbed3D`).
pub fn rope_split(head_dim: usize) -> K3 {
    let mut dt = (head_dim / 4) / 2 * 2;
    let mut dhw = (head_dim - dt) / 2;
    if dhw % 2 != 0 {
        dt -= 2;
        dhw = (head_dim - dt) / 2;
    }
    (dt, dhw, dhw)
}

/// Rotate-half cos / sin tables `[rows, d/2]` for a grid: pair `j` (after
/// the load-time permutation) is the reference's interleaved pair `j`,
/// rotated by its axis position times `1 / 10000^(2i / dim)` (f64, cast to
/// f32 as the reference does).
pub fn rope_tables(head_dim: usize, grid: K3) -> (Vec<f32>, Vec<f32>) {
    let (dt, dh, dw) = rope_split(head_dim);
    let inv = |dim: usize| -> Vec<f32> {
        (0..dim / 2)
            .map(|i| (1.0 / 10000f64.powf((2 * i) as f64 / dim as f64)) as f32)
            .collect()
    };
    let (it, ih, iw) = (inv(dt), inv(dh), inv(dw));
    let half = head_dim / 2;
    // (axis, frequency) of each pair.
    let pairs: Vec<(usize, f32)> = it
        .iter()
        .map(|&f| (0, f))
        .chain(ih.iter().map(|&f| (1, f)))
        .chain(iw.iter().map(|&f| (2, f)))
        .collect();
    debug_assert_eq!(pairs.len(), half);
    let (gt, gh, gw) = grid;
    let rows = gt * gh * gw;
    let (mut cos, mut sin) = (vec![0f32; rows * half], vec![0f32; rows * half]);
    for r in 0..rows {
        let pos = [
            (r / (gh * gw)) as f32,
            ((r / gw) % gh) as f32,
            (r % gw) as f32,
        ];
        for (j, &(axis, f)) in pairs.iter().enumerate() {
            let a = pos[axis] * f;
            cos[r * half + j] = a.cos();
            sin[r * half + j] = a.sin();
        }
    }
    (cos, sin)
}

/// The column of `_patchify`'s channel order `(c, w_off, h_off)` holding
/// [`Backend::patchify`]'s column `j` (`(c, h_off, w_off)`).
fn patch_ref_col(j: usize, p: usize) -> usize {
    let (c, ph, pw) = (j / (p * p), (j / p) % p, j % p);
    (c * p + pw) * p + ph
}

/// The reference channel of a head's rotate-half channel `j`.
fn rope_ref_chan(j: usize, d: usize) -> usize {
    if j < d / 2 {
        2 * j
    } else {
        2 * (j - d / 2) + 1
    }
}

struct Attn<B: Backend> {
    /// `[to_q; to_k; to_v]`, Q / K rows permuted to rotate-half pairs.
    qkv: Linear<B>,
    out: Linear<B>,
    norm_q: B::Buf,
    norm_k: B::Buf,
    kernel: K3,
}

struct Block<B: Backend> {
    norm1: B::Buf,
    norm2: B::Buf,
    attn: Attn<B>,
    /// `[w_up; w_gate]` (the `value, gate` halves of [`Backend::swiglu`]).
    up_gate: Linear<B>,
    down: Linear<B>,
    hidden: usize,
    /// Diffusion blocks: `context_proj` and the `[7, C]` `scale_shift_table`.
    context: Option<Linear<B>>,
    table: Vec<f32>,
}

struct HostLinear {
    w: Vec<f32>,
    b: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl HostLinear {
    fn load(src: &dyn WeightSource, key: &str, rows: usize, cols: usize) -> Result<Self> {
        Ok(Self {
            w: src.get(&format!("{P}{key}.weight"), &[rows, cols])?,
            b: src.get(&format!("{P}{key}.bias"), &[rows])?,
            rows,
            cols,
        })
    }
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        (0..self.rows)
            .map(|r| {
                let w = &self.w[r * self.cols..][..self.cols];
                (w.iter()
                    .zip(x)
                    .map(|(a, b)| *a as f64 * *b as f64)
                    .sum::<f64>()
                    + self.b[r] as f64) as f32
            })
            .collect()
    }
}

fn silu(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + (-*v).exp();
    }
}

pub struct DiffusionDecoder<B: Backend> {
    pub cfg: DiffusionDecoderConfig,
    /// The decoder's own latent statistics (`latents_mean` / `latents_std`),
    /// used by the decode pipeline when no VAE is loaded.
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
    conv_in: Linear<B>,
    stages: Vec<Vec<Block<B>>>,
    upsamples: Vec<Linear<B>>,
    t_lin1: HostLinear,
    t_lin2: HostLinear,
    adaln: HostLinear,
    conv_in_x_t: Linear<B>,
    diff_blocks: Vec<Block<B>>,
    norm_out: B::Buf,
    conv_out: Linear<B>,
}

fn plain<B: Backend>(be: &B, w: &[f32], b: Option<&[f32]>, rows: usize, cols: usize) -> Linear<B> {
    Linear {
        w: be.weight(w, rows, cols),
        b: b.map(|b| be.upload(b)),
        rows,
        cols,
        lora: None,
    }
}

fn load_block<B: Backend>(
    be: &B,
    src: &dyn WeightSource,
    key: &str,
    c: usize,
    d: usize,
    kernel: K3,
    diffusion: bool,
) -> Result<Block<B>> {
    let g = |k: &str, s: &[usize]| src.get(&format!("{P}{key}.{k}"), s);
    // Q / K rows: head h's rotate-half channel j ← reference channel.
    let perm = |w: &[f32], b: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let (mut wo, mut bo) = (vec![0f32; c * c], vec![0f32; c]);
        for r in 0..c {
            let src_r = (r / d) * d + rope_ref_chan(r % d, d);
            wo[r * c..][..c].copy_from_slice(&w[src_r * c..][..c]);
            bo[r] = b[src_r];
        }
        (wo, bo)
    };
    let (qw, qb) = perm(
        &g("attn.to_q.weight", &[c, c])?,
        &g("attn.to_q.bias", &[c])?,
    );
    let (kw, kb) = perm(
        &g("attn.to_k.weight", &[c, c])?,
        &g("attn.to_k.bias", &[c])?,
    );
    let (vw, vb) = (g("attn.to_v.weight", &[c, c])?, g("attn.to_v.bias", &[c])?);
    let w: Vec<f32> = [qw, kw, vw].concat();
    let b: Vec<f32> = [qb, kb, vb].concat();
    let hn = |k: &str| -> Result<B::Buf> {
        let x = g(k, &[d])?;
        Ok(be.upload(&(0..d).map(|j| x[rope_ref_chan(j, d)]).collect::<Vec<_>>()))
    };
    let attn = Attn {
        qkv: plain(be, &w, Some(&b), 3 * c, c),
        out: plain(
            be,
            &g("attn.to_out.0.weight", &[c, c])?,
            Some(&g("attn.to_out.0.bias", &[c])?),
            c,
            c,
        ),
        norm_q: hn("attn.norm_q.weight")?,
        norm_k: hn("attn.norm_k.weight")?,
        kernel,
    };
    let hidden = DiffusionDecoderConfig::mlp_hidden(c);
    let ug = [
        g("mlp.w_up.weight", &[hidden, c])?,
        g("mlp.w_gate.weight", &[hidden, c])?,
    ]
    .concat();
    let (context, table) = if diffusion {
        (
            Some(plain(
                be,
                &g("context_proj.weight", &[c, c])?,
                Some(&g("context_proj.bias", &[c])?),
                c,
                c,
            )),
            g("scale_shift_table", &[7, c])?,
        )
    } else {
        (None, Vec::new())
    };
    Ok(Block {
        norm1: be.upload(&g("norm1.weight", &[c])?),
        norm2: be.upload(&g("norm2.weight", &[c])?),
        attn,
        up_gate: plain(be, &ug, None, 2 * hidden, c),
        down: plain(be, &g("mlp.w_down.weight", &[c, hidden])?, None, c, hidden),
        hidden,
        context,
        table,
    })
}

/// Scratch of one stage: `rows × C` activations plus the attention and
/// MLP buffers.
struct Scratch<B: Backend> {
    n: B::Buf,
    a: B::Buf,
    qkv: B::Buf,
    q: B::Buf,
    k: B::Buf,
    v: B::Buf,
    ug: B::Buf,
    g: B::Buf,
    cos: B::Buf,
    sin: B::Buf,
}

impl<B: Backend> DiffusionDecoder<B> {
    pub fn load(be: &B, cfg: DiffusionDecoderConfig, src: &dyn WeightSource) -> Result<Self> {
        cfg.validate()?;
        let ch = cfg.stage_channels.clone();
        let d = cfg.head_dim;
        let lin = |key: &str, rows: usize, cols: usize| -> Result<Linear<B>> {
            Ok(plain(
                be,
                &src.get(&format!("{P}{key}.weight"), &[rows, cols])?,
                Some(&src.get(&format!("{P}{key}.bias"), &[rows])?),
                rows,
                cols,
            ))
        };
        let conv_in = lin("conv_in", ch[0], cfg.latent_channels)?;
        let mut stages = Vec::new();
        let mut upsamples = Vec::new();
        for (s, &(st, sh, sw)) in cfg.strides.iter().enumerate() {
            let blocks = (0..cfg.stage_depths[s])
                .map(|b| {
                    load_block(
                        be,
                        src,
                        &format!("det_stages.{s}.{b}"),
                        ch[s],
                        d,
                        cfg.stage_kernels[s],
                        false,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            stages.push(blocks);
            upsamples.push(lin(
                &format!("upsamples.{s}.proj"),
                st * sh * sw * ch[s] / cfg.reductions[s],
                ch[s],
            )?);
        }
        let te = cfg.t_emb_dim;
        let c5 = *ch.last().unwrap();
        let p = cfg.patch;
        let px = cfg.out_channels * p * p;
        // `conv_in_x_t` columns and `conv_out` rows into `patchify`'s order.
        let xw = src.get(&format!("{P}conv_in_x_t.weight"), &[c5, px])?;
        let xw: Vec<f32> = (0..c5 * px)
            .map(|i| xw[(i / px) * px + patch_ref_col(i % px, p)])
            .collect();
        let conv_in_x_t = plain(
            be,
            &xw,
            Some(&src.get(&format!("{P}conv_in_x_t.bias"), &[c5])?),
            c5,
            px,
        );
        let ow = src.get(&format!("{P}conv_out.weight"), &[px, c5])?;
        let ob = src.get(&format!("{P}conv_out.bias"), &[px])?;
        let mut w2 = vec![0f32; px * c5];
        let mut b2 = vec![0f32; px];
        for j in 0..px {
            let r = patch_ref_col(j, p);
            w2[j * c5..][..c5].copy_from_slice(&ow[r * c5..][..c5]);
            b2[j] = ob[r];
        }
        let diff_blocks = (0..cfg.stage_depths[cfg.strides.len()])
            .map(|b| {
                load_block(
                    be,
                    src,
                    &format!("diff_blocks.{b}"),
                    c5,
                    d,
                    cfg.stage5_kernel,
                    true,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let lc = cfg.latent_channels;
        Ok(Self {
            latents_mean: src.get("latents_mean", &[lc])?,
            latents_std: src.get("latents_std", &[lc])?,
            conv_in,
            stages,
            upsamples,
            t_lin1: HostLinear::load(src, "t_embedder.timestep_embedder.linear_1", te, 256)?,
            t_lin2: HostLinear::load(src, "t_embedder.timestep_embedder.linear_2", te, te)?,
            adaln: HostLinear::load(src, "shared_adaln.proj", 7 * c5, te)?,
            conv_in_x_t,
            diff_blocks,
            norm_out: be.upload(&src.get(&format!("{P}norm_out.weight"), &[c5])?),
            conv_out: plain(be, &w2, Some(&b2), px, c5),
            cfg,
        })
    }

    fn scratch(&self, be: &B, rows: usize, c: usize, grid: K3) -> Scratch<B> {
        let tile = rows.min(MLP_TILE);
        let hidden = DiffusionDecoderConfig::mlp_hidden(c);
        let (cos, sin) = rope_tables(self.cfg.head_dim, grid);
        Scratch {
            n: be.alloc(rows * c),
            a: be.alloc(rows * c),
            qkv: be.alloc(rows * 3 * c),
            q: be.alloc(rows * c),
            k: be.alloc(rows * c),
            v: be.alloc(rows * c),
            ug: be.alloc(tile * 2 * hidden),
            g: be.alloc(tile * hidden),
            cos: be.upload_table(&cos),
            sin: be.upload_table(&sin),
        }
    }

    /// `s.a = to_out(na(q, k, v))` of `s.n` (`s.n` is reused for the
    /// attention output).
    fn attention(&self, be: &B, at: &Attn<B>, s: &Scratch<B>, rows: usize, c: usize, grid: K3) {
        let d = self.cfg.head_dim;
        let heads = c / d;
        at.qkv.apply(be, &s.n, 0, rows, &s.qkv, 0, None);
        let rope = || Rope {
            cos: &s.cos,
            sin: &s.sin,
            rot: d,
        };
        be.head_split(
            &s.qkv,
            rows,
            3 * c,
            0,
            heads,
            d,
            Some(HeadNorm {
                w: Some(&at.norm_q),
                eps: EPS,
            }),
            Some(rope()),
            &s.q,
        );
        be.head_split(
            &s.qkv,
            rows,
            3 * c,
            c,
            heads,
            d,
            Some(HeadNorm {
                w: Some(&at.norm_k),
                eps: EPS,
            }),
            Some(rope()),
            &s.k,
        );
        be.head_split(&s.qkv, rows, 3 * c, 2 * c, heads, d, None, None, &s.v);
        be.neighborhood_attention(&s.q, &s.k, &s.v, heads, grid, at.kernel, d, &s.n);
        at.out.apply(be, &s.n, 0, rows, &s.a, 0, None);
    }

    /// `s.a = w_down(silu(w_gate n) · w_up n)`, in tiles of [`MLP_TILE`] rows.
    fn mlp(&self, be: &B, b: &Block<B>, s: &Scratch<B>, rows: usize) {
        let mut r0 = 0;
        while r0 < rows {
            let n = (rows - r0).min(MLP_TILE);
            be.linear(&s.n, r0, n, &b.up_gate.w, None, Act::None, &s.ug, 0);
            be.swiglu(&s.ug, n, b.hidden, &s.g);
            be.linear(&s.g, 0, n, &b.down.w, None, Act::None, &s.a, r0);
            r0 += n;
        }
    }

    /// Stages 1–4: a denormalised latent `[C, F, H, W]` → the context
    /// tokens `[rows, C₅]` over the diffusion stage's grid.
    pub fn context(&self, be: &B, z: &Vol<B>) -> Result<(B::Buf, K3)> {
        let cfg = &self.cfg;
        if z.c != cfg.latent_channels {
            return Err(Error::Config(format!(
                "diffusion decoder: {} latent channels, want {}",
                z.c, cfg.latent_channels
            )));
        }
        let grids = cfg.grids(z.t, z.h, z.w);
        let lc = z.c;
        let pad = cfg.pad_frames();
        let plane = z.h * z.w;
        // Channels-last tokens with the ghost frames (copies of the last frame's rows).
        let tok = be.alloc((z.t + pad) * plane * lc);
        be.patchify(&z.buf, lc, z.t, z.h, z.w, (1, 1, 1), &tok, 0);
        for i in 0..pad {
            be.copy(
                &tok,
                (z.t - 1) * plane * lc,
                &tok,
                (z.t + i) * plane * lc,
                plane * lc,
            );
        }
        let mut grid = grids[0];
        let mut rows = grid.0 * grid.1 * grid.2;
        let mut h = be.alloc(rows * cfg.stage_channels[0]);
        self.conv_in.apply(be, &tok, 0, rows, &h, 0, None);
        drop(tok);
        for (si, blocks) in self.stages.iter().enumerate() {
            let c = cfg.stage_channels[si];
            let s = self.scratch(be, rows, c, grid);
            for b in blocks {
                be.rms_norm(&h, rows, c, Some(&b.norm1), Modulation::None, EPS, &s.n);
                self.attention(be, &b.attn, &s, rows, c, grid);
                be.residual_rms_norm(
                    &h,
                    &s.a,
                    rows,
                    c,
                    Gate::None,
                    Some(&b.norm2),
                    Modulation::None,
                    EPS,
                    &s.n,
                );
                self.mlp(be, b, &s, rows);
                be.gate_residual(&h, &s.a, rows, c, Gate::None);
            }
            drop(s);
            // Pixel shuffle: linear → channel-first → depth_to_space → tokens.
            let (st, sh, sw) = cfg.strides[si];
            let co = cfg.stage_channels[si + 1];
            let wide = co * st * sh * sw;
            let y = be.alloc(rows * wide);
            self.upsamples[si].apply(be, &h, 0, rows, &y, 0, None);
            drop(h);
            let vol = be.alloc(rows * wide);
            be.unpatchify(
                &y,
                0,
                wide,
                0,
                wide,
                grid.0,
                grid.1,
                grid.2,
                (1, 1, 1),
                &vol,
            );
            drop(y);
            let full = (grid.0 * st, grid.1 * sh, grid.2 * sw);
            let skip = usize::from(st == 2);
            let next = (full.0 - skip, full.1, full.2);
            let up = be.alloc(co * next.0 * next.1 * next.2);
            be.depth_to_space3d(&vol, co, grid.0, grid.1, grid.2, (st, sh, sw), skip, &up);
            drop(vol);
            grid = next;
            rows = grid.0 * grid.1 * grid.2;
            h = be.alloc(rows * co);
            be.patchify(&up, co, grid.0, grid.1, grid.2, (1, 1, 1), &h, 0);
        }
        // Crop the ghost frames' output (tokens are frame-major).
        let g5 = *grids.last().unwrap();
        debug_assert_eq!((g5.1, g5.2), (grid.1, grid.2));
        let c5 = *cfg.stage_channels.last().unwrap();
        let keep = g5.0 * g5.1 * g5.2;
        if keep == rows {
            return Ok((h, g5));
        }
        let ctx = be.alloc(keep * c5);
        be.copy(&h, 0, &ctx, 0, keep * c5);
        Ok((ctx, g5))
    }

    /// The `[1, 4, C₅]` modulation table of every diffusion block at
    /// timestep `t` (slots: scale / shift of the attention, then the MLP).
    fn modulation(&self, t: f32) -> Vec<Vec<f32>> {
        let c = *self.cfg.stage_channels.last().unwrap();
        let mut e = self
            .t_lin1
            .apply(&timestep_sinusoid(self.cfg.timestep_scale * t));
        silu(&mut e);
        let mut e = self.t_lin2.apply(&e);
        silu(&mut e);
        let m = self.adaln.apply(&e);
        self.diff_blocks
            .iter()
            .map(|b| {
                let mut out = Vec::with_capacity(4 * c);
                for chunk in [0, 1, 3, 4] {
                    out.extend((0..c).map(|i| m[chunk * c + i] + b.table[chunk * c + i]));
                }
                out
            })
            .collect()
    }

    /// One stage-5 forward: `x_t` channel-first `[3, F, H, W]` (on the
    /// device) → the prediction, channel-first.
    pub fn diffusion_step(&self, be: &B, ctx: &B::Buf, grid: K3, x_t: &B::Buf, t: f32) -> B::Buf {
        let cfg = &self.cfg;
        let c = *cfg.stage_channels.last().unwrap();
        let p = cfg.patch;
        let px = cfg.out_channels * p * p;
        let rows = grid.0 * grid.1 * grid.2;
        let (pf, ph, pw) = (grid.0, grid.1 * p, grid.2 * p);
        let s = self.scratch(be, rows, c, grid);
        let xp = be.alloc(rows * px);
        be.patchify(x_t, cfg.out_channels, pf, ph, pw, (1, p, p), &xp, 0);
        let h = be.alloc(rows * c);
        self.conv_in_x_t.apply(be, &xp, 0, rows, &h, 0, None);
        let idx = be.upload_u32(&vec![0u32; rows]);
        for (b, table) in self.diff_blocks.iter().zip(self.modulation(t)) {
            let table = be.upload_table(&table);
            let m = |scale, shift| Modulation::Table {
                m: ModTable {
                    table: &table,
                    idx: &idx,
                    slots: 4,
                },
                scale,
                shift,
            };
            b.context
                .as_ref()
                .unwrap()
                .apply(be, ctx, 0, rows, &s.a, 0, None);
            be.residual_rms_norm(
                &h,
                &s.a,
                rows,
                c,
                Gate::None,
                Some(&b.norm1),
                m(0, 1),
                EPS,
                &s.n,
            );
            self.attention(be, &b.attn, &s, rows, c, grid);
            be.residual_rms_norm(
                &h,
                &s.a,
                rows,
                c,
                Gate::None,
                Some(&b.norm2),
                m(2, 3),
                EPS,
                &s.n,
            );
            self.mlp(be, b, &s, rows);
            be.gate_residual(&h, &s.a, rows, c, Gate::None);
        }
        be.rms_norm(
            &h,
            rows,
            c,
            Some(&self.norm_out),
            Modulation::None,
            EPS,
            &s.n,
        );
        self.conv_out.apply(be, &s.n, 0, rows, &xp, 0, None);
        let out = be.alloc(cfg.out_channels * pf * ph * pw);
        be.unpatchify(&xp, 0, px, 0, cfg.out_channels, pf, ph, pw, (1, p, p), &out);
        out
    }

    /// `denoise`: `steps` stage-5 passes on `linspace(1, 1/n, n)` from the
    /// noise `x_t` (host, channel-first); `x0` output with one step is the
    /// prediction itself. Returns pixels `[3, F, H, W]` in about [−1, 1].
    pub fn denoise(&self, be: &B, ctx: &B::Buf, grid: K3, noise: &[f32], steps: usize) -> Vol<B> {
        let cfg = &self.cfg;
        let p = cfg.patch;
        let (pf, ph, pw) = (grid.0, grid.1 * p, grid.2 * p);
        let vol = |buf| Vol {
            buf,
            c: cfg.out_channels,
            t: pf,
            h: ph,
            w: pw,
        };
        let ts: Vec<f32> = if steps == 1 {
            vec![1.0]
        } else {
            // torch.linspace(1, 1/n, n) in f32.
            let (a, b) = (1.0f32, 1.0 / steps as f32);
            let step = (b - a) / (steps - 1) as f32;
            (0..steps)
                .map(|i| {
                    if i < steps / 2 {
                        a + step * i as f32
                    } else {
                        b - step * (steps - 1 - i) as f32
                    }
                })
                .collect()
        };
        if steps == 1 && cfg.x0 {
            let x = be.upload(noise);
            return vol(self.diffusion_step(be, ctx, grid, &x, 1.0));
        }
        let mut x = noise.to_vec();
        for (i, &t) in ts.iter().enumerate() {
            let next = ts.get(i + 1).copied().unwrap_or(0.0);
            let out = be.download(&self.diffusion_step(be, ctx, grid, &be.upload(&x), t));
            let dt = t - next;
            for (xv, o) in x.iter_mut().zip(&out) {
                let v = if cfg.x0 { (*xv - o) / t } else { *o };
                *xv -= dt * v;
            }
        }
        vol(be.upload(&x))
    }

    /// `decode` (untiled): a denormalised latent → pixels `[3, F, H, W]`.
    /// `noise` is `[3, F, H, W]` of [`DiffusionDecoderConfig::pixel_dims`];
    /// `steps` `None` takes the config's.
    pub fn decode(
        &self,
        be: &B,
        z: &Vol<B>,
        noise: &[f32],
        steps: Option<usize>,
    ) -> Result<Vol<B>> {
        let (f, h, w) = self.cfg.pixel_dims(z.t, z.h, z.w);
        if noise.len() != self.cfg.out_channels * f * h * w {
            return Err(Error::Config(
                "diffusion decoder: noise has the wrong size".into(),
            ));
        }
        let (ctx, grid) = self.context(be, z)?;
        Ok(self.denoise(be, &ctx, grid, noise, steps.unwrap_or(self.cfg.steps)))
    }
}
