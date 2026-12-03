//! `AutoencoderKLLTX2Video`: LTX-2's video VAE (diffusers 0.43.0
//! `autoencoder_kl_ltx2.py`). A 3-D CNN both ways: patch 4 (space-to-depth
//! of the pixels), a causal encoder with space-to-depth downsamplers (32×
//! spatial, 8× temporal, 128 latent channels) and a non-causal decoder with
//! depth-to-space upsamplers. `[128, T, H/32, W/32]` latents decode to
//! `[3, 8(T − 1) + 1, H, W]` frames in `[-1, 1]`.
//!
//! The model is written against [`Backend`] ops on whole volumes (`[c, t,
//! h, w]`, channel-major), one clip at a time:
//!
//! - Every `LTX2VideoCausalConv3d` pads time by repeating the edge frame
//!   (causal: two copies of the first frame in front; non-causal: one copy
//!   of each edge frame) and space with zeros (or reflect). The time padding
//!   is written by the op producing the conv's input — [`Backend::channel_norm`]
//!   for the convs after a norm, a stride-1 [`Backend::space_to_depth3d`]
//!   otherwise — and the conv itself runs with `pad_t = (0, 0)`.
//! - `PerChannelRMSNorm` (eps 1e-8, over channels at every location) and the
//!   channel LayerNorm of a resnet's shortcut are [`Backend::channel_norm`].
//! - Downsamplers: `s2d(conv(x)) + group_mean(s2d(x))` (both read the input
//!   with `stride.0 − 1` copies of its first frame in front).
//! - Upsamplers: `d2s(conv(x))` minus its first `stride.0 − 1` frames.
//! - The patch order of the reference (`c, kw, kh` in the encoder's input
//!   and the decoder's output channels) is folded into the weights at load:
//!   the encoder's `conv_in` columns and the decoder's `conv_out` rows are
//!   permuted to the `c, kh, kw` order of [`Backend::space_to_depth3d`] /
//!   [`Backend::depth_to_space3d`].
//!
//! Peak memory at the released 832×480×121 decode is set by the last up
//! block (128 channels × 121 × 120 × 208): its input, the padded norm, the
//! conv output and the shortcut, ~4 × 0.77 GB in bf16. Diffusers' temporal /
//! spatial tiling (`enable_tiling`, `use_framewise_decoding`: overlapping
//! tiles decoded separately and linearly blended, an approximation of the
//! whole-volume output since the decoder is not causal) is not ported; the
//! pipelines never enable it themselves. Porting it is host-side blending
//! around [`VideoVae::decode`].

use ltx_core::{
    Error, Result,
    backend::{Act, Backend, Conv3dShape, ConvEpilogue, Pad},
    weights::{Manifest, WeightSource},
};

/// The space / time scaling of a down or up sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scale {
    Spatial,
    Temporal,
    SpatioTemporal,
}

impl Scale {
    pub fn stride(self) -> (usize, usize, usize) {
        match self {
            Scale::Spatial => (1, 2, 2),
            Scale::Temporal => (2, 1, 1),
            Scale::SpatioTemporal => (2, 2, 2),
        }
    }
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "spatial" => Scale::Spatial,
            "temporal" => Scale::Temporal,
            "spatiotemporal" => Scale::SpatioTemporal,
            o => {
                return Err(Error::Config(format!(
                    "video VAE sampler type `{o}` is not supported"
                )));
            }
        })
    }
}

/// `AutoencoderKLLTX2Video`'s config (the fields that shape the network).
/// Lists are in the config's order; the decoder reverses
/// `decoder_block_out_channels`, `decoder_layers_per_block`,
/// `decoder_spatio_temporal_scaling`, `upsample_residual` and
/// `upsample_factor` but not `upsample_type`, as the reference does.
#[derive(Debug, Clone, PartialEq)]
pub struct VaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub decoder_block_out_channels: Vec<usize>,
    pub layers_per_block: Vec<usize>,
    pub decoder_layers_per_block: Vec<usize>,
    pub spatio_temporal_scaling: Vec<bool>,
    pub decoder_spatio_temporal_scaling: Vec<bool>,
    pub downsample_type: Vec<Scale>,
    pub upsample_type: Vec<Scale>,
    pub upsample_residual: Vec<bool>,
    pub upsample_factor: Vec<usize>,
    pub patch_size: usize,
    pub patch_size_t: usize,
    pub resnet_norm_eps: f32,
    pub scaling_factor: f32,
    pub encoder_causal: bool,
    pub decoder_causal: bool,
    pub encoder_spatial_padding: Pad,
    pub decoder_spatial_padding: Pad,
}

/// `PerChannelRMSNorm`'s epsilon (its default; the VAE never sets it).
pub const RMS_EPS: f32 = 1e-8;

impl VaeConfig {
    /// `Lightricks/LTX-2.5-Diffusers` `vae/config.json`.
    pub fn ltx25() -> Self {
        use Scale::*;
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 128,
            block_out_channels: vec![256, 512, 1024, 1024],
            decoder_block_out_channels: vec![256, 512, 512, 1024],
            layers_per_block: vec![4, 6, 4, 2, 2],
            decoder_layers_per_block: vec![4, 6, 4, 2, 2],
            spatio_temporal_scaling: vec![true; 4],
            decoder_spatio_temporal_scaling: vec![true; 4],
            downsample_type: vec![Spatial, Temporal, SpatioTemporal, SpatioTemporal],
            upsample_type: vec![SpatioTemporal, SpatioTemporal, Temporal, Spatial],
            upsample_residual: vec![false; 4],
            upsample_factor: vec![2, 2, 1, 2],
            patch_size: 4,
            patch_size_t: 1,
            resnet_norm_eps: 1e-6,
            scaling_factor: 1.0,
            encoder_causal: true,
            decoder_causal: false,
            encoder_spatial_padding: Pad::Zero,
            decoder_spatial_padding: Pad::Zero,
        }
    }

    /// The parity fixture's (`scripts/reference/fixtures_vae.py`): the real
    /// structure at 16 latent channels, plus a group-size-1 temporal
    /// downsampler, two residual upsamplers and a channel-changing `conv_in`.
    pub fn tiny() -> Self {
        use Scale::*;
        Self {
            latent_channels: 16,
            block_out_channels: vec![16, 32, 32, 32],
            decoder_block_out_channels: vec![8, 16, 16, 16],
            layers_per_block: vec![1, 2, 1, 1, 1],
            decoder_layers_per_block: vec![1, 1, 2, 1, 2],
            downsample_type: vec![Spatial, Temporal, SpatioTemporal, SpatioTemporal],
            upsample_type: vec![SpatioTemporal, SpatioTemporal, Temporal, Spatial],
            upsample_residual: vec![false, false, true, true],
            upsample_factor: vec![2, 2, 1, 2],
            ..Self::ltx25()
        }
    }

    /// From a diffusers `config.json`. Timestep conditioning and decoder
    /// noise injection (off in every released LTX-2 VAE) are refused.
    pub fn from_json(text: &str) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error::Config(format!("vae config: {e}")))?;
        let get = |k: &str| {
            v.get(k)
                .ok_or_else(|| Error::Config(format!("vae config: `{k}` missing")))
        };
        let us = |k: &str| -> Result<usize> {
            get(k)?
                .as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| Error::Config(format!("vae config: `{k}` is not an integer")))
        };
        let list = |k: &str| -> Result<Vec<usize>> {
            get(k)?
                .as_array()
                .and_then(|a| a.iter().map(|x| x.as_u64().map(|x| x as usize)).collect())
                .ok_or_else(|| {
                    Error::Config(format!("vae config: `{k}` is not a list of integers"))
                })
        };
        let n_enc = list("layers_per_block")?.len();
        let n_dec = list("decoder_layers_per_block")?.len();
        let bools = |k: &str, n: usize| -> Result<Vec<bool>> {
            let x = get(k)?;
            if let Some(b) = x.as_bool() {
                return Ok(vec![b; n]);
            }
            x.as_array()
                .and_then(|a| a.iter().map(|x| x.as_bool()).collect())
                .ok_or_else(|| Error::Config(format!("vae config: `{k}` is not a bool list")))
        };
        let scales = |k: &str| -> Result<Vec<Scale>> {
            get(k)?
                .as_array()
                .ok_or_else(|| Error::Config(format!("vae config: `{k}` is not a list")))?
                .iter()
                .map(|x| Scale::parse(x.as_str().unwrap_or("?")))
                .collect()
        };
        let pad = |k: &str| -> Result<Pad> {
            match get(k)?.as_str() {
                Some("zeros") => Ok(Pad::Zero),
                Some("reflect") => Ok(Pad::Reflect),
                o => Err(Error::Config(format!(
                    "vae config: `{k}` = {o:?} unsupported"
                ))),
            }
        };
        let flt = |k: &str| -> Result<f32> {
            get(k)?
                .as_f64()
                .map(|x| x as f32)
                .ok_or_else(|| Error::Config(format!("vae config: `{k}` is not a number")))
        };
        if v.get("timestep_conditioning").and_then(|x| x.as_bool()) == Some(true) {
            return Err(Error::Config(
                "vae config: timestep_conditioning is not supported".into(),
            ));
        }
        if bools("decoder_inject_noise", n_dec)?.iter().any(|&b| b) {
            return Err(Error::Config(
                "vae config: decoder_inject_noise is not supported".into(),
            ));
        }
        if let Some(types) = v.get("down_block_types").and_then(|x| x.as_array())
            && types
                .iter()
                .any(|t| t.as_str() != Some("LTX2VideoDownBlock3D"))
        {
            return Err(Error::Config(format!(
                "vae config: down_block_types {types:?} unsupported"
            )));
        }
        let cfg = Self {
            in_channels: us("in_channels")?,
            out_channels: us("out_channels")?,
            latent_channels: us("latent_channels")?,
            block_out_channels: list("block_out_channels")?,
            decoder_block_out_channels: list("decoder_block_out_channels")?,
            layers_per_block: list("layers_per_block")?,
            decoder_layers_per_block: list("decoder_layers_per_block")?,
            spatio_temporal_scaling: bools("spatio_temporal_scaling", n_enc - 1)?,
            decoder_spatio_temporal_scaling: bools("decoder_spatio_temporal_scaling", n_dec - 1)?,
            downsample_type: scales("downsample_type")?,
            upsample_type: scales("upsample_type")?,
            upsample_residual: bools("upsample_residual", n_dec - 1)?,
            upsample_factor: list("upsample_factor")?,
            patch_size: us("patch_size")?,
            patch_size_t: us("patch_size_t")?,
            resnet_norm_eps: flt("resnet_norm_eps")?,
            scaling_factor: flt("scaling_factor")?,
            encoder_causal: get("encoder_causal")?.as_bool().unwrap_or(true),
            decoder_causal: get("decoder_causal")?.as_bool().unwrap_or(false),
            encoder_spatial_padding: pad("encoder_spatial_padding_mode")?,
            decoder_spatial_padding: pad("decoder_spatial_padding_mode")?,
        };
        cfg.encoder_plan()?;
        cfg.decoder_plan()?;
        Ok(cfg)
    }

    /// Pixels per latent along height / width.
    pub fn spatial_ratio(&self) -> usize {
        let s: usize = (0..self.downsample_type.len())
            .filter(|&i| self.spatio_temporal_scaling[i])
            .map(|i| self.downsample_type[i].stride().1)
            .product();
        self.patch_size * s
    }

    /// Pixel frames per latent frame (after the first).
    pub fn temporal_ratio(&self) -> usize {
        let s: usize = (0..self.downsample_type.len())
            .filter(|&i| self.spatio_temporal_scaling[i])
            .map(|i| self.downsample_type[i].stride().0)
            .product();
        self.patch_size_t * s
    }

    /// Every key and shape the VAE reads (encoder, decoder, latent statistics).
    pub fn manifest(&self) -> Result<Manifest> {
        let mut m = Manifest::new();
        let conv = |m: &mut Manifest, k: &str, cout: usize, cin: usize, kk: usize| {
            m.push((format!("{k}.weight"), vec![cout, cin, kk, kk, kk]));
            m.push((format!("{k}.bias"), vec![cout]));
        };
        let resnet = |m: &mut Manifest, r: &ResnetPlan| {
            conv(m, &format!("{}.conv1.conv", r.key), r.cout, r.cin, 3);
            conv(m, &format!("{}.conv2.conv", r.key), r.cout, r.cout, 3);
            if r.cin != r.cout {
                m.push((format!("{}.norm3.weight", r.key), vec![r.cin]));
                m.push((format!("{}.norm3.bias", r.key), vec![r.cin]));
                conv(m, &format!("{}.conv_shortcut", r.key), r.cout, r.cin, 1);
            }
        };
        let e = self.encoder_plan()?;
        conv(&mut m, "encoder.conv_in.conv", e.conv_in.1, e.conv_in.0, 3);
        for b in &e.blocks {
            b.resnets.iter().for_each(|r| resnet(&mut m, r));
            if let Some(d) = &b.down {
                conv(&mut m, &d.key, d.conv_out(), d.cin, 3);
            }
        }
        e.mid.iter().for_each(|r| resnet(&mut m, r));
        conv(
            &mut m,
            "encoder.conv_out.conv",
            e.conv_out.1,
            e.conv_out.0,
            3,
        );
        let d = self.decoder_plan()?;
        conv(&mut m, "decoder.conv_in.conv", d.conv_in.1, d.conv_in.0, 3);
        d.mid.iter().for_each(|r| resnet(&mut m, r));
        for b in &d.blocks {
            if let Some(r) = &b.conv_in {
                resnet(&mut m, r);
            }
            if let Some(u) = &b.up {
                conv(&mut m, &u.key, u.conv_out(), u.cin, 3);
            }
            b.resnets.iter().for_each(|r| resnet(&mut m, r));
        }
        conv(
            &mut m,
            "decoder.conv_out.conv",
            d.conv_out.1,
            d.conv_out.0,
            3,
        );
        m.push(("latents_mean".into(), vec![self.latent_channels]));
        m.push(("latents_std".into(), vec![self.latent_channels]));
        Ok(m)
    }

    fn encoder_plan(&self) -> Result<EncoderPlan> {
        let n = self.block_out_channels.len();
        if self.layers_per_block.len() != n + 1
            || self.downsample_type.len() != n
            || self.spatio_temporal_scaling.len() < n
        {
            return Err(Error::Config("vae encoder: list lengths disagree".into()));
        }
        let mut c = self.latent_channels;
        let mut blocks = Vec::new();
        for i in 0..n {
            let cout = self.block_out_channels[i];
            let key = format!("encoder.down_blocks.{i}");
            let resnets = (0..self.layers_per_block[i])
                .map(|j| ResnetPlan {
                    key: format!("{key}.resnets.{j}"),
                    cin: c,
                    cout: c,
                })
                .collect();
            let down = if self.spatio_temporal_scaling[i] {
                let stride = self.downsample_type[i].stride();
                let prod = stride.0 * stride.1 * stride.2;
                if !cout.is_multiple_of(prod) || !(c * prod).is_multiple_of(cout) {
                    return Err(Error::Config(format!(
                        "vae encoder block {i}: {c} → {cout} channels at stride {stride:?}"
                    )));
                }
                Some(DownPlan {
                    key: format!("{key}.downsamplers.0.conv.conv"),
                    cin: c,
                    cout,
                    stride,
                })
            } else {
                if cout != c {
                    return Err(Error::Config(format!(
                        "vae encoder block {i}: {c} → {cout} channels without a downsampler"
                    )));
                }
                None
            };
            blocks.push(BlockPlan {
                conv_in: None,
                resnets,
                down,
                up: None,
            });
            c = cout;
        }
        let mid = (0..self.layers_per_block[n])
            .map(|j| ResnetPlan {
                key: format!("encoder.mid_block.resnets.{j}"),
                cin: c,
                cout: c,
            })
            .collect();
        Ok(EncoderPlan {
            conv_in: (
                self.in_channels * self.patch_size * self.patch_size * self.patch_size_t,
                self.latent_channels,
            ),
            blocks,
            mid,
            conv_out: (c, self.latent_channels + 1),
        })
    }

    fn decoder_plan(&self) -> Result<DecoderPlan> {
        let boc: Vec<usize> = self
            .decoder_block_out_channels
            .iter()
            .rev()
            .copied()
            .collect();
        let n = boc.len();
        let layers: Vec<usize> = self
            .decoder_layers_per_block
            .iter()
            .rev()
            .copied()
            .collect();
        let scaling: Vec<bool> = self
            .decoder_spatio_temporal_scaling
            .iter()
            .rev()
            .copied()
            .collect();
        let residual: Vec<bool> = self.upsample_residual.iter().rev().copied().collect();
        let factor: Vec<usize> = self.upsample_factor.iter().rev().copied().collect();
        if layers.len() != n + 1
            || scaling.len() != n
            || residual.len() != n
            || factor.len() != n
            || self.upsample_type.len() != n
        {
            return Err(Error::Config("vae decoder: list lengths disagree".into()));
        }
        let c0 = boc[0];
        let mid = (0..layers[0])
            .map(|j| ResnetPlan {
                key: format!("decoder.mid_block.resnets.{j}"),
                cin: c0,
                cout: c0,
            })
            .collect();
        // `hidden` tracks the real channel count; `out` the reference's
        // `output_channel` bookkeeping.
        let (mut hidden, mut out) = (c0, c0);
        let mut blocks = Vec::new();
        for i in 0..n {
            let f = factor[i];
            let cin = out / f;
            out = boc[i] / f;
            let key = format!("decoder.up_blocks.{i}");
            let conv_in = if cin != out {
                if hidden != cin {
                    return Err(Error::Config(format!(
                        "vae decoder block {i}: conv_in takes {cin} channels, the input has {hidden}"
                    )));
                }
                hidden = out;
                Some(ResnetPlan {
                    key: format!("{key}.conv_in"),
                    cin,
                    cout: out,
                })
            } else {
                None
            };
            let up = if scaling[i] {
                let stride = self.upsample_type[i].stride();
                let prod = stride.0 * stride.1 * stride.2;
                let ucin = out * f;
                if hidden != ucin || !(ucin * prod).is_multiple_of(f) {
                    return Err(Error::Config(format!(
                        "vae decoder block {i}: upsampler takes {ucin} channels, the input has {hidden}"
                    )));
                }
                if residual[i] && (!ucin.is_multiple_of(prod) || !prod.is_multiple_of(f)) {
                    return Err(Error::Config(format!(
                        "vae decoder block {i}: residual upsampler at {ucin} channels, stride {stride:?}, factor {f}"
                    )));
                }
                hidden = ucin / f;
                Some(UpPlan {
                    key: format!("{key}.upsamplers.0.conv.conv"),
                    cin: ucin,
                    stride,
                    factor: f,
                    residual: residual[i],
                })
            } else {
                None
            };
            if hidden != out {
                return Err(Error::Config(format!(
                    "vae decoder block {i}: resnets take {out} channels, the input has {hidden}"
                )));
            }
            let resnets = (0..layers[i + 1])
                .map(|j| ResnetPlan {
                    key: format!("{key}.resnets.{j}"),
                    cin: out,
                    cout: out,
                })
                .collect();
            blocks.push(BlockPlan {
                conv_in,
                resnets,
                down: None,
                up,
            });
        }
        Ok(DecoderPlan {
            conv_in: (self.latent_channels, c0),
            mid,
            blocks,
            conv_out: (
                hidden,
                self.out_channels * self.patch_size * self.patch_size * self.patch_size_t,
            ),
        })
    }
}

#[derive(Debug, Clone)]
struct ResnetPlan {
    key: String,
    cin: usize,
    cout: usize,
}

#[derive(Debug, Clone)]
struct DownPlan {
    key: String,
    cin: usize,
    /// Channels after the space-to-depth.
    cout: usize,
    stride: (usize, usize, usize),
}

impl DownPlan {
    fn prod(&self) -> usize {
        self.stride.0 * self.stride.1 * self.stride.2
    }
    fn conv_out(&self) -> usize {
        self.cout / self.prod()
    }
    fn group(&self) -> usize {
        self.cin * self.prod() / self.cout
    }
}

#[derive(Debug, Clone)]
struct UpPlan {
    key: String,
    cin: usize,
    stride: (usize, usize, usize),
    factor: usize,
    residual: bool,
}

impl UpPlan {
    fn prod(&self) -> usize {
        self.stride.0 * self.stride.1 * self.stride.2
    }
    fn conv_out(&self) -> usize {
        self.cin * self.prod() / self.factor
    }
}

#[derive(Debug, Clone)]
struct BlockPlan {
    conv_in: Option<ResnetPlan>,
    resnets: Vec<ResnetPlan>,
    down: Option<DownPlan>,
    up: Option<UpPlan>,
}

struct EncoderPlan {
    conv_in: (usize, usize),
    blocks: Vec<BlockPlan>,
    mid: Vec<ResnetPlan>,
    conv_out: (usize, usize),
}

struct DecoderPlan {
    conv_in: (usize, usize),
    mid: Vec<ResnetPlan>,
    blocks: Vec<BlockPlan>,
    conv_out: (usize, usize),
}

/// The reference's patch channel for our `((c·pt + kt)·p + kh)·p + kw`:
/// diffusers orders the two spatial offsets the other way round
/// (`((c·pt + kt)·p + kw)·p + kh`, encoder input and decoder output alike).
fn patch_perm(c: usize, pt: usize, p: usize) -> Vec<usize> {
    let mut v = Vec::with_capacity(c * pt * p * p);
    for ci in 0..c {
        for kt in 0..pt {
            for kh in 0..p {
                for kw in 0..p {
                    v.push(((ci * pt + kt) * p + kw) * p + kh);
                }
            }
        }
    }
    v
}

struct Conv<B: Backend> {
    w: B::Weight,
    b: B::Buf,
    cin: usize,
    cout: usize,
    k: usize,
}

fn load_conv<B: Backend>(
    be: &B,
    src: &dyn WeightSource,
    key: &str,
    cout: usize,
    cin: usize,
    k: usize,
) -> Result<Conv<B>> {
    let w = src.get(&format!("{key}.weight"), &[cout, cin, k, k, k])?;
    let b = src.get(&format!("{key}.bias"), &[cout])?;
    Ok(Conv {
        w: be.weight(&w, cout, cin * k * k * k),
        b: be.upload(&b),
        cin,
        cout,
        k,
    })
}

struct Resnet<B: Backend> {
    conv1: Conv<B>,
    conv2: Conv<B>,
    /// LayerNorm over channels (weight, bias) + 1×1 conv, when the channel
    /// count changes.
    shortcut: Option<(B::Buf, B::Buf, Conv<B>)>,
}

fn load_resnet<B: Backend>(be: &B, src: &dyn WeightSource, r: &ResnetPlan) -> Result<Resnet<B>> {
    let k = &r.key;
    let shortcut = if r.cin != r.cout {
        Some((
            be.upload(&src.get(&format!("{k}.norm3.weight"), &[r.cin])?),
            be.upload(&src.get(&format!("{k}.norm3.bias"), &[r.cin])?),
            load_conv(be, src, &format!("{k}.conv_shortcut"), r.cout, r.cin, 1)?,
        ))
    } else {
        None
    };
    Ok(Resnet {
        conv1: load_conv(be, src, &format!("{k}.conv1.conv"), r.cout, r.cin, 3)?,
        conv2: load_conv(be, src, &format!("{k}.conv2.conv"), r.cout, r.cout, 3)?,
        shortcut,
    })
}

struct Block<B: Backend> {
    conv_in: Option<Resnet<B>>,
    resnets: Vec<Resnet<B>>,
    down: Option<(DownPlan, Conv<B>)>,
    up: Option<(UpPlan, Conv<B>)>,
}

pub struct Encoder<B: Backend> {
    conv_in: Conv<B>,
    blocks: Vec<Block<B>>,
    mid: Vec<Resnet<B>>,
    conv_out: Conv<B>,
}

pub struct Decoder<B: Backend> {
    conv_in: Conv<B>,
    mid: Vec<Resnet<B>>,
    blocks: Vec<Block<B>>,
    conv_out: Conv<B>,
}

/// A device volume `[c, t, h, w]`.
pub struct Vol<B: Backend> {
    pub buf: B::Buf,
    pub c: usize,
    pub t: usize,
    pub h: usize,
    pub w: usize,
}

impl<B: Backend> Vol<B> {
    pub fn len(&self) -> usize {
        self.c * self.t * self.h * self.w
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct VideoVae<B: Backend> {
    pub cfg: VaeConfig,
    pub encoder: Option<Encoder<B>>,
    pub decoder: Option<Decoder<B>>,
    /// `latents_mean` / `latents_std` (persistent VAE buffers, stored in the
    /// diffusers checkpoint), host copies.
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl<B: Backend> VideoVae<B> {
    pub fn load(
        be: &B,
        cfg: VaeConfig,
        src: &dyn WeightSource,
        encoder: bool,
        decoder: bool,
    ) -> Result<Self> {
        let lc = cfg.latent_channels;
        let latents_mean = src.get("latents_mean", &[lc])?;
        let latents_std = src.get("latents_std", &[lc])?;
        let enc = if encoder {
            Some(Self::load_encoder(be, &cfg, src)?)
        } else {
            None
        };
        let dec = if decoder {
            Some(Self::load_decoder(be, &cfg, src)?)
        } else {
            None
        };
        Ok(Self {
            cfg,
            encoder: enc,
            decoder: dec,
            latents_mean,
            latents_std,
        })
    }

    fn load_blocks(be: &B, src: &dyn WeightSource, plans: &[BlockPlan]) -> Result<Vec<Block<B>>> {
        plans
            .iter()
            .map(|b| {
                Ok(Block {
                    conv_in: b
                        .conv_in
                        .as_ref()
                        .map(|r| load_resnet(be, src, r))
                        .transpose()?,
                    resnets: b
                        .resnets
                        .iter()
                        .map(|r| load_resnet(be, src, r))
                        .collect::<Result<_>>()?,
                    down: b
                        .down
                        .as_ref()
                        .map(|d| {
                            load_conv(be, src, &d.key, d.conv_out(), d.cin, 3)
                                .map(|c| (d.clone(), c))
                        })
                        .transpose()?,
                    up: b
                        .up
                        .as_ref()
                        .map(|u| {
                            load_conv(be, src, &u.key, u.conv_out(), u.cin, 3)
                                .map(|c| (u.clone(), c))
                        })
                        .transpose()?,
                })
            })
            .collect()
    }

    fn load_encoder(be: &B, cfg: &VaeConfig, src: &dyn WeightSource) -> Result<Encoder<B>> {
        let plan = cfg.encoder_plan()?;
        let (cin, cout) = plan.conv_in;
        // Permute conv_in's input channels into the space-to-depth order.
        let w = src.get("encoder.conv_in.conv.weight", &[cout, cin, 3, 3, 3])?;
        let perm = patch_perm(cfg.in_channels, cfg.patch_size_t, cfg.patch_size);
        let mut wp = vec![0f32; w.len()];
        for o in 0..cout {
            for (m, &orig) in perm.iter().enumerate() {
                let (d, s) = ((o * cin + m) * 27, (o * cin + orig) * 27);
                wp[d..d + 27].copy_from_slice(&w[s..s + 27]);
            }
        }
        let conv_in = Conv {
            w: be.weight(&wp, cout, cin * 27),
            b: be.upload(&src.get("encoder.conv_in.conv.bias", &[cout])?),
            cin,
            cout,
            k: 3,
        };
        Ok(Encoder {
            conv_in,
            blocks: Self::load_blocks(be, src, &plan.blocks)?,
            mid: plan
                .mid
                .iter()
                .map(|r| load_resnet(be, src, r))
                .collect::<Result<_>>()?,
            conv_out: load_conv(
                be,
                src,
                "encoder.conv_out.conv",
                plan.conv_out.1,
                plan.conv_out.0,
                3,
            )?,
        })
    }

    fn load_decoder(be: &B, cfg: &VaeConfig, src: &dyn WeightSource) -> Result<Decoder<B>> {
        let plan = cfg.decoder_plan()?;
        let (cin, cout) = plan.conv_out;
        // Permute conv_out's output channels into the depth-to-space order.
        let w = src.get("decoder.conv_out.conv.weight", &[cout, cin, 3, 3, 3])?;
        let b = src.get("decoder.conv_out.conv.bias", &[cout])?;
        let perm = patch_perm(cfg.out_channels, cfg.patch_size_t, cfg.patch_size);
        let row = cin * 27;
        let mut wp = vec![0f32; w.len()];
        let mut bp = vec![0f32; cout];
        for (m, &orig) in perm.iter().enumerate() {
            wp[m * row..(m + 1) * row].copy_from_slice(&w[orig * row..(orig + 1) * row]);
            bp[m] = b[orig];
        }
        let conv_out = Conv {
            w: be.weight(&wp, cout, row),
            b: be.upload(&bp),
            cin,
            cout,
            k: 3,
        };
        Ok(Decoder {
            conv_in: load_conv(
                be,
                src,
                "decoder.conv_in.conv",
                plan.conv_in.1,
                plan.conv_in.0,
                3,
            )?,
            mid: plan
                .mid
                .iter()
                .map(|r| load_resnet(be, src, r))
                .collect::<Result<_>>()?,
            blocks: Self::load_blocks(be, src, &plan.blocks)?,
            conv_out,
        })
    }

    /// `(latents − mean) · scaling / std` in place over `[c, inner]`
    /// (`_normalize_latents`: the conditioning pipelines pass scaling 1).
    pub fn normalize(&self, be: &B, z: &B::Buf, inner: usize) {
        let s = self.cfg.scaling_factor;
        let scale: Vec<f32> = self.latents_std.iter().map(|d| s / d).collect();
        let shift: Vec<f32> = self
            .latents_mean
            .iter()
            .zip(&scale)
            .map(|(m, k)| -m * k)
            .collect();
        self.affine(be, z, inner, &scale, &shift);
    }

    /// `latents · std / scaling + mean` in place (`_denormalize_latents`),
    /// before [`Self::decode`].
    pub fn denormalize(&self, be: &B, z: &B::Buf, inner: usize) {
        let s = self.cfg.scaling_factor;
        let scale: Vec<f32> = self.latents_std.iter().map(|d| d / s).collect();
        let shift = self.latents_mean.clone();
        self.affine(be, z, inner, &scale, &shift);
    }

    fn affine(&self, be: &B, z: &B::Buf, inner: usize, scale: &[f32], shift: &[f32]) {
        let c = self.cfg.latent_channels;
        let tmp = be.alloc(c * inner);
        be.copy(z, 0, &tmp, 0, c * inner);
        be.channel_affine(
            &tmp,
            c,
            inner,
            // Activation buffers, not tables: `channel_affine` reads its
            // scale and shift in the backend's activation precision (bf16
            // on CUDA, where an f32 table read as bf16 is garbage).
            &be.upload(scale),
            Some(&be.upload(shift)),
            z,
        );
    }

    /// Pixel frames decoded from `t` latent frames.
    pub fn frames_for(&self, t: usize) -> usize {
        (t - 1) * self.cfg.temporal_ratio() + 1
    }

    /// Denormalised latents `[latent, t, h, w]` → frames `[3, 8(t − 1) + 1,
    /// 32h, 32w]` (`decoder(z)`, raw: the pipeline's postprocess maps
    /// `[-1, 1]` to `[0, 1]`).
    pub fn decode(&self, be: &B, z: &Vol<B>) -> Result<Vol<B>> {
        let dec = self
            .decoder
            .as_ref()
            .ok_or_else(|| Error::Msg("the video VAE decoder is not loaded".into()))?;
        self.decode_stages(be, dec, z, &mut |_, _| {})
    }

    /// [`Self::decode`] that hands each stage's output (`conv_in`, `mid`,
    /// `up0`, …) to `tap` (parity tests).
    pub fn decode_tapped(
        &self,
        be: &B,
        z: &Vol<B>,
        tap: &mut dyn FnMut(&str, &Vol<B>),
    ) -> Result<Vol<B>> {
        let dec = self
            .decoder
            .as_ref()
            .ok_or_else(|| Error::Msg("the video VAE decoder is not loaded".into()))?;
        self.decode_stages(be, dec, z, tap)
    }

    fn decode_stages(
        &self,
        be: &B,
        dec: &Decoder<B>,
        z: &Vol<B>,
        tap: &mut dyn FnMut(&str, &Vol<B>),
    ) -> Result<Vol<B>> {
        let cfg = &self.cfg;
        if z.c != cfg.latent_channels || z.t == 0 {
            return Err(Error::Geometry(format!(
                "vae decode: latents have {} channels, {} frames",
                z.c, z.t
            )));
        }
        let ctx = Ctx {
            be,
            causal: cfg.decoder_causal,
            pad: cfg.decoder_spatial_padding,
            eps: cfg.resnet_norm_eps,
        };
        let mut x = ctx.conv_padded(z, &dec.conv_in, ConvEpilogue::None);
        tap("conv_in", &x);
        for r in &dec.mid {
            x = ctx.resnet(x, r);
        }
        tap("mid", &x);
        for (i, b) in dec.blocks.iter().enumerate() {
            x = ctx.block(x, b)?;
            tap(&format!("up{i}"), &x);
        }
        let n = ctx.norm_padded(&x, None, Act::Silu);
        drop(x);
        let y = ctx.conv(&n, &dec.conv_out, ConvEpilogue::None);
        drop(n);
        let (pt, p) = (cfg.patch_size_t, cfg.patch_size);
        let c = cfg.out_channels;
        let out = Vol {
            buf: be.alloc(c * y.t * pt * y.h * p * y.w * p),
            c,
            t: y.t * pt,
            h: y.h * p,
            w: y.w * p,
        };
        be.depth_to_space3d(&y.buf, c, y.t, y.h, y.w, (pt, p, p), 0, &out.buf);
        Ok(out)
    }

    /// Pixels `[3, F, H, W]` in `[-1, 1]` (F = 8k + 1, H and W multiples of
    /// 32) → the posterior mean `[latent, k + 1, H/32, W/32]` (the
    /// pipelines' `retrieve_latents(…, sample_mode="argmax")`), not
    /// normalised (see [`Self::normalize`]).
    pub fn encode(&self, be: &B, x: &Vol<B>) -> Result<Vol<B>> {
        self.encode_tapped(be, x, &mut |_, _| {})
    }

    /// [`Self::encode`] with each stage's output (`conv_in`, `down0`, …,
    /// `mid`) handed to `tap`.
    pub fn encode_tapped(
        &self,
        be: &B,
        x: &Vol<B>,
        tap: &mut dyn FnMut(&str, &Vol<B>),
    ) -> Result<Vol<B>> {
        let enc = self
            .encoder
            .as_ref()
            .ok_or_else(|| Error::Msg("the video VAE encoder is not loaded".into()))?;
        let cfg = &self.cfg;
        let (pt, p) = (cfg.patch_size_t, cfg.patch_size);
        let (r, rt) = (cfg.spatial_ratio(), cfg.temporal_ratio());
        if x.c != cfg.in_channels
            || !x.h.is_multiple_of(r)
            || !x.w.is_multiple_of(r)
            || x.t == 0
            || !(x.t - 1).is_multiple_of(rt)
        {
            return Err(Error::Geometry(format!(
                "vae encode: [{}, {}, {}, {}] is not [{}, {}k + 1, {r}·m, {r}·n]",
                x.c, x.t, x.h, x.w, cfg.in_channels, rt
            )));
        }
        let ctx = Ctx {
            be,
            causal: cfg.encoder_causal,
            pad: cfg.encoder_spatial_padding,
            eps: cfg.resnet_norm_eps,
        };
        let pc = x.c * pt * p * p;
        let patched = Vol {
            buf: be.alloc(pc * (x.t / pt) * (x.h / p) * (x.w / p)),
            c: pc,
            t: x.t / pt,
            h: x.h / p,
            w: x.w / p,
        };
        be.space_to_depth3d(
            &x.buf,
            x.c,
            x.t,
            x.h,
            x.w,
            (pt, p, p),
            (0, 0),
            1,
            None,
            &patched.buf,
        );
        let mut h = ctx.conv_padded(&patched, &enc.conv_in, ConvEpilogue::None);
        drop(patched);
        tap("conv_in", &h);
        for (i, b) in enc.blocks.iter().enumerate() {
            h = ctx.block(h, b)?;
            tap(&format!("down{i}"), &h);
        }
        for r in &enc.mid {
            h = ctx.resnet(h, r);
        }
        tap("mid", &h);
        let n = ctx.norm_padded(&h, None, Act::Silu);
        drop(h);
        let m = ctx.conv(&n, &enc.conv_out, ConvEpilogue::None);
        drop(n);
        // Moments are [mean (latent), logvar (1 channel, repeated)]; the
        // mode is the mean, a contiguous prefix.
        let lc = cfg.latent_channels;
        let inner = m.t * m.h * m.w;
        let mean = Vol {
            buf: be.alloc(lc * inner),
            c: lc,
            t: m.t,
            h: m.h,
            w: m.w,
        };
        be.copy(&m.buf, 0, &mean.buf, 0, lc * inner);
        Ok(mean)
    }
}

/// One clip's forward state: the backend and the conv conventions of the
/// encoder or decoder.
struct Ctx<'a, B: Backend> {
    be: &'a B,
    causal: bool,
    pad: Pad,
    eps: f32,
}

impl<B: Backend> Ctx<'_, B> {
    /// Replicate time padding of a k=3 conv's input.
    fn tpad(&self) -> (usize, usize) {
        if self.causal { (2, 0) } else { (1, 1) }
    }

    /// A k=3 conv over an input already padded in time (`x.t` includes
    /// the padding): output `x.t − 2` frames.
    fn conv(&self, x: &Vol<B>, c: &Conv<B>, ep: ConvEpilogue<'_, B::Buf>) -> Vol<B> {
        assert_eq!((x.c, c.k), (c.cin, 3));
        let shape = Conv3dShape {
            cin: c.cin,
            cout: c.cout,
            groups: 1,
            t: x.t,
            h: x.h,
            w: x.w,
            k: (3, 3, 3),
            stride: (1, 1, 1),
            pad_t: (0, 0),
            pad_h: (1, 1),
            pad_w: (1, 1),
            spatial_pad: self.pad,
        };
        let out = self.be.alloc(shape.out_len());
        self.be.conv3d(&x.buf, &shape, &c.w, Some(&c.b), ep, &out);
        Vol {
            buf: out,
            c: c.cout,
            t: x.t - 2,
            h: x.h,
            w: x.w,
        }
    }

    /// `x` with time padding `pad` (replicated edge frames).
    fn pad_t(&self, x: &Vol<B>, pad: (usize, usize)) -> Vol<B> {
        let t = x.t + pad.0 + pad.1;
        let buf = self.be.alloc(x.c * t * x.h * x.w);
        self.be
            .space_to_depth3d(&x.buf, x.c, x.t, x.h, x.w, (1, 1, 1), pad, 1, None, &buf);
        Vol {
            buf,
            c: x.c,
            t,
            h: x.h,
            w: x.w,
        }
    }

    /// The causal conv on an unpadded input.
    fn conv_padded(&self, x: &Vol<B>, c: &Conv<B>, ep: ConvEpilogue<'_, B::Buf>) -> Vol<B> {
        let p = self.pad_t(x, self.tpad());
        self.conv(&p, c, ep)
    }

    /// `act(PerChannelRMSNorm(x))` (or, with `ln`, the affine channel
    /// LayerNorm, unpadded), padded for the next conv.
    fn norm_padded(&self, x: &Vol<B>, ln: Option<(&B::Buf, &B::Buf)>, act: Act) -> Vol<B> {
        let pad = if ln.is_some() { (0, 0) } else { self.tpad() };
        let t = x.t + pad.0 + pad.1;
        let buf = self.be.alloc(x.c * t * x.h * x.w);
        let (center, w, b, eps) = match ln {
            Some((w, b)) => (true, Some(w), Some(b), self.eps),
            None => (false, None, None, RMS_EPS),
        };
        self.be.channel_norm(
            &x.buf,
            x.c,
            x.t,
            x.h * x.w,
            center,
            w,
            b,
            eps,
            act,
            pad,
            &buf,
        );
        Vol {
            buf,
            c: x.c,
            t,
            h: x.h,
            w: x.w,
        }
    }

    fn resnet(&self, x: Vol<B>, r: &Resnet<B>) -> Vol<B> {
        let n1 = self.norm_padded(&x, None, Act::Silu);
        let y1 = self.conv(&n1, &r.conv1, ConvEpilogue::None);
        drop(n1);
        let n2 = self.norm_padded(&y1, None, Act::Silu);
        drop(y1);
        let res = match &r.shortcut {
            Some((w, b, sc)) => {
                let ln = self.norm_padded(&x, Some((w, b)), Act::None);
                drop(x);
                let shape = Conv3dShape {
                    cin: sc.cin,
                    cout: sc.cout,
                    groups: 1,
                    t: ln.t,
                    h: ln.h,
                    w: ln.w,
                    k: (1, 1, 1),
                    stride: (1, 1, 1),
                    pad_t: (0, 0),
                    pad_h: (0, 0),
                    pad_w: (0, 0),
                    spatial_pad: Pad::Zero,
                };
                let out = self.be.alloc(shape.out_len());
                self.be.conv3d(
                    &ln.buf,
                    &shape,
                    &sc.w,
                    Some(&sc.b),
                    ConvEpilogue::None,
                    &out,
                );
                Vol {
                    buf: out,
                    c: sc.cout,
                    t: ln.t,
                    h: ln.h,
                    w: ln.w,
                }
            }
            None => x,
        };
        self.conv(&n2, &r.conv2, ConvEpilogue::Add(&res.buf))
    }

    fn block(&self, mut x: Vol<B>, b: &Block<B>) -> Result<Vol<B>> {
        if let Some(r) = &b.conv_in {
            x = self.resnet(x, r);
        }
        if let Some((u, conv)) = &b.up {
            x = self.upsample(x, u, conv);
        }
        for r in &b.resnets {
            x = self.resnet(x, r);
        }
        if let Some((d, conv)) = &b.down {
            x = self.downsample(x, d, conv)?;
        }
        Ok(x)
    }

    /// `LTX2VideoDownsampler3d`.
    fn downsample(&self, x: Vol<B>, d: &DownPlan, conv: &Conv<B>) -> Result<Vol<B>> {
        let (st, sh, sw) = d.stride;
        let tp = x.t + st - 1;
        if !tp.is_multiple_of(st) || !x.h.is_multiple_of(sh) || !x.w.is_multiple_of(sw) {
            return Err(Error::Geometry(format!(
                "vae downsampler {:?}: input [{}, {}, {}] does not divide",
                d.stride, x.t, x.h, x.w
            )));
        }
        let (front, back) = self.tpad();
        let xp = self.pad_t(&x, (st - 1 + front, back));
        let y = self.conv(&xp, conv, ConvEpilogue::None);
        drop(xp);
        debug_assert_eq!(y.t, tp);
        let (ot, oh, ow) = (tp / st, x.h / sh, x.w / sw);
        let n = d.cout * ot * oh * ow;
        let y2 = self.be.alloc(n);
        self.be
            .space_to_depth3d(&y.buf, y.c, y.t, y.h, y.w, d.stride, (0, 0), 1, None, &y2);
        drop(y);
        let out = self.be.alloc(n);
        self.be.space_to_depth3d(
            &x.buf,
            x.c,
            x.t,
            x.h,
            x.w,
            d.stride,
            (st - 1, 0),
            d.group(),
            Some(&y2),
            &out,
        );
        Ok(Vol {
            buf: out,
            c: d.cout,
            t: ot,
            h: oh,
            w: ow,
        })
    }

    /// `LTX2VideoUpsampler3d`.
    fn upsample(&self, x: Vol<B>, u: &UpPlan, conv: &Conv<B>) -> Vol<B> {
        let (st, sh, sw) = u.stride;
        let y = self.conv_padded(&x, conv, ConvEpilogue::None);
        let c = u.cin / u.factor;
        let (ot, oh, ow) = (x.t * st - (st - 1), x.h * sh, x.w * sw);
        let out = self.be.alloc(c * ot * oh * ow);
        self.be
            .depth_to_space3d(&y.buf, c, y.t, y.h, y.w, u.stride, st - 1, &out);
        drop(y);
        if u.residual {
            let rc = u.cin / u.prod();
            let n = rc * ot * oh * ow;
            let r = self.be.alloc(n);
            self.be
                .depth_to_space3d(&x.buf, rc, x.t, x.h, x.w, u.stride, st - 1, &r);
            for k in 0..c / rc {
                self.be.axpby(&out, k * n, 1.0, &r, 0, 1.0, n);
            }
        }
        Vol {
            buf: out,
            c,
            t: ot,
            h: oh,
            w: ow,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn released_config_matches_the_json() {
        let text = r#"{"_class_name":"AutoencoderKLLTX2Video","block_out_channels":[256,512,1024,1024],
        "decoder_block_out_channels":[256,512,512,1024],"decoder_causal":false,
        "decoder_inject_noise":[false,false,false,false,false],"decoder_layers_per_block":[4,6,4,2,2],
        "decoder_spatial_padding_mode":"zeros","decoder_spatio_temporal_scaling":[true,true,true,true],
        "down_block_types":["LTX2VideoDownBlock3D","LTX2VideoDownBlock3D","LTX2VideoDownBlock3D","LTX2VideoDownBlock3D"],
        "downsample_type":["spatial","temporal","spatiotemporal","spatiotemporal"],"encoder_causal":true,
        "encoder_spatial_padding_mode":"zeros","in_channels":3,"latent_channels":128,"layers_per_block":[4,6,4,2,2],
        "out_channels":3,"patch_size":4,"patch_size_t":1,"resnet_norm_eps":1e-06,"scaling_factor":1.0,
        "spatial_compression_ratio":32,"spatio_temporal_scaling":[true,true,true,true],"temporal_compression_ratio":8,
        "timestep_conditioning":false,"upsample_factor":[2,2,1,2],"upsample_residual":[false,false,false,false],
        "upsample_type":["spatiotemporal","spatiotemporal","temporal","spatial"]}"#;
        let cfg = VaeConfig::from_json(text).unwrap();
        assert_eq!(cfg, VaeConfig::ltx25());
        assert_eq!((cfg.spatial_ratio(), cfg.temporal_ratio()), (32, 8));
        let d = cfg.decoder_plan().unwrap();
        assert!(d.blocks.iter().all(|b| b.conv_in.is_none()));
        assert_eq!(d.conv_out, (128, 48));
        let m = cfg.manifest().unwrap();
        assert!(m.iter().any(
            |(k, s)| k == "decoder.up_blocks.0.upsamplers.0.conv.conv.weight"
                && s == &[4096, 1024, 3, 3, 3]
        ));
        assert!(
            m.iter()
                .any(|(k, s)| k == "encoder.conv_out.conv.weight" && s == &[129, 1024, 3, 3, 3])
        );
        let params = ltx_core::weights::manifest_params(&m);
        eprintln!("ltx25 video VAE: {params} parameters");
    }

    #[test]
    fn patch_perm_swaps_the_spatial_offsets() {
        let p = patch_perm(1, 1, 2);
        assert_eq!(p, vec![0, 2, 1, 3]);
    }
}
