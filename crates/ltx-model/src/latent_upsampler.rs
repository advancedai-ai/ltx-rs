//! `LTX2LatentUpsamplerModel` (diffusers 0.43.0
//! `models/latent_upscaler/latent_upscaler_ltx2.py`): the ×2 spatial latent
//! upsampler of LTX-2.5's two-stage recipe. It works on **denormalised**
//! VAE latents `[in_channels, F, H, W]` and returns `[in_channels, F, 2H,
//! 2W]`, also denormalised:
//!
//! `initial_conv` (3³) → GroupNorm(32) → SiLU → `res_blocks` → per-frame
//! `Conv2d(mid, 4·mid, 3)` + `PixelShuffle(2)` → `post_upsample_res_blocks`
//! → `final_conv` (3³). A `ResBlock` is `silu(norm2(conv2(silu(norm1(
//! conv1(x))))) + x)`. Every 3-D conv pads time and space with one zero
//! (`padding=1`, not LTX's causal replicate padding); the GroupNorms take
//! their statistics over the whole `(channels / 32) × F × H × W` volume.
//!
//! Only the released configuration is ported: `dims = 3`, spatial upsample,
//! no temporal upsample, no rational resampler (`use_rational_resampler:
//! false`, so the per-frame 2-D conv + pixel shuffle). The 2-D conv runs as
//! a `(1, 3, 3)` [`Backend::conv3d`] on the volume (same weight flattening),
//! the shuffle as a `(1, 2, 2)` [`Backend::depth_to_space3d`] (channel `(c,
//! p1, p2)` lands at `(2y + p1, 2x + p2)`, PyTorch's order).

use ltx_core::{
    Error, Result,
    backend::{Act, Backend, Conv3dShape, ConvEpilogue},
    weights::{Manifest, WeightSource},
};

use crate::vae::Vol;

/// `torch.nn.GroupNorm`'s default epsilon (the model never sets one).
pub const GN_EPS: f32 = 1e-5;
pub const GN_GROUPS: usize = 32;

#[derive(Debug, Clone, PartialEq)]
pub struct LatentUpsamplerConfig {
    pub in_channels: usize,
    pub mid_channels: usize,
    pub num_blocks_per_stage: usize,
}

impl LatentUpsamplerConfig {
    /// `Lightricks/LTX-2.5-Diffusers` `latent_upsampler/config.json`.
    pub fn ltx25() -> Self {
        Self {
            in_channels: 128,
            mid_channels: 1024,
            num_blocks_per_stage: 4,
        }
    }

    /// The parity fixture's (`scripts/reference/fixtures_upsampler.py`):
    /// the tiny pipeline's 16 latent channels, 64 mid channels (two per
    /// GroupNorm group), one block per stage (keeps the file under 3 MB).
    pub fn tiny() -> Self {
        Self {
            in_channels: 16,
            mid_channels: 64,
            num_blocks_per_stage: 1,
        }
    }

    /// From the diffusers `config.json`; refuses what is not ported.
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let u = |k: &str, d: usize| v.get(k).and_then(|x| x.as_u64()).map_or(d, |x| x as usize);
        let b = |k: &str, d: bool| v.get(k).and_then(|x| x.as_bool()).unwrap_or(d);
        if u("dims", 3) != 3 || !b("spatial_upsample", true) || b("temporal_upsample", false) {
            return Err(Error::Config(
                "latent upsampler: only dims 3, spatial ×2 (no temporal upsample) is ported".into(),
            ));
        }
        if b("use_rational_resampler", true) {
            return Err(Error::Config(
                "latent upsampler: the rational resampler is not ported (LTX-2.5 sets use_rational_resampler false)"
                    .into(),
            ));
        }
        let cfg = Self {
            in_channels: u("in_channels", 128),
            mid_channels: u("mid_channels", 1024),
            num_blocks_per_stage: u("num_blocks_per_stage", 4),
        };
        if !cfg.mid_channels.is_multiple_of(GN_GROUPS) {
            return Err(Error::Config(format!(
                "latent upsampler: mid_channels {} is not a multiple of {GN_GROUPS}",
                cfg.mid_channels
            )));
        }
        Ok(cfg)
    }

    /// Every key and shape the model reads.
    pub fn manifest(&self) -> Manifest {
        let (c, m) = (self.in_channels, self.mid_channels);
        let mut out = Manifest::new();
        let conv = |o: &mut Manifest, k: &str, cout: usize, cin: usize| {
            o.push((format!("{k}.weight"), vec![cout, cin, 3, 3, 3]));
            o.push((format!("{k}.bias"), vec![cout]));
        };
        let norm = |o: &mut Manifest, k: &str| {
            o.push((format!("{k}.weight"), vec![m]));
            o.push((format!("{k}.bias"), vec![m]));
        };
        conv(&mut out, "initial_conv", m, c);
        norm(&mut out, "initial_norm");
        for stage in ["res_blocks", "post_upsample_res_blocks"] {
            for i in 0..self.num_blocks_per_stage {
                conv(&mut out, &format!("{stage}.{i}.conv1"), m, m);
                norm(&mut out, &format!("{stage}.{i}.norm1"));
                conv(&mut out, &format!("{stage}.{i}.conv2"), m, m);
                norm(&mut out, &format!("{stage}.{i}.norm2"));
            }
        }
        out.push(("upsampler.0.weight".into(), vec![4 * m, m, 3, 3]));
        out.push(("upsampler.0.bias".into(), vec![4 * m]));
        conv(&mut out, "final_conv", c, m);
        out
    }
}

struct Conv<B: Backend> {
    w: B::Weight,
    b: B::Buf,
    cin: usize,
    cout: usize,
    /// Temporal kernel size: 3, or 1 for the per-frame 2-D conv.
    kt: usize,
}

struct Norm<B: Backend> {
    w: B::Buf,
    b: B::Buf,
}

struct ResBlock<B: Backend> {
    conv1: Conv<B>,
    norm1: Norm<B>,
    conv2: Conv<B>,
    norm2: Norm<B>,
}

pub struct LatentUpsampler<B: Backend> {
    pub cfg: LatentUpsamplerConfig,
    initial_conv: Conv<B>,
    initial_norm: Norm<B>,
    res_blocks: Vec<ResBlock<B>>,
    upsampler: Conv<B>,
    post_blocks: Vec<ResBlock<B>>,
    final_conv: Conv<B>,
}

fn load_conv<B: Backend>(be: &B, src: &dyn WeightSource, key: &str, cout: usize, cin: usize) -> Result<Conv<B>> {
    let w = src.get(&format!("{key}.weight"), &[cout, cin, 3, 3, 3])?;
    Ok(Conv {
        w: be.weight(&w, cout, cin * 27),
        b: be.upload(&src.get(&format!("{key}.bias"), &[cout])?),
        cin,
        cout,
        kt: 3,
    })
}

fn load_norm<B: Backend>(be: &B, src: &dyn WeightSource, key: &str, c: usize) -> Result<Norm<B>> {
    Ok(Norm {
        w: be.upload(&src.get(&format!("{key}.weight"), &[c])?),
        b: be.upload(&src.get(&format!("{key}.bias"), &[c])?),
    })
}

impl<B: Backend> LatentUpsampler<B> {
    pub fn load(be: &B, cfg: LatentUpsamplerConfig, src: &dyn WeightSource) -> Result<Self> {
        let (c, m) = (cfg.in_channels, cfg.mid_channels);
        if !m.is_multiple_of(GN_GROUPS) {
            return Err(Error::Config(format!("latent upsampler: mid_channels {m} % {GN_GROUPS} != 0")));
        }
        let blocks = |stage: &str| -> Result<Vec<ResBlock<B>>> {
            (0..cfg.num_blocks_per_stage)
                .map(|i| {
                    let k = format!("{stage}.{i}");
                    Ok(ResBlock {
                        conv1: load_conv(be, src, &format!("{k}.conv1"), m, m)?,
                        norm1: load_norm(be, src, &format!("{k}.norm1"), m)?,
                        conv2: load_conv(be, src, &format!("{k}.conv2"), m, m)?,
                        norm2: load_norm(be, src, &format!("{k}.norm2"), m)?,
                    })
                })
                .collect()
        };
        let up_w = src.get("upsampler.0.weight", &[4 * m, m, 3, 3])?;
        Ok(Self {
            initial_conv: load_conv(be, src, "initial_conv", m, c)?,
            initial_norm: load_norm(be, src, "initial_norm", m)?,
            res_blocks: blocks("res_blocks")?,
            upsampler: Conv {
                w: be.weight(&up_w, 4 * m, m * 9),
                b: be.upload(&src.get("upsampler.0.bias", &[4 * m])?),
                cin: m,
                cout: 4 * m,
                kt: 1,
            },
            post_blocks: blocks("post_upsample_res_blocks")?,
            final_conv: load_conv(be, src, "final_conv", c, m)?,
            cfg,
        })
    }

    fn conv(&self, be: &B, x: &Vol<B>, c: &Conv<B>) -> Vol<B> {
        assert_eq!(x.c, c.cin);
        let mut shape = Conv3dShape::same(c.cin, c.cout, x.t, x.h, x.w, 3);
        if c.kt == 1 {
            shape.k = (1, 3, 3);
            shape.pad_t = (0, 0);
        }
        let out = be.alloc(shape.out_len());
        be.conv3d(&x.buf, &shape, &c.w, Some(&c.b), ConvEpilogue::None, &out);
        Vol {
            buf: out,
            c: c.cout,
            t: x.t,
            h: x.h,
            w: x.w,
        }
    }

    /// `act(GroupNorm32(x))`.
    fn norm(&self, be: &B, x: &Vol<B>, n: &Norm<B>, act: Act) -> Vol<B> {
        let out = be.alloc(x.len());
        be.group_norm(&x.buf, x.c, x.t, x.h * x.w, GN_GROUPS, false, &n.w, &n.b, GN_EPS, act, &out);
        Vol {
            buf: out,
            c: x.c,
            t: x.t,
            h: x.h,
            w: x.w,
        }
    }

    fn res_block(&self, be: &B, x: Vol<B>, r: &ResBlock<B>) -> Vol<B> {
        let h = self.norm(be, &self.conv(be, &x, &r.conv1), &r.norm1, Act::Silu);
        let h = self.norm(be, &self.conv(be, &h, &r.conv2), &r.norm2, Act::None);
        be.add_act(&h.buf, &x.buf, h.len(), Act::Silu);
        h
    }

    /// The first stage (initial conv, norm, `res_blocks`): `[mid, F, H, W]`.
    pub fn pre(&self, be: &B, x: &Vol<B>) -> Vol<B> {
        let h = self.norm(be, &self.conv(be, x, &self.initial_conv), &self.initial_norm, Act::Silu);
        self.res_blocks.iter().fold(h, |h, r| self.res_block(be, h, r))
    }

    /// Denormalised latents `[in_channels, F, H, W]` → `[in_channels, F, 2H, 2W]`.
    pub fn forward(&self, be: &B, x: &Vol<B>) -> Result<Vol<B>> {
        if x.c != self.cfg.in_channels {
            return Err(Error::Config(format!(
                "latent upsampler takes {} channels, got {}",
                self.cfg.in_channels, x.c
            )));
        }
        let h = self.pre(be, x);
        let u = self.conv(be, &h, &self.upsampler);
        drop(h);
        let m = self.cfg.mid_channels;
        let s = be.alloc(m * u.t * 4 * u.h * u.w);
        be.depth_to_space3d(&u.buf, m, u.t, u.h, u.w, (1, 2, 2), 0, &s);
        let h = Vol {
            buf: s,
            c: m,
            t: u.t,
            h: 2 * u.h,
            w: 2 * u.w,
        };
        drop(u);
        let h = self.post_blocks.iter().fold(h, |h, r| self.res_block(be, h, r));
        Ok(self.conv(be, &h, &self.final_conv))
    }
}
