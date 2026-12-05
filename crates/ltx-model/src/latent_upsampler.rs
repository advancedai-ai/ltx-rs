//! `LTX2LatentUpsamplerModel` (diffusers 0.43.0
//! `models/latent_upscaler/latent_upscaler_ltx2.py`): LTX-2.5's latent
//! upsamplers. They work on **denormalised** VAE latents `[in_channels, F,
//! H, W]` and return denormalised latents:
//!
//! `initial_conv` (3³) → GroupNorm(32) → SiLU → `res_blocks` → upsampler
//! → `post_upsample_res_blocks` → `final_conv` (3³). A `ResBlock` is
//! `silu(norm2(conv2(silu(norm1(conv1(x))))) + x)`. Every 3-D conv pads time
//! and space with one zero (`padding=1`, not LTX's causal replicate
//! padding); the GroupNorms take their statistics over the whole `(channels
//! / 32) × F × H × W` volume.
//!
//! The upsamplers ([`UpsampleMode`]):
//! - spatial ×2 (`latent_upsampler/`, the two-stage recipe): per-frame
//!   `Conv2d(mid, 4·mid, 3)` + `PixelShuffle(2)` → `[c, F, 2H, 2W]`;
//! - the rational resampler (`use_rational_resampler`, scales 0.75 / 1.5 /
//!   2 / 4 = num / den): per-frame `Conv2d(mid, num²·mid, 3)` +
//!   `PixelShuffle(num)` + a depthwise 5×5 binomial blur at stride `den`
//!   (padding 2; skipped at stride 1) → `[c, F, H·num/den, W·num/den]`;
//! - temporal ×2 (`temporal_latent_upsampler/`, the DFR temporal refine):
//!   `Conv3d(mid, 2·mid, 3)` + the temporal shuffle, first frame dropped →
//!   `[c, 2F − 1, H, W]`;
//! - spatio-temporal ×2: `Conv3d(mid, 8·mid, 3)` + the 3-D shuffle, first
//!   frame dropped → `[c, 2F − 1, 2H, 2W]`.
//!
//! `dims = 2` runs every conv per frame (`Conv2d`) and every GroupNorm per
//! frame (frames are folded into the batch); spatial modes only.
//!
//! A per-frame 2-D conv runs as a `(1, 3, 3)` [`Backend::conv3d`] on the
//! volume (same weight flattening), the shuffles as
//! [`Backend::depth_to_space3d`] (channel `(c, p1[, p2, p3])`, PyTorch's
//! order; `drop_front = 1` for the temporal ones), the blur as a grouped
//! (depthwise) strided conv3d.

use ltx_core::{
    Error, Result,
    backend::{Act, Backend, Conv3dShape, ConvEpilogue, Pad},
    weights::{Manifest, WeightSource},
};

use crate::vae::Vol;

/// `torch.nn.GroupNorm`'s default epsilon (the model never sets one).
pub const GN_EPS: f32 = 1e-5;
pub const GN_GROUPS: usize = 32;
/// `BlurDownsample`'s binomial kernel size.
pub const BLUR_K: usize = 5;

/// What the upsampler block does between the two stages of res blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpsampleMode {
    /// `Conv2d(mid, 4·mid)` + `PixelShuffle(2)` (`use_rational_resampler`
    /// false): `upsampler.0`.
    Spatial,
    /// `SpatialRationalResampler`: `upsampler.conv` + `upsampler.blur_down`,
    /// scale `num / den`.
    Rational { num: usize, den: usize },
    /// `Conv3d(mid, 2·mid)` + temporal shuffle, first frame dropped.
    Temporal,
    /// `Conv3d(mid, 8·mid)` + 3-D shuffle, first frame dropped.
    SpatioTemporal,
}

impl UpsampleMode {
    /// `RATIONAL_RESAMPLER_SCALE_MAPPING`.
    pub fn rational(scale: f64) -> Result<Self> {
        let (num, den) = match scale {
            s if s == 0.75 => (3, 4),
            s if s == 1.5 => (3, 2),
            s if s == 2.0 => (2, 1),
            s if s == 4.0 => (4, 1),
            s => {
                return Err(Error::Config(format!(
                    "latent upsampler: rational scale {s} is not one of 0.75, 1.5, 2, 4"
                )));
            }
        };
        Ok(UpsampleMode::Rational { num, den })
    }

    /// Output `(frames, height, width)` for an input `(f, h, w)`.
    pub fn out_dims(self, f: usize, h: usize, w: usize) -> (usize, usize, usize) {
        match self {
            UpsampleMode::Spatial => (f, 2 * h, 2 * w),
            UpsampleMode::Rational { num, den } => {
                let o = |n: usize| (n * num + 2 * (BLUR_K / 2) - BLUR_K) / den + 1;
                if den == 1 {
                    (f, h * num, w * num)
                } else {
                    (f, o(h), o(w))
                }
            }
            UpsampleMode::Temporal => (2 * f - 1, h, w),
            UpsampleMode::SpatioTemporal => (2 * f - 1, 2 * h, 2 * w),
        }
    }

    /// The shuffle stride `(st, sh, sw)` and the channel factor of the conv.
    fn shuffle(self) -> (usize, usize, usize) {
        match self {
            UpsampleMode::Spatial => (1, 2, 2),
            UpsampleMode::Rational { num, .. } => (1, num, num),
            UpsampleMode::Temporal => (2, 1, 1),
            UpsampleMode::SpatioTemporal => (2, 2, 2),
        }
    }

    /// Whether the upsampler's conv is 3-D (else per frame).
    fn conv3d(self) -> bool {
        matches!(self, UpsampleMode::Temporal | UpsampleMode::SpatioTemporal)
    }

    fn conv_key(self) -> &'static str {
        match self {
            UpsampleMode::Rational { .. } => "upsampler.conv",
            _ => "upsampler.0",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LatentUpsamplerConfig {
    pub in_channels: usize,
    pub mid_channels: usize,
    pub num_blocks_per_stage: usize,
    /// 3 (`Conv3d` + volume GroupNorms) or 2 (everything per frame).
    pub dims: usize,
    pub mode: UpsampleMode,
}

impl LatentUpsamplerConfig {
    /// `Lightricks/LTX-2.5-Diffusers` `latent_upsampler/config.json`.
    pub fn ltx25() -> Self {
        Self {
            in_channels: 128,
            mid_channels: 1024,
            num_blocks_per_stage: 4,
            dims: 3,
            mode: UpsampleMode::Spatial,
        }
    }

    /// `Lightricks/LTX-2.5-Diffusers` `temporal_latent_upsampler/config.json`
    /// (`temporal_upsample: true`, `spatial_upsample: false`, mid 512).
    pub fn ltx25_temporal() -> Self {
        Self {
            in_channels: 128,
            mid_channels: 512,
            num_blocks_per_stage: 4,
            dims: 3,
            mode: UpsampleMode::Temporal,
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
            dims: 3,
            mode: UpsampleMode::Spatial,
        }
    }

    /// The mode fixtures' (`scripts/reference/fixtures_upsampler_modes.py`):
    /// [`Self::tiny`] at 32 mid channels (one per GroupNorm group, so the
    /// spatio-temporal file stays small) with another upsampler / `dims`.
    pub fn tiny_with(mode: UpsampleMode, dims: usize) -> Self {
        Self {
            mid_channels: 32,
            mode,
            dims,
            ..Self::tiny()
        }
    }

    /// From the diffusers `config.json`; refuses what diffusers refuses.
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let u = |k: &str, d: usize| v.get(k).and_then(|x| x.as_u64()).map_or(d, |x| x as usize);
        let b = |k: &str, d: bool| v.get(k).and_then(|x| x.as_bool()).unwrap_or(d);
        let dims = u("dims", 3);
        if dims != 2 && dims != 3 {
            return Err(Error::Config(format!(
                "latent upsampler: dims {dims} (2 or 3)"
            )));
        }
        let (spatial, temporal) = (b("spatial_upsample", true), b("temporal_upsample", false));
        let mode = match (spatial, temporal) {
            (true, true) => UpsampleMode::SpatioTemporal,
            (true, false) if b("use_rational_resampler", true) => UpsampleMode::rational(
                v.get("rational_spatial_scale")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(2.0),
            )?,
            (true, false) => UpsampleMode::Spatial,
            (false, true) => UpsampleMode::Temporal,
            (false, false) => {
                return Err(Error::Config(
                    "latent upsampler: either spatial_upsample or temporal_upsample must be true"
                        .into(),
                ));
            }
        };
        if dims == 2 && mode.conv3d() {
            return Err(Error::Config(
                "latent upsampler: dims 2 takes spatial upsampling only (the temporal conv is 3-D)"
                    .into(),
            ));
        }
        let cfg = Self {
            in_channels: u("in_channels", 128),
            mid_channels: u("mid_channels", 1024),
            num_blocks_per_stage: u("num_blocks_per_stage", 4),
            dims,
            mode,
        };
        if !cfg.mid_channels.is_multiple_of(GN_GROUPS) {
            return Err(Error::Config(format!(
                "latent upsampler: mid_channels {} is not a multiple of {GN_GROUPS}",
                cfg.mid_channels
            )));
        }
        Ok(cfg)
    }

    /// The kernel shape of the model's own convs (`[k, k, k]` or `[k, k]`).
    fn kshape(&self) -> Vec<usize> {
        if self.dims == 3 {
            vec![3, 3, 3]
        } else {
            vec![3, 3]
        }
    }

    /// Every key and shape the model reads.
    pub fn manifest(&self) -> Manifest {
        let (c, m) = (self.in_channels, self.mid_channels);
        let ks = self.kshape();
        let mut out = Manifest::new();
        let conv = |o: &mut Manifest, k: &str, cout: usize, cin: usize| {
            let mut s = vec![cout, cin];
            s.extend(&ks);
            o.push((format!("{k}.weight"), s));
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
        let (st, sh, sw) = self.mode.shuffle();
        let key = self.mode.conv_key();
        let mut us = vec![st * sh * sw * m, m, 3, 3];
        if self.mode.conv3d() {
            us.insert(2, 3);
        }
        out.push((format!("{key}.weight"), us));
        out.push((format!("{key}.bias"), vec![st * sh * sw * m]));
        if let UpsampleMode::Rational { .. } = self.mode {
            out.push((
                "upsampler.blur_down.kernel".into(),
                vec![1, 1, BLUR_K, BLUR_K],
            ));
        }
        conv(&mut out, "final_conv", c, m);
        out
    }
}

struct Conv<B: Backend> {
    w: B::Weight,
    b: B::Buf,
    cin: usize,
    cout: usize,
    /// Temporal kernel size: 3, or 1 for a per-frame 2-D conv.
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
    /// The rational resampler's depthwise blur `[mid, 25]` (stride > 1 only).
    blur: Option<B::Weight>,
    post_blocks: Vec<ResBlock<B>>,
    final_conv: Conv<B>,
}

/// A conv of the model's own `dims` (`kt` 3 for 3-D, 1 for 2-D).
fn load_conv<B: Backend>(
    be: &B,
    src: &dyn WeightSource,
    key: &str,
    cout: usize,
    cin: usize,
    kt: usize,
) -> Result<Conv<B>> {
    let shape: Vec<usize> = if kt == 3 {
        vec![cout, cin, 3, 3, 3]
    } else {
        vec![cout, cin, 3, 3]
    };
    let w = src.get(&format!("{key}.weight"), &shape)?;
    Ok(Conv {
        w: be.weight(&w, cout, cin * kt * 9),
        b: be.upload(&src.get(&format!("{key}.bias"), &[cout])?),
        cin,
        cout,
        kt,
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
            return Err(Error::Config(format!(
                "latent upsampler: mid_channels {m} % {GN_GROUPS} != 0"
            )));
        }
        if cfg.dims != 2 && cfg.dims != 3 {
            return Err(Error::Config(format!(
                "latent upsampler: dims {}",
                cfg.dims
            )));
        }
        if cfg.dims == 2 && cfg.mode.conv3d() {
            return Err(Error::Config(
                "latent upsampler: dims 2 takes spatial upsampling only".into(),
            ));
        }
        let kt = if cfg.dims == 3 { 3 } else { 1 };
        let blocks = |stage: &str| -> Result<Vec<ResBlock<B>>> {
            (0..cfg.num_blocks_per_stage)
                .map(|i| {
                    let k = format!("{stage}.{i}");
                    Ok(ResBlock {
                        conv1: load_conv(be, src, &format!("{k}.conv1"), m, m, kt)?,
                        norm1: load_norm(be, src, &format!("{k}.norm1"), m)?,
                        conv2: load_conv(be, src, &format!("{k}.conv2"), m, m, kt)?,
                        norm2: load_norm(be, src, &format!("{k}.norm2"), m)?,
                    })
                })
                .collect()
        };
        let (st, sh, sw) = cfg.mode.shuffle();
        let upsampler = load_conv(
            be,
            src,
            cfg.mode.conv_key(),
            st * sh * sw * m,
            m,
            if cfg.mode.conv3d() { 3 } else { 1 },
        )?;
        let blur = match cfg.mode {
            UpsampleMode::Rational { den, .. } => {
                // The checkpoint carries the binomial kernel as a buffer.
                let k = src.get("upsampler.blur_down.kernel", &[1, 1, BLUR_K, BLUR_K])?;
                if den > 1 {
                    let w: Vec<f32> = (0..m).flat_map(|_| k.iter().copied()).collect();
                    Some(be.weight(&w, m, BLUR_K * BLUR_K))
                } else {
                    None
                }
            }
            _ => None,
        };
        Ok(Self {
            initial_conv: load_conv(be, src, "initial_conv", m, c, kt)?,
            initial_norm: load_norm(be, src, "initial_norm", m)?,
            res_blocks: blocks("res_blocks")?,
            upsampler,
            blur,
            post_blocks: blocks("post_upsample_res_blocks")?,
            final_conv: load_conv(be, src, "final_conv", c, m, kt)?,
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

    /// `act(GroupNorm32(x))`, per frame when `dims` is 2.
    fn norm(&self, be: &B, x: &Vol<B>, n: &Norm<B>, act: Act) -> Vol<B> {
        let out = be.alloc(x.len());
        let per_frame = self.cfg.dims == 2;
        be.group_norm(
            &x.buf,
            x.c,
            x.t,
            x.h * x.w,
            GN_GROUPS,
            per_frame,
            &n.w,
            &n.b,
            GN_EPS,
            act,
            &out,
        );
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
        let h = self.norm(
            be,
            &self.conv(be, x, &self.initial_conv),
            &self.initial_norm,
            Act::Silu,
        );
        self.res_blocks
            .iter()
            .fold(h, |h, r| self.res_block(be, h, r))
    }

    /// The upsampler block: `[mid, F, H, W]` → `[mid, F', H', W']`.
    pub fn upsample(&self, be: &B, h: &Vol<B>) -> Vol<B> {
        let u = self.conv(be, h, &self.upsampler);
        let m = self.cfg.mid_channels;
        let (st, sh, sw) = self.cfg.mode.shuffle();
        let skip = usize::from(st == 2);
        let (ot, oh, ow) = (u.t * st - skip, u.h * sh, u.w * sw);
        let s = be.alloc(m * ot * oh * ow);
        be.depth_to_space3d(&u.buf, m, u.t, u.h, u.w, (st, sh, sw), skip, &s);
        drop(u);
        let v = Vol {
            buf: s,
            c: m,
            t: ot,
            h: oh,
            w: ow,
        };
        let Some(blur) = &self.blur else { return v };
        let UpsampleMode::Rational { den, .. } = self.cfg.mode else {
            unreachable!("a blur belongs to the rational resampler")
        };
        let p = BLUR_K / 2;
        let shape = Conv3dShape {
            cin: m,
            cout: m,
            groups: m,
            t: v.t,
            h: v.h,
            w: v.w,
            k: (1, BLUR_K, BLUR_K),
            stride: (1, den, den),
            pad_t: (0, 0),
            pad_h: (p, p),
            pad_w: (p, p),
            spatial_pad: Pad::Zero,
        };
        let (bt, bh, bw) = shape.out_dims();
        let out = be.alloc(shape.out_len());
        be.conv3d(&v.buf, &shape, blur, None, ConvEpilogue::None, &out);
        Vol {
            buf: out,
            c: m,
            t: bt,
            h: bh,
            w: bw,
        }
    }

    /// Denormalised latents `[in_channels, F, H, W]` → `[in_channels,
    /// mode.out_dims(F, H, W)]`.
    pub fn forward(&self, be: &B, x: &Vol<B>) -> Result<Vol<B>> {
        if x.c != self.cfg.in_channels {
            return Err(Error::Config(format!(
                "latent upsampler takes {} channels, got {}",
                self.cfg.in_channels, x.c
            )));
        }
        let h = self.pre(be, x);
        let h2 = self.upsample(be, &h);
        drop(h);
        let h = self
            .post_blocks
            .iter()
            .fold(h2, |h, r| self.res_block(be, h, r));
        Ok(self.conv(be, &h, &self.final_conv))
    }
}
