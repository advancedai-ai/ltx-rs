//! LTX-2.5's audio VAE decoder (`AutoencoderKLLTX2Audio`, diffusers 0.43.0):
//! packed audio latents `[L, C·M]` → stereo mel spectrogram `[2, 4L − 3,
//! mel_bins]`.
//!
//! The released VAE is a 2-D conv net over `[channels, time, mel]` with
//! per-pixel RMS norms (`norm_type="pixel"`), convolutions causal along time
//! (`causality_axis="height"`: 2 rows of zeros in front, 1 column either
//! side), no attention, and two nearest ×2 upsamples. The encoder is not
//! ported: the released recipe never encodes audio (it would only serve
//! audio conditioning).
//!
//! Upsampling: the reference upsamples, runs a causal 3×3 conv and drops the
//! first row. That equals a "same"-padded 3×3 conv over the upsampled input
//! ([`ConvShape::upsample`]) minus its *last* row. The decoder keeps that
//! trailing row instead of cropping each channel: everything after it is
//! causal along time (or per position), so a trailing row never reaches an
//! earlier one, and the final crop to `4L − 3` rows drops the extras of both
//! upsamples at once.

use ltx_core::{
    Error, Result,
    backend::{Act, Backend, Conv3dShape, ConvEpilogue, ConvShape, Pad},
    weights::{Manifest, WeightSource},
};

/// The latent downsampling of time and mel bins (`LATENT_DOWNSAMPLE_FACTOR`).
pub const LATENT_DOWNSAMPLE: usize = 4;

#[derive(Debug, Clone, PartialEq)]
pub struct AudioVaeConfig {
    pub base_channels: usize,
    pub output_channels: usize,
    pub ch_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub latent_channels: usize,
    pub mel_bins: usize,
    pub sample_rate: usize,
    pub mel_hop_length: usize,
    /// `LTX2AudioPixelNorm(eps=1e-6)`.
    pub norm_eps: f32,
}

impl AudioVaeConfig {
    /// `audio_vae/config.json` of `Lightricks/LTX-2.5-Diffusers`.
    pub fn ltx25() -> Self {
        Self {
            base_channels: 128,
            output_channels: 2,
            ch_mult: vec![1, 2, 4],
            num_res_blocks: 2,
            latent_channels: 8,
            mel_bins: 64,
            sample_rate: 16000,
            mel_hop_length: 160,
            norm_eps: 1e-6,
        }
    }
    /// The parity fixture's (`scripts/reference/fixtures_audio.py`): latent
    /// channels 4, mel bins 16, so packed latents are 16 wide.
    pub fn tiny() -> Self {
        Self {
            base_channels: 16,
            mel_bins: 16,
            latent_channels: 4,
            ..Self::ltx25()
        }
    }
    /// Mel bins of the latent (`mel_bins / 4`).
    pub fn latent_mel(&self) -> usize {
        self.mel_bins / LATENT_DOWNSAMPLE
    }
    /// Width of a packed latent row (`latent_channels · latent_mel`): the
    /// DiT's `audio_in_channels`, and the length of `latents_mean` / `_std`.
    pub fn packed_dim(&self) -> usize {
        self.latent_channels * self.latent_mel()
    }
    /// Mel frames decoded from `latent_frames` (causal: `4L − 3`).
    pub fn mel_frames(&self, latent_frames: usize) -> usize {
        (latent_frames * LATENT_DOWNSAMPLE)
            .saturating_sub(LATENT_DOWNSAMPLE - 1)
            .max(1)
    }
    fn validate(&self) -> Result<()> {
        if self.ch_mult.len() != 3 {
            return Err(Error::Msg(
                "the audio VAE decoder supports two upsamples (ch_mult of length 3) only".into(),
            ));
        }
        if self.packed_dim() != self.base_channels {
            return Err(Error::Msg(format!(
                "latents_mean has base_channels = {} entries but packed latents are {} wide",
                self.base_channels,
                self.packed_dim()
            )));
        }
        Ok(())
    }
}

/// `(key, in, out, shortcut)` of every decoder ResNet block, then the
/// upsample convs `(key, channels)`, in run order.
fn layout(cfg: &AudioVaeConfig) -> (Vec<(String, usize, usize)>, Vec<Option<(String, usize)>>) {
    let top = cfg.base_channels * cfg.ch_mult[cfg.ch_mult.len() - 1];
    let mut blocks = vec![
        ("decoder.mid.block_1".to_string(), top, top),
        ("decoder.mid.block_2".to_string(), top, top),
    ];
    let mut ups = vec![None, None];
    let mut cin = top;
    for level in (0..cfg.ch_mult.len()).rev() {
        let cout = cfg.base_channels * cfg.ch_mult[level];
        for i in 0..=cfg.num_res_blocks {
            blocks.push((format!("decoder.up.{level}.block.{i}"), cin, cout));
            ups.push(None);
            cin = cout;
        }
        if level != 0 {
            *ups.last_mut().unwrap() =
                Some((format!("decoder.up.{level}.upsample.conv.conv"), cout));
        }
    }
    (blocks, ups)
}

/// Every Diffusers key (decoder only) and its shape.
pub fn manifest(cfg: &AudioVaeConfig) -> Manifest {
    let mut m: Manifest = Vec::new();
    let mut conv = |key: &str, cout: usize, cin: usize, k: usize| {
        m.push((format!("{key}.weight"), vec![cout, cin, k, k]));
        m.push((format!("{key}.bias"), vec![cout]));
    };
    let top = cfg.base_channels * cfg.ch_mult[cfg.ch_mult.len() - 1];
    conv("decoder.conv_in.conv", top, cfg.latent_channels, 3);
    let (blocks, ups) = layout(cfg);
    for ((key, cin, cout), up) in blocks.iter().zip(&ups) {
        conv(&format!("{key}.conv1.conv"), *cout, *cin, 3);
        conv(&format!("{key}.conv2.conv"), *cout, *cout, 3);
        if cin != cout {
            conv(&format!("{key}.nin_shortcut.conv"), *cout, *cin, 1);
        }
        if let Some((k, c)) = up {
            conv(k, *c, *c, 3);
        }
    }
    conv(
        "decoder.conv_out.conv",
        cfg.output_channels,
        cfg.base_channels * cfg.ch_mult[0],
        3,
    );
    m.push(("latents_mean".into(), vec![cfg.base_channels]));
    m.push(("latents_std".into(), vec![cfg.base_channels]));
    m
}

struct Conv<B: Backend> {
    w: B::Weight,
    b: B::Buf,
    cin: usize,
    cout: usize,
    k: usize,
}

fn conv<B: Backend>(
    be: &B,
    src: &dyn WeightSource,
    key: &str,
    cout: usize,
    cin: usize,
    k: usize,
) -> Result<Conv<B>> {
    let w = src.get(&format!("{key}.weight"), &[cout, cin, k, k])?;
    Ok(Conv {
        w: be.weight(&w, cout, cin * k * k),
        b: be.upload(&src.get(&format!("{key}.bias"), &[cout])?),
        cin,
        cout,
        k,
    })
}

impl<B: Backend> Conv<B> {
    /// `LTX2AudioCausalConv2d` (causal along time) over `[cin, t, f]`.
    fn causal(
        &self,
        be: &B,
        x: &B::Buf,
        t: usize,
        f: usize,
        ep: ConvEpilogue<'_, B::Buf>,
    ) -> B::Buf {
        let p = self.k - 1;
        let s = Conv3dShape {
            cin: self.cin,
            cout: self.cout,
            groups: 1,
            t: 1,
            h: t,
            w: f,
            k: (1, self.k, self.k),
            stride: (1, 1, 1),
            pad_t: (0, 0),
            pad_h: (p, 0),
            pad_w: (p / 2, p - p / 2),
            spatial_pad: Pad::Zero,
        };
        let out = be.alloc(s.out_len());
        be.conv3d(x, &s, &self.w, Some(&self.b), ep, &out);
        out
    }
}

struct ResBlock<B: Backend> {
    conv1: Conv<B>,
    conv2: Conv<B>,
    nin: Option<Conv<B>>,
}

pub struct AudioVae<B: Backend> {
    pub cfg: AudioVaeConfig,
    /// `diag(latents_std)` and `latents_mean`: the denormalisation of packed
    /// rows is one `linear` with a bias.
    denorm: (B::Weight, B::Buf),
    conv_in: Conv<B>,
    blocks: Vec<ResBlock<B>>,
    ups: Vec<Option<Conv<B>>>,
    conv_out: Conv<B>,
}

impl<B: Backend> AudioVae<B> {
    pub fn load(be: &B, cfg: AudioVaeConfig, src: &dyn WeightSource) -> Result<Self> {
        cfg.validate()?;
        let n = cfg.base_channels;
        let mean = src.get("latents_mean", &[n])?;
        let std = src.get("latents_std", &[n])?;
        let mut diag = vec![0.0f32; n * n];
        for i in 0..n {
            diag[i * n + i] = std[i];
        }
        let top = cfg.base_channels * cfg.ch_mult[cfg.ch_mult.len() - 1];
        let conv_in = conv(be, src, "decoder.conv_in.conv", top, cfg.latent_channels, 3)?;
        let (layout_blocks, layout_ups) = layout(&cfg);
        let mut blocks = Vec::new();
        let mut ups = Vec::new();
        for ((key, cin, cout), up) in layout_blocks.iter().zip(&layout_ups) {
            blocks.push(ResBlock {
                conv1: conv(be, src, &format!("{key}.conv1.conv"), *cout, *cin, 3)?,
                conv2: conv(be, src, &format!("{key}.conv2.conv"), *cout, *cout, 3)?,
                nin: if cin != cout {
                    Some(conv(
                        be,
                        src,
                        &format!("{key}.nin_shortcut.conv"),
                        *cout,
                        *cin,
                        1,
                    )?)
                } else {
                    None
                },
            });
            ups.push(match up {
                Some((k, c)) => Some(conv(be, src, k, *c, *c, 3)?),
                None => None,
            });
        }
        let conv_out = conv(
            be,
            src,
            "decoder.conv_out.conv",
            cfg.output_channels,
            cfg.base_channels * cfg.ch_mult[0],
            3,
        )?;
        Ok(Self {
            denorm: (be.weight(&diag, n, n), be.upload(&mean)),
            cfg,
            conv_in,
            blocks,
            ups,
            conv_out,
        })
    }

    /// `_denormalize_audio_latents` + `_unpack_audio_latents`: packed rows
    /// `[frames, C·M]` (the DiT's audio output) → latents `[C, frames, M]`.
    pub fn unpack(&self, be: &B, packed: &B::Buf, frames: usize) -> B::Buf {
        let (c, m) = (self.cfg.latent_channels, self.cfg.latent_mel());
        let n = c * m;
        let den = be.alloc(frames * n);
        be.linear(
            packed,
            0,
            frames,
            &self.denorm.0,
            Some(&self.denorm.1),
            Act::None,
            &den,
            0,
        );
        // Rows `l`, features `c·M + m` → `[C, 1, L, M]`: unpatchify with a
        // `(1, 1, M)` patch.
        let z = be.alloc(n * frames);
        be.unpatchify(&den, 0, n, 0, c, 1, frames, m, (1, 1, m), &z);
        z
    }

    /// Latents `[C, frames, M]` → mel `[output_channels, 4·frames − 3, mel_bins]`;
    /// returns the buffer and its mel frame count.
    pub fn decode(&self, be: &B, z: &B::Buf, frames: usize) -> (B::Buf, usize) {
        let cfg = &self.cfg;
        let eps = cfg.norm_eps;
        let (mut t, mut f) = (frames, cfg.latent_mel());
        let mut x = self.conv_in.causal(be, z, t, f, ConvEpilogue::None);
        for (blk, up) in self.blocks.iter().zip(&self.ups) {
            let (cin, cout) = (blk.conv1.cin, blk.conv1.cout);
            let n = t * f;
            let h = be.alloc(cin * n);
            be.pixel_norm(&x, cin, n, eps, Act::Silu, &h);
            let h = blk.conv1.causal(be, &h, t, f, ConvEpilogue::None);
            let h2 = be.alloc(cout * n);
            be.pixel_norm(&h, cout, n, eps, Act::Silu, &h2);
            let skip = match &blk.nin {
                Some(nin) => nin.causal(be, &x, t, f, ConvEpilogue::None),
                None => x,
            };
            x = blk.conv2.causal(be, &h2, t, f, ConvEpilogue::Add(&skip));
            if let Some(u) = up {
                // Nearest ×2 + 3×3 "same" conv; the trailing row is kept (see
                // the module docs).
                let s = ConvShape {
                    frames: 1,
                    cin_a: u.cin,
                    cin_b: 0,
                    cout: u.cout,
                    h: t,
                    w: f,
                    upsample: true,
                    k: 3,
                };
                let y = be.alloc(s.out_len());
                be.conv2d(&x, None, &s, &u.w, Some(&u.b), ConvEpilogue::None, &y);
                x = y;
                t *= 2;
                f *= 2;
            }
        }
        let c = self.conv_out.cin;
        let n = t * f;
        let h = be.alloc(c * n);
        be.pixel_norm(&x, c, n, eps, Act::Silu, &h);
        let y = self.conv_out.causal(be, &h, t, f, ConvEpilogue::None);
        debug_assert_eq!(f, cfg.mel_bins);
        let keep = cfg.mel_frames(frames);
        let oc = cfg.output_channels;
        if keep == t {
            return (y, keep);
        }
        let out = be.alloc(oc * keep * f);
        for ch in 0..oc {
            be.copy(&y, ch * t * f, &out, ch * keep * f, keep * f);
        }
        (out, keep)
    }

    /// The DiT's packed audio rows → mel `[output_channels, frames, mel_bins]`.
    pub fn decode_packed(&self, be: &B, packed: &B::Buf, frames: usize) -> (B::Buf, usize) {
        let z = self.unpack(be, packed, frames);
        self.decode(be, &z, frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ltx_core::weights::{Synthetic, missing};
    use ltx_cpu::Cpu;

    #[test]
    fn manifest_sizes() {
        let m = manifest(&AudioVaeConfig::ltx25());
        // 28 decoder convs plus mean / std; the checkpoint's other 44
        // tensors are the encoder's.
        assert_eq!(m.len(), 58);
        assert!(missing(&Synthetic { seed: 1 }, &m).is_empty());
    }

    #[test]
    fn tiny_shapes() {
        let be = Cpu;
        let cfg = AudioVaeConfig::tiny();
        let vae = AudioVae::load(&be, cfg.clone(), &Synthetic { seed: 3 }).unwrap();
        let frames = 5;
        let packed = be.upload(&vec![0.1; frames * cfg.packed_dim()]);
        let (mel, t) = vae.decode_packed(&be, &packed, frames);
        assert_eq!(t, 17);
        let v = be.download(&mel);
        assert_eq!(v.len(), 2 * 17 * 16);
        assert!(v.iter().all(|x| x.is_finite()));
    }
}

// ---- ltx audio encoder ----
//
// `AutoencoderKLLTX2Audio.encode` (`LTX2AudioEncoder`): log-mel `[2, T,
// mel_bins]` → the posterior's moments `[2·C, L, M]`; `latent_dist.mode()`
// is the mean, the first `C` channels. The same convs as the decoder
// (causal along time, pixel norms, no attention), `num_res_blocks` ResNet
// blocks per level, and a stride-2 3×3 downsample after every level but the
// last, padded 2 rows in front along time and 1 column after along mel
// (`LTX2AudioDownsample`, `causality_axis="height"`): `T → ⌊(T−1)/2⌋ + 1`
// twice, so `4L − 3` mel frames give `L` latent frames.

/// Every encoder key and its shape, plus `latents_mean` / `latents_std` (the
/// normalisation of the packed latents).
pub fn encoder_manifest(cfg: &AudioVaeConfig) -> Manifest {
    let mut m: Manifest = Vec::new();
    let mut conv = |key: &str, cout: usize, cin: usize, k: usize| {
        m.push((format!("{key}.weight"), vec![cout, cin, k, k]));
        m.push((format!("{key}.bias"), vec![cout]));
    };
    conv(
        "encoder.conv_in.conv",
        cfg.base_channels,
        cfg.output_channels,
        3,
    );
    let (blocks, downs) = encoder_layout(cfg);
    for ((key, cin, cout), down) in blocks.iter().zip(&downs) {
        conv(&format!("{key}.conv1.conv"), *cout, *cin, 3);
        conv(&format!("{key}.conv2.conv"), *cout, *cout, 3);
        if cin != cout {
            conv(&format!("{key}.nin_shortcut.conv"), *cout, *cin, 1);
        }
        if let Some((k, c)) = down {
            conv(k, *c, *c, 3);
        }
    }
    let top = cfg.base_channels * cfg.ch_mult[cfg.ch_mult.len() - 1];
    conv("encoder.conv_out.conv", 2 * cfg.latent_channels, top, 3);
    m.push(("latents_mean".into(), vec![cfg.base_channels]));
    m.push(("latents_std".into(), vec![cfg.base_channels]));
    m
}

/// `(key, in, out)` of every encoder ResNet block in run order, and the
/// downsample conv `(key, channels)` that follows it, if any.
fn encoder_layout(
    cfg: &AudioVaeConfig,
) -> (Vec<(String, usize, usize)>, Vec<Option<(String, usize)>>) {
    let (mut blocks, mut downs) = (Vec::new(), Vec::new());
    let mut cin = cfg.base_channels;
    let levels = cfg.ch_mult.len();
    for level in 0..levels {
        let cout = cfg.base_channels * cfg.ch_mult[level];
        for i in 0..cfg.num_res_blocks {
            blocks.push((format!("encoder.down.{level}.block.{i}"), cin, cout));
            downs.push(None);
            cin = cout;
        }
        if level != levels - 1 {
            *downs.last_mut().unwrap() =
                Some((format!("encoder.down.{level}.downsample.conv"), cout));
        }
    }
    let top = cin;
    blocks.push(("encoder.mid.block_1".into(), top, top));
    downs.push(None);
    blocks.push(("encoder.mid.block_2".into(), top, top));
    downs.push(None);
    (blocks, downs)
}

/// Latent frames the encoder makes from `mel_frames` (two stride-2
/// downsamples with 2 rows of causal padding: `⌊(T − 1)/2⌋ + 1` each).
pub fn encoded_frames(mel_frames: usize) -> usize {
    let d = |t: usize| (t.max(1) - 1) / 2 + 1;
    d(d(mel_frames))
}

/// The audio VAE's encoder (audio conditioning only; the released recipe
/// never encodes audio).
pub struct AudioEncoder<B: Backend> {
    pub cfg: AudioVaeConfig,
    conv_in: Conv<B>,
    blocks: Vec<ResBlock<B>>,
    downs: Vec<Option<Conv<B>>>,
    conv_out: Conv<B>,
    /// `latents_mean` / `latents_std` on the host, `[C·M]` (packed order).
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl<B: Backend> AudioEncoder<B> {
    pub fn load(be: &B, cfg: AudioVaeConfig, src: &dyn WeightSource) -> Result<Self> {
        cfg.validate()?;
        let n = cfg.base_channels;
        let mean = src.get("latents_mean", &[n])?;
        let std = src.get("latents_std", &[n])?;
        let conv_in = conv(
            be,
            src,
            "encoder.conv_in.conv",
            cfg.base_channels,
            cfg.output_channels,
            3,
        )?;
        let (layout_blocks, layout_downs) = encoder_layout(&cfg);
        let mut blocks = Vec::new();
        let mut downs = Vec::new();
        for ((key, cin, cout), down) in layout_blocks.iter().zip(&layout_downs) {
            blocks.push(ResBlock {
                conv1: conv(be, src, &format!("{key}.conv1.conv"), *cout, *cin, 3)?,
                conv2: conv(be, src, &format!("{key}.conv2.conv"), *cout, *cout, 3)?,
                nin: if cin != cout {
                    Some(conv(
                        be,
                        src,
                        &format!("{key}.nin_shortcut.conv"),
                        *cout,
                        *cin,
                        1,
                    )?)
                } else {
                    None
                },
            });
            downs.push(match down {
                Some((k, c)) => Some(conv(be, src, k, *c, *c, 3)?),
                None => None,
            });
        }
        let top = cfg.base_channels * cfg.ch_mult[cfg.ch_mult.len() - 1];
        let conv_out = conv(
            be,
            src,
            "encoder.conv_out.conv",
            2 * cfg.latent_channels,
            top,
            3,
        )?;
        Ok(Self {
            cfg,
            conv_in,
            blocks,
            downs,
            conv_out,
            mean,
            std,
        })
    }

    /// Log-mel `[output_channels, mel_frames, mel_bins]` → the posterior's
    /// moments `[2·C, L, M]` (mean channels first, then log-variance) and `L`.
    pub fn moments(&self, be: &B, mel: &B::Buf, mel_frames: usize) -> Result<(B::Buf, usize)> {
        let cfg = &self.cfg;
        if mel_frames == 0 {
            return Err(Error::Msg("audio encoder: no mel frames".into()));
        }
        let eps = cfg.norm_eps;
        let (mut t, mut f) = (mel_frames, cfg.mel_bins);
        let mut x = self.conv_in.causal(be, mel, t, f, ConvEpilogue::None);
        for (blk, down) in self.blocks.iter().zip(&self.downs) {
            let (cin, cout) = (blk.conv1.cin, blk.conv1.cout);
            let n = t * f;
            let h = be.alloc(cin * n);
            be.pixel_norm(&x, cin, n, eps, Act::Silu, &h);
            let h = blk.conv1.causal(be, &h, t, f, ConvEpilogue::None);
            let h2 = be.alloc(cout * n);
            be.pixel_norm(&h, cout, n, eps, Act::Silu, &h2);
            let skip = match &blk.nin {
                Some(nin) => nin.causal(be, &x, t, f, ConvEpilogue::None),
                None => x,
            };
            x = blk.conv2.causal(be, &h2, t, f, ConvEpilogue::Add(&skip));
            if let Some(d) = down {
                // `F.pad(x, (0, 1, 2, 0))` then a 3×3 stride-2 conv.
                let s = Conv3dShape {
                    cin: d.cin,
                    cout: d.cout,
                    groups: 1,
                    t: 1,
                    h: t,
                    w: f,
                    k: (1, 3, 3),
                    stride: (1, 2, 2),
                    pad_t: (0, 0),
                    pad_h: (2, 0),
                    pad_w: (0, 1),
                    spatial_pad: Pad::Zero,
                };
                let (_, nt, nf) = s.out_dims();
                let y = be.alloc(s.out_len());
                be.conv3d(&x, &s, &d.w, Some(&d.b), ConvEpilogue::None, &y);
                x = y;
                (t, f) = (nt, nf);
            }
        }
        let c = self.conv_out.cin;
        let n = t * f;
        let h = be.alloc(c * n);
        be.pixel_norm(&x, c, n, eps, Act::Silu, &h);
        let y = self.conv_out.causal(be, &h, t, f, ConvEpilogue::None);
        if f != cfg.latent_mel() || t != encoded_frames(mel_frames) {
            return Err(Error::Msg(format!(
                "audio encoder: [{t}, {f}] latents from {mel_frames} mel frames"
            )));
        }
        Ok((y, t))
    }

    /// `encode(mel).latent_dist.mode()`: the raw (denormalised) latents
    /// `[C, L, M]` on the host, and `L`.
    pub fn encode(&self, be: &B, mel: &B::Buf, mel_frames: usize) -> Result<(Vec<f32>, usize)> {
        let (y, l) = self.moments(be, mel, mel_frames)?;
        let n = self.cfg.latent_channels * l * self.cfg.latent_mel();
        Ok((be.download(&y)[..n].to_vec(), l))
    }

    /// `_pack_audio_latents` + `_normalize_audio_latents`: raw latents `[C,
    /// L, M]` → normalised packed rows `[L, C·M]`, what the DiT denoises.
    pub fn pack_normalize(&self, z: &[f32], frames: usize) -> Vec<f32> {
        pack_normalize(
            z,
            frames,
            self.cfg.latent_channels,
            self.cfg.latent_mel(),
            &self.mean,
            &self.std,
        )
    }
}

/// `_pack_audio_latents` (`[C, L, M]` → `[L, C·M]`, feature `c·M + m`) then
/// `(x − mean) / std` per feature, on the host.
pub fn pack_normalize(
    z: &[f32],
    frames: usize,
    c: usize,
    m: usize,
    mean: &[f32],
    std: &[f32],
) -> Vec<f32> {
    assert_eq!(z.len(), c * frames * m, "latents are [C, L, M]");
    let mut out = vec![0f32; frames * c * m];
    for l in 0..frames {
        for ci in 0..c {
            for mi in 0..m {
                let j = ci * m + mi;
                out[l * c * m + j] = (z[(ci * frames + l) * m + mi] - mean[j]) / std[j];
            }
        }
    }
    out
}

#[cfg(test)]
mod encoder_tests {
    use super::*;
    use ltx_core::weights::{Synthetic, missing};
    use ltx_cpu::Cpu;

    #[test]
    fn encoder_manifest_sizes() {
        // The checkpoint's 44 encoder tensors plus mean / std.
        let m = encoder_manifest(&AudioVaeConfig::ltx25());
        assert_eq!(m.len(), 46);
        assert!(missing(&Synthetic { seed: 1 }, &m).is_empty());
    }

    #[test]
    fn tiny_encoder_shapes() {
        let be = Cpu;
        let cfg = AudioVaeConfig::tiny();
        let enc = AudioEncoder::load(&be, cfg.clone(), &Synthetic { seed: 3 }).unwrap();
        for t in [1usize, 2, 17, 26] {
            let mel = be.upload(&vec![0.1; 2 * t * cfg.mel_bins]);
            let (z, l) = enc.encode(&be, &mel, t).unwrap();
            assert_eq!(l, encoded_frames(t));
            assert_eq!(z.len(), cfg.latent_channels * l * cfg.latent_mel());
            assert!(z.iter().all(|x| x.is_finite()));
        }
        assert_eq!(encoded_frames(17), 5);
    }
}
