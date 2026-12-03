//! LTX-2.5's vocoder (`LTX2VocoderWithBWE`, diffusers 0.43.0): stereo mel
//! `[2, frames, mel]` → 16 kHz waveform (a BigVGAN-style generator with
//! anti-aliased SnakeBeta activations), then bandwidth extension to 48 kHz:
//! a causal STFT + log-mel of that waveform drives a second generator whose
//! output is added to a Hann-sinc ×3 resampling of the 16 kHz waveform and
//! clamped to `[−1, 1]`.
//!
//! Every step runs on the backend. The STFT is a strided `conv1d` with the
//! checkpoint's `forward_basis` (one group per audio channel), the magnitude
//! [`Backend::stft_magnitude`], the mel projection a `k = 1` `conv1d` with
//! `mel_basis`, then [`Backend::log_clamp`]. The anti-aliasing filters are
//! the checkpoint's own (persistent buffers, bf16 in the release); the
//! resampler's filter is not stored and is computed here as diffusers does.

use ltx_core::{
    Error, Result,
    backend::{Backend, Conv1dShape, ConvEpilogue, ConvT1dShape, Snake},
    weights::{Manifest, WeightSource},
};

/// The final activation of a generator (`final_act_fn`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinalAct {
    None,
    Tanh,
    Clamp,
}

/// One `LTX2Vocoder` (snakebeta + anti-aliasing: the only kind LTX-2.5 ships).
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratorConfig {
    pub in_channels: usize,
    pub hidden_channels: usize,
    pub out_channels: usize,
    pub upsample_kernel_sizes: Vec<usize>,
    pub upsample_factors: Vec<usize>,
    pub resnet_kernel_sizes: Vec<usize>,
    pub resnet_dilations: Vec<Vec<usize>>,
    pub antialias_ratio: usize,
    pub antialias_kernel_size: usize,
    pub final_act: FinalAct,
    pub final_bias: bool,
}

impl GeneratorConfig {
    pub fn total_upsample(&self) -> usize {
        self.upsample_factors.iter().product()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VocoderConfig {
    pub vocoder: GeneratorConfig,
    pub bwe: GeneratorConfig,
    pub filter_length: usize,
    pub hop_length: usize,
    pub window_length: usize,
    pub num_mel_channels: usize,
    pub input_sampling_rate: usize,
    pub output_sampling_rate: usize,
}

impl VocoderConfig {
    /// `vocoder/config.json` of `Lightricks/LTX-2.5-Diffusers`.
    pub fn ltx25() -> Self {
        let res = |hidden, k: &[usize], f: &[usize]| GeneratorConfig {
            in_channels: 128,
            hidden_channels: hidden,
            out_channels: 2,
            upsample_kernel_sizes: k.to_vec(),
            upsample_factors: f.to_vec(),
            resnet_kernel_sizes: vec![3, 7, 11],
            resnet_dilations: vec![vec![1, 3, 5]; 3],
            antialias_ratio: 2,
            antialias_kernel_size: 12,
            final_act: FinalAct::None,
            final_bias: false,
        };
        Self {
            vocoder: res(1536, &[11, 4, 4, 4, 4, 4], &[5, 2, 2, 2, 2, 2]),
            bwe: res(512, &[12, 11, 4, 4, 4], &[6, 5, 2, 2, 2]),
            filter_length: 512,
            hop_length: 80,
            window_length: 512,
            num_mel_channels: 64,
            input_sampling_rate: 16000,
            output_sampling_rate: 48000,
        }
    }
    /// The parity fixture's (`scripts/reference/fixtures_audio.py`): mel 16
    /// per channel (the tiny audio VAE's), hop 12 so the 16 kHz waveform
    /// needs the reference's padding to a whole hop.
    pub fn tiny() -> Self {
        let res = |k: &[usize], f: &[usize]| GeneratorConfig {
            in_channels: 32,
            hidden_channels: 32,
            out_channels: 2,
            upsample_kernel_sizes: k.to_vec(),
            upsample_factors: f.to_vec(),
            resnet_kernel_sizes: vec![3, 7, 11],
            resnet_dilations: vec![vec![1, 3, 5]; 3],
            antialias_ratio: 2,
            antialias_kernel_size: 12,
            final_act: FinalAct::None,
            final_bias: false,
        };
        Self {
            vocoder: res(&[11, 4], &[5, 2]),
            bwe: res(&[12, 7, 4], &[6, 3, 2]),
            filter_length: 32,
            hop_length: 12,
            window_length: 32,
            num_mel_channels: 16,
            input_sampling_rate: 16000,
            output_sampling_rate: 48000,
        }
    }
    pub fn n_freqs(&self) -> usize {
        self.filter_length / 2 + 1
    }
    /// The resampler's ratio (`output_sampling_rate // input_sampling_rate`).
    pub fn ratio(&self) -> usize {
        self.output_sampling_rate / self.input_sampling_rate
    }
    /// Output samples per channel for `frames` mel frames.
    pub fn output_samples(&self, frames: usize) -> usize {
        frames * self.vocoder.total_upsample() * self.output_sampling_rate
            / self.input_sampling_rate
    }
    fn validate(&self) -> Result<()> {
        let ch = self.vocoder.out_channels;
        if self.bwe.in_channels != ch * self.num_mel_channels || self.bwe.out_channels != ch {
            return Err(Error::Msg(format!(
                "the BWE generator takes {} channels and gives {}, expected {} and {ch}",
                self.bwe.in_channels,
                self.bwe.out_channels,
                ch * self.num_mel_channels
            )));
        }
        if self.bwe.total_upsample() != self.hop_length * self.ratio() {
            return Err(Error::Msg(format!(
                "BWE upsampling {} is not hop {} × ratio {}",
                self.bwe.total_upsample(),
                self.hop_length,
                self.ratio()
            )));
        }
        for g in [&self.vocoder, &self.bwe] {
            let k = g.antialias_kernel_size;
            let r = g.antialias_ratio;
            let pad = k / r - 1;
            if pad * r + (k - r) / 2 != pad * r + (k - r + 1) / 2 {
                return Err(Error::Msg(
                    "anti-aliasing filters with an asymmetric crop are not supported".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Every Diffusers key and its shape.
pub fn manifest(cfg: &VocoderConfig) -> Manifest {
    let mut m = Manifest::new();
    for (p, g) in [("vocoder", &cfg.vocoder), ("bwe_generator", &cfg.bwe)] {
        generator_manifest(&mut m, p, g);
    }
    let nf = cfg.n_freqs();
    m.push(("mel_stft.mel_basis".into(), vec![cfg.num_mel_channels, nf]));
    m.push((
        "mel_stft.stft_fn.forward_basis".into(),
        vec![2 * nf, 1, cfg.filter_length],
    ));
    m
}

fn act_manifest(m: &mut Manifest, key: &str, c: usize, k: usize) {
    m.push((format!("{key}.act.alpha"), vec![c]));
    m.push((format!("{key}.act.beta"), vec![c]));
    m.push((format!("{key}.upsample.filter"), vec![1, 1, k]));
    m.push((format!("{key}.downsample.filter"), vec![1, 1, k]));
}

fn generator_manifest(m: &mut Manifest, p: &str, g: &GeneratorConfig) {
    let h = g.hidden_channels;
    let ak = g.antialias_kernel_size;
    m.push((format!("{p}.conv_in.weight"), vec![h, g.in_channels, 7]));
    m.push((format!("{p}.conv_in.bias"), vec![h]));
    let mut c = h;
    let nk = g.resnet_kernel_sizes.len();
    for (i, &k) in g.upsample_kernel_sizes.iter().enumerate() {
        m.push((format!("{p}.upsamplers.{i}.weight"), vec![c, c / 2, k]));
        m.push((format!("{p}.upsamplers.{i}.bias"), vec![c / 2]));
        c /= 2;
        for (j, (&rk, dil)) in g
            .resnet_kernel_sizes
            .iter()
            .zip(&g.resnet_dilations)
            .enumerate()
        {
            let r = format!("{p}.resnets.{}", i * nk + j);
            for d in 0..dil.len() {
                for s in ["convs1", "convs2"] {
                    m.push((format!("{r}.{s}.{d}.weight"), vec![c, c, rk]));
                    m.push((format!("{r}.{s}.{d}.bias"), vec![c]));
                }
                act_manifest(m, &format!("{r}.acts1.{d}"), c, ak);
                act_manifest(m, &format!("{r}.acts2.{d}"), c, ak);
            }
        }
    }
    act_manifest(m, &format!("{p}.act_out"), c, ak);
    m.push((format!("{p}.conv_out.weight"), vec![g.out_channels, c, 7]));
    if g.final_bias {
        m.push((format!("{p}.conv_out.bias"), vec![g.out_channels]));
    }
}

struct Conv<B: Backend> {
    w: B::Weight,
    b: Option<B::Buf>,
    k: usize,
}

fn conv<B: Backend>(
    be: &B,
    src: &dyn WeightSource,
    key: &str,
    cout: usize,
    cin: usize,
    k: usize,
    bias: bool,
) -> Result<Conv<B>> {
    let w = src.get(&format!("{key}.weight"), &[cout, cin, k])?;
    Ok(Conv {
        w: be.weight(&w, cout, cin * k),
        b: if bias {
            Some(be.upload(&src.get(&format!("{key}.bias"), &[cout])?))
        } else {
            None
        },
        k,
    })
}

/// A depthwise `[c, k]` weight repeating one filter, times `gain`.
fn depthwise<B: Backend>(be: &B, filter: &[f32], c: usize, gain: f32) -> B::Weight {
    let w: Vec<f32> = (0..c)
        .flat_map(|_| filter.iter().map(move |v| v * gain))
        .collect();
    be.weight(&w, c, filter.len())
}

/// `AntiAliasAct1d(SnakeBeta)`.
struct AaAct<B: Backend> {
    alpha: B::Buf,
    beta: B::Buf,
    /// The upsample filter × ratio (`UpSample1d` multiplies its output).
    up: B::Weight,
    down: B::Weight,
}

fn aa_act<B: Backend>(
    be: &B,
    src: &dyn WeightSource,
    key: &str,
    c: usize,
    g: &GeneratorConfig,
) -> Result<AaAct<B>> {
    let k = g.antialias_kernel_size;
    let up = src.get(&format!("{key}.upsample.filter"), &[1, 1, k])?;
    let down = src.get(&format!("{key}.downsample.filter"), &[1, 1, k])?;
    Ok(AaAct {
        alpha: be.upload(&src.get(&format!("{key}.act.alpha"), &[c])?),
        beta: be.upload(&src.get(&format!("{key}.act.beta"), &[c])?),
        up: depthwise(be, &up, c, g.antialias_ratio as f32),
        down: depthwise(be, &down, c, 1.0),
    })
}

struct ResBlock<B: Backend> {
    /// `(act1, conv1, dilation, act2, conv2)` per dilation.
    units: Vec<(AaAct<B>, Conv<B>, usize, AaAct<B>, Conv<B>)>,
}

/// One `LTX2Vocoder`.
pub struct Generator<B: Backend> {
    pub cfg: GeneratorConfig,
    conv_in: Conv<B>,
    ups: Vec<(Conv<B>, usize)>,
    resnets: Vec<ResBlock<B>>,
    act_out: AaAct<B>,
    conv_out: Conv<B>,
}

impl<B: Backend> Generator<B> {
    pub fn load(be: &B, cfg: GeneratorConfig, src: &dyn WeightSource, p: &str) -> Result<Self> {
        let h = cfg.hidden_channels;
        let conv_in = conv(
            be,
            src,
            &format!("{p}.conv_in"),
            h,
            cfg.in_channels,
            7,
            true,
        )?;
        let mut ups = Vec::new();
        let mut resnets = Vec::new();
        let mut c = h;
        let nk = cfg.resnet_kernel_sizes.len();
        for (i, (&k, &f)) in cfg
            .upsample_kernel_sizes
            .iter()
            .zip(&cfg.upsample_factors)
            .enumerate()
        {
            // ConvTranspose1d weight `[cin, cout, k]` as stored.
            let key = format!("{p}.upsamplers.{i}");
            let w = src.get(&format!("{key}.weight"), &[c, c / 2, k])?;
            let b = src.get(&format!("{key}.bias"), &[c / 2])?;
            ups.push((
                Conv {
                    w: be.weight(&w, c, c / 2 * k),
                    b: Some(be.upload(&b)),
                    k,
                },
                f,
            ));
            c /= 2;
            for (j, (&rk, dil)) in cfg
                .resnet_kernel_sizes
                .iter()
                .zip(&cfg.resnet_dilations)
                .enumerate()
            {
                let r = format!("{p}.resnets.{}", i * nk + j);
                let mut units = Vec::new();
                for (d, &dl) in dil.iter().enumerate() {
                    units.push((
                        aa_act(be, src, &format!("{r}.acts1.{d}"), c, &cfg)?,
                        conv(be, src, &format!("{r}.convs1.{d}"), c, c, rk, true)?,
                        dl,
                        aa_act(be, src, &format!("{r}.acts2.{d}"), c, &cfg)?,
                        conv(be, src, &format!("{r}.convs2.{d}"), c, c, rk, true)?,
                    ));
                }
                resnets.push(ResBlock { units });
            }
        }
        let act_out = aa_act(be, src, &format!("{p}.act_out"), c, &cfg)?;
        let conv_out = conv(
            be,
            src,
            &format!("{p}.conv_out"),
            cfg.out_channels,
            c,
            7,
            cfg.final_bias,
        )?;
        Ok(Self {
            cfg,
            conv_in,
            ups,
            resnets,
            act_out,
            conv_out,
        })
    }

    /// A stride-1 conv with "same" padding (`dilation · (k − 1) / 2` each side).
    fn same(
        be: &B,
        x: &B::Buf,
        cv: &Conv<B>,
        cin: usize,
        cout: usize,
        len: usize,
        dilation: usize,
        ep: ConvEpilogue<'_, B::Buf>,
    ) -> B::Buf {
        let p = dilation * (cv.k - 1) / 2;
        let s = Conv1dShape {
            cin,
            cout,
            groups: 1,
            len,
            k: cv.k,
            stride: 1,
            dilation,
            pad: (p, p),
        };
        let out = be.alloc(s.out_len());
        be.conv1d(x, &s, &cv.w, cv.b.as_ref(), ep, &out);
        out
    }

    /// `AntiAliasAct1d`: replicate pad, ×2 Kaiser-sinc upsample (the
    /// transposed conv's `pad` is the reference's symmetric crop), SnakeBeta,
    /// replicate pad, ×2 decimating low-pass.
    fn activation(&self, be: &B, x: &B::Buf, c: usize, len: usize, a: &AaAct<B>) -> B::Buf {
        let k = self.cfg.antialias_kernel_size;
        let r = self.cfg.antialias_ratio;
        let pad = k / r - 1;
        let crop = pad * r + (k - r) / 2;
        let padded = be.alloc(c * (len + 2 * pad));
        be.replicate_pad1d(x, c, len, pad, pad, &padded);
        let ts = ConvT1dShape {
            cin: c,
            cout: c,
            groups: c,
            len: len + 2 * pad,
            k,
            stride: r,
            pad: crop,
        };
        let up_len = ts.out_len_1d();
        let up = be.alloc(c * up_len);
        be.conv_transpose1d(&padded, &ts, &a.up, None, &up);
        be.snake(
            &up,
            c,
            up_len,
            Snake::AlphaBeta {
                alpha: &a.alpha,
                beta: &a.beta,
            },
        );
        let (dl, dr) = (k / 2 + k % 2 - 1, k / 2);
        let dp = be.alloc(c * (up_len + dl + dr));
        be.replicate_pad1d(&up, c, up_len, dl, dr, &dp);
        let ds = Conv1dShape {
            cin: c,
            cout: c,
            groups: c,
            len: up_len + dl + dr,
            k,
            stride: r,
            dilation: 1,
            pad: (0, 0),
        };
        let out = be.alloc(ds.out_len());
        be.conv1d(&dp, &ds, &a.down, None, ConvEpilogue::None, &out);
        debug_assert_eq!(ds.out_len_1d(), len);
        out
    }

    /// `[in_channels, len]` → `[out_channels, len · total_upsample]`.
    pub fn forward(&self, be: &B, x: &B::Buf, len: usize) -> (B::Buf, usize) {
        let cfg = &self.cfg;
        let mut c = cfg.hidden_channels;
        let mut n = len;
        let mut cur = Self::same(
            be,
            x,
            &self.conv_in,
            cfg.in_channels,
            c,
            n,
            1,
            ConvEpilogue::None,
        );
        let nk = cfg.resnet_kernel_sizes.len();
        for (i, (up, stride)) in self.ups.iter().enumerate() {
            let ts = ConvT1dShape {
                cin: c,
                cout: c / 2,
                groups: 1,
                len: n,
                k: up.k,
                stride: *stride,
                pad: (up.k - stride) / 2,
            };
            let y = be.alloc(ts.out_len());
            be.conv_transpose1d(&cur, &ts, &up.w, up.b.as_ref(), &y);
            c /= 2;
            n = ts.out_len_1d();
            let mut sum: Option<B::Buf> = None;
            for j in 0..nk {
                let blk = &self.resnets[i * nk + j];
                let mut h: Option<B::Buf> = None;
                for (a1, c1, dil, a2, c2) in &blk.units {
                    let xin = h.as_ref().unwrap_or(&y);
                    let t = self.activation(be, xin, c, n, a1);
                    let t = Self::same(be, &t, c1, c, c, n, *dil, ConvEpilogue::None);
                    let t = self.activation(be, &t, c, n, a2);
                    h = Some(Self::same(be, &t, c2, c, c, n, 1, ConvEpilogue::Add(xin)));
                }
                let h = h.unwrap_or_else(|| {
                    let b = be.alloc(c * n);
                    be.copy(&y, 0, &b, 0, c * n);
                    b
                });
                match &sum {
                    None => sum = Some(h),
                    Some(s) => be.axpby(s, 0, 1.0, &h, 0, 1.0, c * n),
                }
            }
            cur = sum.unwrap();
            be.axpby(&cur, 0, 1.0 / nk as f32, &cur, 0, 0.0, c * n);
        }
        let a = self.activation(be, &cur, c, n, &self.act_out);
        let out = Self::same(
            be,
            &a,
            &self.conv_out,
            c,
            cfg.out_channels,
            n,
            1,
            ConvEpilogue::None,
        );
        let total = cfg.out_channels * n;
        match cfg.final_act {
            FinalAct::None => {}
            FinalAct::Tanh => be.tanh_clamp(&out, total, 1.0),
            FinalAct::Clamp => be.clamp(&out, total, -1.0, 1.0),
        }
        (out, n)
    }
}

/// `UpSample1d(window_type="hann")`: the filter (×ratio folded in) and its
/// replicate pad / crop.
pub struct HannResampler {
    pub ratio: usize,
    /// `ceil(6 / 0.99)`: replicate padding on each side.
    pub pad: usize,
    pub filter: Vec<f32>,
    /// The kept samples start at `pad_left`; the transposed conv crops
    /// `pad_right` from both ends, so they start at `pad_left − pad_right`.
    pub pad_left: usize,
    pub pad_right: usize,
}

impl HannResampler {
    pub fn new(ratio: usize) -> Self {
        let rolloff = 0.99f32;
        let lowpass_width = 6.0f32;
        let width = (lowpass_width as f64 / rolloff as f64).ceil() as usize;
        let k = 2 * width * ratio + 1;
        let pi = std::f32::consts::PI;
        let filter = (0..k)
            .map(|i| {
                let t = (i as f32 / ratio as f32 - width as f32) * rolloff;
                let tc = t.clamp(-lowpass_width, lowpass_width);
                let w = (tc * pi / lowpass_width / 2.0).cos();
                let sinc = if t == 0.0 {
                    1.0
                } else {
                    (pi * t).sin() / (pi * t)
                };
                // `sinc · window · rolloff / ratio`, then the forward's `ratio ·`.
                sinc * (w * w) * rolloff / ratio as f32 * ratio as f32
            })
            .collect();
        Self {
            ratio,
            pad: width,
            filter,
            pad_left: 2 * width * ratio,
            pad_right: k - ratio,
        }
    }
}

/// `LTX2VocoderWithBWE`.
pub struct Vocoder<B: Backend> {
    pub cfg: VocoderConfig,
    pub vocoder: Generator<B>,
    pub bwe: Generator<B>,
    /// `forward_basis` repeated per audio channel: `[ch · 2·n_freqs, filter_length]`.
    stft: B::Weight,
    /// `mel_basis` repeated per audio channel: `[ch · n_mel, n_freqs]`.
    mel: B::Weight,
    resampler: HannResampler,
    resample_w: B::Weight,
}

impl<B: Backend> Vocoder<B> {
    pub fn load(be: &B, cfg: VocoderConfig, src: &dyn WeightSource) -> Result<Self> {
        cfg.validate()?;
        let ch = cfg.vocoder.out_channels;
        let nf = cfg.n_freqs();
        let fl = cfg.filter_length;
        let basis = src.get("mel_stft.stft_fn.forward_basis", &[2 * nf, 1, fl])?;
        let mel = src.get("mel_stft.mel_basis", &[cfg.num_mel_channels, nf])?;
        let rep = |v: &[f32]| -> Vec<f32> { (0..ch).flat_map(|_| v.iter().copied()).collect() };
        let resampler = HannResampler::new(cfg.ratio());
        Ok(Self {
            vocoder: Generator::load(be, cfg.vocoder.clone(), src, "vocoder")?,
            bwe: Generator::load(be, cfg.bwe.clone(), src, "bwe_generator")?,
            stft: be.weight(&rep(&basis), ch * 2 * nf, fl),
            mel: be.weight(&rep(&mel), ch * cfg.num_mel_channels, nf),
            resample_w: depthwise(be, &resampler.filter, ch, 1.0),
            resampler,
            cfg,
        })
    }

    /// Mel `[ch, frames, mel]` (the audio VAE's output) → the generator's
    /// input `[ch · mel, frames]` (`transpose(2, 3).flatten(1, 2)`).
    pub fn mel_to_channels(&self, be: &B, mel: &B::Buf, frames: usize) -> B::Buf {
        let ch = self.cfg.vocoder.out_channels;
        let m = self.cfg.vocoder.in_channels / ch;
        let out = be.alloc(ch * m * frames);
        let tmp = if ch > 1 {
            Some(be.alloc(m * frames))
        } else {
            None
        };
        for c in 0..ch {
            // Rows `c·frames + t` of width `m` → `[m, 1, 1, frames]`.
            let dst = if c == 0 { &out } else { tmp.as_ref().unwrap() };
            be.unpatchify(mel, c * frames, m, 0, m, 1, 1, frames, (1, 1, 1), dst);
            if c > 0 {
                be.copy(dst, 0, &out, c * m * frames, m * frames);
            }
        }
        out
    }

    /// Stage 1: mel `[ch, frames, mel]` → 16 kHz waveform `[ch, n]`.
    pub fn stage1(&self, be: &B, mel: &B::Buf, frames: usize) -> (B::Buf, usize) {
        let x = self.mel_to_channels(be, mel, frames);
        self.vocoder.forward(be, &x, frames)
    }

    /// `MelSTFT` of a waveform `[ch, n]` whose length is a whole number of
    /// hops: log-mel `[ch, n_mel, n / hop]`.
    pub fn log_mel(&self, be: &B, wave: &B::Buf, n: usize) -> (B::Buf, usize) {
        let cfg = &self.cfg;
        let ch = cfg.vocoder.out_channels;
        let nf = cfg.n_freqs();
        let s = Conv1dShape {
            cin: ch,
            cout: ch * 2 * nf,
            groups: ch,
            len: n,
            k: cfg.filter_length,
            stride: cfg.hop_length,
            dilation: 1,
            pad: (cfg.window_length.saturating_sub(cfg.hop_length), 0),
        };
        let frames = s.out_len_1d();
        let spec = be.alloc(s.out_len());
        be.conv1d(wave, &s, &self.stft, None, ConvEpilogue::None, &spec);
        let mag = be.alloc(ch * nf * frames);
        be.stft_magnitude(&spec, ch, nf, frames, &mag);
        let ms = Conv1dShape {
            cin: ch * nf,
            cout: ch * cfg.num_mel_channels,
            groups: ch,
            len: frames,
            k: 1,
            stride: 1,
            dilation: 1,
            pad: (0, 0),
        };
        let mel = be.alloc(ms.out_len());
        be.conv1d(&mag, &ms, &self.mel, None, ConvEpilogue::None, &mel);
        be.log_clamp(&mel, ms.out_len(), 1e-5);
        (mel, frames)
    }

    /// Mel `[ch, frames, mel]` → 48 kHz waveform `[ch, output_samples(frames)]`
    /// in `[−1, 1]`.
    pub fn forward(&self, be: &B, mel: &B::Buf, frames: usize) -> (B::Buf, usize) {
        let cfg = &self.cfg;
        let ch = cfg.vocoder.out_channels;
        let (wave, n) = self.stage1(be, mel, frames);
        // Zero-pad to a whole hop.
        let hop = cfg.hop_length;
        let np = n.div_ceil(hop) * hop;
        let x = if np == n {
            wave
        } else {
            let x = be.alloc(ch * np);
            for c in 0..ch {
                be.copy(&wave, c * n, &x, c * np, n);
            }
            x
        };
        let (lm, mf) = self.log_mel(be, &x, np);
        let (res, rn) = self.bwe.forward(be, &lm, mf);
        let r = cfg.ratio();
        debug_assert_eq!(rn, np * r);
        // Skip: Hann-sinc resampling of the padded 16 kHz waveform.
        let rs = &self.resampler;
        let padded = be.alloc(ch * (np + 2 * rs.pad));
        be.replicate_pad1d(&x, ch, np, rs.pad, rs.pad, &padded);
        let ts = ConvT1dShape {
            cin: ch,
            cout: ch,
            groups: ch,
            len: np + 2 * rs.pad,
            k: rs.filter.len(),
            stride: r,
            pad: rs.pad_right,
        };
        let sl = ts.out_len_1d();
        let skip = be.alloc(ts.out_len());
        be.conv_transpose1d(&padded, &ts, &self.resample_w, None, &skip);
        let off = rs.pad_left - rs.pad_right;
        debug_assert!(off + rn <= sl);
        for c in 0..ch {
            be.axpby(&res, c * rn, 1.0, &skip, c * sl + off, 1.0, rn);
        }
        be.clamp(&res, ch * rn, -1.0, 1.0);
        let keep = n * cfg.output_sampling_rate / cfg.input_sampling_rate;
        if keep == rn {
            return (res, keep);
        }
        let out = be.alloc(ch * keep);
        for c in 0..ch {
            be.copy(&res, c * rn, &out, c * keep, keep);
        }
        (out, keep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ltx_core::weights::{Synthetic, missing};
    use ltx_cpu::Cpu;

    #[test]
    fn real_config_is_consistent() {
        let cfg = VocoderConfig::ltx25();
        cfg.validate().unwrap();
        assert_eq!(cfg.vocoder.total_upsample(), 160);
        assert_eq!(cfg.output_samples(500), 240_000);
        // The checkpoint holds 1227 tensors: the manifest plus the unused
        // `inverse_basis` (keys and shapes checked against the released
        // file's safetensors header on 2026-12-02).
        assert_eq!(manifest(&cfg).len(), 1226);
    }

    #[test]
    fn hann_resampler_filter() {
        let r = HannResampler::new(3);
        assert_eq!(
            (r.filter.len(), r.pad, r.pad_left, r.pad_right),
            (43, 7, 42, 40)
        );
        // Centre tap: sinc(0) · window(0) · rolloff.
        assert!((r.filter[21] - 0.99).abs() < 1e-6);
    }

    #[test]
    fn tiny_shapes() {
        let be = Cpu;
        let cfg = VocoderConfig::tiny();
        let src = Synthetic { seed: 5 };
        assert!(missing(&src, &manifest(&cfg)).is_empty());
        let v = Vocoder::load(&be, cfg.clone(), &src).unwrap();
        let frames = 9;
        let mel = be.upload(&vec![0.2; 2 * frames * 16]);
        let (out, n) = v.forward(&be, &mel, frames);
        assert_eq!(n, cfg.output_samples(frames));
        let w = be.download(&out);
        assert_eq!(w.len(), 2 * n);
        assert!(w.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
    }
}
