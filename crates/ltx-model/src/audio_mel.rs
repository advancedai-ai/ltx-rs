//! The audio VAE encoder's front end on the host: a waveform → the log-mel
//! spectrogram `AutoencoderKLLTX2Audio.encode` takes.
//!
//! diffusers 0.43.0's LTX-2 pipelines never encode audio; the one place in
//! the library that does is the Echo modular pipeline's `_encode_audio`
//! (`modular_pipelines/echo/encoders.py`, the LTX-2 audio VAE), which
//! repeats ltx-core's `AudioProcessor`: stereo (mono duplicated, extra
//! channels dropped), `torchaudio.functional.resample` to the VAE's rate
//! (Hann-windowed sinc, 6 zero crossings, roll-off 0.99), a magnitude
//! STFT (`n_fft = win = 1024`, the VAE's hop, periodic Hann window,
//! centred with reflect padding), the Slaney-normalised Slaney-scale mel
//! filterbank over `[0, rate/2]`, then `log(max(mel, 1e-5))`. Echo's crop of
//! waveforms longer than 9.62 s to their loudest window is memory-slot
//! policy, not the encoder's, and is not ported.
//!
//! Everything here is f64 arithmetic rounded to f32 where torchaudio keeps
//! f32 (the resampling kernel, the filterbank); the parity test holds the
//! result to torchaudio's within 2e-3.

use std::f64::consts::PI;

/// `n_fft` (and window length) of the front end.
pub const N_FFT: usize = 1024;

/// `torchaudio.functional.resample(x, from, to)` with the defaults
/// (`sinc_interp_hann`, `lowpass_filter_width = 6`, `rolloff = 0.99`), one
/// channel.
pub fn resample(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    assert!(from > 0 && to > 0, "sample rates must be positive");
    if from == to {
        return x.to_vec();
    }
    let g = gcd(from, to);
    let (orig, new) = (from / g, to / g);
    let lpw = 6.0f64;
    let base = orig.min(new) as f64 * 0.99;
    let width = (lpw * orig as f64 / base).ceil() as usize;
    let taps = 2 * width + orig;
    // kernels[j][k]: t = f32(−j / new) + (k − width) / orig (torch builds the
    // first term in f32, the second in f64).
    let mut kern = vec![0f32; new * taps];
    for j in 0..new {
        let tj = (-(j as f32) / new as f32) as f64;
        for k in 0..taps {
            let idx = (k as f64 - width as f64) / orig as f64;
            let t = ((tj + idx) * base).clamp(-lpw, lpw);
            let window = (t * PI / lpw / 2.0).cos().powi(2);
            let t = t * PI;
            let s = if t == 0.0 { 1.0 } else { t.sin() / t };
            kern[j * taps + k] = (s * window * (base / orig as f64)) as f32;
        }
    }
    // Pad `width` in front and `width + orig` after, conv with stride
    // `orig`, interleave the `new` phases, keep ⌈new·len / orig⌉.
    let len = x.len();
    let padded_len = len + 2 * width + orig;
    let at = |i: usize| -> f32 {
        if i < width || i >= width + len {
            0.0
        } else {
            x[i - width]
        }
    };
    let frames = (padded_len - taps) / orig + 1;
    let target = (new as u128 * len as u128).div_ceil(orig as u128) as usize;
    let mut out = Vec::with_capacity(frames * new);
    'outer: for fr in 0..frames {
        for j in 0..new {
            if out.len() == target {
                break 'outer;
            }
            let k = &kern[j * taps..(j + 1) * taps];
            let mut acc = 0f64;
            for (i, &w) in k.iter().enumerate() {
                acc += w as f64 * at(fr * orig + i) as f64;
            }
            out.push(acc as f32);
        }
    }
    out
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn hz_to_mel_slaney(f: f64) -> f64 {
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        f / f_sp
    }
}

fn mel_to_hz_slaney(m: f64) -> f64 {
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if m >= min_log_mel {
        min_log_hz * (logstep * (m - min_log_mel)).exp()
    } else {
        f_sp * m
    }
}

/// `torchaudio.functional.melscale_fbanks(n_fft/2 + 1, 0, rate/2, n_mels,
/// rate, norm="slaney", mel_scale="slaney")`: `[freqs, n_mels]`.
pub fn mel_filterbank(n_freqs: usize, rate: usize, n_mels: usize) -> Vec<f32> {
    let f_max = rate as f64 / 2.0;
    let all: Vec<f64> = (0..n_freqs)
        .map(|i| (rate / 2) as f64 * i as f64 / (n_freqs - 1) as f64)
        .collect();
    let (m_min, m_max) = (hz_to_mel_slaney(0.0), hz_to_mel_slaney(f_max));
    let f_pts: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz_slaney(m_min + (m_max - m_min) * i as f64 / (n_mels + 1) as f64))
        .collect();
    let mut fb = vec![0f32; n_freqs * n_mels];
    for (i, &f) in all.iter().enumerate() {
        for m in 0..n_mels {
            let down = (f - f_pts[m]) / (f_pts[m + 1] - f_pts[m]);
            let up = (f_pts[m + 2] - f) / (f_pts[m + 2] - f_pts[m + 1]);
            let tri = down.min(up).max(0.0);
            let enorm = 2.0 / (f_pts[m + 2] - f_pts[m]);
            fb[i * n_mels + m] = (tri * enorm) as f32;
        }
    }
    fb
}

/// In-place radix-2 complex FFT (`re`, `im` of a power-of-two length).
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
                let (a, b) = (start + k, start + k + len / 2);
                let (xr, xi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
        len <<= 1;
    }
}

/// `torchaudio.transforms.MelSpectrogram(rate, n_fft=1024, win_length=1024,
/// hop, f_min=0, f_max=rate/2, n_mels, hann_window, center=True,
/// pad_mode="reflect", power=1, mel_scale="slaney", norm="slaney")` then
/// `log(clamp(·, 1e-5))`, one channel: `[frames, n_mels]` with `frames =
/// len / hop + 1`. `len` must exceed `N_FFT / 2` (reflect padding).
pub fn log_mel(x: &[f32], rate: usize, hop: usize, n_mels: usize) -> Vec<f32> {
    let n = N_FFT;
    let pad = n / 2;
    assert!(
        x.len() > pad,
        "a waveform of {} samples is too short for the STFT",
        x.len()
    );
    let len = x.len();
    // Reflect: x[−i] = x[i], x[len − 1 + i] = x[len − 1 − i].
    let at = |i: isize| -> f64 {
        let j = if i < 0 {
            -i
        } else if i >= len as isize {
            2 * (len as isize - 1) - i
        } else {
            i
        };
        x[j as usize] as f64
    };
    let window: Vec<f64> = (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos())
        .collect();
    let n_freqs = n / 2 + 1;
    let fb = mel_filterbank(n_freqs, rate, n_mels);
    let frames = len / hop + 1;
    let mut out = vec![0f32; frames * n_mels];
    let (mut re, mut im, mut mag) = (vec![0f64; n], vec![0f64; n], vec![0f64; n_freqs]);
    for t in 0..frames {
        let start = (t * hop) as isize - pad as isize;
        for i in 0..n {
            re[i] = at(start + i as isize) * window[i];
            im[i] = 0.0;
        }
        fft(&mut re, &mut im);
        for k in 0..n_freqs {
            // torch keeps the spectrogram in f32.
            mag[k] = (re[k].hypot(im[k]) as f32) as f64;
        }
        for m in 0..n_mels {
            let mut acc = 0f64;
            for k in 0..n_freqs {
                acc += mag[k] * fb[k * n_mels + m] as f64;
            }
            out[t * n_mels + m] = (acc as f32).max(1e-5).ln();
        }
    }
    out
}

/// Echo's `_encode_audio` front end: `channels` (1 = mono, duplicated;
/// beyond 2 the first two) at `rate` → stereo log-mel `[2, frames, n_mels]`
/// at `vae_rate` (padded with zeros to `⌈N_FFT·rate / vae_rate⌉` samples
/// before resampling and to `N_FFT` after, as there), and `frames`.
pub fn waveform_to_mel(
    channels: &[Vec<f32>],
    rate: usize,
    vae_rate: usize,
    hop: usize,
    n_mels: usize,
) -> (Vec<f32>, usize) {
    assert!(!channels.is_empty(), "no audio channels");
    let stereo = [&channels[0], &channels[channels.len().min(2) - 1]];
    let min_in = (N_FFT as u128 * rate as u128).div_ceil(vae_rate as u128) as usize;
    let mut mels = Vec::new();
    let mut frames = 0;
    for ch in stereo {
        let mut w = ch.to_vec();
        if w.len() < min_in {
            w.resize(min_in, 0.0);
        }
        let mut w = resample(&w, rate, vae_rate);
        if w.len() < N_FFT {
            w.resize(N_FFT, 0.0);
        }
        let m = log_mel(&w, vae_rate, hop, n_mels);
        frames = m.len() / n_mels;
        mels.extend(m);
    }
    (mels, frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_lengths_and_identity() {
        let x: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.01).sin()).collect();
        assert_eq!(resample(&x, 16000, 16000), x);
        assert_eq!(resample(&x, 44100, 16000).len(), 363);
        assert_eq!(resample(&x, 8000, 16000).len(), 2000);
        // A slow sine survives a 2× upsample.
        let y = resample(&x, 8000, 16000);
        assert!((y[1000] - x[500]).abs() < 1e-3);
    }

    #[test]
    fn mel_shapes() {
        let x: Vec<f32> = (0..4000).map(|i| (i as f32 * 0.05).sin()).collect();
        let (m, t) = waveform_to_mel(&[x], 16000, 16000, 160, 16);
        assert_eq!(t, 26);
        assert_eq!(m.len(), 2 * 26 * 16);
        assert!(m.iter().all(|v| v.is_finite() && *v >= (1e-5f32).ln()));
    }
}
