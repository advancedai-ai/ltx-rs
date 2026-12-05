//! Joining per-clip audio across chain seams (strobe `audio.py`
//! `ClipAudioStitcher`).
//!
//! Each continuation clip's first `overlap_frames` repeat the previous
//! clip's tail (the video drops them), so the previous clip's last overlap
//! window is held back and blended with the new clip's head: level-matched
//! (the new clip's loudness scaled to the previous tail and eased back to
//! unity over `level_match_s`), then an equal-power crossfade. Offline on
//! real LTX-2.5 chains this cut the seam level-step excess over the track's
//! p95 from 16.1 dB (hard cut) to 1.7 dB (strobe timeline). Every clip emits
//! exactly (its new video frames) × samples-per-frame samples; the held-back
//! window keeps audio one overlap behind video, and [`ClipAudioStitcher::flush`]
//! returns it at the end.

use crate::{Error, Result};

/// `[channels, samples]` audio, channel-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    pub channels: usize,
    pub data: Vec<f32>,
}

impl Audio {
    pub fn new(channels: usize, data: Vec<f32>) -> Self {
        assert!(channels > 0 && data.len() % channels == 0);
        Self { channels, data }
    }

    pub fn zeros(channels: usize, samples: usize) -> Self {
        Self::new(channels, vec![0.0; channels * samples])
    }

    pub fn samples(&self) -> usize {
        self.data.len() / self.channels
    }

    pub fn channel(&self, c: usize) -> &[f32] {
        let n = self.samples();
        &self.data[c * n..(c + 1) * n]
    }

    /// Samples `[a, b)` of every channel (empty when `b ≤ a`, as numpy).
    pub fn slice(&self, a: usize, b: usize) -> Audio {
        let b = b.max(a);
        let mut d = Vec::with_capacity(self.channels * (b - a));
        for c in 0..self.channels {
            d.extend_from_slice(&self.channel(c)[a..b]);
        }
        Audio::new(self.channels, d)
    }

    /// `[self | other]` along time.
    pub fn concat(&self, other: &Audio) -> Audio {
        assert_eq!(self.channels, other.channels);
        let mut d = Vec::with_capacity(self.data.len() + other.data.len());
        for c in 0..self.channels {
            d.extend_from_slice(self.channel(c));
            d.extend_from_slice(other.channel(c));
        }
        Audio::new(self.channels, d)
    }

    /// Trim or zero-pad to exactly `samples` (LTX-2.5 clips run ~28 ms
    /// short of their frames: 240640 samples for 121 frames at 48 kHz /
    /// 24 fps = 242000).
    pub fn fit(&self, samples: usize) -> Audio {
        let n = self.samples();
        let mut d = Vec::with_capacity(self.channels * samples);
        for c in 0..self.channels {
            let ch = self.channel(c);
            d.extend_from_slice(&ch[..n.min(samples)]);
            d.extend(std::iter::repeat_n(0.0, samples.saturating_sub(n)));
        }
        Audio::new(self.channels, d)
    }

    fn rms(&self) -> f64 {
        if self.data.is_empty() {
            return 0.0;
        }
        let s: f64 = self.data.iter().map(|&x| (x as f64) * (x as f64)).sum();
        (s / self.data.len() as f64).sqrt()
    }
}

/// `np.linspace(a, b, n)` in f32 (numpy computes in f64 and casts).
fn linspace(a: f32, b: f32, n: usize) -> Vec<f32> {
    match n {
        0 => vec![],
        1 => vec![a],
        _ => {
            let step = (b as f64 - a as f64) / (n - 1) as f64;
            (0..n)
                .map(|i| {
                    if i == n - 1 {
                        b
                    } else {
                        (a as f64 + step * i as f64) as f32
                    }
                })
                .collect()
        }
    }
}

pub struct ClipAudioStitcher {
    pub sample_rate: usize,
    pub samples_per_frame: usize,
    overlap: usize,
    level_match: usize,
    reference: usize,
    /// The previous clip's last overlap window (after its gain).
    hold: Option<Audio>,
    /// The previous clip's last `reference` samples (after its gain).
    reference_tail: Option<Audio>,
}

impl ClipAudioStitcher {
    /// strobe's defaults: `level_match_s` 3.0, `reference_s` 0.5.
    pub fn new(sample_rate: usize, fps: usize, overlap_frames: usize) -> Result<Self> {
        Self::with(sample_rate, fps, overlap_frames, 3.0, 0.5)
    }

    pub fn with(
        sample_rate: usize,
        fps: usize,
        overlap_frames: usize,
        level_match_s: f64,
        reference_s: f64,
    ) -> Result<Self> {
        if fps == 0 || sample_rate % fps != 0 {
            return Err(Error::Config(format!(
                "sample_rate {sample_rate} must be a multiple of fps {fps}"
            )));
        }
        let spf = sample_rate / fps;
        Ok(Self {
            sample_rate,
            samples_per_frame: spf,
            overlap: overlap_frames * spf,
            level_match: (level_match_s * sample_rate as f64) as usize,
            reference: (reference_s * sample_rate as f64) as usize,
            hold: None,
            reference_tail: None,
        })
    }

    /// One clip's audio (`clip_frames` of video, at least two overlaps for
    /// the emitted audio to match the clip's new frames) → the samples to
    /// queue now.
    pub fn add(&mut self, audio: &Audio, clip_frames: usize) -> Audio {
        let mut a = audio.fit(clip_frames * self.samples_per_frame);
        let n = a.samples();
        let ov = self.overlap;
        let out = match (&self.hold, &self.reference_tail) {
            (Some(hold), Some(refr)) => {
                let r = refr.rms();
                let head = a.slice(ov, (ov + self.reference).min(n)).rms();
                let g0 = (r / head.max(1e-6)).clamp(0.25, 4.0) as f32;
                let mut gain = vec![1.0f32; n];
                gain[..ov].fill(g0);
                let m = self.level_match.min(n.saturating_sub(ov));
                if m > 0 {
                    gain[ov..ov + m].copy_from_slice(&linspace(g0, 1.0, m));
                }
                for c in 0..a.channels {
                    for (x, g) in a.data[c * n..(c + 1) * n].iter_mut().zip(&gain) {
                        *x *= g;
                    }
                }
                let ramp = linspace(0.0, 1.0, ov);
                let mut blended = Vec::with_capacity(a.channels * ov);
                for c in 0..a.channels {
                    let (h, x) = (hold.channel(c), &a.channel(c)[..ov]);
                    for i in 0..ov {
                        let t = ramp[i] * std::f32::consts::FRAC_PI_2;
                        blended.push(h[i] * t.cos() + x[i] * t.sin());
                    }
                }
                Audio::new(a.channels, blended).concat(&a.slice(ov, n - ov))
            }
            _ => a.slice(0, n - ov),
        };
        self.hold = Some(a.slice(n - ov, n));
        self.reference_tail = Some(a.slice(n.saturating_sub(self.reference), n));
        out
    }

    /// The held-back tail, for the end of a stream.
    pub fn flush(&mut self) -> Option<Audio> {
        self.reference_tail = None;
        self.hold.take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    const SR: usize = 48_000;
    const FPS: usize = 24;
    const T: usize = 121;
    const K: usize = 9;
    const SPF: usize = SR / FPS;

    /// LTX-2.5-like clips: 28 ms short of their frames, loudness varying
    /// clip to clip.
    fn clips(n: usize) -> Vec<Audio> {
        let mut rng = Rng::new(0);
        (0..n)
            .map(|i| {
                let scale = 0.05 * (1.0 + 3.0 * (i % 2) as f32);
                let d = rng
                    .normal(2 * 240_640)
                    .into_iter()
                    .map(|x| x * scale)
                    .collect();
                Audio::new(2, d)
            })
            .collect()
    }

    #[test]
    fn each_clip_emits_exactly_its_new_frames_worth_of_samples() {
        let mut st = ClipAudioStitcher::new(SR, FPS, K).unwrap();
        let (mut video, mut audio) = (0, 0);
        for (i, c) in clips(4).iter().enumerate() {
            let out = st.add(c, T);
            video += if i == 0 { T } else { T - K };
            audio += out.samples();
            // The first clip holds back its overlap window.
            assert_eq!((out.channels, out.samples()), (2, (T - K) * SPF));
        }
        // Audio trails video by exactly one overlap window, which flush returns.
        assert_eq!(video * SPF - audio, K * SPF);
        assert_eq!(st.flush().unwrap().samples(), K * SPF);
    }

    #[test]
    fn seams_are_level_matched_and_crossfaded() {
        // A quiet clip followed by one 4x louder: the louder clip's head is
        // scaled down to the quiet tail's level (gain clamped to [1/4, 4]),
        // and the crossfade starts on the held tail and ends on the new clip.
        let quiet = Audio::new(1, vec![0.1; T * SPF]);
        let loud = Audio::new(1, vec![0.4; T * SPF]);
        let mut st = ClipAudioStitcher::new(SR, FPS, K).unwrap();
        st.add(&quiet, T);
        let out = st.add(&loud, T);
        let x = out.channel(0);
        assert!((x[0] - 0.1).abs() < 1e-6, "{}", x[0]); // cos(0)·hold
        let ov = K * SPF;
        // End of the fade: sin(π/2)·(0.4·0.25) = the matched level.
        assert!((x[ov - 1] - 0.1).abs() < 1e-6, "{}", x[ov - 1]);
        // Eased back to unity 3 s after the seam.
        assert!((x[ov + 3 * SR] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn fit_pads_short_clips_and_trims_long_ones() {
        let a = Audio::new(2, vec![1.0; 2 * 240_640]);
        let f = a.fit(242_000);
        assert_eq!(f.samples(), 242_000);
        assert_eq!(f.channel(1)[241_999], 0.0);
        assert_eq!(a.fit(1000).samples(), 1000);
    }

    #[test]
    fn rejects_a_rate_that_does_not_divide_into_frames() {
        assert!(ClipAudioStitcher::new(44_100, 24, K).is_err());
    }
}
