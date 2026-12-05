//! Clip geometry and frame conditioning (diffusers `LTX2Pipeline` /
//! `LTX2ConditionPipeline`): what a request becomes before the DiT runs.
//!
//! Video latents are `[128, (F − 1)/8 + 1, H/32, W/32]`, packed one token per
//! latent voxel in `(frame, row, column)` order. Audio latents are
//! `[8, L, 16]` with `L = round(F / fps · 25)` (16 kHz, hop 160, 4× VAE
//! compression), packed one token per latent frame (`[L, 8·16]`).

use crate::{Error, Result};

pub const VAE_TEMPORAL: usize = 8;
pub const VAE_SPATIAL: usize = 32;
/// Audio latents per second: 16000 / 160 / 4.
pub const AUDIO_LATENTS_PER_SECOND: f64 = 25.0;
/// The vocoder's output rate.
pub const AUDIO_SAMPLE_RATE: usize = 48_000;

/// Python's `round` (half to even), which the pipelines use for the audio
/// latent count.
pub fn round_half_even(x: f64) -> i64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && (r as i64) % 2 != 0 {
        (r - x.signum()) as i64
    } else {
        r as i64
    }
}

/// One clip's canvas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geometry {
    pub width: usize,
    pub height: usize,
    /// Pixel frames, `8k + 1`.
    pub frames: usize,
    /// Playback frame rate.
    pub fps: f32,
}

impl Geometry {
    pub fn new(width: usize, height: usize, frames: usize, fps: f32) -> Result<Self> {
        if width == 0 || height == 0 || width % VAE_SPATIAL != 0 || height % VAE_SPATIAL != 0 {
            return Err(Error::Geometry(format!(
                "{width}x{height}: width and height must be positive multiples of {VAE_SPATIAL}"
            )));
        }
        if frames == 0 || (frames - 1) % VAE_TEMPORAL != 0 {
            return Err(Error::Geometry(format!(
                "{frames} frames: must be 8k + 1 (121 = 5.0 s at 24 fps)"
            )));
        }
        if !(fps > 0.0) {
            return Err(Error::Geometry(format!("fps {fps}")));
        }
        Ok(Self {
            width,
            height,
            frames,
            fps,
        })
    }

    /// strobe's live geometry and the model card's recipe: 832×480, 121 frames, 24 fps.
    pub fn recipe() -> Self {
        Self::new(832, 480, 121, 24.0).expect("constant")
    }

    /// `(frames, height, width)` of the video latent.
    pub fn latent(&self) -> (usize, usize, usize) {
        (
            (self.frames - 1) / VAE_TEMPORAL + 1,
            self.height / VAE_SPATIAL,
            self.width / VAE_SPATIAL,
        )
    }

    pub fn video_tokens(&self) -> usize {
        let (f, h, w) = self.latent();
        f * h * w
    }

    pub fn duration_s(&self) -> f64 {
        self.frames as f64 / self.fps as f64
    }

    /// Audio latent frames: `round(F / fps · 25)`.
    pub fn audio_frames(&self) -> usize {
        round_half_even(self.duration_s() * AUDIO_LATENTS_PER_SECOND) as usize
    }

    /// Output samples per video frame at 48 kHz, when the rate divides.
    pub fn samples_per_frame(&self) -> Option<usize> {
        let s = AUDIO_SAMPLE_RATE as f64 / self.fps as f64;
        (s.fract() == 0.0).then_some(s as usize)
    }
}

/// One frame condition (`LTX2VideoCondition`): `frames` pixel frames placed
/// at latent index `index` with `strength`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Condition {
    pub frames: usize,
    pub index: isize,
    pub strength: f32,
}

/// A condition after trimming, as the pipeline applies it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacedCondition {
    /// Pixel frames kept (`8k + 1`, trimmed to fit the clip).
    pub pixel_frames: usize,
    /// Latent frames the VAE encodes them to.
    pub latent_frames: usize,
    pub latent_index: usize,
    pub strength: f32,
    /// First token of the condition in the packed sequence: inside the base
    /// tokens for index 0 (overwritten), appended after them otherwise
    /// (keyframe tokens).
    pub token_offset: usize,
    pub tokens: usize,
    /// For appended keyframes: the pixel frame they sit at
    /// (`(index − 1)·8 + 1`).
    pub pixel_frame_idx: usize,
}

/// The packed video sequence of a conditioned clip and its per-token
/// conditioning mask (`1` = keep clean, `0` = denoise).
#[derive(Debug, Clone, PartialEq)]
pub struct ConditionPlan {
    pub base_tokens: usize,
    pub conditions: Vec<PlacedCondition>,
    /// One value per token of the whole sequence (base + appended).
    pub mask: Vec<f32>,
}

impl ConditionPlan {
    /// `preprocess_conditions` + `prepare_latents` of `LTX2ConditionPipeline`.
    /// Conditions whose index is past the clip are skipped, as there.
    pub fn new(g: &Geometry, conditions: &[Condition]) -> Result<Self> {
        let (lf, lh, lw) = g.latent();
        let per_frame = lh * lw;
        let base_tokens = lf * per_frame;
        let mut mask = vec![0.0f32; base_tokens];
        let mut placed = Vec::new();
        for c in conditions {
            if c.frames == 0 {
                return Err(Error::Geometry("a condition with no frames".into()));
            }
            let idx = if c.index < 0 {
                c.index.rem_euclid(lf as isize) as usize
            } else {
                c.index as usize
            };
            if idx >= lf {
                continue;
            }
            let start = if idx == 0 {
                0
            } else {
                (idx - 1) * VAE_TEMPORAL + 1
            };
            let n = c.frames.min(g.frames - start);
            let pixel_frames = (n - 1) / VAE_TEMPORAL * VAE_TEMPORAL + 1;
            let latent_frames = (pixel_frames - 1) / VAE_TEMPORAL + 1;
            let tokens = latent_frames * per_frame;
            let token_offset = if idx == 0 {
                for m in &mut mask[..tokens] {
                    *m = c.strength;
                }
                0
            } else {
                let off = mask.len();
                mask.extend(std::iter::repeat_n(c.strength, tokens));
                off
            };
            placed.push(PlacedCondition {
                pixel_frames,
                latent_frames,
                latent_index: idx,
                strength: c.strength,
                token_offset,
                tokens,
                pixel_frame_idx: start,
            });
        }
        Ok(Self {
            base_tokens,
            conditions: placed,
            mask,
        })
    }

    pub fn tokens(&self) -> usize {
        self.mask.len()
    }

    /// Per-token DiT timesteps for step timestep `t`: `t · (1 − mask)`.
    pub fn timesteps(&self, t: f32) -> Vec<f32> {
        self.mask.iter().map(|m| t * (1.0 - m)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipe_geometry_matches_the_pipeline() {
        let g = Geometry::recipe();
        assert_eq!(g.latent(), (16, 15, 26));
        assert_eq!(g.video_tokens(), 6240);
        // round(121 / 24 · 25) = round(126.04) = 126
        assert_eq!(g.audio_frames(), 126);
        assert_eq!(g.samples_per_frame(), Some(2000));
        assert!(Geometry::new(832, 480, 120, 24.0).is_err());
        assert!(Geometry::new(830, 480, 121, 24.0).is_err());
    }

    #[test]
    fn python_rounding_is_half_to_even() {
        assert_eq!(round_half_even(2.5), 2);
        assert_eq!(round_half_even(3.5), 4);
        assert_eq!(round_half_even(-2.5), -2);
        assert_eq!(round_half_even(2.4999), 2);
        // 9 frames at 24 fps: 9.375 audio latents → 9; 25 frames: 26.04 → 26.
        assert_eq!(Geometry::new(32, 32, 9, 24.0).unwrap().audio_frames(), 9);
    }

    #[test]
    fn strobe_chain_condition_overwrites_the_first_two_latent_frames() {
        // strobe's continuation: the previous clip's last 9 frames at index 0.
        let g = Geometry::recipe();
        let p = ConditionPlan::new(
            &g,
            &[Condition {
                frames: 9,
                index: 0,
                strength: 1.0,
            }],
        )
        .unwrap();
        let c = p.conditions[0];
        assert_eq!((c.pixel_frames, c.latent_frames, c.token_offset), (9, 2, 0));
        assert_eq!(p.tokens(), g.video_tokens());
        assert!(p.mask[..2 * 390].iter().all(|&m| m == 1.0));
        assert!(p.mask[2 * 390..].iter().all(|&m| m == 0.0));
        let t = p.timesteps(1000.0);
        assert_eq!((t[0], t[780]), (0.0, 1000.0));
    }

    #[test]
    fn trimming_and_keyframes_follow_the_pipeline() {
        let g = Geometry::recipe();
        // 16 frames trim to 9 (8k + 1); a keyframe at latent 3 is appended at
        // pixel frame 17 with its own strength; index 99 is skipped.
        let p = ConditionPlan::new(
            &g,
            &[
                Condition {
                    frames: 16,
                    index: 0,
                    strength: 1.0,
                },
                Condition {
                    frames: 1,
                    index: 3,
                    strength: 0.8,
                },
                Condition {
                    frames: 1,
                    index: 99,
                    strength: 1.0,
                },
            ],
        )
        .unwrap();
        assert_eq!(p.conditions.len(), 2);
        assert_eq!(p.conditions[0].pixel_frames, 9);
        let k = p.conditions[1];
        assert_eq!((k.pixel_frame_idx, k.latent_frames, k.tokens), (17, 1, 390));
        assert_eq!(k.token_offset, g.video_tokens());
        assert_eq!(p.tokens(), g.video_tokens() + 390);
        assert!(p.mask[g.video_tokens()..].iter().all(|&m| m == 0.8));
        // A negative index counts from the end: −1 is the last latent frame.
        let q = ConditionPlan::new(
            &g,
            &[Condition {
                frames: 1,
                index: -1,
                strength: 1.0,
            }],
        )
        .unwrap();
        assert_eq!(q.conditions[0].latent_index, 15);
    }
}
