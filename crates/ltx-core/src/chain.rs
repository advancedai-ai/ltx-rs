//! Chained clips: strobe's `ltx25` live lane (`sources/ltx25.py`
//! `run_chain`, `ChainStats`), independent of the model.
//!
//! LTX-2.5 has no causal path, so a stream is back-to-back 5 s clips: the
//! first from the prompt, each later one conditioned on the previous clip's
//! last `overlap_frames` frames (an `8k + 1` condition at latent index 0).
//! A continuation re-generates those frames, so they are dropped and only
//! its new frames are emitted.
//!
//! Pacing: against wall clock from the first emit. The next clip lands one
//! *cycle* later (generate + hand-off), so the chain waits only while the
//! video still queued after that cycle (`ahead − cycle`) would exceed
//! `lead_s`, using the slowest of the last three cycles. Waiting on `ahead`
//! alone would idle through the queue and deliver the next clip after
//! playback ran dry (caught by simulation before renting); estimating from
//! generation alone ignores the hand-off.

use crate::stitch::{Audio, ClipAudioStitcher};
use crate::{Error, Result};

/// `[T, H, W, 3]` u8 RGB frames.
#[derive(Debug, Clone, PartialEq)]
pub struct Frames {
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<u8>,
}

impl Frames {
    pub fn new(t: usize, h: usize, w: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), t * h * w * 3);
        Self { t, h, w, data }
    }

    fn frame_len(&self) -> usize {
        self.h * self.w * 3
    }

    /// Frames `[a, b)`.
    pub fn slice(&self, a: usize, b: usize) -> Frames {
        let f = self.frame_len();
        Frames::new(b - a, self.h, self.w, self.data[a * f..b * f].to_vec())
    }

    pub fn frame(&self, i: usize) -> &[u8] {
        let f = self.frame_len();
        &self.data[i * f..(i + 1) * f]
    }
}

/// One generated clip: frames and, for models with sound, `[C, S]` audio.
#[derive(Debug, Clone)]
pub struct Clip {
    pub frames: Frames,
    pub audio: Option<Audio>,
}

/// What the chain needs from a model: one clip per call. `cond` is the
/// previous clip's last `overlap_frames` frames, or `None` for the first.
pub trait ClipModel {
    fn generate(&mut self, prompt: &str, cond: Option<&Frames>, clip_index: usize) -> Result<Clip>;
}

/// One emitted chunk: the clip's new frames and, with a stitcher, audio for
/// exactly those frames.
#[derive(Debug, Clone)]
pub struct Chunk {
    pub frames: Frames,
    pub audio: Option<Audio>,
}

pub trait Clock {
    fn now(&mut self) -> f64;
    fn sleep(&mut self, s: f64);
}

/// Monotonic wall clock.
pub struct WallClock(std::time::Instant);

impl Default for WallClock {
    fn default() -> Self {
        Self(std::time::Instant::now())
    }
}

impl Clock for WallClock {
    fn now(&mut self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }
    fn sleep(&mut self, s: f64) {
        std::thread::sleep(std::time::Duration::from_secs_f64(s.max(0.0)));
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChainConfig {
    /// `8k + 1` (the pipeline trims a condition to that length).
    pub overlap_frames: usize,
    pub frame_rate: f64,
    /// Seconds of video to keep queued beyond one cycle.
    pub lead_s: f64,
}

impl ChainConfig {
    /// strobe's defaults: 9 frames, 24 fps, 2 s lead.
    pub fn strobe() -> Self {
        Self {
            overlap_frames: 9,
            frame_rate: 24.0,
            lead_s: 2.0,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.overlap_frames == 0 || (self.overlap_frames - 1) % 8 != 0 {
            return Err(Error::Config(format!(
                "overlap {} must be 8k+1 (the pipeline trims 16 to 9)",
                self.overlap_frames
            )));
        }
        Ok(())
    }
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChainStats {
    pub clips: usize,
    pub frames_emitted: usize,
    pub generate_s: Vec<f64>,
    /// generate + hand-off: what competes with playout for each clip.
    pub cycle_s: Vec<f64>,
    /// Queued video (s) when each clip after the first started; falling
    /// toward 0 means losing the race.
    pub ahead_s: Vec<f64>,
    pub waited_s: f64,
}

impl ChainStats {
    /// Mean of the steady (non-first) cycles over the video they add.
    pub fn steady_rtf(
        &self,
        new_frames_per_clip: usize,
        fps: f64,
        generate_only: bool,
    ) -> Option<f64> {
        let v = if generate_only {
            &self.generate_s
        } else {
            &self.cycle_s
        };
        let later = v.get(1..).filter(|l| !l.is_empty())?;
        Some(round3(
            later.iter().sum::<f64>() / (later.len() as f64 * new_frames_per_clip as f64 / fps),
        ))
    }
}

/// Generate clips until `should_stop`, emitting each clip's new frames (and
/// with `stitcher` its audio) as one chunk. Returns on stop or on the
/// model's first error.
#[allow(clippy::too_many_arguments)]
pub fn run_chain(
    model: &mut dyn ClipModel,
    prompt: &mut dyn FnMut() -> String,
    emit: &mut dyn FnMut(Chunk),
    should_stop: &mut dyn FnMut() -> bool,
    cfg: &ChainConfig,
    stats: &mut ChainStats,
    clock: &mut dyn Clock,
    mut stitcher: Option<&mut ClipAudioStitcher>,
) -> Result<()> {
    cfg.validate()?;
    let mut cond: Option<Frames> = None;
    let mut started: Option<f64> = None;
    let mut emitted_s = 0.0;
    while !should_stop() {
        if let (Some(s), false) = (started, stats.cycle_s.is_empty()) {
            let ahead = emitted_s - (clock.now() - s);
            stats.ahead_s.push(ahead);
            let n = stats.cycle_s.len();
            let slowest = stats.cycle_s[n.saturating_sub(3)..]
                .iter()
                .copied()
                .fold(f64::MIN, f64::max);
            let wait = ahead - slowest - cfg.lead_s;
            if wait > 0.0 {
                stats.waited_s += wait;
                clock.sleep(wait);
                if should_stop() {
                    break;
                }
            }
        }
        let t0 = clock.now();
        let p = prompt();
        let clip = model.generate(&p, cond.as_ref(), stats.clips)?;
        let t_gen = clock.now();
        let total = clip.frames.t;
        if cond.is_some() && total <= cfg.overlap_frames {
            return Err(Error::Msg(format!(
                "a {total}-frame clip cannot follow a {}-frame overlap",
                cfg.overlap_frames
            )));
        }
        let chunk_frames = match cond {
            None => clip.frames.clone(),
            Some(_) => clip.frames.slice(cfg.overlap_frames, total),
        };
        let audio = match (stitcher.as_deref_mut(), &clip.audio) {
            (Some(st), Some(a)) => Some(st.add(a, total)),
            _ => None,
        };
        let new = chunk_frames.t;
        emit(Chunk {
            frames: chunk_frames,
            audio,
        });
        if started.is_none() {
            started = Some(clock.now());
        }
        stats.generate_s.push(round3(t_gen - t0));
        stats.cycle_s.push(round3(clock.now() - t0));
        emitted_s += new as f64 / cfg.frame_rate;
        stats.clips += 1;
        stats.frames_emitted += new;
        cond = Some(clip.frames.slice(total - cfg.overlap_frames, total));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    const T: usize = 121;
    const K: usize = 9;
    const H: usize = 4;
    const W: usize = 6;
    const FPS: f64 = 24.0;

    #[derive(Clone, Default)]
    struct FakeClock(Rc<RefCell<f64>>);

    impl Clock for FakeClock {
        fn now(&mut self) -> f64 {
            *self.0.borrow()
        }
        fn sleep(&mut self, s: f64) {
            *self.0.borrow_mut() += s;
        }
    }

    /// Frame values encode (clip, frame) so stitching and conditioning are
    /// checkable; generation advances the fake clock.
    struct FakeModel {
        clock: FakeClock,
        generate_s: f64,
        calls: Vec<(String, Option<Frames>, usize)>,
    }

    impl ClipModel for FakeModel {
        fn generate(&mut self, prompt: &str, cond: Option<&Frames>, i: usize) -> Result<Clip> {
            self.calls.push((prompt.to_string(), cond.cloned(), i));
            *self.clock.0.borrow_mut() += self.generate_s;
            let mut data = Vec::with_capacity(T * H * W * 3);
            for f in 0..T {
                data.extend(std::iter::repeat_n(((i * 7 + f) % 200) as u8, H * W * 3));
            }
            Ok(Clip {
                frames: Frames::new(T, H, W, data),
                audio: None,
            })
        }
    }

    fn model(clock: &FakeClock, generate_s: f64) -> FakeModel {
        FakeModel {
            clock: clock.clone(),
            generate_s,
            calls: vec![],
        }
    }

    fn chain(
        m: &mut FakeModel,
        clips: usize,
        prompts: &mut dyn FnMut() -> String,
    ) -> (Vec<Chunk>, ChainStats) {
        let mut chunks = Vec::new();
        let mut stats = ChainStats::default();
        let n = Rc::new(RefCell::new(0usize));
        let (n1, n2) = (n.clone(), n.clone());
        let mut clock = m.clock.clone();
        run_chain(
            m,
            prompts,
            &mut |c| {
                *n1.borrow_mut() += 1;
                chunks.push(c)
            },
            &mut || *n2.borrow() >= clips,
            &ChainConfig::strobe(),
            &mut stats,
            &mut clock,
            None,
        )
        .unwrap();
        (chunks, stats)
    }

    #[test]
    fn first_clip_is_whole_and_continuations_drop_the_overlap() {
        let clock = FakeClock::default();
        let mut m = model(&clock, 0.0);
        let (chunks, stats) = chain(&mut m, 3, &mut || "p".into());
        assert_eq!(
            chunks.iter().map(|c| c.frames.t).collect::<Vec<_>>(),
            [T, T - K, T - K]
        );
        // Clip 1's emitted frames start right after its re-generated overlap.
        assert_eq!(chunks[1].frames.frame(0)[0] as usize, (7 + K) % 200);
        assert_eq!((stats.clips, stats.frames_emitted), (3, T + 2 * (T - K)));
    }

    #[test]
    fn each_continuation_is_conditioned_on_the_previous_clips_tail() {
        let clock = FakeClock::default();
        let mut m = model(&clock, 0.0);
        chain(&mut m, 3, &mut || "p".into());
        assert!(m.calls[0].1.is_none());
        for clip in 1..3 {
            let cond = m.calls[clip].1.as_ref().unwrap();
            assert_eq!((cond.t, cond.h, cond.w), (K, H, W));
            for (j, f) in (T - K..T).enumerate() {
                assert_eq!(cond.frame(j)[0] as usize, ((clip - 1) * 7 + f) % 200);
            }
        }
    }

    #[test]
    fn prompt_changes_apply_at_the_next_clip() {
        let clock = FakeClock::default();
        let mut m = model(&clock, 0.0);
        let mut it = ["a", "a", "b"].into_iter();
        chain(&mut m, 3, &mut || it.next().unwrap().to_string());
        assert_eq!(
            m.calls.iter().map(|c| c.0.as_str()).collect::<Vec<_>>(),
            ["a", "a", "b"]
        );
    }

    /// Simulate a 24 fps playout of the emitted chunks; per-emit queue depth
    /// (s) before and after the chunk lands. `handoff_s` is time spent after
    /// generation before the chunk is queued: it belongs to the cycle.
    fn playout(
        generate_s: f64,
        clips: usize,
        lead_s: f64,
        handoff_s: f64,
    ) -> (Vec<(f64, f64)>, ChainStats) {
        let clock = FakeClock::default();
        let mut m = model(&clock, generate_s);
        let emits = Rc::new(RefCell::new(Vec::<(f64, usize)>::new()));
        let (e1, e2) = (emits.clone(), emits.clone());
        let c1 = clock.clone();
        let mut stats = ChainStats::default();
        let cfg = ChainConfig {
            lead_s,
            ..ChainConfig::strobe()
        };
        let mut clk = clock.clone();
        run_chain(
            &mut m,
            &mut || "p".into(),
            &mut |c| {
                *c1.0.borrow_mut() += handoff_s;
                e1.borrow_mut().push((*c1.0.borrow(), c.frames.t));
            },
            &mut || e2.borrow().len() >= clips,
            &cfg,
            &mut stats,
            &mut clk,
            None,
        )
        .unwrap();
        let emits = emits.borrow();
        let start = emits[0].0;
        let mut queued = 0.0;
        let depths = emits
            .iter()
            .map(|&(t, n)| {
                let before = queued - (t - start);
                queued += n as f64 / FPS;
                (before, before + n as f64 / FPS)
            })
            .collect();
        (depths, stats)
    }

    #[test]
    fn pacing_never_runs_dry_and_settles_when_generation_is_fast() {
        // H200 measurement: a continuation takes ~4.0 s for 112 new frames (4.67 s).
        let (depths, stats) = playout(4.0, 40, 2.0, 0.0);
        // strobe's pacer buffer: two clips + lead + 1 s.
        let cap_s = (2 * T) as f64 / FPS + 3.0;
        let befores: Vec<f64> = depths[1..].iter().map(|d| d.0).collect();
        let min = befores.iter().copied().fold(f64::MAX, f64::min);
        let peak = depths.iter().map(|d| d.1).fold(f64::MIN, f64::max);
        assert!(min > 0.0, "playback ran dry: {min:.2}s");
        assert!(
            peak <= cap_s,
            "queue {peak:.2}s exceeds the pacer buffer {cap_s:.2}s"
        );
        assert!(stats.waited_s > 0.0);
        let tail = &befores[befores.len() - 10..];
        let spread = tail.iter().copied().fold(f64::MIN, f64::max)
            - tail.iter().copied().fold(f64::MAX, f64::min);
        assert!(spread < 1.0, "drifting: {spread:.2}s");
    }

    #[test]
    fn pacing_counts_hand_off_time_in_the_cycle() {
        let (depths, stats) = playout(3.8, 40, 2.0, 0.8);
        let befores: Vec<f64> = depths[1..].iter().map(|d| d.0).collect();
        assert!(befores.iter().all(|&b| b > 0.0));
        // Once throttling engages the queue holds at the lead (a
        // generation-only estimate would leave lead − 0.8 s).
        let tail_min = befores[befores.len() - 10..]
            .iter()
            .copied()
            .fold(f64::MAX, f64::min);
        assert!(tail_min > 1.9, "queue fell to {tail_min:.2}s");
        assert_eq!(
            (
                *stats.cycle_s.last().unwrap(),
                *stats.generate_s.last().unwrap()
            ),
            (4.6, 3.8)
        );
        assert_eq!(
            stats.steady_rtf(T - K, FPS, false),
            Some(round3(4.6 / ((T - K) as f64 / FPS)))
        );
    }

    #[test]
    fn no_waiting_when_generation_is_slower_than_real_time() {
        let (_, stats) = playout(5.3, 6, 2.0, 0.0);
        assert_eq!(stats.waited_s, 0.0);
    }

    #[test]
    fn chunks_carry_audio_for_exactly_their_frames() {
        struct AudioModel;
        impl ClipModel for AudioModel {
            fn generate(&mut self, _: &str, _: Option<&Frames>, _: usize) -> Result<Clip> {
                Ok(Clip {
                    frames: Frames::new(T, 1, 1, vec![0; T * 3]),
                    audio: Some(Audio::new(2, vec![0.01; 2 * 240_640])),
                })
            }
        }
        let mut st = ClipAudioStitcher::new(48_000, 24, K).unwrap();
        let mut chunks = Vec::new();
        let mut clock = FakeClock::default();
        let mut stats = ChainStats::default();
        let count = Rc::new(RefCell::new(0));
        let c2 = count.clone();
        run_chain(
            &mut AudioModel,
            &mut || "p".into(),
            &mut |c| {
                *count.borrow_mut() += 1;
                chunks.push(c)
            },
            &mut || *c2.borrow() >= 3,
            &ChainConfig::strobe(),
            &mut stats,
            &mut clock,
            Some(&mut st),
        )
        .unwrap();
        assert_eq!(
            chunks.iter().map(|c| c.frames.t).collect::<Vec<_>>(),
            [T, T - K, T - K]
        );
        assert!(
            chunks
                .iter()
                .all(|c| c.audio.as_ref().unwrap().samples() == (T - K) * 2000)
        );
    }

    #[test]
    fn overlap_must_be_8k_plus_1() {
        let cfg = ChainConfig {
            overlap_frames: 8,
            ..ChainConfig::strobe()
        };
        assert!(cfg.validate().is_err());
    }
}
