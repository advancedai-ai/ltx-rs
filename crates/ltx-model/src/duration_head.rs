//! `LTX2DurationHead` (diffusers 0.43.0 `pipelines/ltx2/duration_head.py`):
//! predicts the natural duration of the shot a caption implies, from the
//! text connectors' outputs, so a pipeline called without `num_frames`
//! picks its own length (LTX-2.5 onward).
//!
//! `tokens = cat(video_input_proj(video) + video_emb, audio_input_proj(audio)
//! + audio_emb)` (the modality embeddings are folded into the projections'
//! biases here), an attention pooler (`num_queries` learnable queries
//! cross-attending every token, no mask: the connectors already replaced the
//! pad rows with registers), `flatten`, `mlp_hidden` + tanh-GELU, `mlp_out`
//! → log-seconds, `exp`. [`snap_frames`] is `predict_num_frames`' clamp to
//! `[min_seconds, max_seconds]` and snap to the VAE's `8k + 1` grid.

use ltx_core::{
    Error, Result,
    backend::{Act, Backend},
    weights::{Manifest, WeightSource},
};

use crate::connectors::TextContext;
use crate::linear::{self, Linear};

#[derive(Debug, Clone, PartialEq)]
pub struct DurationHeadConfig {
    pub video_dim: usize,
    pub audio_dim: usize,
    pub hidden: usize,
    pub queries: usize,
    pub heads: usize,
    pub mlp_hidden: usize,
}

impl DurationHeadConfig {
    /// `Lightricks/LTX-2.5-Diffusers` `duration_head/config.json`.
    pub fn ltx25() -> Self {
        Self {
            video_dim: 4096,
            audio_dim: 2048,
            hidden: 256,
            queries: 1,
            heads: 4,
            mlp_hidden: 256,
        }
    }

    /// The parity fixture's (`scripts/reference/fixtures_duration_head.py`):
    /// fed by the tiny connectors (64-wide video, 32-wide audio).
    pub fn tiny() -> Self {
        Self {
            video_dim: 64,
            audio_dim: 32,
            hidden: 32,
            queries: 2,
            heads: 4,
            mlp_hidden: 16,
        }
    }

    /// From the diffusers `config.json` (defaults are the class's).
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let u = |k: &str, d: usize| v.get(k).and_then(|x| x.as_u64()).map_or(d, |x| x as usize);
        let cfg = Self {
            video_dim: u("video_cross_attention_dim", 4096),
            audio_dim: u("audio_cross_attention_dim", 2048),
            hidden: u("pooler_hidden_dim", 256),
            queries: u("num_queries", 1),
            heads: u("num_pooler_heads", 4),
            mlp_hidden: u("mlp_hidden_dim", 256),
        };
        if cfg.heads == 0 || !cfg.hidden.is_multiple_of(cfg.heads) {
            return Err(Error::Config(format!(
                "duration head: pooler_hidden_dim {} is not a multiple of num_pooler_heads {}",
                cfg.hidden, cfg.heads
            )));
        }
        Ok(cfg)
    }

    /// Every key and shape the head reads.
    pub fn manifest(&self) -> Manifest {
        let h = self.hidden;
        let mut m = Manifest::new();
        let lin = |m: &mut Manifest, k: &str, o: usize, i: usize| {
            m.push((format!("{k}.weight"), vec![o, i]));
            m.push((format!("{k}.bias"), vec![o]));
        };
        lin(&mut m, "video_input_proj", h, self.video_dim);
        m.push(("video_modality_emb".into(), vec![h]));
        lin(&mut m, "audio_input_proj", h, self.audio_dim);
        m.push(("audio_modality_emb".into(), vec![h]));
        m.push((
            "attention_pooler.query_tokens".into(),
            vec![self.queries, h],
        ));
        for p in ["to_q", "to_k", "to_v", "to_out"] {
            lin(&mut m, &format!("attention_pooler.{p}"), h, h);
        }
        lin(&mut m, "mlp_hidden", self.mlp_hidden, h * self.queries);
        lin(&mut m, "mlp_out", 1, self.mlp_hidden);
        m
    }
}

pub struct DurationHead<B: Backend> {
    pub cfg: DurationHeadConfig,
    /// Biases carry the modality embeddings.
    video_in: Linear<B>,
    audio_in: Linear<B>,
    queries: B::Buf,
    q: Linear<B>,
    k: Linear<B>,
    v: Linear<B>,
    out: Linear<B>,
    mlp_hidden: Linear<B>,
    mlp_out: Linear<B>,
}

impl<B: Backend> DurationHead<B> {
    pub fn load(be: &B, src: &dyn WeightSource, cfg: DurationHeadConfig) -> Result<Self> {
        let missing = ltx_core::weights::missing(src, &cfg.manifest());
        if !missing.is_empty() {
            return Err(Error::Weights(format!(
                "duration head: missing {} keys, first `{}`",
                missing.len(),
                missing[0]
            )));
        }
        let h = cfg.hidden;
        let plain = |k: &str, o: usize, i: usize| linear::load_plain(be, src, k, o, i, true);
        let with_emb = |k: &str, emb: &str, i: usize| -> Result<Linear<B>> {
            let w = src.get(&format!("{k}.weight"), &[h, i])?;
            let b = src.get(&format!("{k}.bias"), &[h])?;
            let e = src.get(emb, &[h])?;
            let b: Vec<f32> = b.iter().zip(&e).map(|(b, e)| b + e).collect();
            Ok(Linear {
                w: be.weight(&w, h, i),
                b: Some(be.upload(&b)),
                rows: h,
                cols: i,
                lora: None,
            })
        };
        Ok(Self {
            video_in: with_emb("video_input_proj", "video_modality_emb", cfg.video_dim)?,
            audio_in: with_emb("audio_input_proj", "audio_modality_emb", cfg.audio_dim)?,
            queries: be.upload(&src.get("attention_pooler.query_tokens", &[cfg.queries, h])?),
            q: plain("attention_pooler.to_q", h, h)?,
            k: plain("attention_pooler.to_k", h, h)?,
            v: plain("attention_pooler.to_v", h, h)?,
            out: plain("attention_pooler.to_out", h, h)?,
            mlp_hidden: plain("mlp_hidden", cfg.mlp_hidden, h * cfg.queries)?,
            mlp_out: plain("mlp_out", 1, cfg.mlp_hidden)?,
            cfg,
        })
    }

    /// The pooler's output `[queries · hidden]` and the predicted seconds,
    /// from `video` `[nv, video_dim]` and / or `audio` `[na, audio_dim]`
    /// (`(buffer, rows)`; at least one).
    pub fn forward_pooled(
        &self,
        be: &B,
        video: Option<(&B::Buf, usize)>,
        audio: Option<(&B::Buf, usize)>,
    ) -> Result<(Vec<f32>, f32)> {
        let c = &self.cfg;
        let (nv, na) = (video.map_or(0, |v| v.1), audio.map_or(0, |a| a.1));
        let n = nv + na;
        if n == 0 {
            return Err(Error::Msg(
                "duration head needs video and / or audio tokens".into(),
            ));
        }
        let (h, nq) = (c.hidden, c.queries);
        let hd = h / c.heads;
        let tokens = be.alloc(n * h);
        if let Some((buf, rows)) = video {
            self.video_in.apply(be, buf, 0, rows, &tokens, 0, None);
        }
        if let Some((buf, rows)) = audio {
            self.audio_in.apply(be, buf, 0, rows, &tokens, nv, None);
        }
        let (qp, kp, vp) = (be.alloc(nq * h), be.alloc(n * h), be.alloc(n * h));
        self.q.apply(be, &self.queries, 0, nq, &qp, 0, None);
        self.k.apply(be, &tokens, 0, n, &kp, 0, None);
        self.v.apply(be, &tokens, 0, n, &vp, 0, None);
        let (qh, kh, vh) = (be.alloc(nq * h), be.alloc(n * h), be.alloc(n * h));
        be.head_split(&qp, nq, h, 0, c.heads, hd, None, None, &qh);
        be.head_split(&kp, n, h, 0, c.heads, hd, None, None, &kh);
        be.head_split(&vp, n, h, 0, c.heads, hd, None, None, &vh);
        let att = be.alloc(nq * h);
        be.attention(&qh, &kh, &vh, c.heads, c.heads, nq, n, hd, false, &att);
        let pooled = be.alloc(nq * h);
        self.out.apply(be, &att, 0, nq, &pooled, 0, None);
        // `flatten(1)`: the `[queries, hidden]` rows are one row of the MLP.
        let m = be.alloc(c.mlp_hidden);
        be.linear(
            &pooled,
            0,
            1,
            &self.mlp_hidden.w,
            self.mlp_hidden.b.as_ref(),
            Act::GeluTanh,
            &m,
            0,
        );
        let y = be.alloc(1);
        self.mlp_out.apply(be, &m, 0, 1, &y, 0, None);
        let log_s = be.download(&y)[0];
        Ok((be.download(&pooled), log_s.exp()))
    }

    /// Predicted seconds (`forward`).
    pub fn seconds(
        &self,
        be: &B,
        video: Option<(&B::Buf, usize)>,
        audio: Option<(&B::Buf, usize)>,
    ) -> Result<f32> {
        Ok(self.forward_pooled(be, video, audio)?.1)
    }

    /// `predict_num_frames` on a prompt's connector outputs (both streams,
    /// every row, as the pipelines pass them).
    pub fn predict_frames(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        bounds: &DurationBounds,
    ) -> Result<Snapped> {
        let s = self.seconds(
            be,
            Some((&ctx.video, ctx.seq_len)),
            Some((&ctx.audio, ctx.seq_len)),
        )?;
        Ok(snap_frames(s as f64, bounds))
    }
}

/// `predict_num_frames`' arguments besides the tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DurationBounds {
    /// Playback frames per second.
    pub fps: f64,
    /// The VAE's temporal compression (8): the grid is `k · ratio + 1`.
    pub ratio: usize,
    pub min_seconds: f64,
    pub max_seconds: f64,
}

impl DurationBounds {
    /// The pipelines' defaults: 1 to 20 s.
    pub fn new(fps: f64, ratio: usize) -> Self {
        Self {
            fps,
            ratio,
            min_seconds: 1.0,
            max_seconds: 20.0,
        }
    }

    /// The pipelines' `check_inputs` rule.
    pub fn validate(&self) -> Result<()> {
        if self.min_seconds >= self.max_seconds {
            return Err(Error::Config(format!(
                "min seconds ({}) must be less than max seconds ({})",
                self.min_seconds, self.max_seconds
            )));
        }
        Ok(())
    }
}

/// A frame count from [`snap_frames`] and what the diffusers code logs.
#[derive(Debug, Clone, PartialEq)]
pub struct Snapped {
    pub frames: usize,
    pub seconds: f64,
    /// The prediction was outside the bounds.
    pub clamped: bool,
    /// The bounds hold no grid point: the nearest was taken.
    pub off_grid_bounds: bool,
}

/// Python's `round()` on a float: ties to even.
fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// `LTX2DurationHead.predict_num_frames` after the forward: clamp the
/// predicted `seconds` to the bounds in frames, snap down to the
/// `k · ratio + 1` grid, snap up instead when that undershoots the minimum,
/// and take the nearest grid point when the bounds hold none.
pub fn snap_frames(seconds: f64, b: &DurationBounds) -> Snapped {
    let r = b.ratio as i64;
    let min_frames = py_round(b.min_seconds * b.fps).max(1);
    let max_frames = py_round(b.max_seconds * b.fps);
    let clamped_frames = min_frames.max(py_round(seconds * b.fps).min(max_frames));
    let mut n = (clamped_frames - 1).div_euclid(r) * r + 1;
    let mut off = false;
    if n < min_frames {
        let up = n + r;
        if up <= max_frames {
            n = up;
        } else {
            if (up - clamped_frames).abs() < (n - clamped_frames).abs() {
                n = up;
            }
            off = true;
        }
    }
    Snapped {
        frames: n.max(1) as usize,
        seconds,
        clamped: seconds < b.min_seconds || seconds > b.max_seconds,
        off_grid_bounds: off,
    }
}
