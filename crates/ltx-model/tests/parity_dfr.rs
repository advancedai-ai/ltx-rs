//! End-to-end parity of the DFR pipelines ([`Pipeline::dfr_pass`],
//! [`Pipeline::dfr_temporal_round`], [`Pipeline::dfr_rebuild_epilogue_keyframes`],
//! [`Pipeline::dfr_compose`]) with diffusers 0.43.0's `LTX2DFRPipeline` +
//! `LTX2DFRTemporalRefinePipeline` on the fixture written by
//! `scripts/reference/fixtures_dfr.py`: the tiny components, the tiny
//! spatial latent upsampler, a temporal-upsampler stub (repeated here), and
//! the reference's own Gaussian draws, replayed in order. The chain is the
//! docs' recipe: stage 1 (two conditions, two slots), stage 2 (upsampled
//! video and slots, the stage-1 reference), two temporal refine rounds (2
//! and 4 tiles), and the tiled epilogue at twice the canvas (16 tiles,
//! keyframes rebuilt through RGB). Each stage starts from the *reference's*
//! previous output, so the errors do not compound; `dfr_compose` then runs
//! the whole chain from scratch. A second fixture holds stage 1 decoded, a
//! third one temporal round on the real tiny ×2 temporal latent upsampler
//! (`fixtures_dfr_temporal.py`).

use ltx_core::{
    Backend,
    chain::Frames,
    weights::{SafetensorsDir, WeightSource},
};
use ltx_cpu::Cpu;
use ltx_model::{
    audio_vae::{AudioVae, AudioVaeConfig},
    connectors::{Connectors, ConnectorsConfig, TextContext},
    dit::{LoadOptions, LtxDit, LtxDitConfig},
    latent_upsampler::{LatentUpsampler, LatentUpsamplerConfig},
    pipeline::{FrameCondition, Pipeline},
    pipeline_dfr::{
        DfrOutput, DfrPass, DfrRecipe, FnResample, Latent, LatentResample, Noise, TemporalRound,
    },
    vae::{VaeConfig, VideoVae, Vol},
    vocoder::{Vocoder, VocoderConfig},
};
use std::collections::BTreeMap;
use std::path::PathBuf;

const TOL: f32 = 2e-3;
const STAGE_1: [f32; 4] = [1.0, 0.9875, 0.725, 0.421875];
const STAGE_2: [f32; 3] = [0.909375, 0.725, 0.421875];
const TEMPORAL: [f32; 4] = [0.975, 0.909375, 0.725, 0.421875];

fn open(name: &str) -> SafetensorsDir {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    SafetensorsDir::open(&p)
        .unwrap_or_else(|e| panic!("{name}: {e} (run scripts/reference/fixtures_*.py)"))
}

fn get(src: &SafetensorsDir, name: &str) -> (Vec<f32>, Vec<usize>) {
    let s = src.shape(name).unwrap();
    (src.get(name, &s).unwrap(), s)
}

fn rel(what: &str, a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    let e = a.iter().zip(b).fold(0f32, |m, (x, y)| {
        if (x - y).is_nan() {
            f32::INFINITY
        } else {
            m.max((x - y).abs())
        }
    }) / scale;
    eprintln!("  {what}: {e:.2e}");
    e
}

struct Fixture {
    be: Cpu,
    fx: SafetensorsDir,
    pipe: Pipeline<Cpu>,
    ctx: TextContext<Cpu>,
    up: LatentUpsampler<Cpu>,
    conds: Vec<FrameCondition>,
    layout: BTreeMap<String, serde_json::Value>,
    draws: Vec<Vec<f32>>,
}

fn fixture() -> Fixture {
    let be = Cpu;
    let fx = open("dfr_tiny.safetensors");
    let pipe = Pipeline {
        dit: LtxDit::load(
            &be,
            LtxDitConfig::tiny(),
            &open("dit_tiny.safetensors"),
            &LoadOptions::default(),
        )
        .unwrap(),
        vae: VideoVae::load(
            &be,
            VaeConfig::tiny(),
            &open("vae_tiny.safetensors"),
            true,
            true,
        )
        .unwrap(),
        audio_vae: Some(
            AudioVae::load(
                &be,
                AudioVaeConfig::tiny(),
                &open("audio_vae_tiny.safetensors"),
            )
            .unwrap(),
        ),
        vocoder: Some(
            Vocoder::load(
                &be,
                VocoderConfig::tiny(),
                &open("vocoder_tiny.safetensors"),
            )
            .unwrap(),
        ),
    };
    let conn = Connectors::load(
        &be,
        &open("text_connectors_tiny.safetensors"),
        ConnectorsConfig::tiny(),
    )
    .unwrap();
    let (stacked, s) = get(&fx, "prompt.stacked");
    let (mask, _) = get(&fx, "prompt.mask");
    let (t, cl) = (s[0], s[1]);
    let l = ConnectorsConfig::tiny().text_proj_in_factor;
    let c = cl / l;
    let real: Vec<usize> = (0..t).filter(|&i| mask[i] > 0.5).collect();
    let n = real.len();
    let mut lm = vec![0f32; l * n * c];
    for li in 0..l {
        for (r, &ti) in real.iter().enumerate() {
            for ci in 0..c {
                lm[(li * n + r) * c + ci] = stacked[ti * cl + ci * l + li];
            }
        }
    }
    let ctx = conn.forward_stacked(&be, &be.upload(&lm), n, t).unwrap();
    let up = LatentUpsampler::load(
        &be,
        LatentUpsamplerConfig::tiny(),
        &open("latent_upsampler_tiny.safetensors"),
    )
    .unwrap();
    let frames = |name: &str| {
        let (px, s) = get(&fx, name);
        let (f, h, w) = if s.len() == 3 {
            (1, s[0], s[1])
        } else {
            (s[0], s[1], s[2])
        };
        Frames::new(f, h, w, px.iter().map(|&v| v as u8).collect())
    };
    let conds = vec![
        FrameCondition {
            frames: frames("cond0"),
            index: 0,
            strength: 1.0,
        },
        FrameCondition {
            frames: frames("cond1"),
            index: -1,
            strength: 0.8,
        },
    ];
    let layout: BTreeMap<String, serde_json::Value> =
        serde_json::from_str(&fx.metadata("layout").expect("layout metadata")).unwrap();
    let (flat, _) = get(&fx, "draws");
    let (lens, _) = get(&fx, "draw_lengths");
    let mut draws = Vec::new();
    let mut off = 0;
    for l in lens {
        let l = l as usize;
        draws.push(flat[off..off + l].to_vec());
        off += l;
    }
    assert_eq!(off, flat.len());
    Fixture {
        be,
        fx,
        pipe,
        ctx,
        up,
        conds,
        layout,
        draws,
    }
}

impl Fixture {
    /// The reference's raw latent `name`, normalised.
    fn latent(&self, name: &str) -> Latent {
        let (v, s) = get(&self.fx, name);
        let mut l = Latent::new(s[0], s[1], s[2], s[3], v).unwrap();
        self.pipe
            .dfr_normalize(&mut l, self.pipe.vae.cfg.scaling_factor);
        l
    }

    fn positions(&self, stage: &str) -> Vec<usize> {
        self.layout[&format!("{stage}.positions")]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect()
    }

    /// The draws of `stage` (between the previous stage's end and its own).
    fn noise(&self, prev: Option<&str>, stage: &str) -> Noise {
        let at = |s: &str| self.layout[&format!("{s}.draws_end")].as_u64().unwrap() as usize;
        let start = prev.map(at).unwrap_or(0);
        Noise::replay(self.draws[start..at(stage)].to_vec())
    }

    /// Compare a stage's output with the reference's (both raw latents).
    fn check(&self, stage: &str, out: &DfrOutput) -> f32 {
        eprintln!("{stage}:");
        let raw = |l: &Latent| {
            let mut l = l.clone();
            self.pipe.dfr_denormalize(&mut l);
            l.data
        };
        let mut worst = rel(
            "video",
            &raw(&out.video),
            &get(&self.fx, &format!("{stage}.video")).0,
        );
        let name = format!("{stage}.keyframes");
        if self.fx.contains_raw(&name) {
            worst = worst.max(rel(
                "keyframes",
                &raw(out.keyframes.as_ref().unwrap()),
                &get(&self.fx, &name).0,
            ));
        }
        assert_eq!(
            out.keyframe_positions.clone().unwrap_or_default(),
            self.positions(stage),
            "{stage} positions"
        );
        worst.max(rel(
            "audio (packed, normalised)",
            &out.audio,
            &get(&self.fx, &format!("{stage}.audio")).0,
        ))
    }
}

/// The fixture's temporal-upsampler stub: frames, midpoints, `0.9·y + 0.05`.
fn temporal_stub(be: &Cpu, x: &Vol<Cpu>) -> ltx_core::Result<Vol<Cpu>> {
    let (c, f, hw) = (x.c, x.t, x.h * x.w);
    let v = be.download(&x.buf);
    let t = 2 * f - 1;
    let mut y = vec![0f32; c * t * hw];
    for ch in 0..c {
        for j in 0..t {
            for p in 0..hw {
                let a = |k: usize| v[(ch * f + k) * hw + p];
                let val = if j % 2 == 0 {
                    a(j / 2)
                } else {
                    0.5 * (a(j / 2) + a(j / 2 + 1))
                };
                y[(ch * t + j) * hw + p] = 0.9 * val + 0.05;
            }
        }
    }
    Ok(Vol {
        buf: be.upload(&y),
        c,
        t,
        h: x.h,
        w: x.w,
    })
}

#[test]
fn dfr_stages() {
    let fx = fixture();
    let (be, pipe) = (&fx.be, &fx.pipe);
    let mut worst = 0f32;

    // Stage 1.
    let mut p1 = DfrPass::new(64, 64, 41, 24.0);
    p1.conditions = &fx.conds;
    p1.sigmas = &STAGE_1;
    let mut noise = fx.noise(None, "stage1");
    let s1 = pipe
        .dfr_pass(be, &fx.ctx, &p1, &mut noise, &mut || {})
        .unwrap();
    assert_eq!(noise.remaining(), 0);
    assert_eq!((s1.canvas_frames, s1.audio_frames), (49, 51));
    worst = worst.max(fx.check("stage1", &s1));

    // Stage 2 from the reference's stage 1.
    let v1 = fx.latent("stage1.video");
    let k1 = fx.latent("stage1.keyframes");
    let a1 = get(&fx.fx, "stage1.audio").0;
    let up_v = pipe.dfr_resample(be, &fx.up, &v1).unwrap();
    let up_k = pipe.dfr_resample(be, &fx.up, &k1).unwrap();
    let pos1 = fx.positions("stage1");
    let mut p2 = DfrPass::new(128, 128, 41, 24.0);
    p2.conditions = &fx.conds;
    p2.latents = Some(&up_v);
    p2.audio = Some(&a1);
    p2.keyframes = Some(&up_k);
    p2.keyframe_positions = Some(&pos1);
    p2.reference = Some((&v1, 2));
    p2.sigmas = &STAGE_2;
    let mut noise = fx.noise(Some("stage1"), "stage2");
    let s2 = pipe
        .dfr_pass(be, &fx.ctx, &p2, &mut noise, &mut || {})
        .unwrap();
    assert_eq!(noise.remaining(), 0);
    worst = worst.max(fx.check("stage2", &s2));

    // Two temporal refine rounds, each from the reference's previous output.
    let stub = FnResample(temporal_stub);
    let source_seconds = 49.0 / 24.0;
    let mut fps = 24.0;
    let mut prev = "stage2";
    for (round, name) in [(1, "round1"), (2, "round2")] {
        let v = fx.latent(&format!("{prev}.video"));
        let k = fx.latent(&format!("{prev}.keyframes"));
        let pos = fx.positions(prev);
        let r = TemporalRound {
            latents: &v,
            keyframes: &k,
            keyframe_positions: &pos,
            audio: &a1,
            conditions: &fx.conds,
            width: 128,
            height: 128,
            num_frames: (v.f - 1) * 8 + 1,
            frame_rate: fps,
            source_seconds: Some(source_seconds),
            condition_num_frames: Some(41),
            round_index: round,
            sigmas: &TEMPORAL,
            noise_scale: None,
            eta: ltx_core::dfr::TEMPORAL_ANCESTRAL_ETA,
        };
        let mut noise = fx.noise(Some(prev), name);
        let out = pipe
            .dfr_temporal_round(be, &fx.ctx, &stub, &r, &mut noise, &mut || {})
            .unwrap();
        assert_eq!(noise.remaining(), 0);
        worst = worst.max(fx.check(name, &out));
        fps *= 2.0;
        prev = name;
    }

    // The epilogue: keyframes rebuilt through RGB, 4 × 2 × 2 tiles.
    let v = fx.latent("round2.video");
    let k = fx.latent("round2.keyframes");
    let pos = fx.positions("round2");
    let rebuilt = pipe.dfr_rebuild_epilogue_keyframes(be, &k).unwrap();
    let mut raw = rebuilt.clone();
    pipe.dfr_denormalize(&mut raw);
    eprintln!("epilogue keyframes:");
    worst = worst.max(rel(
        "rebuilt (raw)",
        &raw.data,
        &get(&fx.fx, "epilogue.guidance").0,
    ));
    let rebuilt = fx.latent("epilogue.guidance");
    let up = pipe.dfr_resample(be, &fx.up, &v).unwrap();
    let seams: Vec<usize> = fx
        .positions("round1")
        .iter()
        .map(|p| ltx_core::dfr::pixel_to_latent_index(2 * p, 8).unwrap())
        .collect();
    let tiles = ltx_core::dfr::epilogue_tiles((up.f, up.h, up.w), 4, &seams).unwrap();
    assert_eq!(
        tiles.len() as u64,
        fx.layout["epilogue.tiles"].as_u64().unwrap()
    );
    let refined = (v.f - 1) * 8 + 1;
    let mut pe = DfrPass::new(256, 256, refined, fps);
    pe.conditions = &fx.conds;
    pe.latents = Some(&up);
    pe.audio = Some(&a1);
    pe.generate_slots = false;
    pe.guidance_keyframes = Some((&rebuilt, &pos, ltx_core::dfr::EPILOGUE_KEYFRAME_STRENGTH));
    pe.reference = Some((&v, 2));
    pe.sigmas = &STAGE_2;
    pe.freeze_audio = true;
    pe.video_tiles = Some(&tiles);
    let mut noise = fx.noise(Some("round2"), "epilogue");
    let e = pipe
        .dfr_pass(be, &fx.ctx, &pe, &mut noise, &mut || {})
        .unwrap();
    assert_eq!(noise.remaining(), 0);
    worst = worst.max(fx.check("epilogue", &e));
    assert!(worst <= TOL, "worst {worst:.3e} > {TOL:e}");
}

/// The whole recipe from scratch through `dfr_compose`, against the
/// reference's epilogue (errors compound over the six passes).
#[test]
fn dfr_compose_chain() {
    let fx = fixture();
    let recipe = DfrRecipe {
        width: 128,
        height: 128,
        num_frames: 41,
        frame_rate: 24.0,
        conditions: &fx.conds,
        temporal_rounds: 2,
        epilogue: true,
        stage1_sigmas: &STAGE_1,
        stage2_sigmas: &STAGE_2,
        temporal_sigmas: &TEMPORAL,
        eta: ltx_core::dfr::TEMPORAL_ANCESTRAL_ETA,
    };
    let stub = FnResample(temporal_stub);
    let mut noise = Noise::replay(fx.draws.clone());
    let mut stages = Vec::new();
    let out = fx
        .pipe
        .dfr_compose(
            &fx.be,
            &fx.ctx,
            &fx.up,
            Some(&stub as &dyn LatentResample<Cpu>),
            None,
            &recipe,
            &mut noise,
            &mut |s| stages.push(s.to_string()),
            &mut || {},
        )
        .unwrap();
    assert_eq!(noise.remaining(), 0);
    assert_eq!(stages.len(), 6, "{stages:?}");
    assert_eq!((out.requested_frames, out.frame_rate), (161, 96.0));
    // The shipped audio is stage 1's.
    let mut out = out;
    let audio = out.audio.clone();
    out.audio = get(&fx.fx, "epilogue.audio").0;
    let worst = fx.check("epilogue", &out);
    let worst = worst.max(rel(
        "shipped audio = stage 1's",
        &audio,
        &get(&fx.fx, "stage1.audio").0,
    ));
    assert!(worst <= TOL, "worst {worst:.3e} > {TOL:e}");
}

/// Stage 1 decoded (`output_type="np"`): the trimmed VAE decode and the
/// waveform cut to the request's duration.
#[test]
fn dfr_decode_stage1() {
    let fx = fixture();
    let dec = open("dfr_decode_tiny.safetensors");
    let mut p1 = DfrPass::new(64, 64, 41, 24.0);
    p1.conditions = &fx.conds;
    p1.sigmas = &STAGE_1;
    let mut noise = fx.noise(None, "stage1");
    let s1 = fx
        .pipe
        .dfr_pass(&fx.be, &fx.ctx, &p1, &mut noise, &mut || {})
        .unwrap();
    let (px, audio) = fx
        .pipe
        .dfr_decode(&fx.be, &s1, s1.requested_frames, true)
        .unwrap();
    assert_eq!((px.c, px.t, px.h, px.w), (3, 41, 64, 64));
    let v = fx.be.download(&px.buf);
    let hw = 64 * 64;
    let mut every4 = Vec::new();
    for c in 0..3 {
        for t in (0..41).step_by(4) {
            every4.extend_from_slice(&v[(c * 41 + t) * hw..(c * 41 + t + 1) * hw]);
        }
    }
    eprintln!("stage 1 decoded:");
    let mut worst = rel(
        "frames (every 4th)",
        &every4,
        &get(&dec, "decoded_every4").0,
    );
    let (a, _) = audio.unwrap();
    let (wave, ws) = get(&dec, "audio");
    assert_eq!(
        (a.channels, a.data.len()),
        (ws[0], wave.len()),
        "waveform shape"
    );
    worst = worst.max(rel("waveform", &a.data, &wave));
    assert!(worst <= TOL, "worst {worst:.3e} > {TOL:e}");
}

/// One temporal refine round with the real ×2 temporal latent upsampler
/// (`LatentUpsampler` in `UpsampleMode::Temporal`, the tiny weights of
/// `fixtures_upsampler_modes.py`) against `fixtures_dfr_temporal.py`: the
/// reference's stage-2 output in, its round-1 draws replayed.
#[test]
fn dfr_temporal_round_real_upsampler() {
    use ltx_model::latent_upsampler::UpsampleMode;
    let fx = fixture();
    let (be, pipe) = (&fx.be, &fx.pipe);
    let tfx = open("dfr_temporal_tiny.safetensors");
    let temporal = LatentUpsampler::load(
        be,
        LatentUpsamplerConfig::tiny_with(UpsampleMode::Temporal, 3),
        &open("latent_upsampler_temporal_tiny.safetensors"),
    )
    .unwrap();
    let v = fx.latent("stage2.video");
    let k = fx.latent("stage2.keyframes");
    let pos = fx.positions("stage2");
    let a1 = get(&fx.fx, "stage1.audio").0;
    let canvas = (v.f - 1) * 8 + 1;
    let r = TemporalRound {
        latents: &v,
        keyframes: &k,
        keyframe_positions: &pos,
        audio: &a1,
        conditions: &fx.conds,
        width: 128,
        height: 128,
        num_frames: canvas,
        frame_rate: 24.0,
        source_seconds: Some(canvas as f64 / 24.0),
        condition_num_frames: Some(41),
        round_index: 1,
        sigmas: &TEMPORAL,
        noise_scale: None,
        eta: ltx_core::dfr::TEMPORAL_ANCESTRAL_ETA,
    };
    let (flat, _) = get(&tfx, "draws");
    let (lens, _) = get(&tfx, "draw_lengths");
    let mut draws = Vec::new();
    let mut off = 0;
    for l in lens {
        draws.push(flat[off..off + l as usize].to_vec());
        off += l as usize;
    }
    let mut noise = Noise::replay(draws);
    let out = pipe
        .dfr_temporal_round(be, &fx.ctx, &temporal, &r, &mut noise, &mut || {})
        .unwrap();
    assert_eq!(noise.remaining(), 0);
    let layout: BTreeMap<String, serde_json::Value> =
        serde_json::from_str(&tfx.metadata("layout").expect("layout metadata")).unwrap();
    let want_pos: Vec<usize> = layout["round1.positions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    assert_eq!(out.keyframe_positions.clone().unwrap_or_default(), want_pos);
    let raw = |l: &Latent| {
        let mut l = l.clone();
        pipe.dfr_denormalize(&mut l);
        l.data
    };
    eprintln!("round 1, real temporal upsampler:");
    let worst = rel("video", &raw(&out.video), &get(&tfx, "round1.video").0)
        .max(rel(
            "keyframes",
            &raw(out.keyframes.as_ref().unwrap()),
            &get(&tfx, "round1.keyframes").0,
        ))
        .max(rel("audio", &out.audio, &get(&tfx, "round1.audio").0));
    assert!(worst <= TOL, "worst {worst:.3e} > {TOL:e}");
}
