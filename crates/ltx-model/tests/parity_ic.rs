//! Parity of the in-context LoRA pipelines ([`Pipeline::denoise_ic`],
//! [`Pipeline::denoise_hdr`]) and of LTX original-format LoRA loading
//! ([`Adapter::open_ltx_file`] + [`Merged`]) with diffusers 0.43.0's
//! `LTX2InContextPipeline`, `LTX2HDRPipeline` and
//! `LTX2LoraLoaderMixin.load_lora_weights`, on the fixture written by
//! `scripts/reference/fixtures_ic.py` (the tiny components of
//! `fixtures_pipeline.py`, the reference's own noise draws):
//!
//! * `i1` references of two lengths and strengths, an index-0 condition, a
//!   keyframe, `conditioning_attention_strength` 0.6 with a pixel mask
//!   (the grouped self-attention mask), `motion_speed` 0.5;
//! * `i2` guidance on (CFG, STG, modality, rescale), the shifted scheduler
//!   with μ over the reference tokens too, `reference_downscale_factor` 2;
//! * `l` `i1`'s request through a LoRA in LTX's original key format at
//!   adapter weight 0.7, on the DiT and the connectors;
//! * `h1` / `h2` the HDR pipeline (replicate / reflect pad, a resized
//!   reference, STG + modality + rescale) to linear LogC3 output.

use ltx_core::{
    Backend,
    chain::Frames,
    lora::{Adapter, Merged},
    plan::Geometry,
    schedule::Schedule,
    weights::{SafetensorsDir, WeightSource},
};
use ltx_cpu::Cpu;
use ltx_model::{
    audio_vae::{AudioVae, AudioVaeConfig},
    connectors::{Connectors, ConnectorsConfig, TextContext},
    dit::{LoadOptions, LtxDit, LtxDitConfig},
    pipeline::{FrameCondition, GuidanceScales, Pipeline, Timings},
    pipeline_ic::{HdrRequest, IcRequest, PixelMask, Reference, scene_context},
    vae::{VaeConfig, VideoVae},
    vocoder::{Vocoder, VocoderConfig},
};
use std::path::PathBuf;

const TOL: f32 = 2e-3;
const SIGMAS: [f32; 4] = [1.0, 0.9875, 0.725, 0.421875];

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn open(name: &str) -> SafetensorsDir {
    SafetensorsDir::open(&path(name))
        .unwrap_or_else(|e| panic!("{name}: {e} (run scripts/reference/fixtures_*.py)"))
}

fn get(src: &SafetensorsDir, name: &str) -> (Vec<f32>, Vec<usize>) {
    let s = src.shape(name).unwrap_or_else(|e| panic!("{name}: {e}"));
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

fn frames(fx: &SafetensorsDir, name: &str) -> Frames {
    let (px, s) = get(fx, name);
    Frames::new(s[0], s[1], s[2], px.iter().map(|&v| v as u8).collect())
}

fn pipeline(be: &Cpu, dit_src: &dyn WeightSource) -> Pipeline<Cpu> {
    Pipeline {
        dit: LtxDit::load(be, LtxDitConfig::tiny(), dit_src, &LoadOptions::default()).unwrap(),
        vae: VideoVae::load(
            be,
            VaeConfig::tiny(),
            &open("vae_tiny.safetensors"),
            true,
            true,
        )
        .unwrap(),
        audio_vae: Some(
            AudioVae::load(
                be,
                AudioVaeConfig::tiny(),
                &open("audio_vae_tiny.safetensors"),
            )
            .unwrap(),
        ),
        vocoder: Some(
            Vocoder::load(be, VocoderConfig::tiny(), &open("vocoder_tiny.safetensors")).unwrap(),
        ),
    }
}

/// A prompt's context: the connectors on the real rows of the stacked
/// Gemma states (as `parity_pipeline`).
fn context(
    be: &Cpu,
    conn: &Connectors<Cpu>,
    fx: &SafetensorsDir,
    stacked: &str,
    mask: &str,
) -> TextContext<Cpu> {
    let (stacked, s) = get(fx, stacked);
    let (mask, _) = get(fx, mask);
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
    conn.forward_stacked(be, &be.upload(&lm), n, t).unwrap()
}

fn i1_request<'a>(fx: &SafetensorsDir, noise_case: &str, with_mask: bool) -> IcRequest<'a, Cpu> {
    let (am, s) = get(fx, "amask");
    IcRequest {
        geometry: Geometry::new(64, 64, 17, 24.0).unwrap(),
        schedule: Schedule::from_sigmas(&SIGMAS).unwrap(),
        seed: 0,
        conditions: vec![
            FrameCondition {
                frames: frames(fx, "i1.cond0"),
                index: 0,
                strength: 1.0,
            },
            FrameCondition {
                frames: frames(fx, "i1.cond1"),
                index: -1,
                strength: 0.8,
            },
        ],
        references: vec![
            Reference {
                frames: frames(fx, "i1.ref0"),
                strength: 1.0,
            },
            Reference {
                frames: frames(fx, "i1.ref1"),
                strength: 0.7,
            },
        ],
        downscale: 1,
        attention_strength: if with_mask { 0.6 } else { 1.0 },
        attention_mask: with_mask.then(|| PixelMask {
            f: s[0],
            h: s[1],
            w: s[2],
            data: am,
        }),
        motion_speed: 0.5,
        audio: true,
        use_cross_timestep: true,
        noise: Some((
            get(fx, &format!("{noise_case}.noise_video")).0,
            get(fx, &format!("{noise_case}.noise_audio")).0,
        )),
        guidance: None,
        negative: None,
    }
}

fn check_ic(
    be: &Cpu,
    pipe: &Pipeline<Cpu>,
    ctx: &TextContext<Cpu>,
    fx: &SafetensorsDir,
    name: &str,
    req: &IcRequest<'_, Cpu>,
    decode: bool,
) {
    eprintln!("case {name}:");
    let d = pipe
        .denoise_ic(be, ctx, req, &mut Timings::default(), &mut |_, _| {})
        .unwrap();
    let mut worst = rel(
        "final latents",
        &d.latents,
        &get(fx, &format!("{name}.latents")).0,
    );
    worst = worst.max(rel(
        "final audio latents",
        &d.audio,
        &get(fx, &format!("{name}.audio_latents")).0,
    ));
    if decode {
        let px = pipe.decode_video(be, &d).unwrap();
        worst = worst.max(rel(
            "decoded video",
            &be.download(&px.buf),
            &get(fx, &format!("{name}.decoded")).0,
        ));
    }
    assert!(worst <= TOL, "case {name}: {worst:.3e} > {TOL:e}");
}

/// Two references (17 and 9 frames, strengths 1 / 0.7), an index-0
/// condition and a keyframe, the grouped attention mask from strength 0.6
/// and a pixel mask, motion speed 0.5.
#[test]
fn ic_references_masked() {
    let be = Cpu;
    let fx = open("ic_tiny.safetensors");
    let pipe = pipeline(&be, &open("dit_tiny.safetensors"));
    let conn = Connectors::load(
        &be,
        &open("text_connectors_tiny.safetensors"),
        ConnectorsConfig::tiny(),
    )
    .unwrap();
    let ptx = open("pipeline_tiny.safetensors");
    let ctx = context(&be, &conn, &ptx, "prompt.stacked", "prompt.mask");
    check_ic(
        &be,
        &pipe,
        &ctx,
        &fx,
        "i1",
        &i1_request(&fx, "i1", true),
        true,
    );

    // Without the attention mask the same draws land elsewhere: the mask
    // is what the match measures.
    let d = pipe
        .denoise_ic(
            &be,
            &ctx,
            &i1_request(&fx, "i1", false),
            &mut Timings::default(),
            &mut |_, _| {},
        )
        .unwrap();
    let e = rel(
        "final latents without the mask",
        &d.latents,
        &get(&fx, "i1.latents").0,
    );
    assert!(
        e > 10.0 * TOL,
        "the attention mask changes nothing measurable ({e:.2e})"
    );
}

/// Guidance on, the shifted ladder over 15 tokens (12 base + 3 reference),
/// a half-size reference with doubled spatial positions, strength-0.5
/// attention mask in every guidance pass.
#[test]
fn ic_guided_downscaled() {
    let be = Cpu;
    let fx = open("ic_tiny.safetensors");
    let pipe = pipeline(&be, &open("dit_tiny.safetensors"));
    let conn = Connectors::load(
        &be,
        &open("text_connectors_tiny.safetensors"),
        ConnectorsConfig::tiny(),
    )
    .unwrap();
    let ptx = open("pipeline_tiny.safetensors");
    let ctx = context(&be, &conn, &ptx, "prompt.stacked", "prompt.mask");
    let neg = context(&be, &conn, &fx, "neg.stacked", "neg.mask");
    let schedule = Schedule::full(3, 15).unwrap();
    let want_sigmas = get(&fx, "i2.sigmas").0;
    rel("sigmas", &schedule.sigmas, &want_sigmas);
    let req = IcRequest {
        geometry: Geometry::new(64, 64, 17, 24.0).unwrap(),
        schedule,
        seed: 0,
        conditions: vec![],
        references: vec![Reference {
            frames: frames(&fx, "i2.ref0"),
            strength: 1.0,
        }],
        downscale: 2,
        attention_strength: 0.5,
        attention_mask: None,
        motion_speed: 1.0,
        audio: true,
        use_cross_timestep: true,
        noise: Some((get(&fx, "i2.noise_video").0, get(&fx, "i2.noise_audio").0)),
        guidance: Some(GuidanceScales {
            cfg: 3.0,
            audio_cfg: 2.0,
            stg: 1.0,
            audio_stg: 0.5,
            stg_blocks: vec![1],
            modality: 2.0,
            audio_modality: 1.5,
            rescale: 0.7,
            audio_rescale: 0.5,
        }),
        negative: Some(&neg),
    };
    check_ic(&be, &pipe, &ctx, &fx, "i2", &req, false);
}

/// `i1`'s request (no attention mask) with an original-format LoRA merged
/// at load into the DiT and the connectors, at adapter weight 0.7.
#[test]
fn ic_lora_original_format() {
    let be = Cpu;
    let fx = open("ic_tiny.safetensors");
    let lora = path("ic_lora_tiny.safetensors");
    let dit_ad = [Adapter::open_ltx_file(&lora, "transformer", 0.7).unwrap()];
    let conn_ad = [Adapter::open_ltx_file(&lora, "connectors", 0.7).unwrap()];
    let dit_base = open("dit_tiny.safetensors");
    let dit_src = Merged::new(&dit_base, &dit_ad);
    let pipe = pipeline(&be, &dit_src);
    assert!(
        dit_src.unused().is_empty(),
        "DiT LoRA modules not consumed: {:?}",
        dit_src.unused()
    );
    let conn_base = open("text_connectors_tiny.safetensors");
    let conn_src = Merged::new(&conn_base, &conn_ad);
    let conn = Connectors::load(&be, &conn_src, ConnectorsConfig::tiny()).unwrap();
    assert!(
        conn_src.unused().is_empty(),
        "connector LoRA modules not consumed: {:?}",
        conn_src.unused()
    );
    let ptx = open("pipeline_tiny.safetensors");
    let ctx = context(&be, &conn, &ptx, "prompt.stacked", "prompt.mask");
    check_ic(
        &be,
        &pipe,
        &ctx,
        &fx,
        "l",
        &i1_request(&fx, "l", false),
        false,
    );

    // Without the LoRA the same request lands far from the reference: the
    // merge is what the match measures.
    let plain = pipeline(&be, &open("dit_tiny.safetensors"));
    let conn = Connectors::load(
        &be,
        &open("text_connectors_tiny.safetensors"),
        ConnectorsConfig::tiny(),
    )
    .unwrap();
    let ctx = context(&be, &conn, &ptx, "prompt.stacked", "prompt.mask");
    let d = plain
        .denoise_ic(
            &be,
            &ctx,
            &i1_request(&fx, "l", false),
            &mut Timings::default(),
            &mut |_, _| {},
        )
        .unwrap();
    let e = rel(
        "final latents without the LoRA",
        &d.latents,
        &get(&fx, "l.latents").0,
    );
    assert!(
        e > 10.0 * TOL,
        "the LoRA changes nothing measurable ({e:.2e})"
    );
}

fn hdr_case(name: &str, ref_strength: f32, guidance: Option<GuidanceScales>) {
    let be = Cpu;
    let fx = open("ic_tiny.safetensors");
    let pipe = pipeline(&be, &open("dit_tiny.safetensors"));
    let (sv, s) = get(&fx, "scene.video");
    let (sa, _) = get(&fx, "scene.audio");
    let scene = scene_context(&be, &sv, &sa, s[0]);
    let req = HdrRequest {
        geometry: Geometry::new(64, 64, 17, 24.0).unwrap(),
        schedule: Schedule::from_sigmas(&SIGMAS).unwrap(),
        seed: 0,
        references: vec![Reference {
            frames: frames(&fx, &format!("{name}.ref0")),
            strength: ref_strength,
        }],
        downscale: 1,
        use_cross_timestep: false,
        noise: Some((
            get(&fx, &format!("{name}.noise_video")).0,
            get(&fx, &format!("{name}.noise_audio")).0,
        )),
        guidance,
    };
    eprintln!("case {name}:");
    let d = pipe
        .denoise_hdr(&be, &scene, &req, &mut Timings::default(), &mut |_, _| {})
        .unwrap();
    let mut worst = rel(
        "final latents",
        &d.latents,
        &get(&fx, &format!("{name}.latents")).0,
    );
    assert_eq!(
        d.audio,
        get(&fx, &format!("{name}.audio_latents")).0,
        "audio latents stay at the noise draw"
    );
    if fx.contains(&format!("{name}.hdr")) {
        let (hdr, _) = pipe.decode_hdr(&be, &d).unwrap();
        worst = worst.max(rel(
            "linear HDR frames",
            &hdr,
            &get(&fx, &format!("{name}.hdr")).0,
        ));
    }
    assert!(worst <= TOL, "case {name}: {worst:.3e} > {TOL:e}");
}

/// A 32×32 reference on the 64×64 canvas: no resize, replicate pad.
#[test]
fn hdr_replicate_pad() {
    hdr_case("h1", 1.0, None);
}

/// A 96×64 reference resized to 43×64 and reflect-padded, strength 0.9,
/// STG at block 0, modality 2, rescale 0.5 (video only).
#[test]
fn hdr_reflect_pad_guided() {
    hdr_case(
        "h2",
        0.9,
        Some(GuidanceScales {
            cfg: 1.0,
            audio_cfg: 1.0,
            stg: 1.0,
            audio_stg: 0.0,
            stg_blocks: vec![0],
            modality: 2.0,
            audio_modality: 1.0,
            rescale: 0.5,
            audio_rescale: 0.0,
        }),
    );
}

/// The released Ingredients IC-LoRA's header (fetched with an HTTP Range
/// request, no weights): every key maps through
/// [`ltx_core::lora::ltx_original_to_diffusers`] onto a linear of the
/// LTX-2.5 DiT manifest with matching shapes (`lora_A [r, in]`, `lora_B
/// [out, r]`), and the reference downscale factor is in the metadata.
#[test]
fn ingredients_header_maps_onto_the_ltx25_dit() {
    use std::collections::HashMap;
    let p = path("ic_lora_ingredients_header.json");
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
    assert_eq!(v["metadata"]["reference_downscale_factor"], "1");
    let manifest: HashMap<String, Vec<usize>> = ltx_model::dit::manifest(&LtxDitConfig::ltx25())
        .into_iter()
        .collect();
    let tensors = v["tensors"].as_object().unwrap();
    let shape = |k: &str| -> Vec<usize> {
        tensors[k]["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap() as usize)
            .collect()
    };
    let mut modules = 0;
    for k in tensors.keys() {
        let Some(m) = k.strip_suffix(".lora_A.weight") else {
            assert!(k.ends_with(".lora_B.weight"), "{k}: not a LoRA pair key");
            continue;
        };
        let (component, module) =
            ltx_core::lora::ltx_original_to_diffusers(m).unwrap_or_else(|| panic!("{k}"));
        assert_eq!(component, "transformer", "{k}");
        let w = manifest
            .get(&format!("{module}.weight"))
            .unwrap_or_else(|| panic!("{k} → {module}: not a weight of the LTX-2.5 DiT"));
        let (a, b) = (shape(k), shape(&format!("{m}.lora_B.weight")));
        assert_eq!(
            (b[0], a[1]),
            (w[0], w[1]),
            "{module}: LoRA shapes vs weight"
        );
        assert_eq!(a[0], b[1], "{module}: ranks");
        modules += 1;
    }
    assert_eq!(modules, 480);
}
