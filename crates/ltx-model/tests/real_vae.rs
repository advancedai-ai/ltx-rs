//! The released LTX-2.5 video VAE on real latents against diffusers, stage
//! by stage (opt-in: needs the weights).
//!
//!     LTX_REAL_VAE=<tree>/vae LTX_REAL_VAE_REF=ref_crop.safetensors \
//!       cargo test --release -p ltx-model --test real_vae -- --nocapture
//!
//! `ref_crop.safetensors` holds a crop of real denormalised latents, the
//! decoder's stage outputs and the frames from diffusers in f32 (written
//! by `scripts/reference/real_vae_ref.py`).

use ltx_core::{
    Backend,
    weights::{SafetensorsDir, WeightSource},
};
use ltx_cpu::Cpu;
use ltx_model::vae::{VaeConfig, VideoVae, Vol};
use std::path::PathBuf;

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

#[test]
fn released_vae_decodes_real_latents_like_diffusers() {
    let (Some(dir), Some(refp)) = (
        std::env::var_os("LTX_REAL_VAE"),
        std::env::var_os("LTX_REAL_VAE_REF"),
    ) else {
        eprintln!("skipped: set LTX_REAL_VAE and LTX_REAL_VAE_REF");
        return;
    };
    let dir = PathBuf::from(dir);
    let cfg =
        VaeConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let src = SafetensorsDir::open(&dir).unwrap();
    let be = Cpu;
    let vae = VideoVae::load(&be, cfg, &src, false, true).unwrap();
    let r = SafetensorsDir::open(&PathBuf::from(refp)).unwrap();
    let shape = r.shape("latents").unwrap();
    let z = Vol {
        buf: be.upload(&r.get("latents", &shape).unwrap()),
        c: shape[0],
        t: shape[1],
        h: shape[2],
        w: shape[3],
    };
    let mut worst = 0f32;
    let out = vae
        .decode_tapped(&be, &z, &mut |name, v| {
            let s = r.shape(name).unwrap();
            let want = r.get(name, &s).unwrap();
            let got = be.download(&v.buf);
            let e = rel(&got[..want.len()], &want);
            eprintln!("{name:8} {:?} rel {e:.2e}", [v.c, v.t, v.h, v.w]);
            worst = worst.max(e);
        })
        .unwrap();
    let s = r.shape("out").unwrap();
    let want = r.get("out", &s).unwrap();
    let e = rel(&be.download(&out.buf)[..want.len()], &want);
    eprintln!("frames   {s:?} rel {e:.2e}");
    assert!(
        e < 2e-3 && worst < 2e-3,
        "stage {worst:.2e}, frames {e:.2e}"
    );
}
