//! The whole path through the binary on the tiny synthetic stack (CPU):
//! prompt → Gemma → connectors → DiT → VAE + audio VAE + vocoder, and
//! strobe's chain with its stitched soundtrack, and the two-stage recipe
//! through the tiny latent upsampler.

use std::process::Command;

fn ltx(args: &[&str], dir: &std::path::Path) {
    let out = Command::new(env!("CARGO_BIN_EXE_ltx"))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run ltx");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

fn y4m_frames(p: &std::path::Path) -> usize {
    let d = std::fs::read(p).unwrap();
    d.windows(6).filter(|w| w == b"FRAME\n").count()
}

fn wav_samples(p: &std::path::Path) -> usize {
    // 16-bit stereo PCM after a 44-byte header.
    (std::fs::read(p).unwrap().len() - 44) / 4
}

#[test]
fn generate_and_chain_on_the_synthetic_stack() {
    let dir = std::env::temp_dir().join(format!("ltx-cli-synth-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    ltx(&["generate", "--synthetic", "--backend", "cpu", "--prompt", "a fox", "--out", "one"], &dir);
    assert_eq!(y4m_frames(&dir.join("one.y4m")), 17);
    // The two-stage recipe with the tiny latent upsampler: 64×64 → 128×128.
    ltx(
        &["generate", "--synthetic", "--backend", "cpu", "--two-stage", "--prompt", "a fox", "--out", "two"],
        &dir,
    );
    assert_eq!(y4m_frames(&dir.join("two.y4m")), 17);
    let head = std::fs::read(dir.join("two.y4m")).unwrap();
    let head = String::from_utf8_lossy(&head[..64]);
    assert!(head.contains(" W128 H128 "), "{head}");
    // The same soundtrack length as the one-stage clip (the vocoder's raw output).
    assert_eq!(wav_samples(&dir.join("two.wav")), wav_samples(&dir.join("one.wav")));
    ltx(
        &[
            "chain", "--synthetic", "--backend", "cpu", "--frames", "25", "--clips", "3", "--prompt", "a fox",
            "--next-prompt", "a dog", "--out", "chain",
        ],
        &dir,
    );
    // 25 + 2 × (25 − 9) frames; audio exactly as long as the video at 48 kHz.
    assert_eq!(y4m_frames(&dir.join("chain.y4m")), 57);
    assert_eq!(wav_samples(&dir.join("chain.wav")), 57 * 2000);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The diffusion decoder (tiny, synthetic weights) in place of the VAE
/// decoder, `ltx decode` on the clip's `LTX_DUMP`, and the two-stage
/// recipe's AdaIN / tone-map options.
#[test]
fn diffusion_decode_and_upsample_options_on_the_synthetic_stack() {
    let dir = std::env::temp_dir().join(format!("ltx-cli-synth-dd-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_ltx"))
        .args(["generate", "--synthetic", "--backend", "cpu", "--diffusion-decode", "--prompt", "a fox", "--out", "dd"])
        .env("LTX_DUMP", dir.join("dump.safetensors"))
        .current_dir(&dir)
        .output()
        .expect("run ltx");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(y4m_frames(&dir.join("dd.y4m")), 17);
    let head = std::fs::read(dir.join("dd.y4m")).unwrap();
    assert!(String::from_utf8_lossy(&head[..64]).contains(" W64 H64 "));
    assert!(wav_samples(&dir.join("dd.wav")) > 0);
    ltx(&["decode", "--synthetic", "--backend", "cpu", "--dump", "dump.safetensors", "--out", "dec"], &dir);
    // The same decoder, latents and seed (0 vs the clip's 42: other noise).
    assert_eq!(y4m_frames(&dir.join("dec.y4m")), 17);
    ltx(
        &[
            "generate", "--synthetic", "--backend", "cpu", "--two-stage", "--adain-factor", "0.5", "--tone-map", "0.5",
            "--diffusion-decode", "--decode-steps", "2", "--prompt", "a fox", "--out", "two",
        ],
        &dir,
    );
    assert_eq!(y4m_frames(&dir.join("two.y4m")), 17);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The full transformer's recipe (shifted `--steps` ladder, CFG against the
/// default negative prompt, STG at the tiny DiT's last block, modality
/// isolation, rescale) through `generate` and a two-clip `chain`.
#[test]
fn guided_full_recipe_on_the_synthetic_stack() {
    let dir = std::env::temp_dir().join(format!("ltx-cli-synth-full-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    ltx(
        &["generate", "--synthetic", "--backend", "cpu", "--recipe", "full", "--steps", "3", "--prompt", "a fox", "--out", "full"],
        &dir,
    );
    assert_eq!(y4m_frames(&dir.join("full.y4m")), 17);
    ltx(
        &[
            "chain", "--synthetic", "--backend", "cpu", "--recipe", "full", "--steps", "2", "--frames", "25", "--clips",
            "2", "--prompt", "a fox", "--negative-prompt", "", "--stg-blocks", "0,1", "--out", "chain",
        ],
        &dir,
    );
    assert_eq!(y4m_frames(&dir.join("chain.y4m")), 41);
    let _ = std::fs::remove_dir_all(&dir);
}
