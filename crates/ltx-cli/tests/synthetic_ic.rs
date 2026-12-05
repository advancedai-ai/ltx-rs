//! `ltx ic` and `ltx hdr` through the binary on the tiny synthetic stack
//! (CPU): references (two, one with a strength), the tiny original-format
//! LoRA fixture merged into the DiT and the connectors, the attention mask,
//! motion speed and a frame condition; HDR with a half-size reference and
//! STG, written as `.npy` + an sRGB `.y4m` preview.

use std::process::Command;

fn ltx(args: &[&str], dir: &std::path::Path) {
    let out = Command::new(env!("CARGO_BIN_EXE_ltx"))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run ltx");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn y4m_frames(p: &std::path::Path) -> usize {
    let d = std::fs::read(p).unwrap();
    d.windows(6).filter(|w| w == b"FRAME\n").count()
}

#[test]
fn ic_and_hdr_on_the_synthetic_stack() {
    let dir = std::env::temp_dir().join(format!("ltx-cli-ic-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lora = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../ltx-model/tests/fixtures/ic_lora_tiny.safetensors");
    let lora = format!("{}:0.7", lora.display());
    ltx(
        &[
            "generate",
            "--synthetic",
            "--backend",
            "cpu",
            "--prompt",
            "a fox",
            "--no-audio",
            "--out",
            "ref",
        ],
        &dir,
    );
    ltx(
        &[
            "ic",
            "--synthetic",
            "--backend",
            "cpu",
            "--prompt",
            "a fox",
            "--reference",
            "ref.y4m:0.9",
            "--reference",
            "ref.y4m",
            "--lora",
            &lora,
            "--attention-strength",
            "0.5",
            "--attention-mask",
            "ref.y4m",
            "--motion-speed",
            "0.5",
            "--cond",
            "ref.y4m",
            "--out",
            "ic",
        ],
        &dir,
    );
    assert_eq!(y4m_frames(&dir.join("ic.y4m")), 17);
    assert!(dir.join("ic.wav").exists());
    ltx(
        &[
            "hdr",
            "--synthetic",
            "--backend",
            "cpu",
            "--reference",
            "ref.y4m",
            "--downscale",
            "2",
            "--stg-scale",
            "1",
            "--stg-blocks",
            "0",
            "--out",
            "hdr",
        ],
        &dir,
    );
    assert_eq!(y4m_frames(&dir.join("hdr.y4m")), 17);
    let npy = std::fs::read(dir.join("hdr.npy")).unwrap();
    let hl = u16::from_le_bytes([npy[8], npy[9]]) as usize;
    assert_eq!(npy.len(), 10 + hl + 17 * 64 * 64 * 3 * 4);
    let _ = std::fs::remove_dir_all(&dir);
}
