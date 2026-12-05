//! `generate`'s conditioning flags through the binary on the tiny synthetic
//! stack (CPU): a single-image condition re-compressed at the default CRF
//! (when ffmpeg is on PATH), `--motion-speed`, and `--cond-audio` with a
//! ladder starting below 1, so the audio latents survive the re-noising.

use std::path::{Path, PathBuf};
use std::process::Command;

fn ltx(args: &[&str], dir: &Path) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_ltx"))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run ltx");
    let err = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "{err}");
    err
}

fn write_wav(p: &Path, rate: u32, samples: &[i16]) {
    let mut d = Vec::new();
    let data_len = (samples.len() * 2) as u32;
    d.extend(b"RIFF");
    d.extend((36 + data_len).to_le_bytes());
    d.extend(b"WAVEfmt ");
    d.extend(16u32.to_le_bytes());
    d.extend(1u16.to_le_bytes());
    d.extend(1u16.to_le_bytes()); // mono
    d.extend(rate.to_le_bytes());
    d.extend((rate * 2).to_le_bytes());
    d.extend(2u16.to_le_bytes());
    d.extend(16u16.to_le_bytes());
    d.extend(b"data");
    d.extend(data_len.to_le_bytes());
    for s in samples {
        d.extend(s.to_le_bytes());
    }
    std::fs::write(p, d).unwrap();
}

#[test]
fn image_crf_motion_speed_and_audio_condition() {
    let dir = std::env::temp_dir().join(format!("ltx-cli-cond-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let img = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/runs/2026-12-03-runpod-pro6000-first-real/06-i2v.jpg");
    let ffmpeg = Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success());
    let wav = dir.join("a.wav");
    let s: Vec<i16> = (0..12000)
        .map(|i| ((i as f32 * 0.07).sin() * 9000.0) as i16)
        .collect();
    write_wav(&wav, 22050, &s);
    let mut args = vec![
        "generate",
        "--synthetic",
        "--backend",
        "cpu",
        "--prompt",
        "a fox",
        "--out",
        "c",
        "--cond",
        img.to_str().unwrap(),
        "--motion-speed",
        "0.5",
        "--cond-audio",
        "a.wav",
        "--sigmas",
        "stage2",
    ];
    if !ffmpeg {
        eprintln!("no ffmpeg on PATH: --cond-crf 0");
        args.extend(["--cond-crf", "0"]);
    }
    let err = ltx(&args, &dir);
    if ffmpeg {
        assert!(err.contains("re-compressed at CRF 18"), "{err}");
    }
    assert!(err.contains("audio condition"), "{err}");
    assert!(dir.join("c.y4m").exists() && dir.join("c.wav").exists());
    let _ = std::fs::remove_dir_all(&dir);
}
