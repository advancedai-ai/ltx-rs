//! Conditioning inputs prepared outside the library: the H.264 CRF
//! re-compression of single-image conditions (through the `ffmpeg` binary)
//! and the audio condition (a WAV → normalised audio latents through the
//! audio VAE encoder).

use crate::media::{self, Image};
use anyhow::{Context, Result, bail};
use ltx_core::{
    Backend, chain::Frames, plan::Geometry, weights::SafetensorsDir, weights::Synthetic,
};
use ltx_model::{
    audio_mel,
    audio_vae::{AudioEncoder, AudioVaeConfig},
    pipeline::AudioLatents,
};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

/// `LTX2_5_IMAGE_CRF` (diffusers `pipelines/ltx2/utils.py`): the CRF
/// LTX-2.5 was trained against (`resolve_default_image_crf` for a Gemma 4
/// text encoder; 33 for the LTX-2 generations before it).
pub const LTX25_IMAGE_CRF: u32 = 18;

fn ffmpeg() -> String {
    std::env::var("LTX_FFMPEG").unwrap_or_else(|_| "ffmpeg".into())
}

/// Run `ffmpeg args` with `input` on stdin, return stdout.
fn pipe(args: &[&str], input: Vec<u8>) -> Result<Vec<u8>> {
    let bin = ffmpeg();
    let mut child = Command::new(&bin)
        .args(["-nostdin", "-hide_banner", "-v", "error"])
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| {
            format!("run {bin} (CRF re-compression of image conditions needs ffmpeg with libx264; --cond-crf 0 skips it)")
        })?;
    let mut stdin = child.stdin.take().expect("piped stdin");
    let writer = std::thread::spawn(move || stdin.write_all(&input));
    let mut out = Vec::new();
    child
        .stdout
        .take()
        .expect("piped stdout")
        .read_to_end(&mut out)?;
    let mut err = String::new();
    child
        .stderr
        .take()
        .expect("piped stderr")
        .read_to_string(&mut err)?;
    let status = child.wait()?;
    let _ = writer.join();
    if !status.success() {
        bail!("{bin} {}: {status}: {}", args.join(" "), err.trim());
    }
    Ok(out)
}

/// `apply_image_conditioning_crf(image, crf)`: crop to even width and
/// height (top-left), encode one frame with libx264 (`crf`, preset
/// `veryfast`, rate 1) and decode it back to RGB. `crf == 0` returns the
/// image as is.
///
/// The arguments reproduce PyAV's (the reference's) choices exactly, which
/// ffmpeg's command line does not make by default: the RGB → yuv420p
/// conversion and back with swscale's *bilinear* flag (PyAV's
/// `reformat` default) and x264's *sliced* threads (PyAV opens codecs with
/// `thread_type = SLICE` and an automatic count, so the frame is cut into
/// one slice per core; ffmpeg's frame threads code it as one slice). With
/// ffmpeg's defaults (bicubic auto-inserted scaler, frame threads) a
/// 1248×720 frame came out 39.8 dB from PyAV's, 29 levels off at worst;
/// with the bilinear scaler alone 50.9 dB. With both, the
/// decoded frame is byte-identical to PyAV 19.0.2's (FFmpeg 8, x264 core
/// 165) from Ubuntu's ffmpeg 6.1.1 (x264 core 164) on the same machine. The
/// slice count follows the core count in both, so so does the result.
pub fn recompress(img: &Image, crf: u32) -> Result<Image> {
    if crf == 0 {
        return Ok(img.clone());
    }
    let (w, h) = (img.width / 2 * 2, img.height / 2 * 2);
    if w == 0 || h == 0 {
        bail!(
            "a {}x{} image is too small to re-compress",
            img.width,
            img.height
        );
    }
    let mut rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        rgb.extend_from_slice(&img.rgb[y * img.width * 3..][..w * 3]);
    }
    let size = format!("{w}x{h}");
    let crf_s = crf.to_string();
    let h264 = pipe(
        &[
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &size,
            "-r",
            "1",
            "-i",
            "-",
            "-vf",
            "scale=flags=bilinear,format=yuv420p",
            "-thread_type",
            "slice",
            "-c:v",
            "libx264",
            "-crf",
            &crf_s,
            "-preset",
            "veryfast",
            "-f",
            "h264",
            "-",
        ],
        rgb,
    )?;
    let out = pipe(
        &[
            "-f",
            "h264",
            "-i",
            "-",
            "-frames:v",
            "1",
            "-vf",
            "scale=flags=bilinear",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        h264,
    )?;
    if out.len() != w * h * 3 {
        bail!("ffmpeg decoded {} bytes for a {w}x{h} frame", out.len());
    }
    Ok(Image::new(w, h, out))
}

/// `preprocess_conditions`' rule: a single-frame condition is re-compressed
/// at `crf` (multi-frame video conditions are not).
pub fn condition_frames(imgs: &[Image], crf: u32) -> Result<Frames> {
    if imgs.len() == 1 && crf != 0 {
        let t0 = std::time::Instant::now();
        let im = recompress(&imgs[0], crf)?;
        eprintln!(
            "image condition re-compressed at CRF {crf} ({}x{}, {:.2}s)",
            im.width,
            im.height,
            t0.elapsed().as_secs_f64()
        );
        media::to_frames(&[im])
    } else {
        media::to_frames(imgs)
    }
}

/// The audio condition: a WAV (any rate, mono or stereo) padded with
/// silence or cut to the clip's duration plus one latent frame, through the
/// mel front end and the audio VAE encoder (`<model_dir>/audio_vae`, or the
/// tiny config on synthetic weights), normalised and packed, then cut to the
/// clip's `audio_frames` (the encoder is causal along time, so the cut
/// drops only the tail).
pub fn audio_latents<B: Backend>(
    be: &B,
    path: &Path,
    g: &Geometry,
    model_dir: Option<&Path>,
    synthetic: bool,
) -> Result<AudioLatents> {
    let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let rate = wav_rate(&data).with_context(|| format!("{}", path.display()))?;
    // At its own rate: the identity in `decode_wav`'s resampler.
    let [l, r] = media::decode_wav(&data, rate).with_context(|| format!("{}", path.display()))?;
    let (cfg, enc) = if synthetic {
        let cfg = AudioVaeConfig::tiny();
        (
            cfg.clone(),
            AudioEncoder::load(be, cfg, &Synthetic { seed: 7 })?,
        )
    } else {
        let dir = model_dir
            .context("--cond-audio needs --model-dir (audio_vae/) or --synthetic")?
            .join("audio_vae");
        let src = SafetensorsDir::open(&dir).with_context(|| format!("open {}", dir.display()))?;
        let cfg = AudioVaeConfig::ltx25();
        (cfg.clone(), AudioEncoder::load(be, cfg, &src)?)
    };
    let latent_s = (cfg.mel_hop_length * ltx_model::audio_vae::LATENT_DOWNSAMPLE) as f64
        / cfg.sample_rate as f64;
    let n = ((g.duration_s() + latent_s) * rate as f64).ceil() as usize;
    let fit = |mut c: Vec<f32>| {
        c.resize(n, 0.0);
        c
    };
    let (mel, t) = audio_mel::waveform_to_mel(
        &[fit(l), fit(r)],
        rate,
        cfg.sample_rate,
        cfg.mel_hop_length,
        cfg.mel_bins,
    );
    let (z, frames) = enc.encode(be, &be.upload(&mel), t)?;
    let want = g.audio_frames();
    if frames < want {
        bail!(
            "{} audio latent frames from {} mel frames, the clip needs {want}",
            frames,
            t
        );
    }
    let mut packed = enc.pack_normalize(&z, frames);
    packed.truncate(want * cfg.packed_dim());
    eprintln!(
        "audio condition: {} ({:.2} s at {rate} Hz used) -> {want} latent frames",
        path.display(),
        n as f64 / rate as f64
    );
    Ok(AudioLatents {
        packed,
        frames: want,
    })
}

/// The sample rate in a WAV's `fmt ` chunk.
fn wav_rate(data: &[u8]) -> Result<usize> {
    if data.len() < 12 || &data[..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        bail!("not a WAV file");
    }
    let mut pos = 12usize;
    while pos + 8 <= data.len() {
        let len = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if &data[pos..pos + 4] == b"fmt " && pos + 16 <= data.len() {
            return Ok(u32::from_le_bytes(data[pos + 12..pos + 16].try_into().unwrap()) as usize);
        }
        pos += 8 + len + (len & 1);
    }
    bail!("WAV without fmt chunk")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn have_ffmpeg() -> bool {
        Command::new(ffmpeg())
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    /// The re-compressed frame against PyAV's (`apply_image_conditioning_crf`
    /// on the same image, `scripts/reference/fixtures_crf.py`).
    #[test]
    fn crf_matches_pyav() {
        if !have_ffmpeg() {
            eprintln!("SKIP: no ffmpeg on PATH (LTX_FFMPEG)");
            return;
        }
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/crf_tiny.safetensors");
        let src = SafetensorsDir::open(&p).expect("run scripts/reference/fixtures_crf.py");
        use ltx_core::weights::WeightSource;
        let s = src.shape("input").unwrap();
        let px: Vec<u8> = src
            .get("input", &s)
            .unwrap()
            .iter()
            .map(|&v| v as u8)
            .collect();
        let img = Image::new(s[1], s[0], px);
        for crf in [18u32, 33] {
            let name = format!("crf{crf}");
            let ws = src.shape(&name).unwrap();
            let want: Vec<u8> = src
                .get(&name, &ws)
                .unwrap()
                .iter()
                .map(|&v| v as u8)
                .collect();
            let got = recompress(&img, crf).unwrap();
            assert_eq!((got.height, got.width), (ws[0], ws[1]), "even crop");
            let (mut worst, mut se) = (0i32, 0f64);
            for (a, b) in got.rgb.iter().zip(&want) {
                let d = *a as i32 - *b as i32;
                worst = worst.max(d.abs());
                se += (d * d) as f64;
            }
            let mse = se / want.len() as f64;
            let psnr = if mse == 0.0 {
                f64::INFINITY
            } else {
                10.0 * (255f64 * 255.0 / mse).log10()
            };
            eprintln!("CRF {crf}: max {worst} level(s) off PyAV, PSNR {psnr:.1} dB");
            // Byte-identical when the slice counts agree (same core count as
            // the fixture's machine); else a different, equally valid encode.
            assert!(psnr > 40.0, "CRF {crf}: {psnr:.1} dB from PyAV");
            if std::env::var("LTX_CRF_EXACT").is_ok_and(|v| v == "1") {
                assert_eq!(worst, 0, "CRF {crf}");
            }
        }
        assert_eq!(recompress(&img, 0).unwrap(), img);
    }

    #[test]
    fn audio_condition_on_the_tiny_encoder() {
        let dir = std::env::temp_dir().join(format!("ltx-cond-audio-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("a.wav");
        let s: Vec<f32> = (0..30000).map(|i| (i as f32 * 0.03).sin() * 0.3).collect();
        media::write_wav(&wav, &[s.clone(), s], 22050).unwrap();
        let g = Geometry::new(64, 64, 17, 24.0).unwrap();
        let a = audio_latents(&ltx_cpu::Cpu, &wav, &g, None, true).unwrap();
        assert_eq!(a.frames, g.audio_frames());
        assert_eq!(
            a.packed.len(),
            a.frames * AudioVaeConfig::tiny().packed_dim()
        );
        assert!(a.packed.iter().all(|v| v.is_finite()));
        std::fs::remove_dir_all(&dir).ok();
    }
}
