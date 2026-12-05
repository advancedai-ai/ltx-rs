//! Image preparation for Gemma 4's vision tower as LTX-2.5's I2V prompt
//! enhancement runs it:
//!
//! 1. diffusers 0.43.0 `_prepare_enhance_image`: the condition frame's long
//!    side to 896 with PIL's bicubic (`Image.resize`, 8-bit fixed point,
//!    22 fractional bits, horizontal pass then vertical through an 8-bit
//!    intermediate);
//! 2. transformers' `Gemma4ImageProcessor` (the torchvision backend the
//!    released `processor/` loads): an aspect-preserving resize into the
//!    patch budget (`get_aspect_ratio_preserving_size`: 280 soft tokens ·
//!    3² patches of 16², sides multiples of 48) with torchvision's uint8
//!    bicubic antialias (torch's CPU kernel: the same separable filter, int16
//!    weights at the largest precision that fits), ×1/255, patchify
//!    (`(py, px, c)` per patch, patches row-major), positions `(x, y)`.
//!
//! The processor pads to the budget with `(−1, −1)` positions; those rows are
//! masked as keys and dropped by the pooler, so they are never produced
//! here.

use ltx_core::{Error, Result};

/// An 8-bit RGB image, row-major `[height, width, 3]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Rgb8 {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// Which implementation's fixed-point bicubic to reproduce.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Resampler {
    /// Pillow's `ImagingResample` (22 fractional bits).
    Pil,
    /// torch's CPU uint8 antialias kernel (int16 weights).
    Torch,
}

fn bicubic_pil(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

fn bicubic_torch(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

/// Per output index: first input index and integer weights.
struct Coeffs {
    xmin: Vec<usize>,
    w: Vec<Vec<i32>>,
    precision: u32,
}

fn coeffs(input: usize, output: usize, r: Resampler) -> Coeffs {
    let scale = input as f64 / output as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ss = 1.0 / filterscale;
    let filter = match r {
        Resampler::Pil => bicubic_pil,
        Resampler::Torch => bicubic_torch,
    };
    let mut xmins = Vec::with_capacity(output);
    let mut ws: Vec<Vec<f64>> = Vec::with_capacity(output);
    let mut wmax = 0f64;
    for xx in 0..output {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(input as i64) as usize;
        let mut k: Vec<f64> = (xmin..xmax)
            .map(|x| filter((x as f64 - center + 0.5) * ss))
            .collect();
        let total: f64 = k.iter().sum();
        if total != 0.0 {
            for v in &mut k {
                *v /= total;
                wmax = wmax.max(*v);
            }
        }
        xmins.push(xmin);
        ws.push(k);
    }
    let precision = match r {
        Resampler::Pil => 22,
        Resampler::Torch => {
            let mut p = 0u32;
            while p < 22 {
                let next = (0.5 + wmax * (1u64 << (p + 1)) as f64) as i64;
                if next >= 1 << 15 {
                    break;
                }
                p += 1;
            }
            p
        }
    };
    let one = (1u64 << precision) as f64;
    let w = ws
        .into_iter()
        .map(|k| {
            k.into_iter()
                .map(|v| {
                    let s = v * one;
                    (if s < 0.0 { s - 0.5 } else { s + 0.5 }) as i32
                })
                .collect()
        })
        .collect();
    Coeffs {
        xmin: xmins,
        w,
        precision,
    }
}

fn clip8(acc: i64, precision: u32) -> u8 {
    (acc >> precision).clamp(0, 255) as u8
}

/// Bicubic resize (antialiased when shrinking), horizontal pass first, each
/// pass rounding to 8 bits; an unchanged axis is not resampled.
pub fn resize(img: &Rgb8, width: usize, height: usize, r: Resampler) -> Rgb8 {
    let mut cur = img.clone();
    if width != cur.width {
        let c = coeffs(cur.width, width, r);
        let mut out = vec![0u8; cur.height * width * 3];
        let half = 1i64 << (c.precision - 1);
        for y in 0..cur.height {
            let row = &cur.data[y * cur.width * 3..][..cur.width * 3];
            for x in 0..width {
                for ch in 0..3 {
                    let mut acc = half;
                    for (j, &w) in c.w[x].iter().enumerate() {
                        acc += row[(c.xmin[x] + j) * 3 + ch] as i64 * w as i64;
                    }
                    out[(y * width + x) * 3 + ch] = clip8(acc, c.precision);
                }
            }
        }
        cur = Rgb8 {
            width,
            height: cur.height,
            data: out,
        };
    }
    if height != cur.height {
        let c = coeffs(cur.height, height, r);
        let mut out = vec![0u8; height * cur.width * 3];
        let half = 1i64 << (c.precision - 1);
        let stride = cur.width * 3;
        for y in 0..height {
            for i in 0..stride {
                let mut acc = half;
                for (j, &w) in c.w[y].iter().enumerate() {
                    acc += cur.data[(c.xmin[y] + j) * stride + i] as i64 * w as i64;
                }
                out[y * stride + i] = clip8(acc, c.precision);
            }
        }
        cur = Rgb8 {
            width: cur.width,
            height,
            data: out,
        };
    }
    cur
}

/// diffusers `_prepare_enhance_image`: the long side to `long_side` (896)
/// with PIL bicubic, the other side truncated.
pub fn prepare_enhance_image(img: &Rgb8, long_side: usize) -> Rgb8 {
    let scale = long_side as f64 / img.width.max(img.height) as f64;
    let (w, h) = (
        (img.width as f64 * scale) as usize,
        (img.height as f64 * scale) as usize,
    );
    if (w, h) == (img.width, img.height) {
        return img.clone();
    }
    resize(img, w, h, Resampler::Pil)
}

/// transformers `get_aspect_ratio_preserving_size`: `(height, width)`.
pub fn aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    patch: usize,
    max_patches: usize,
    pooling: usize,
) -> Result<(usize, usize)> {
    let total = (height * width) as f64;
    let target_px = (max_patches * patch * patch) as f64;
    let factor = (target_px / total).sqrt();
    let side = pooling * patch;
    let mut th = ((factor * height as f64) / side as f64).floor() as usize * side;
    let mut tw = ((factor * width as f64) / side as f64).floor() as usize * side;
    if th == 0 && tw == 0 {
        return Err(Error::Msg(format!(
            "Gemma 4 image processor: {height}x{width} resizes to 0x0"
        )));
    }
    let max_side = (max_patches / (pooling * pooling)) * side;
    if th == 0 {
        th = side;
        tw = ((width as f64 / height as f64).floor() as usize * side).min(max_side);
    } else if tw == 0 {
        tw = side;
        th = ((height as f64 / width as f64).floor() as usize * side).min(max_side);
    }
    if th * tw > max_patches * patch * patch {
        return Err(Error::Msg(format!(
            "Gemma 4 image processor: {height}x{width} → {th}x{tw} exceeds {max_patches} patches"
        )));
    }
    Ok((th, tw))
}

/// The vision tower's input: real patches only.
#[derive(Debug, Clone)]
pub struct Patches {
    /// `[n, patch·patch·3]` in `[0, 1]`.
    pub pixels: Vec<f32>,
    /// `(x, y)` per patch.
    pub positions: Vec<(usize, usize)>,
    /// Patch grid `(width, height)`.
    pub grid: (usize, usize),
    pub patch: usize,
}

impl Patches {
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }
}

/// `Gemma4ImageProcessor` settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageProcessor {
    pub patch: usize,
    pub max_soft_tokens: usize,
    pub pooling: usize,
}

impl ImageProcessor {
    /// The released `processor/processor_config.json`.
    pub fn gemma4() -> Self {
        Self {
            patch: 16,
            max_soft_tokens: 280,
            pooling: 3,
        }
    }

    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let v = v.get("image_processor").unwrap_or(v);
        let d = Self::gemma4();
        let u = |k: &str, d: usize| v.get(k).and_then(|x| x.as_u64()).map_or(d, |x| x as usize);
        let p = Self {
            patch: u("patch_size", d.patch),
            max_soft_tokens: u("max_soft_tokens", d.max_soft_tokens),
            pooling: u("pooling_kernel_size", d.pooling),
        };
        for (k, want) in [
            ("do_normalize", false),
            ("do_rescale", true),
            ("do_resize", true),
        ] {
            if let Some(b) = v.get(k).and_then(|x| x.as_bool())
                && b != want
            {
                return Err(Error::Config(format!(
                    "Gemma 4 image processor: `{k}` = {b} is not ported"
                )));
            }
        }
        if let Some(r) = v.get("resample").and_then(|x| x.as_u64())
            && r != 3
        {
            return Err(Error::Config(format!(
                "Gemma 4 image processor: resample {r} (only bicubic, 3)"
            )));
        }
        Ok(p)
    }

    /// The resized image the processor patchifies.
    pub fn resize(&self, img: &Rgb8) -> Result<Rgb8> {
        let max_patches = self.max_soft_tokens * self.pooling * self.pooling;
        let (h, w) = aspect_ratio_preserving_size(
            img.height,
            img.width,
            self.patch,
            max_patches,
            self.pooling,
        )?;
        Ok(if (w, h) == (img.width, img.height) {
            img.clone()
        } else {
            resize(img, w, h, Resampler::Torch)
        })
    }

    /// Resize, rescale and patchify.
    pub fn process(&self, img: &Rgb8) -> Result<Patches> {
        let r = self.resize(img)?;
        Ok(self.patchify(&r))
    }

    pub fn patchify(&self, r: &Rgb8) -> Patches {
        let p = self.patch;
        let (gw, gh) = (r.width / p, r.height / p);
        let scale = (1.0f64 / 255.0) as f32;
        let mut pixels = Vec::with_capacity(gw * gh * p * p * 3);
        let mut positions = Vec::with_capacity(gw * gh);
        for py in 0..gh {
            for px in 0..gw {
                for y in 0..p {
                    for x in 0..p {
                        for c in 0..3 {
                            let v = r.data[((py * p + y) * r.width + px * p + x) * 3 + c];
                            pixels.push(v as f32 * scale);
                        }
                    }
                }
                positions.push((px, py));
            }
        }
        Patches {
            pixels,
            positions,
            grid: (gw, gh),
            patch: p,
        }
    }

    /// Soft tokens of a processed image (`num_soft_tokens_per_image`).
    pub fn soft_tokens(&self, p: &Patches) -> usize {
        p.len() / (self.pooling * self.pooling)
    }
}
