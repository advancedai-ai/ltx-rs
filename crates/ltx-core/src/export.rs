//! Quantized checkpoints: the DiT with its block linears stored as int8 or
//! 4-bit codes (fastwan-rs's `quant/1` format, one safetensors file), and
//! merged-adapter exports.
//!
//! A quantized linear `X` (`X.weight` in Diffusers) becomes, by
//! [`WeightQuant::for_key`]:
//!
//! | tensor | int8 | 4-bit |
//! |---|---|---|
//! | `X.weight.q8` / `X.weight.q4` | I8 `[out, in]` | U8 `[out, in/2]`, element `2i` low nibble |
//! | `X.weight.scale` | F32 `[out, in/group]` | F16 `[out, in/group]` |
//! | `X.weight.zero` | — | F16 `[out, in/group]` |
//!
//! Every other tensor keeps its name and is stored as F16 when its values fit
//! (F32 if not; BF16 / F16 sources copied). Metadata `ltx.format = "quant/1"`,
//! `ltx.weights = "<format>"`. A stored file decides its own format: the loader
//! reads the codes as they are ([`crate::weights::WeightSource::stored`]).

use crate::{
    Error, Result,
    quant::{Mxfp8, Q4, Q8, Stored, WeightQuant},
    weights::{Manifest, WeightSource},
};
use safetensors::Dtype;
use std::collections::HashMap;
use std::path::Path;

/// One tensor to write: name, dtype, shape, little-endian bytes.
pub type Tensor = (String, Dtype, Vec<usize>, Vec<u8>);

/// A hook that can rewrite a weight before it is stored (adapter merging).
pub type Patch<'a> = &'a dyn Fn(&str, &mut [f32], &[usize]) -> Result<()>;

/// The DiT's tensors with the block linears quantized as `quant` says, after
/// `patch` (if any) has edited each f32 weight. `names` is the DiT's
/// manifest and `layers` its depth (MXFP8 keeps the edge blocks native).
pub fn quantize_dit(
    src: &dyn WeightSource,
    names: &Manifest,
    layers: usize,
    quant: WeightQuant,
    patch: Option<Patch<'_>>,
) -> Result<Vec<Tensor>> {
    let mut out = Vec::new();
    for (name, shape) in names.iter().cloned() {
        let key = name.strip_suffix(".weight");
        let fmt = key.map_or(WeightQuant::Native, |k| quant.for_layer_key(k, layers));
        let mut w = match (key, src.stored(key.unwrap_or(""))?) {
            (Some(_), Some(stored)) => stored.dequantize(),
            _ => src.get(&name, &shape)?,
        };
        if let Some(p) = patch {
            p(&name, &mut w, &shape)?;
        }
        if fmt == WeightQuant::Native {
            out.push(plain(&name, &shape, &w, None)?);
            continue;
        }
        let (rows, cols) = (shape[0], shape[1..].iter().product::<usize>());
        match fmt {
            WeightQuant::Mxfp8 => {
                if cols % 32 != 0 {
                    return Err(Error::Weights(format!(
                        "`{name}`: MXFP8 needs a row length divisible by 32, got {cols}"
                    )));
                }
                let q = Mxfp8::quantize(&w, rows, cols);
                out.push((format!("{name}.mx8"), Dtype::U8, vec![rows, cols], q.codes));
                out.push((
                    format!("{name}.mxs"),
                    Dtype::U8,
                    vec![q.scales.len()],
                    q.scales,
                ));
            }
            WeightQuant::Int8 => {
                let q = Q8::quantize(&w, rows, cols);
                let ng = cols / q.group;
                out.push((
                    format!("{name}.q8"),
                    Dtype::I8,
                    vec![rows, cols],
                    q.q.iter().map(|&v| v as u8).collect(),
                ));
                out.push((
                    format!("{name}.scale"),
                    Dtype::F32,
                    vec![rows, ng],
                    f32_bytes(&q.scales),
                ));
            }
            WeightQuant::Int4 { group, hqq, .. } => {
                if cols % 2 != 0 {
                    return Err(Error::Weights(format!(
                        "`{name}`: 4-bit needs an even row length, got {cols}"
                    )));
                }
                let q = Q4::quantize(&w, rows, cols, group, hqq);
                let ng = cols / q.group;
                out.push((
                    format!("{name}.q4"),
                    Dtype::U8,
                    vec![rows, cols / 2],
                    q.packed(),
                ));
                out.push((
                    format!("{name}.scale"),
                    Dtype::F16,
                    vec![rows, ng],
                    f16_bytes(&q.scales),
                ));
                out.push((
                    format!("{name}.zero"),
                    Dtype::F16,
                    vec![rows, ng],
                    f16_bytes(&q.zeros),
                ));
            }
            WeightQuant::Nvfp4 | WeightQuant::Mxfp8Fp4Ffn => {
                return Err(Error::Weights(
                    "NVFP4 is a loaded (or load-time) format, not an export target".into(),
                ));
            }
            WeightQuant::Native => unreachable!(),
        }
    }
    Ok(out)
}

/// A tensor kept as is: F16 when the values fit, else F32; a BF16 source
/// stays BF16 when unpatched values are written (lossless).
fn plain(name: &str, shape: &[usize], w: &[f32], src_dtype: Option<Dtype>) -> Result<Tensor> {
    let fits = w.iter().all(|x| x.is_finite() && x.abs() <= 65504.0);
    Ok(match src_dtype {
        Some(Dtype::BF16) => (name.into(), Dtype::BF16, shape.to_vec(), bf16_bytes(w)),
        _ if fits => (name.into(), Dtype::F16, shape.to_vec(), f16_bytes(w)),
        _ => (name.into(), Dtype::F32, shape.to_vec(), f32_bytes(w)),
    })
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
        .collect()
}

pub fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| half::bf16::from_f32(x).to_le_bytes())
        .collect()
}

/// Write `tensors` as one safetensors file with `metadata`.
pub fn write(path: &Path, tensors: &[Tensor], metadata: HashMap<String, String>) -> Result<()> {
    let views = tensors
        .iter()
        .map(|(n, dt, shape, data)| {
            safetensors::tensor::TensorView::new(*dt, shape.clone(), data)
                .map(|v| (n.clone(), v))
                .map_err(|e| Error::Weights(format!("`{n}`: {e}")))
        })
        .collect::<Result<Vec<_>>>()?;
    safetensors::serialize_to_file(views, Some(metadata), path)
        .map_err(|e| Error::Weights(e.to_string()))
}

/// The metadata a quantized checkpoint carries.
pub fn metadata(quant: WeightQuant, variant: &str) -> HashMap<String, String> {
    HashMap::from([
        ("ltx.format".to_string(), "quant/1".to_string()),
        ("ltx.weights".to_string(), quant.to_string()),
        ("ltx.variant".to_string(), variant.to_string()),
    ])
}

/// Re-read a stored linear to confirm it matches `quant` for `key`.
pub fn stored_matches(stored: &Option<Stored>, fmt: WeightQuant) -> bool {
    matches!(
        (stored, fmt),
        (None, WeightQuant::Native)
            | (Some(Stored::Q8(_)), WeightQuant::Int8)
            | (Some(Stored::Q4(_)), WeightQuant::Int4 { .. })
            | (Some(Stored::Mxfp8(_)), WeightQuant::Mxfp8)
    )
}
