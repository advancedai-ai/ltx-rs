//! `ltx-core`: everything about LTX-2.5 that is not a GPU.
//!
//! The DiT, the text connectors, the two VAEs and the vocoder in `ltx-model`
//! are written once against [`backend::Backend`]; the CPU reference, WebGPU
//! and CUDA backends implement that one op vocabulary (forked from h3-rs,
//! which forked fastwan-rs). Nothing here allocates device memory.

pub mod backend;
pub mod chain;
pub mod dfr;
pub mod export;
pub mod ic;
pub mod lora;
pub mod plan;
pub mod quant;
pub mod rng;
pub mod schedule;
pub mod stitch;
pub mod vsa;
pub mod weights;

pub use backend::{
    Act, Backend, Conv1dShape, Conv3dShape, ConvEpilogue, ConvShape, ConvT1dShape, FlowStep, Gate,
    HeadNorm, ModRef, ModTable, Modulation, Rope,
};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("weights: {0}")]
    Weights(String),
    #[error("geometry: {0}")]
    Geometry(String),
    #[error("config: {0}")]
    Config(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Msg(String),
}

pub type Result<T> = std::result::Result<T, Error>;
