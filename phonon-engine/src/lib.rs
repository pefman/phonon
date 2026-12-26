//! phonon-engine — Qwen4-35B-A3B-NVFP4 inference engine over Phonon format v1 packs.
// Engine hot paths pass many device buffers/shapes per call and index several
// parallel arrays per loop; restructuring these would touch numerics-critical code.
#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop
)]
// chunks_exact(N) is kept over as_chunks::<N>() to avoid churn in decode/convert paths.
#![allow(clippy::chunks_exact_to_as_chunks)]

pub mod constraint;
pub mod dense;
pub mod dflash2;
pub mod engine;
pub mod expert_pool;
pub mod experts;
pub mod gdn;
pub mod hooks;
pub mod kv;
pub mod loader;
pub mod moe;
pub mod moe_gpu;
pub mod ple;
pub mod prefix_cache;
pub mod qsa;
pub mod registry;
pub mod sampling;
pub mod tiering;
pub mod tokenizer;

use std::fmt;

/// Engine-level error type.
#[derive(Debug)]
pub enum EngineError {
    Io(std::io::Error),
    Pack(phonon_core::PhError),
    Json(serde_json::Error),
    Tokenizer(String),
    Cuda(String),
    InsufficientVram(String),
    Invalid(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::Io(e) => write!(f, "I/O error: {e}"),
            EngineError::Pack(e) => write!(f, "pack error: {e}"),
            EngineError::Json(e) => write!(f, "JSON error: {e}"),
            EngineError::Tokenizer(s) => write!(f, "tokenizer error: {s}"),
            EngineError::Cuda(s) => write!(f, "CUDA error: {s}"),
            EngineError::InsufficientVram(s) => write!(f, "insufficient VRAM: {s}"),
            EngineError::Invalid(s) => write!(f, "invalid engine state: {s}"),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<std::io::Error> for EngineError {
    fn from(e: std::io::Error) -> Self {
        EngineError::Io(e)
    }
}

impl From<phonon_core::PhError> for EngineError {
    fn from(e: phonon_core::PhError) -> Self {
        EngineError::Pack(e)
    }
}

impl From<serde_json::Error> for EngineError {
    fn from(e: serde_json::Error) -> Self {
        EngineError::Json(e)
    }
}

pub type EngineResult<T> = std::result::Result<T, EngineError>;
