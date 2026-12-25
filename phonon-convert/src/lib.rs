//! Phonon format v1/v2 importer side: safetensors directory reader, hf_quant_config parser,
//! model map + classification, plan building, slice conversion, and the
//! synthetic fixture for tests.
// Converter helpers mirror tensor layouts and take many shape arguments.
#![allow(clippy::too_many_arguments)]

pub mod dflash2;
pub mod fixture;
pub mod model;
pub mod quant_config;
pub mod safetensors;

pub use model::{
    ExpertChunks, PackProfile, Plan, Proj, ScalePart, SectionKind, TensorKind, build_plan,
    build_plan_with_options, build_plan_with_profile, build_plan_with_v3_options, classify,
    compact_dense_codec, convert_plan,
    header_from,
};
pub use quant_config::{QuantAlgo, QuantConfig, parse_quant_config};
pub use safetensors::{
    Dtype, SafetensorsDir, TensorInfo, dtype_bytes, dtype_from_name, dtype_name,
};
