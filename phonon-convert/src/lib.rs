//! Phonon format v1 importer side: safetensors directory reader, hf_quant_config parser,
//! model map + classification, plan building, slice conversion, and the
//! synthetic fixture for tests.

pub mod fixture;
pub mod model;
pub mod quant_config;
pub mod safetensors;

pub use model::{
    build_plan, classify, convert_plan, header_from, ExpertChunks, Plan, Proj, ScalePart,
    SectionKind, TensorKind,
};
pub use quant_config::{parse_quant_config, QuantAlgo, QuantConfig};
pub use safetensors::{
    dtype_bytes, dtype_from_name, dtype_name, Dtype, SafetensorsDir, TensorInfo,
};
