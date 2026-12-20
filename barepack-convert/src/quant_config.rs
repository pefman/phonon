//! `hf_quant_config.json` parser — the importer's source of truth for which
//! modules are quantized and with which algorithm (PLAN.md §3).
//!
//! Real-pack shape (verified 2026-12-20 against
//! `models/source/nvfp4-official/hf_quant_config.json`):
//! `quantization.quant_algo == "MIXED_PRECISION"`, `quantized_layers` is a
//! map of module-name → `{quant_algo: NVFP4|FP8, group_size?}`, plus a
//! flat `exclude_modules` array.

use std::collections::BTreeMap;

use serde_json::Value;

use barepack_core::{BpError, Result};

/// How one module was quantized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantAlgo {
    /// NVFP4 (4-bit E2M1 codes + per-16 E4M3 group scales + global scale2).
    Nvfp4 { group_size: usize },
    /// FP8 E4M3 (PLE ngram shards).
    Fp8E4M3,
}

/// Parsed quant config.
#[derive(Debug, Clone)]
pub struct QuantConfig {
    /// Top-level `quantization.quant_algo` (must be `MIXED_PRECISION`).
    pub quant_algo: String,
    /// Module name → algorithm.
    pub targets: BTreeMap<String, QuantAlgo>,
    /// Flat exclude list (module-name prefixes/globs the importer skips).
    pub exclude_modules: Vec<String>,
}

/// Parse the `hf_quant_config.json` value. Anything the importer does not
/// understand is a hard [`BpError::Config`] — never a silent default.
pub fn parse_quant_config(v: &Value) -> Result<QuantConfig> {
    let q = &v["quantization"];
    let quant_algo = q["quant_algo"]
        .as_str()
        .ok_or_else(|| BpError::Config("quantization.quant_algo missing".into()))?;
    if quant_algo != "MIXED_PRECISION" {
        return Err(BpError::Config(format!(
            "unsupported top-level quant_algo '{quant_algo}' \
             (importer handles MIXED_PRECISION)"
        )));
    }

    let layers = q["quantized_layers"]
        .as_object()
        .ok_or_else(|| BpError::Config("quantization.quantized_layers missing".into()))?;
    let mut targets: BTreeMap<String, QuantAlgo> = BTreeMap::new();
    for (module, spec) in layers {
        let algo = spec["quant_algo"]
            .as_str()
            .ok_or_else(|| {
                BpError::Config(format!("quantized_layers[{module}]: quant_algo missing"))
            })?;
        let parsed = match algo {
            "NVFP4" => {
                let group_size = spec["group_size"]
                    .as_u64()
                    .ok_or_else(|| {
                        BpError::Config(format!(
                            "quantized_layers[{module}]: NVFP4 without group_size"
                        ))
                    })? as usize;
                if group_size == 0 {
                    return Err(BpError::Config(format!(
                        "quantized_layers[{module}]: group_size must be > 0"
                    )));
                }
                QuantAlgo::Nvfp4 { group_size }
            }
            "FP8" => QuantAlgo::Fp8E4M3,
            other => {
                return Err(BpError::Config(format!(
                    "quantized_layers[{module}]: unsupported quant_algo '{other}'"
                )));
            }
        };
        targets.insert(module.clone(), parsed);
    }

    let exclude_modules = match q.get("exclude_modules") {
        Some(Value::Null) | None => Vec::new(),
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| BpError::Config("exclude_modules: non-string entry".into()))
            })
            .collect::<Result<_>>()?,
        Some(_) => {
            return Err(BpError::Config(
                "exclude_modules must be an array".into(),
            ))
        }
    };

    Ok(QuantConfig {
        quant_algo: quant_algo.to_string(),
        targets,
        exclude_modules,
    })
}