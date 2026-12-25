//! Phonon format v1 JSON header types. Serialization is canonical by construction:
//! `BTreeMap` keys sort, struct fields serialize in declaration order, no
//! timestamps — so the same logical header always yields the same bytes, and
//! `pack_id` (BLAKE3-128 over the canonical JSON) is deterministic.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{PhError, Result};
use crate::hash::blake3_128_hex;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ModelInfo {
    pub arch: String,
    pub name: String,
    pub license: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct TensorRecord {
    pub codec: u16,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub section: String,
    pub offset: usize,
    pub size: usize,
    pub alias: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct SectionRecord {
    pub name: String,
    pub tier: String,
    pub offset: usize,
    pub size: usize,
    pub blake3: String,
    pub sha256: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ProjectionRecord {
    /// Pack-absolute offset of the codes block within the experts section.
    pub codes_off: usize,
    pub codes_len: usize,
    /// Pack-absolute offset of the (tiled) scales block.
    pub scales_off: usize,
    pub scales_len: usize,
    /// Per-tensor FP32 global scale (NVFP4 `weight_scale_2`).
    pub scale2: f32,
    /// Activation-side scale, stored for the runtime; not applied to weights.
    pub input_scale: f32,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ExpertRecord {
    pub layer: u32,
    pub expert: u32,
    pub gate: ProjectionRecord,
    pub up: ProjectionRecord,
    pub down: ProjectionRecord,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct NgramInfo {
    /// Number of PLE ngram shards (128 for Qwen4-35B-A3B).
    pub shards: usize,
    pub shard_shape: Vec<usize>,
    pub heads_offsets: Vec<i64>,
    pub heads_vocab_sizes: Vec<i64>,
    pub layer_multipliers: Vec<i64>,
    pub embedding_weight_scale: f32,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct DrafterInfo {
    /// Drafter architecture kind (e.g. "dflash2").
    pub kind: String,
    /// Upstream checkpoint provenance (e.g. "RadixArk/Qwen4-35B-A3B-Dflash2").
    pub source: String,
    /// Upstream license (e.g. "Apache-2.0").
    pub license: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub sliding_window: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    /// Target layer IDs from drafter config (e.g. [19,23,27,31,35]; in Phonon's
    /// 0-indexed layer loop, tap tid is captured as layer (tid+1)'s attn_in).
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    /// Residual output scale from upstream `dflash_config.output_multiplier` (defaults explicitly to `1.0` when absent).
    pub output_multiplier: f32,
}


/// Calibration provenance for an embedded Format v3 expert hotness profile.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ExpertProfileCalibration {
    /// Approximate number of tokens processed during calibration.
    pub tokens: u64,
    /// Short description of the calibration corpus mix (no local paths or hostnames).
    pub mix: String,
    /// Version of the profile generator (e.g. "phonon 2.2.0").
    pub generator: String,
}

/// Optional Format v3 embedded expert hotness profile.
///
/// Stores the same `[layers][experts_per_layer]` routing counts as a sidecar
/// `.profile.json` file, plus calibration metadata and a BLAKE3 digest of the
/// counts. Because it lives inside the canonical JSON header, `pack_id` covers
/// it as well.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ExpertProfileHeader {
    pub layers: usize,
    pub experts_per_layer: usize,
    pub counts: Vec<Vec<u64>>,
    pub calibration: ExpertProfileCalibration,
    /// 64-char lowercase hex BLAKE3 over little-endian `layers: u32`,
    /// `experts_per_layer: u32`, and row-major `counts[l][e]: u64`.
    pub blake3: String,
}

/// Compute the canonical BLAKE3 digest of expert profile counts:
/// `BLAKE3(layers_u32_le || experts_per_layer_u32_le || counts[0][0]_u64_le || ...)`.
pub fn compute_profile_counts_blake3(
    layers: usize,
    experts_per_layer: usize,
    counts: &[Vec<u64>],
) -> String {
    let mut h = blake3::Hasher::new();
    h.update(&(layers as u32).to_le_bytes());
    h.update(&(experts_per_layer as u32).to_le_bytes());
    for row in counts {
        for &c in row {
            h.update(&c.to_le_bytes());
        }
    }
    h.finalize().to_hex().to_string()
}

impl ExpertProfileHeader {
    /// Construct a validated `ExpertProfileHeader` and compute its `blake3`.
    pub fn new(
        layers: usize,
        experts_per_layer: usize,
        counts: Vec<Vec<u64>>,
        calibration: ExpertProfileCalibration,
    ) -> Result<Self> {
        if counts.len() != layers || counts.iter().any(|r| r.len() != experts_per_layer) {
            return Err(PhError::Config(format!(
                "expert_profile counts shape mismatch: expected {layers}x{experts_per_layer}"
            )));
        }
        let blake3 = compute_profile_counts_blake3(layers, experts_per_layer, &counts);
        Ok(Self {
            layers,
            experts_per_layer,
            counts,
            calibration,
            blake3,
        })
    }

    /// Parse a sidecar `.profile.json` (`{layers, experts_per_layer, counts}`)
    /// and attach calibration metadata + BLAKE3 digest.
    pub fn from_sidecar_json(
        json: &str,
        calibration: ExpertProfileCalibration,
    ) -> Result<Self> {
        #[derive(Deserialize)]
        struct SidecarProfile {
            layers: usize,
            experts_per_layer: usize,
            counts: Vec<Vec<u64>>,
        }
        let sidecar: SidecarProfile = serde_json::from_str(json)?;
        Self::new(
            sidecar.layers,
            sidecar.experts_per_layer,
            sidecar.counts,
            calibration,
        )
    }

    /// Total routing hits summed across all layers and experts.
    pub fn total_hits(&self) -> u64 {
        self.counts
            .iter()
            .flat_map(|r| r.iter())
            .copied()
            .fold(0u64, u64::saturating_add)
    }

    /// Verify dimensions and `blake3` digest of the counts table.
    pub fn verify(&self) -> Result<()> {
        if self.counts.len() != self.layers
            || self.counts.iter().any(|r| r.len() != self.experts_per_layer)
        {
            return Err(PhError::Config(format!(
                "expert_profile counts shape mismatch: expected {}x{}",
                self.layers, self.experts_per_layer
            )));
        }
        let found = compute_profile_counts_blake3(self.layers, self.experts_per_layer, &self.counts);
        if found != self.blake3 {
            return Err(PhError::HashMismatch {
                section: "header".into(),
                which: "expert_profile.blake3",
                expected: self.blake3.clone(),
                found,
            });
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Header {
    pub version: u32,
    /// BLAKE3-128 over the canonical JSON of this header with `pack_id`
    /// zeroed (32 hex chars). Set by `finalize_pack_id`.
    pub pack_id: String,
    pub model: ModelInfo,
    /// codec id → name; every id any tensor uses must be present.
    pub codecs: BTreeMap<u16, String>,
    pub tensors: BTreeMap<String, TensorRecord>,
    pub sections: Vec<SectionRecord>,
    pub experts_layout: Vec<ExpertRecord>,
    /// PLE sidecar; `None` for models without PLE.
    pub ngram: Option<NgramInfo>,
    /// Optional speculative drafter sidecar (Format v2+ `drafter` section).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafter: Option<DrafterInfo>,
    /// Optional embedded expert hotness profile (Format v3+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_profile: Option<ExpertProfileHeader>,
}

impl Header {
    /// Canonical JSON bytes: sorted map keys, fixed struct order, no
    /// timestamps. Same logical header → same bytes, always.
    pub fn canonical_json(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(self)?)
    }

    /// `pack_id` = BLAKE3-128 over the canonical JSON with `pack_id` zeroed.
    /// Idempotent: zero → canonicalize → hash → assign.
    pub fn finalize_pack_id(&mut self) -> Result<()> {
        self.pack_id = "0".repeat(32);
        let json = self.canonical_json()?;
        self.pack_id = blake3_128_hex(&json);
        Ok(())
    }
}
