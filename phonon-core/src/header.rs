//! Phonon format v1 JSON header types. Serialization is canonical by construction:
//! `BTreeMap` keys sort, struct fields serialize in declaration order, no
//! timestamps — so the same logical header always yields the same bytes, and
//! `pack_id` (BLAKE3-128 over the canonical JSON) is deterministic.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::Result;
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
    /// Optional speculative drafter sidecar (Format v2 `drafter` section).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafter: Option<DrafterInfo>,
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
