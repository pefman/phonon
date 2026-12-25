//! Model map: name classification, plan building, slice conversion.
//!
//! The importer's brain: every safetensors name in the checkpoint maps to a
//! `(SectionKind, TensorKind)` pair; the plan builder turns the mapped set
//! into a `Plan` (section sizes, tensor records, expert layout, ngram sidecar)
//! and `convert_plan` streams the plan into a Phonon format v1 pack via `PackWriter`.
//!
//! Design calls pinned in the SDD ledger (`.superpowers/sdd/`):
//! - Expert tensor records = codes + scales only (6 per expert);
//!   `weight_scale_2`/`input_scale` are header-only f32 fields in
//!   `experts_layout`, no tensor records (no F32 codec among 256–259).
//! - PLE aux tensors are header metadata (`ngram` object), not tensor records.
//! - `convert_plan` resolves all pack-absolute expert offsets via its own
//!   fixed-point pass mirroring the writer; the writer stays dumb.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use phonon_codecs::{
    fp8_row_byte_len, int8_row_byte_len, iq4_nl_row_bytes, quantize_fp8_row_bf16,
    quantize_int8_row_bf16, quantize_iq4_nl_row_from_e4m3, quantize_nvfp4_bf16, tile_scales,
};
use phonon_core::header::{
    DrafterInfo, ExpertRecord, Header, ModelInfo, NgramInfo, ProjectionRecord, SectionRecord,
    TensorRecord,
};
use phonon_core::{
    ExpertProfileHeader, FORMAT_VERSION_V1, FORMAT_VERSION_V2, FORMAT_VERSION_V3, HEADER_ALIGN,
    PackWriter, PhError, Result, SECTION_ALIGN,
    align_up,
};

use crate::quant_config::{QuantAlgo, QuantConfig};
use crate::safetensors::{Dtype, SafetensorsDir};

const ZERO64: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Which section a tensor lives in. Section order (frozen): dense, experts,
/// mtp, ngram.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SectionKind {
    Dense,
    Experts,
    Mtp,
    Ngram,
}

/// Pack conversion profile: Format v1 (bit-exact BF16 dense + FP8 PLE) or
/// Format v2 compact (INT8_ROW dense, FP8_E4M3_ROW HC, IQ4_NL PLE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackProfile {
    V1,
    Compact,
    V3,
}

impl PackProfile {
    /// Returns true for compact quantization layouts (Format v2 and Format v3).
    pub fn is_compact(self) -> bool {
        matches!(self, PackProfile::Compact | PackProfile::V3)
    }
}

/// Choose the Format v2 codec for a dense or MTP BF16 tensor by name and shape.
pub fn compact_dense_codec(name: &str, shape: &[usize]) -> u16 {
    if shape.len() != 2 {
        return phonon_core::CODEC_BF16;
    }
    if name.contains("hyper_connection") && name.ends_with(".weight") {
        return phonon_core::CODEC_FP8_E4M3_ROW;
    }
    if name == "model.language_model.embed_tokens.weight"
        || name.ends_with(".mlp.gate.weight")
        || name.contains(".ple.")
    {
        return phonon_core::CODEC_BF16;
    }
    phonon_core::CODEC_INT8_ROW
}

fn dense_record_meta(
    name: &str,
    info: &crate::safetensors::TensorInfo,
    profile: PackProfile,
) -> (u16, String, usize) {
    if profile.is_compact() && info.dtype == Dtype::BF16 {
        match compact_dense_codec(name, &info.shape) {
            phonon_core::CODEC_INT8_ROW => (
                phonon_core::CODEC_INT8_ROW,
                "I8_ROW".to_string(),
                int8_row_byte_len(info.shape[0], info.shape[1]),
            ),
            phonon_core::CODEC_FP8_E4M3_ROW => (
                phonon_core::CODEC_FP8_E4M3_ROW,
                "F8_E4M3_ROW".to_string(),
                fp8_row_byte_len(info.shape[0], info.shape[1]),
            ),
            _ => (phonon_core::CODEC_BF16, dtype_str(info.dtype), info.len),
        }
    } else {
        (phonon_core::CODEC_BF16, dtype_str(info.dtype), info.len)
    }
}

/// Storage tier for a section (frozen: hot | warm | cold).
pub fn tier(kind: SectionKind) -> &'static str {
    match kind {
        SectionKind::Dense => "hot",
        SectionKind::Experts => "warm",
        SectionKind::Mtp => "hot",
        SectionKind::Ngram => "cold",
    }
}

/// Section name as it appears in the header (frozen strings).
pub fn section_name(kind: SectionKind) -> &'static str {
    match kind {
        SectionKind::Dense => "dense",
        SectionKind::Experts => "experts",
        SectionKind::Mtp => "mtp",
        SectionKind::Ngram => "ngram",
    }
}

/// How a tensor is stored (or skipped).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TensorKind {
    /// Raw BF16 passthrough (dense, mtp).
    MirrorBf16,
    /// MTP routed expert BF16 tensor quantized to NVFP4_PLANES (lossy draft head).
    MtpNvfp4Experts,
    /// Raw FP8 E4M3 passthrough (PLE ngram shards).
    MirrorFp8,
    /// NVFP4 packed E2M1 codes (U8, K-packed row-major).
    Nvfp4Codes,
    /// NVFP4 per-16 E4M3 group scales, re-tiled 128×4.
    Nvfp4Scale,
    /// NVFP4 global FP32 scale (header-only f32 in `experts_layout`).
    Nvfp4Scale2,
    /// NVFP4 activation-side FP32 scale (header-only f32).
    Nvfp4InputScale,
    /// Skipped everywhere (visual tower, PLE aux metadata).
    Skip,
}

/// Which projection an expert tensor belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Proj {
    Gate,
    Up,
    Down,
}

impl Proj {
    fn as_str(self) -> &'static str {
        match self {
            Proj::Gate => "gate",
            Proj::Up => "up",
            Proj::Down => "down",
        }
    }
}

/// Which quartet member an expert tensor is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ScalePart {
    Weight,
    WeightScale,
    WeightScale2,
    InputScale,
}

/// The four PLE aux tensor names (exact, verified against the real index
/// 2026-12-20). Their values are lifted into the header `ngram` object.
const PLE_AUX_NAMES: [&str; 4] = [
    "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
    "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
    "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
];

/// Classify one safetensors name → (section, kind).
///
/// Rules (frozen, PLAN.md §3):
/// - `model.visual.*` → `(Dense, Skip)` (333 tensors, text-only scope).
/// - `mtp.*` → `(Mtp, MirrorBf16)` (names verbatim incl. fused
///   `gate_up_proj`/`down_proj`, no `.weight` suffix).
/// - `…ple.ple_embedding.ngram_embedding.shard_{K}.weight` →
///   `(Ngram, MirrorFp8)`.
/// - The four PLE aux names → `(Dense, Skip)` (header metadata, not records).
/// - Other `…ple.*` (conv1d, key/value proj, norms) → `(Dense, MirrorBf16)`.
/// - `…mlp.experts.{E}.{P}_proj.{S}` quartet (P ∈ gate/up/down) →
///   `(Experts, …)` per part.
/// - Everything else under `model.language_model.*` + `lm_head.weight` →
///   `(Dense, MirrorBf16)`.
/// - Unmatched → `PhError::Config("unclassified tensor <name>")`.
pub fn classify(name: &str) -> Result<(SectionKind, TensorKind)> {
    if name.starts_with("model.visual.") {
        return Ok((SectionKind::Dense, TensorKind::Skip));
    }
    if name == "mtp.layers.0.mlp.experts.gate_up_proj"
        || name == "mtp.layers.0.mlp.experts.down_proj"
    {
        return Ok((SectionKind::Mtp, TensorKind::MtpNvfp4Experts));
    }
    if name.starts_with("mtp.") {
        return Ok((SectionKind::Mtp, TensorKind::MirrorBf16));
    }
    if name == "lm_head.weight" {
        return Ok((SectionKind::Dense, TensorKind::MirrorBf16));
    }
    if name.starts_with("model.language_model.") {
        if PLE_AUX_NAMES.contains(&name) {
            return Ok((SectionKind::Dense, TensorKind::Skip));
        }
        if let Some(rest) = name.strip_prefix("model.language_model.layers.") {
            // rest = "{L}.…" with L a decimal number.
            let (head, tail) = split_first_dot(rest).ok_or_else(|| unclassified(name))?;
            let layer: u32 = head.parse().map_err(|_| unclassified(name))?;
            let _ = layer; // layer index is not needed for classification
            if let Some(t) = tail.strip_prefix("ple.ple_embedding.ngram_embedding.shard_") {
                // t = "{K}.weight"
                if let Some((k, suffix)) = split_first_dot(t)
                    && suffix == "weight"
                    && k.parse::<u32>().is_ok()
                {
                    return Ok((SectionKind::Ngram, TensorKind::MirrorFp8));
                }
                return Err(unclassified(name));
            }
            if tail.starts_with("ple.") {
                return Ok((SectionKind::Dense, TensorKind::MirrorBf16));
            }
            if let Some(t) = tail.strip_prefix("mlp.experts.") {
                // t = "{E}.{P}_proj.{S}"
                if let Some((e, rest2)) = split_first_dot(t)
                    && let Some((p, s)) = split_first_dot(rest2)
                {
                    let expert_ok = e.parse::<u32>().is_ok();
                    let proj = match p {
                        "gate_proj" => Some(Proj::Gate),
                        "up_proj" => Some(Proj::Up),
                        "down_proj" => Some(Proj::Down),
                        _ => None,
                    };
                    let part = match s {
                        "weight" => Some(TensorKind::Nvfp4Codes),
                        "weight_scale" => Some(TensorKind::Nvfp4Scale),
                        "weight_scale_2" => Some(TensorKind::Nvfp4Scale2),
                        "input_scale" => Some(TensorKind::Nvfp4InputScale),
                        _ => None,
                    };
                    if expert_ok && let (Some(_), Some(kind)) = (proj, part) {
                        return Ok((SectionKind::Experts, kind));
                    }
                }
                return Err(unclassified(name));
            }
        }
        // embed_tokens, mlp.gate, shared_expert, linear_attn, QSA o_proj /
        // indexer, attn_hyper_connection, hyper_connection_mixer, norms, …
        return Ok((SectionKind::Dense, TensorKind::MirrorBf16));
    }
    Err(unclassified(name))
}

fn unclassified(name: &str) -> PhError {
    PhError::Config(format!("unclassified tensor {name}"))
}

/// Split `"a.b.c.d"` at the first `.` → `("a", "b.c.d")`.
fn split_first_dot(s: &str) -> Option<(&str, &str)> {
    let (head, rest) = s.split_once('.')?;
    if head.is_empty() {
        return None;
    }
    Some((head, rest))
}

/// Parse `model.language_model.layers.{L}.mlp.experts.{E}.{P}_proj.{S}` →
/// `(layer, expert, proj, part)`. Returns `None` for any other name.
pub fn parse_expert_name(name: &str) -> Option<(u32, u32, Proj, ScalePart)> {
    let rest = name.strip_prefix("model.language_model.layers.")?;
    let (layer_s, tail) = split_first_dot(rest)?;
    let layer: u32 = layer_s.parse().ok()?;
    let tail = tail.strip_prefix("mlp.experts.")?;
    let (expert_s, tail) = split_first_dot(tail)?;
    let expert: u32 = expert_s.parse().ok()?;
    let (proj_s, part_s) = split_first_dot(tail)?;
    let proj = match proj_s {
        "gate_proj" => Proj::Gate,
        "up_proj" => Proj::Up,
        "down_proj" => Proj::Down,
        _ => return None,
    };
    let part = match part_s {
        "weight" => ScalePart::Weight,
        "weight_scale" => ScalePart::WeightScale,
        "weight_scale_2" => ScalePart::WeightScale2,
        "input_scale" => ScalePart::InputScale,
        _ => return None,
    };
    Some((layer, expert, proj, part))
}

/// The byte blobs one expert's section chunk is built from: packed codes +
/// re-tiled scales, ready to stream in (layer, expert) order.
#[derive(Debug, Clone)]
pub struct ExpertChunks {
    pub gate_codes: Vec<u8>,
    pub gate_scales_tiled: Vec<u8>,
    pub up_codes: Vec<u8>,
    pub up_scales_tiled: Vec<u8>,
    pub down_codes: Vec<u8>,
    pub down_scales_tiled: Vec<u8>,
}

/// The full importer plan: section table, tensor records, expert layout,
/// ngram sidecar, and the per-expert byte chunks the writer streams.
#[derive(Debug)]
pub struct Plan {
    pub format_version: u32,
    pub profile: PackProfile,
    pub model: ModelInfo,
    pub sections: Vec<SectionRecord>,
    pub tensors: BTreeMap<String, TensorRecord>,
    pub experts_layout: Vec<ExpertRecord>,
    pub ngram: Option<NgramInfo>,
    pub codecs: BTreeMap<u16, String>,
    /// Dense tensor names in write order (sorted).
    pub dense_order: Vec<String>,
    /// MTP tensor names in write order (sorted).
    pub mtp_order: Vec<String>,
    /// Ngram shard names in write order (numeric `shard_K`).
    pub ngram_order: Vec<String>,
    /// Pre-quantized NVFP4_PLANES buffers for MTP routed expert tensor records.
    pub mtp_quantized: BTreeMap<String, Vec<u8>>,
    /// Optional DFlash 2 drafter metadata (Format v2 drafter section).
    pub drafter: Option<DrafterInfo>,
    /// Source directory for the optional drafter checkpoint (used by convert_plan).
    pub drafter_dir: Option<PathBuf>,
    pub expert_profile: Option<ExpertProfileHeader>,
    /// Drafter tensor names in write order (prefixed drafter.).
    pub drafter_order: Vec<String>,
    /// Per (layer, expert) byte chunks for the experts section.
    pub expert_chunks: BTreeMap<(u32, u32), ExpertChunks>,
}

/// Build a plan from an opened safetensors dir + parsed quant config.
///
/// - `slice = Some((layer, expert))` restricts experts to that one pair and
///   dense to `dense_subset` names; mtp/ngram are present with size 0 when
///   sliced out (empty sections exercise the alignment path).
/// - `dense_subset = None` means "all dense names".
pub fn build_plan(
    st: &SafetensorsDir,
    qc: &QuantConfig,
    slice: Option<(u32, u32)>,
    dense_subset: Option<&[String]>,
) -> Result<Plan> {
    build_plan_with_profile(st, qc, slice, dense_subset, PackProfile::V1)
}

/// Build a plan with an explicit pack profile (V1 or Compact).
pub fn build_plan_with_profile(
    st: &SafetensorsDir,
    qc: &QuantConfig,
    slice: Option<(u32, u32)>,
    dense_subset: Option<&[String]>,
    profile: PackProfile,
) -> Result<Plan> {
    build_plan_with_options(st, qc, slice, dense_subset, profile, None)
}

/// Build a plan with an explicit pack profile and optional DFlash 2 drafter directory.
pub fn build_plan_with_options(
    st: &SafetensorsDir,
    qc: &QuantConfig,
    slice: Option<(u32, u32)>,
    dense_subset: Option<&[String]>,
    profile: PackProfile,
    drafter_dir: Option<&Path>,
) -> Result<Plan> {
    build_plan_with_v3_options(st, qc, slice, dense_subset, profile, drafter_dir, None)
}

/// Build a plan with an explicit pack profile, optional DFlash 2 drafter directory,
/// and optional Format v3 embedded expert hotness profile.
pub fn build_plan_with_v3_options(
    st: &SafetensorsDir,
    qc: &QuantConfig,
    slice: Option<(u32, u32)>,
    dense_subset: Option<&[String]>,
    profile: PackProfile,
    drafter_dir: Option<&Path>,
    expert_profile: Option<ExpertProfileHeader>,
) -> Result<Plan> {
    if let Some(ref prof) = expert_profile {
        if profile != PackProfile::V3 {
            return Err(PhError::Config(
                "--expert-profile requires --profile v3 (Format v3)".into(),
            ));
        }
        prof.verify()?;
    }
    let model = ModelInfo {
        arch: "Qwen4MoeForConditionalGeneration".to_string(),
        name: "nvidia/Qwen4-35B-A3B-NVFP4".to_string(),
        license: "Apache-2.0".to_string(),
    };

    // ---- pass 1: classify + group -----------------------------------------
    let mut dense_names: Vec<String> = Vec::new();
    let mut mtp_names: Vec<String> = Vec::new();
    let mut mtp_expert_names: Vec<String> = Vec::new();
    let mut ngram_names: Vec<String> = Vec::new();
    let mut experts_by_key: BTreeMap<(u32, u32), BTreeMap<(Proj, ScalePart), String>> =
        BTreeMap::new();

    for name in st.names() {
        let (sec, kind) = classify(name)?;
        match (sec, kind) {
            (SectionKind::Dense, TensorKind::MirrorBf16) => dense_names.push(name.clone()),
            (SectionKind::Dense, TensorKind::Skip) => {} // visual + aux: no records
            (SectionKind::Mtp, TensorKind::MirrorBf16) => mtp_names.push(name.clone()),
            (SectionKind::Mtp, TensorKind::MtpNvfp4Experts) => mtp_expert_names.push(name.clone()),
            (SectionKind::Ngram, TensorKind::MirrorFp8) => ngram_names.push(name.clone()),
            (SectionKind::Experts, _) => {
                let (layer, expert, proj, part) =
                    parse_expert_name(name).ok_or_else(|| unclassified(name))?;
                experts_by_key
                    .entry((layer, expert))
                    .or_default()
                    .insert((proj, part), name.clone());
            }
            _ => return Err(unclassified(name)),
        }
    }

    // Quant config ↔ classification cross-check runs *after* the classification
    // pass so a stray tensor names itself before any config complaint (pinned
    // by tests/slice.rs::unclassified_name_errors).
    cross_check_quant_config(st, qc)?;

    // ---- slicing -------------------------------------------------------------
    // Dense: subset filter (sorted order preserved).
    if let Some(subset) = dense_subset {
        dense_names.retain(|n| subset.iter().any(|s| s == n));
    }
    dense_names.sort();
    mtp_names.sort();
    // Ngram: numeric shard_K order (not string order).
    ngram_names.sort_by(|a, b| {
        let ka = shard_k(a).unwrap_or(u32::MAX);
        let kb = shard_k(b).unwrap_or(u32::MAX);
        ka.cmp(&kb).then_with(|| a.cmp(b))
    });
    // Experts: slice keeps only (layer, expert).
    if let Some((sl, se)) = slice {
        experts_by_key.retain(|&(l, e), _| l == sl && e == se);
    }

    // Format v2 (Compact) omits MTP weights entirely (future drafters live in an optional drafter section).
    if profile.is_compact() {
        mtp_names.clear();
        mtp_expert_names.clear();
    }
    // MTP/ngram sliced out → empty orders (sections still present, size 0).
    if slice.is_some() {
        mtp_names.clear();
        mtp_expert_names.clear();
        ngram_names.clear();
    }

    // ---- section byte sizes ---------------------------------------------------
    // Dense + mtp + ngram: sum of member bytes.
    let mut dense_size: usize = 0;
    for n in &dense_names {
        let info = st.tensor_info(n)?;
        dense_size += dense_record_meta(n, info, profile).2;
    }
    // Quantize MTP routed expert BF16 tensors to NVFP4_PLANES (lossy draft head).
    let mut mtp_quantized: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut mtp_quant_meta: BTreeMap<String, (String, Vec<usize>)> = BTreeMap::new();
    mtp_expert_names.sort();
    for base in &mtp_expert_names {
        let info = st.tensor_info(base)?;
        if info.dtype != Dtype::BF16 || info.shape.len() != 3 {
            return Err(PhError::Config(format!(
                "{base}: expected 3D BF16 MTP expert tensor, got {:?} {:?}",
                info.dtype, info.shape
            )));
        }
        let (num_exp, n, k) = (info.shape[0], info.shape[1], info.shape[2]);
        if k % 16 != 0 {
            return Err(PhError::Config(format!(
                "{base}: K ({k}) must be a multiple of 16 for NVFP4_PLANES"
            )));
        }
        let raw = st.tensor_bytes(base)?;
        let exp_bf16_bytes = n * k * 2;
        // Parallelize per-expert NVFP4 quantization across up to 8 threads.
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .min(8)
            .min(num_exp.max(1));
        let chunk = num_exp.div_ceil(threads);
        let mut per_exp: Vec<Option<phonon_codecs::Nvfp4Quantized>> =
            (0..num_exp).map(|_| None).collect();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (ti, slot_chunk) in per_exp.chunks_mut(chunk).enumerate() {
                let start = ti * chunk;
                handles.push(scope.spawn(move || {
                    for (local_i, slot) in slot_chunk.iter_mut().enumerate() {
                        let e = start + local_i;
                        let slice = &raw[e * exp_bf16_bytes..(e + 1) * exp_bf16_bytes];
                        *slot = Some(quantize_nvfp4_bf16(slice, n, k));
                    }
                }));
            }
            for h in handles {
                h.join().expect("MTP quantizer thread panicked");
            }
        });
        let mut all_codes = Vec::with_capacity(num_exp * n * (k / 2));
        let scales_per_exp = per_exp[0]
            .as_ref()
            .map(|q| q.scales_tiled.len())
            .unwrap_or(0);
        let mut all_scales = Vec::with_capacity(num_exp * scales_per_exp);
        let mut all_scale2 = Vec::with_capacity(num_exp * 4);
        let mut all_input_scale = Vec::with_capacity(num_exp * 4);
        for slot in per_exp {
            let q = slot.unwrap();
            all_codes.extend_from_slice(&q.codes);
            all_scales.extend_from_slice(&q.scales_tiled);
            all_scale2.extend_from_slice(&q.scale2.to_le_bytes());
            all_input_scale.extend_from_slice(&1.0f32.to_le_bytes());
        }
        for (suffix, dtype, shape, buf) in [
            ("weight", "U8", vec![num_exp, n, k / 2], all_codes),
            (
                "weight_scale",
                "F8_E4M3",
                vec![num_exp, n, k / 16],
                all_scales,
            ),
            ("weight_scale_2", "F32", vec![num_exp], all_scale2),
            ("input_scale", "F32", vec![num_exp], all_input_scale),
        ] {
            let rec_name = format!("{base}.{suffix}");
            mtp_quant_meta.insert(rec_name.clone(), (dtype.to_string(), shape));
            mtp_quantized.insert(rec_name.clone(), buf);
            mtp_names.push(rec_name);
        }
    }
    mtp_names.sort();
    let mut mtp_size: usize = 0;
    for n in &mtp_names {
        if let Some(buf) = mtp_quantized.get(n) {
            mtp_size += buf.len();
        } else {
            let info = st.tensor_info(n)?;
            mtp_size += dense_record_meta(n, info, profile).2;
        }
    }
    let mut ngram_size: usize = 0;
    for n in &ngram_names {
        let info = st.tensor_info(n)?;
        if profile.is_compact() {
            ngram_size += info.shape[0] * iq4_nl_row_bytes(info.shape[1]);
        } else {
            ngram_size += info.len;
        }
    }

    // Experts: per expert, per projection — codes len + *tiled* scales len.
    // `tile_scales` runs here so sizes are exact and `expert_chunks` holds the
    // tiled bytes ready to write.
    let mut experts_size: usize = 0;
    let mut expert_chunks: BTreeMap<(u32, u32), ExpertChunks> = BTreeMap::new();
    let mut experts_layout: Vec<ExpertRecord> = Vec::new();
    let mut tensors: BTreeMap<String, TensorRecord> = BTreeMap::new();

    for (&(layer, expert), parts) in &experts_by_key {
        let mut chunks = ExpertChunks {
            gate_codes: Vec::new(),
            gate_scales_tiled: Vec::new(),
            up_codes: Vec::new(),
            up_scales_tiled: Vec::new(),
            down_codes: Vec::new(),
            down_scales_tiled: Vec::new(),
        };
        let mut proj_records: [Option<ProjectionRecord>; 3] = [None, None, None];
        // Per projection: codes, scales, scale2, input_scale.
        for (pi, proj) in [Proj::Gate, Proj::Up, Proj::Down].into_iter().enumerate() {
            let codes_name = parts.get(&(proj, ScalePart::Weight)).ok_or_else(|| {
                PhError::Config(format!(
                    "expert {layer}/{expert} {} missing weight",
                    proj.as_str()
                ))
            })?;
            let scales_name = parts.get(&(proj, ScalePart::WeightScale)).ok_or_else(|| {
                PhError::Config(format!(
                    "expert {layer}/{expert} {} missing weight_scale",
                    proj.as_str()
                ))
            })?;
            let scale2_name = parts.get(&(proj, ScalePart::WeightScale2)).ok_or_else(|| {
                PhError::Config(format!(
                    "expert {layer}/{expert} {} missing weight_scale_2",
                    proj.as_str()
                ))
            })?;
            let input_name = parts.get(&(proj, ScalePart::InputScale)).ok_or_else(|| {
                PhError::Config(format!(
                    "expert {layer}/{expert} {} missing input_scale",
                    proj.as_str()
                ))
            })?;

            let codes_info = st.tensor_info(codes_name)?;
            let scales_info = st.tensor_info(scales_name)?;
            // Codes: [n, k2] U8; scales: [n, k16] E4M3 (k2 = k16*8).
            let n = codes_info.shape[0];
            let k2 = codes_info.shape[1];
            let k16 = scales_info.shape[1];
            if codes_info.dtype != Dtype::U8 || scales_info.dtype != Dtype::F8E4M3 {
                return Err(PhError::Config(format!(
                    "expert {layer}/{expert} {}: codes must be U8, scales F8_E4M3",
                    proj.as_str()
                )));
            }
            if k2 != k16 * 8 || scales_info.shape[0] != n {
                return Err(PhError::Config(format!(
                    "expert {layer}/{expert} {}: shape mismatch codes {codes_info:?} scales {scales_info:?}",
                    proj.as_str()
                )));
            }

            let codes_len = codes_info.len;
            let scales_tiled = tile_scales(st.tensor_bytes(scales_name)?, n, k16);
            let scales_len = scales_tiled.len();
            experts_size += codes_len + scales_len;

            // scale2 / input_scale: F32 scalars (shape []) → f32 bits.
            let scale2 = read_f32_scalar(st, scale2_name)?;
            let input_scale = read_f32_scalar(st, input_name)?;

            // Chunk assembly (in order: gate codes, gate scales, up, down).
            match pi {
                0 => {
                    chunks.gate_codes = st.tensor_bytes(codes_name)?.to_vec();
                    chunks.gate_scales_tiled = scales_tiled;
                }
                1 => {
                    chunks.up_codes = st.tensor_bytes(codes_name)?.to_vec();
                    chunks.up_scales_tiled = scales_tiled;
                }
                _ => {
                    chunks.down_codes = st.tensor_bytes(codes_name)?.to_vec();
                    chunks.down_scales_tiled = scales_tiled;
                }
            }

            // Tensor records: codes + scales only (owner ruling, ledger T6).
            // Offsets are section-relative at build time; `convert_plan`
            // resolves pack-absolute after the writer's fixed-point.
            tensors.insert(
                codes_name.clone(),
                TensorRecord {
                    codec: phonon_core::CODEC_NVFP4_PLANES,
                    dtype: "U8".to_string(),
                    shape: codes_info.shape.clone(),
                    section: "experts".to_string(),
                    offset: 0, // resolved by convert_plan
                    size: codes_len,
                    alias: None,
                },
            );
            tensors.insert(
                scales_name.clone(),
                TensorRecord {
                    codec: phonon_core::CODEC_NVFP4_PLANES,
                    dtype: "F8_E4M3".to_string(),
                    shape: scales_info.shape.clone(),
                    section: "experts".to_string(),
                    offset: 0, // resolved by convert_plan
                    size: scales_len,
                    alias: None,
                },
            );

            proj_records[pi] = Some(ProjectionRecord {
                // Pack-absolute; resolved by convert_plan after fixed-point.
                codes_off: 0,
                codes_len,
                scales_off: 0,
                scales_len,
                scale2,
                input_scale,
            });
        }

        // Sanity: the quartet is complete per projection (4 parts each).
        if parts.len() != 12 {
            return Err(PhError::Config(format!(
                "expert {layer}/{expert}: expected 12 quartet tensors, got {}",
                parts.len()
            )));
        }

        experts_layout.push(ExpertRecord {
            layer,
            expert,
            gate: proj_records[0].clone().unwrap(),
            up: proj_records[1].clone().unwrap(),
            down: proj_records[2].clone().unwrap(),
        });
        expert_chunks.insert((layer, expert), chunks);
    }

    // ---- dense/mtp/ngram tensor records --------------------------------------
    let mut dense_off: usize = 0;
    for name in &dense_names {
        let info = st.tensor_info(name)?;
        let (codec, dtype, size) = dense_record_meta(name, info, profile);
        tensors.insert(
            name.clone(),
            TensorRecord {
                codec,
                dtype,
                shape: info.shape.clone(),
                section: "dense".to_string(),
                offset: dense_off,
                size,
                alias: None,
            },
        );
        dense_off += size;
    }
    let mut mtp_off: usize = 0;
    for name in &mtp_names {
        if let Some(buf) = mtp_quantized.get(name) {
            let (dtype, shape) = mtp_quant_meta.get(name).unwrap();
            tensors.insert(
                name.clone(),
                TensorRecord {
                    codec: phonon_core::CODEC_NVFP4_PLANES,
                    dtype: dtype.clone(),
                    shape: shape.clone(),
                    section: "mtp".to_string(),
                    offset: mtp_off,
                    size: buf.len(),
                    alias: None,
                },
            );
            mtp_off += buf.len();
        } else {
            let info = st.tensor_info(name)?;
            let (codec, dtype, size) = dense_record_meta(name, info, profile);
            tensors.insert(
                name.clone(),
                TensorRecord {
                    codec,
                    dtype,
                    shape: info.shape.clone(),
                    section: "mtp".to_string(),
                    offset: mtp_off,
                    size,
                    alias: None,
                },
            );
            mtp_off += size;
        }
    }
    let mut ngram_off: usize = 0;
    for name in &ngram_names {
        let info = st.tensor_info(name)?;
        let (codec, dtype, size) = if profile.is_compact() {
            (
                phonon_core::CODEC_IQ4_NL,
                "IQ4_NL".to_string(),
                info.shape[0] * iq4_nl_row_bytes(info.shape[1]),
            )
        } else {
            (phonon_core::CODEC_FP8_E4M3, dtype_str(info.dtype), info.len)
        };
        tensors.insert(
            name.clone(),
            TensorRecord {
                codec,
                dtype,
                shape: info.shape.clone(),
                section: "ngram".to_string(),
                offset: ngram_off,
                size,
                alias: None,
            },
        );
        ngram_off += size;
    }

    // ---- ngram sidecar (lifted from aux tensors) ------------------------------
    let ngram = build_ngram_info(st, &ngram_names)?;

    // ---- sections ---------------------------------------------------------------
    let mut sections = vec![
        SectionRecord {
            name: "dense".to_string(),
            tier: tier(SectionKind::Dense).to_string(),
            offset: 0, // writer resolves
            size: dense_size,
            blake3: ZERO64.to_string(),
            sha256: ZERO64.to_string(),
        },
        SectionRecord {
            name: "experts".to_string(),
            tier: tier(SectionKind::Experts).to_string(),
            offset: 0,
            size: experts_size,
            blake3: ZERO64.to_string(),
            sha256: ZERO64.to_string(),
        },
    ];
    if profile == PackProfile::V1 {
        sections.push(SectionRecord {
            name: "mtp".to_string(),
            tier: tier(SectionKind::Mtp).to_string(),
            offset: 0,
            size: mtp_size,
            blake3: ZERO64.to_string(),
            sha256: ZERO64.to_string(),
        });
    }
    sections.push(SectionRecord {
        name: "ngram".to_string(),
        tier: tier(SectionKind::Ngram).to_string(),
        offset: 0,
        size: ngram_size,
        blake3: ZERO64.to_string(),
        sha256: ZERO64.to_string(),
    });

    let mut codecs = BTreeMap::from([
        (phonon_core::CODEC_NVFP4_PLANES, "NVFP4_PLANES".to_string()),
        (
            phonon_core::CODEC_MXFP4_RESERVED,
            "MXFP4_RESERVED".to_string(),
        ),
        (phonon_core::CODEC_FP8_E4M3, "FP8_E4M3".to_string()),
        (phonon_core::CODEC_BF16, "BF16".to_string()),
    ]);
    let format_version = match profile {
        PackProfile::V1 => FORMAT_VERSION_V1,
        PackProfile::Compact => {
            codecs.insert(phonon_core::CODEC_INT8_ROW, "INT8_ROW".to_string());
            codecs.insert(phonon_core::CODEC_FP8_E4M3_ROW, "FP8_E4M3_ROW".to_string());
            codecs.insert(phonon_core::CODEC_IQ4_NL, "IQ4_NL".to_string());
            FORMAT_VERSION_V2
        }
        PackProfile::V3 => {
            codecs.insert(phonon_core::CODEC_INT8_ROW, "INT8_ROW".to_string());
            codecs.insert(phonon_core::CODEC_FP8_E4M3_ROW, "FP8_E4M3_ROW".to_string());
            codecs.insert(phonon_core::CODEC_IQ4_NL, "IQ4_NL".to_string());
            FORMAT_VERSION_V3
        }
    };

    let mut drafter_info: Option<DrafterInfo> = None;
    let mut drafter_order: Vec<String> = Vec::new();
    let drafter_dir_buf = drafter_dir.map(|p| p.to_path_buf());
    if let Some(ddir) = drafter_dir {
        if !profile.is_compact() {
            return Err(PhError::Config(
                "--drafter requires --profile compact (v2) or v3".into(),
            ));
        }
        let dcfg = crate::dflash2::DFlash2Config::from_dir(ddir)?;
        let dst = crate::dflash2::SingleSafetensors::open(&ddir.join("model.safetensors"))?;
        let mut vram_names = Vec::new();
        let mut host_names = Vec::new();
        for raw_name in dst.entries().keys() {
            match crate::dflash2::classify_dflash2_tensor(raw_name)? {
                crate::dflash2::DFlash2TensorRole::Int8VramProj
                | crate::dflash2::DFlash2TensorRole::Bf16Vram => vram_names.push(raw_name.clone()),
                crate::dflash2::DFlash2TensorRole::Bf16HostPinned => {
                    host_names.push(raw_name.clone())
                }
            }
        }
        let mut drafter_off = 0usize;
        for raw_name in vram_names.into_iter().chain(host_names) {
            let meta = &dst.entries()[&raw_name];
            if meta.dtype != "BF16" {
                return Err(PhError::Config(format!(
                    "drafter tensor {raw_name}: expected BF16, got {}",
                    meta.dtype
                )));
            }
            let role = crate::dflash2::classify_dflash2_tensor(&raw_name)?;
            let (codec, dtype_s, size) = match role {
                crate::dflash2::DFlash2TensorRole::Int8VramProj => {
                    if meta.shape.len() != 2 {
                        return Err(PhError::Config(format!(
                            "drafter int8 proj {raw_name} expected 2D, got {:?}",
                            meta.shape
                        )));
                    }
                    codecs.insert(
                        phonon_core::CODEC_INT8_ROW,
                        phonon_core::codec_name(phonon_core::CODEC_INT8_ROW).to_string(),
                    );
                    (
                        phonon_core::CODEC_INT8_ROW,
                        "I8_ROW".to_string(),
                        int8_row_byte_len(meta.shape[0], meta.shape[1]),
                    )
                }
                crate::dflash2::DFlash2TensorRole::Bf16Vram
                | crate::dflash2::DFlash2TensorRole::Bf16HostPinned => {
                    codecs.insert(
                        phonon_core::CODEC_BF16,
                        phonon_core::codec_name(phonon_core::CODEC_BF16).to_string(),
                    );
                    (
                        phonon_core::CODEC_BF16,
                        "BF16".to_string(),
                        meta.end - meta.start,
                    )
                }
            };
            let full_name = format!("drafter.{raw_name}");
            tensors.insert(
                full_name.clone(),
                TensorRecord {
                    codec,
                    dtype: dtype_s,
                    shape: meta.shape.clone(),
                    section: "drafter".to_string(),
                    offset: drafter_off,
                    size,
                    alias: None,
                },
            );
            drafter_off += size;
            drafter_order.push(full_name);
        }
        sections.push(SectionRecord {
            name: "drafter".to_string(),
            tier: "hot".to_string(),
            offset: 0,
            size: drafter_off,
            blake3: "0".repeat(64),
            sha256: "0".repeat(64),
        });
        drafter_info = Some(DrafterInfo {
            kind: "dflash2".to_string(),
            source: "RadixArk/Qwen4-35B-A3B-Dflash2".to_string(),
            license: "Apache-2.0".to_string(),
            hidden_size: dcfg.hidden_size,
            intermediate_size: dcfg.intermediate_size,
            vocab_size: dcfg.vocab_size,
            num_hidden_layers: dcfg.num_hidden_layers,
            num_attention_heads: dcfg.num_attention_heads,
            num_key_value_heads: dcfg.num_key_value_heads,
            head_dim: dcfg.head_dim,
            rms_norm_eps: dcfg.rms_norm_eps,
            rope_theta: dcfg.rope_theta,
            sliding_window: dcfg.sliding_window,
            block_size: dcfg.block_size,
            mask_token_id: dcfg.mask_token_id,
            target_layer_ids: dcfg.target_layer_ids,
            conv_kernel_size: dcfg.conv_kernel_size,
            conv_group_size: dcfg.conv_group_size,
            selector_rank: dcfg.selector_rank,
            selector_top_k: dcfg.selector_top_k,
            output_multiplier: dcfg.output_multiplier,
        });
    }

    Ok(Plan {
        format_version,
        profile,
        model,
        sections,
        tensors,
        experts_layout,
        ngram,
        codecs,
        dense_order: dense_names,
        mtp_order: mtp_names,
        ngram_order: ngram_names,
        mtp_quantized,
        drafter: drafter_info,
        drafter_dir: drafter_dir_buf,
        drafter_order,
        expert_chunks,
        expert_profile,
    })
}

fn dtype_str(d: Dtype) -> String {
    match d {
        Dtype::U8 => "U8".to_string(),
        Dtype::BF16 => "BF16".to_string(),
        Dtype::F8E4M3 => "F8_E4M3".to_string(),
        Dtype::F32 => "F32".to_string(),
        Dtype::I64 => "I64".to_string(),
    }
}

/// Read one F32 scalar tensor (shape `[]`, 4 bytes LE) as f32.
fn read_f32_scalar(st: &SafetensorsDir, name: &str) -> Result<f32> {
    let info = st.tensor_info(name)?;
    let bytes = st.tensor_bytes(name)?;
    if info.dtype != Dtype::F32 || bytes.len() != 4 {
        return Err(PhError::Config(format!(
            "{name}: expected F32 scalar (4 bytes), got {:?} len {}",
            info.dtype,
            bytes.len()
        )));
    }
    Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Extract `shard_K` from `…ngram_embedding.shard_{K}.weight`.
fn shard_k(name: &str) -> Option<u32> {
    let rest = name.rsplit_once(".shard_")?.1;
    let k = rest.strip_suffix(".weight")?;
    k.parse().ok()
}

/// Lift the four PLE aux tensors into the header `ngram` object.
fn build_ngram_info(st: &SafetensorsDir, ngram_names: &[String]) -> Result<Option<NgramInfo>> {
    if ngram_names.is_empty() {
        return Ok(None);
    }
    let shard_shape = {
        let first = &ngram_names[0];
        st.tensor_info(first)?.shape.clone()
    };
    let offsets = read_i64_vec(st, PLE_AUX_NAMES[0])?;
    let vocab_sizes = read_i64_vec(st, PLE_AUX_NAMES[1])?;
    let multipliers = read_i64_vec(st, PLE_AUX_NAMES[2])?;
    let embedding_weight_scale = read_f32_scalar(st, PLE_AUX_NAMES[3])?;
    Ok(Some(NgramInfo {
        shards: ngram_names.len(),
        shard_shape,
        heads_offsets: offsets,
        heads_vocab_sizes: vocab_sizes,
        layer_multipliers: multipliers,
        embedding_weight_scale,
    }))
}

fn read_i64_vec(st: &SafetensorsDir, name: &str) -> Result<Vec<i64>> {
    let info = st.tensor_info(name)?;
    let bytes = st.tensor_bytes(name)?;
    if info.dtype != Dtype::I64 {
        return Err(PhError::Config(format!(
            "{name}: expected I64, got {:?}",
            info.dtype
        )));
    }
    if bytes.len() % 8 != 0 {
        return Err(PhError::Bounds {
            what: format!("{name}: I64 length {} not a multiple of 8", bytes.len()),
        });
    }
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect())
}

/// Cross-check the quant config against the classification rules: every
/// `*.mlp.experts` target's tensors must classify as Nvfp4* and the PLE
/// target as MirrorFp8; mismatch → `PhError::Config`.
fn cross_check_quant_config(st: &SafetensorsDir, qc: &QuantConfig) -> Result<()> {
    for (module, algo) in &qc.targets {
        match algo {
            QuantAlgo::Nvfp4 { group_size } => {
                // The module is `model.language_model.layers.{L}.mlp.experts`;
                // its tensors are the quartet names under it.
                let prefix = format!("{module}.");
                let mut found = 0usize;
                for name in st.names() {
                    if name.starts_with(&prefix) {
                        found += 1;
                        let (_, kind) = classify(name)?;
                        match kind {
                            TensorKind::Nvfp4Codes
                            | TensorKind::Nvfp4Scale
                            | TensorKind::Nvfp4Scale2
                            | TensorKind::Nvfp4InputScale => {}
                            other => {
                                return Err(PhError::Config(format!(
                                    "quant target {module}: tensor {name} classified {other:?}, \
                                     expected NVFP4 quartet (group_size {group_size})"
                                )));
                            }
                        }
                    }
                }
                if found == 0 {
                    return Err(PhError::Config(format!(
                        "quant target {module}: no tensors under it in the safetensors index"
                    )));
                }
            }
            QuantAlgo::Fp8E4M3 => {
                // PLE target: `…ple.ple_embedding.ngram_embedding` — its
                // shards must classify MirrorFp8.
                let prefix = format!("{module}.shard_");
                let mut found = 0usize;
                for name in st.names() {
                    if name.starts_with(&prefix) {
                        found += 1;
                        let (sec, kind) = classify(name)?;
                        if sec != SectionKind::Ngram || kind != TensorKind::MirrorFp8 {
                            return Err(PhError::Config(format!(
                                "quant target {module}: shard {name} classified ({sec:?}, {kind:?}), \
                                 expected (Ngram, MirrorFp8)"
                            )));
                        }
                    }
                }
                if found == 0 {
                    return Err(PhError::Config(format!(
                        "quant target {module}: no ngram shards under it"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Build the Phonon format v1 `Header` from a plan (pack_id left zeroed — `PackWriter`
/// finalizes it).
pub fn header_from(plan: &Plan) -> Header {
    Header {
        version: plan.format_version,
        pack_id: "0".repeat(32),
        model: plan.model.clone(),
        codecs: plan.codecs.clone(),
        tensors: plan.tensors.clone(),
        sections: plan.sections.clone(),
        experts_layout: plan.experts_layout.clone(),
        ngram: plan.ngram.clone(),
        drafter: plan.drafter.clone(),
        expert_profile: plan.expert_profile.clone(),
    }
}

/// Convert a plan into a Phonon format v1 pack at `out`.
///
/// Order of operations (the T6↔T2 ruling):
/// 1. Build the header from the plan (zeroed section offsets).
/// 2. Fixed-point pass mirroring `PackWriter::create`: section offsets ←
///    JSON length ← expert-record offsets (digit widths) → repeat until the
///    JSON length is stable. Expert `TensorRecord.offset`s are section-
///    relative; `ProjectionRecord` offsets are pack-absolute (the reader's
///    `verify()` checks them against the experts span).
/// 3. `PackWriter::create` (it re-solves the same fixed point and re-verifies
///    stability), then `write_section` per section in header order, then
///    `finish`.
pub fn convert_plan(st: &SafetensorsDir, plan: &Plan, out: &Path) -> Result<()> {
    let mut header = header_from(plan);

    // --- fixed-point: section offsets + expert record offsets -----------------
    let mut prev_len = 0usize;
    let mut converged = false;
    for _ in 0..8 {
        // Section offsets from the current canonical JSON length (the writer's
        // algorithm, verbatim).
        let json_len = header.canonical_json()?.len();
        let padded = align_up(json_len, HEADER_ALIGN);
        let mut off = align_up(22 + padded, SECTION_ALIGN);
        let mut offsets: BTreeMap<String, usize> = BTreeMap::new();
        for s in &header.sections {
            offsets.insert(s.name.clone(), off);
            off = align_up(off + s.size, SECTION_ALIGN);
        }
        let expert_base = offsets["experts"];

        // Expert tensor records + projection records: walk the experts section
        // in write order ((layer, expert) asc, gate/up/down, codes-then-scales)
        // and assign offsets. TensorRecord.offset is section-relative;
        // ProjectionRecord.{codes_off,scales_off} is pack-absolute.
        // Contiguous gate|up per expert: gate_codes, up_codes, gate_scales, up_scales, down_codes, down_scales.
        let mut cursor: usize = 0;
        for e in &mut header.experts_layout {
            e.gate.codes_off = expert_base + cursor;
            cursor += e.gate.codes_len;
            e.up.codes_off = expert_base + cursor;
            cursor += e.up.codes_len;
            e.gate.scales_off = expert_base + cursor;
            cursor += e.gate.scales_len;
            e.up.scales_off = expert_base + cursor;
            cursor += e.up.scales_len;
            e.down.codes_off = expert_base + cursor;
            cursor += e.down.codes_len;
            e.down.scales_off = expert_base + cursor;
            cursor += e.down.scales_len;
        }
        let mut tcursor: usize = 0;
        for e in &header.experts_layout {
            for (proj, part, len) in [
                ("gate", "weight", e.gate.codes_len),
                ("up", "weight", e.up.codes_len),
                ("gate", "weight_scale", e.gate.scales_len),
                ("up", "weight_scale", e.up.scales_len),
                ("down", "weight", e.down.codes_len),
                ("down", "weight_scale", e.down.scales_len),
            ] {
                let tname = expert_tensor_name(e.layer, e.expert, proj, part);
                if let Some(rec) = header.tensors.get_mut(&tname) {
                    rec.offset = tcursor;
                }
                tcursor += len;
            }
        }
        debug_assert_eq!(tcursor, cursor, "record walk and layout walk must agree");

        // Convergence: the JSON length must stop changing (offset digit
        // widths stabilize after a round or two, exactly like the writer).
        if header.canonical_json()?.len() == prev_len {
            converged = true;
            break;
        }
        prev_len = header.canonical_json()?.len();
    }
    if !converged {
        return Err(PhError::Config(
            "expert offset fixed-point did not converge".into(),
        ));
    }

    // --- write -----------------------------------------------------------------
    let mut writer = PackWriter::create(out, header)?;

    // Dense: stream passthrough or quantized INT8_ROW / FP8_E4M3_ROW tensors.
    writer.begin_section("dense")?;
    let mut dense_written = 0usize;
    for n in &plan.dense_order {
        let rec = &plan.tensors[n];
        let src = st.tensor_bytes(n)?;
        match rec.codec {
            phonon_core::CODEC_INT8_ROW => {
                let buf = quantize_int8_row_bf16(src, rec.shape[0], rec.shape[1]);
                writer.write_section_chunk(&buf)?;
                dense_written += buf.len();
            }
            phonon_core::CODEC_FP8_E4M3_ROW => {
                let buf = quantize_fp8_row_bf16(src, rec.shape[0], rec.shape[1]);
                writer.write_section_chunk(&buf)?;
                dense_written += buf.len();
            }
            _ => {
                writer.write_section_chunk(src)?;
                dense_written += src.len();
            }
        }
    }
    writer.end_section(dense_written)?;

    // Experts: per (layer, expert) in ascending order.
    let mut expert_chunks: Vec<&[u8]> = Vec::new();
    for chunks in plan.expert_chunks.values() {
        expert_chunks.push(&chunks.gate_codes);
        expert_chunks.push(&chunks.up_codes);
        expert_chunks.push(&chunks.gate_scales_tiled);
        expert_chunks.push(&chunks.up_scales_tiled);
        expert_chunks.push(&chunks.down_codes);
        expert_chunks.push(&chunks.down_scales_tiled);
    }
    writer.write_section("experts", &expert_chunks)?;

    // MTP (v1 only; omitted in Format v2).
    if plan.sections.iter().any(|s| s.name == "mtp") {
        writer.begin_section("mtp")?;
        let mut mtp_written = 0usize;
        for n in &plan.mtp_order {
            if let Some(buf) = plan.mtp_quantized.get(n) {
                writer.write_section_chunk(buf)?;
                mtp_written += buf.len();
            } else {
                let rec = &plan.tensors[n];
                let src = st.tensor_bytes(n)?;
                match rec.codec {
                    phonon_core::CODEC_INT8_ROW => {
                        let buf = quantize_int8_row_bf16(src, rec.shape[0], rec.shape[1]);
                        writer.write_section_chunk(&buf)?;
                        mtp_written += buf.len();
                    }
                    phonon_core::CODEC_FP8_E4M3_ROW => {
                        let buf = quantize_fp8_row_bf16(src, rec.shape[0], rec.shape[1]);
                        writer.write_section_chunk(&buf)?;
                        mtp_written += buf.len();
                    }
                    _ => {
                        writer.write_section_chunk(src)?;
                        mtp_written += src.len();
                    }
                }
            }
        }
        writer.end_section(mtp_written)?;
    }

    // Ngram: passthrough FP8 (v1) or multi-threaded IQ4_NL (v2 compact).
    writer.begin_section("ngram")?;
    let mut ngram_written = 0usize;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    for (idx, n) in plan.ngram_order.iter().enumerate() {
        let rec = &plan.tensors[n];
        let src = st.tensor_bytes(n)?;
        if rec.codec == phonon_core::CODEC_IQ4_NL {
            let rows = rec.shape[0];
            let cols = rec.shape[1];
            let out_row_bytes = iq4_nl_row_bytes(cols);
            let mut out_buf = vec![0u8; rows * out_row_bytes];
            let rows_per_chunk = rows.div_ceil(n_threads);
            std::thread::scope(|s| {
                for (t_idx, out_chunk) in out_buf
                    .chunks_mut(rows_per_chunk * out_row_bytes)
                    .enumerate()
                {
                    let r_start = t_idx * rows_per_chunk;
                    let chunk_rows = out_chunk.len() / out_row_bytes;
                    let in_chunk = &src[r_start * cols..(r_start + chunk_rows) * cols];
                    s.spawn(move || {
                        for r in 0..chunk_rows {
                            quantize_iq4_nl_row_from_e4m3(
                                &in_chunk[r * cols..(r + 1) * cols],
                                &mut out_chunk[r * out_row_bytes..(r + 1) * out_row_bytes],
                            );
                        }
                    });
                }
            });
            writer.write_section_chunk(&out_buf)?;
            ngram_written += out_buf.len();
            if (idx + 1) % 16 == 0 || idx + 1 == plan.ngram_order.len() {
                eprintln!(
                    "convert: quantized ngram shard {}/{} (IQ4_NL)",
                    idx + 1,
                    plan.ngram_order.len()
                );
            }
        } else {
            writer.write_section_chunk(src)?;
            ngram_written += src.len();
        }
    }
    writer.end_section(ngram_written)?;

    // Optional drafter section (Format v2 DFlash 2).
    if let Some(ddir) = &plan.drafter_dir {
        let dst = crate::dflash2::SingleSafetensors::open(&ddir.join("model.safetensors"))?;
        writer.begin_section("drafter")?;
        let mut drafter_written = 0usize;
        for full_name in &plan.drafter_order {
            let raw_name = full_name.strip_prefix("drafter.").ok_or_else(|| {
                PhError::Config(format!("expected drafter. prefix on {full_name}"))
            })?;
            let rec = &plan.tensors[full_name];
            let src = dst.bytes(raw_name)?;
            match rec.codec {
                phonon_core::CODEC_INT8_ROW => {
                    let buf = quantize_int8_row_bf16(src, rec.shape[0], rec.shape[1]);
                    writer.write_section_chunk(&buf)?;
                    drafter_written += buf.len();
                }
                _ => {
                    writer.write_section_chunk(src)?;
                    drafter_written += src.len();
                }
            }
        }
        writer.end_section(drafter_written)?;
    }

    writer.finish()
}

/// The tensor-record name for an expert quartet member (pure lookup key —
/// records and layout are built in lockstep by `build_plan`).
fn expert_tensor_name(layer: u32, expert: u32, proj: &str, part: &str) -> String {
    format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}_proj.{part}")
}
