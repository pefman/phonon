//! DFlash 2 drafter section converter (Option B placement).
//!
//! Converts RadixArk/Qwen4-35B-A3B-Dflash2 (81 BF16 tensors, 753.71 MiB) into
//! a compact dflash2 section (~509 MiB on disk, ~266.8 MiB VRAM weights):
//! - 36 2D projections (fc.weight + 5x q/k/v/o, gate/up/down): symmetric
//!   per-row int8 (I8 weights + F32 per-row scales), placed in vram.
//! - 43 small tensors (2-tap dynamic convs, selector hidden_projection, all
//!   RMSNorms): BF16 passthrough, placed in vram.
//! - 2 large selector codebooks (predecessor_codebook, successor_codebook,
//!   [248320, 256] BF16, 242.5 MiB): BF16 passthrough, placed in host_pinned
//!   so the runtime maps them into pinned host RAM (0 MiB VRAM).
//!
//! In Format v2 packs (`drafter` section), tensors are packed back to back with
//! no padding (all VRAM tensors sorted by upstream name, followed by the two
//! host-pinned selector codebooks sorted by upstream name). `StandaloneSectionBuffer`
//! keeps 64-byte alignment (`DFLASH2_TENSOR_ALIGN`) for standalone parity tests.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use memmap2::Mmap;
use phonon_codecs::bf16_to_f32;
use phonon_core::{PhError, Result, align_up};
use serde::{Deserialize, Serialize};

/// Alignment of every tensor blob inside the dflash2 section (64 B cacheline).
pub const DFLASH2_TENSOR_ALIGN: usize = 64;

pub const DFLASH2_DTYPE_BF16: &str = "BF16";
pub const DFLASH2_DTYPE_I8: &str = "I8";
pub const DFLASH2_DTYPE_F32: &str = "F32";

/// Placement tier inside the dflash2 section.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DFlash2Tier {
    /// Resident in GPU VRAM (int8 projections + BF16 convs/selector/norms).
    Vram,
    /// Resident in pinned host RAM (242.5 MiB selector codebooks; 0 MiB VRAM).
    HostPinned,
}

/// Classification of each source tensor in RadixArk/Qwen4-35B-A3B-Dflash2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2TensorRole {
    /// 2D linear projection -> per-row symmetric int8 in VRAM (q + scale).
    Int8VramProj,
    /// Convs, selector hidden_projection, RMSNorms -> BF16 in VRAM.
    Bf16Vram,
    /// Selector codebooks [vocab, rank] -> BF16 in pinned host RAM.
    Bf16HostPinned,
}

/// Parsed DFlash 2 drafter hyperparameters from config.json.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DFlash2Config {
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
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub output_multiplier: f32,
}

#[derive(Deserialize)]
struct RawDFlashInner {
    block_size: usize,
    target_layer_ids: Vec<usize>,
    mask_token_id: u32,
    conv_kernel_size: usize,
    conv_group_size: usize,
    selector_rank: usize,
    selector_top_k: usize,
    #[serde(default = "default_output_multiplier")]
    output_multiplier: f32,
}

/// Explicit default for `dflash_config.output_multiplier` when omitted from upstream `config.json`.
pub const DFLASH2_DEFAULT_OUTPUT_MULTIPLIER: f32 = 1.0;

fn default_output_multiplier() -> f32 {
    DFLASH2_DEFAULT_OUTPUT_MULTIPLIER
}

#[derive(Deserialize)]
struct RawConfigJson {
    #[serde(default)]
    architectures: Vec<String>,
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    rope_theta: f64,
    sliding_window: usize,
    dflash_config: RawDFlashInner,
}

impl DFlash2Config {
    pub fn from_json_str(s: &str) -> Result<Self> {
        let raw: RawConfigJson = serde_json::from_str(s)?;
        if !raw.architectures.is_empty()
            && !raw.architectures.iter().any(|a| a == "DFlash2DraftModel")
        {
            return Err(PhError::Config(format!(
                "expected DFlash2DraftModel architecture, got {:?}",
                raw.architectures
            )));
        }
        Ok(Self {
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            vocab_size: raw.vocab_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta: raw.rope_theta,
            sliding_window: raw.sliding_window,
            block_size: raw.dflash_config.block_size,
            mask_token_id: raw.dflash_config.mask_token_id,
            target_layer_ids: raw.dflash_config.target_layer_ids,
            conv_kernel_size: raw.dflash_config.conv_kernel_size,
            conv_group_size: raw.dflash_config.conv_group_size,
            selector_rank: raw.dflash_config.selector_rank,
            selector_top_k: raw.dflash_config.selector_top_k,
            output_multiplier: raw.dflash_config.output_multiplier,
        })
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(dir.join("config.json"))?;
        Self::from_json_str(&text)
    }
}

/// Metadata for one tensor stored inside the dflash2 section.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DFlash2TensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub tier: DFlash2Tier,
    /// Byte offset relative to the start of the dflash2 section payload.
    pub offset: usize,
    /// Exact byte length of this tensor payload (before padding).
    pub size: usize,
}

/// Section manifest describing all tensors in the dflash2 section.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DFlash2Manifest {
    pub config: DFlash2Config,
    pub tensors: BTreeMap<String, DFlash2TensorEntry>,
    pub vram_bytes: usize,
    pub host_pinned_bytes: usize,
    pub total_payload_bytes: usize,
}

/// Summary statistics from converting a DFlash 2 checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2ConvertStats {
    pub source_tensors: usize,
    pub emitted_tensors: usize,
    pub int8_projs: usize,
    pub bf16_vram_tensors: usize,
    pub bf16_host_tensors: usize,
    pub vram_bytes: usize,
    pub host_pinned_bytes: usize,
    pub total_payload_bytes: usize,
    /// Worst per-tensor relative RMS quantization error across int8 projections.
    pub max_int8_rel_rms: f32,
}

/// Classify a DFlash2DraftModel safetensors key into its placement/quant role.
pub fn classify_dflash2_tensor(name: &str) -> Result<DFlash2TensorRole> {
    if name == "candidate_selector.predecessor_codebook"
        || name == "candidate_selector.successor_codebook"
    {
        return Ok(DFlash2TensorRole::Bf16HostPinned);
    }
    if name == "fc.weight" {
        return Ok(DFlash2TensorRole::Int8VramProj);
    }
    if name == "hidden_norm.weight"
        || name == "norm.weight"
        || name == "candidate_selector.hidden_projection.weight"
    {
        return Ok(DFlash2TensorRole::Bf16Vram);
    }
    if let Some(rest) = name.strip_prefix("layers.") {
        let Some((_idx, suffix)) = rest.split_once('.') else {
            return Err(PhError::Config(format!(
                "malformed dflash2 layer tensor name: {name}"
            )));
        };
        return match suffix {
            "self_attn.q_proj.weight"
            | "self_attn.k_proj.weight"
            | "self_attn.v_proj.weight"
            | "self_attn.o_proj.weight"
            | "mlp.gate_proj.weight"
            | "mlp.up_proj.weight"
            | "mlp.down_proj.weight" => Ok(DFlash2TensorRole::Int8VramProj),
            "attention_conv.base_kernel"
            | "attention_conv.kernel_projection.weight"
            | "mlp_conv.base_kernel"
            | "mlp_conv.kernel_projection.weight"
            | "input_layernorm.weight"
            | "post_attention_layernorm.weight"
            | "self_attn.q_norm.weight"
            | "self_attn.k_norm.weight" => Ok(DFlash2TensorRole::Bf16Vram),
            _ => Err(PhError::Config(format!(
                "unrecognized dflash2 tensor: {name}"
            ))),
        };
    }
    Err(PhError::Config(format!(
        "unrecognized dflash2 tensor: {name}"
    )))
}

/// Symmetric per-row int8 quantization of a BF16 [rows, cols] matrix.
pub fn quantize_bf16_per_row_i8(
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<f32>, f32)> {
    let expected = rows * cols * 2;
    if bf16_bytes.len() != expected {
        return Err(PhError::Config(format!(
            "bf16 byte length mismatch: got {}, expected {} ({}x{})",
            bf16_bytes.len(),
            expected,
            rows,
            cols
        )));
    }
    let mut q_out = vec![0u8; rows * cols];
    let mut scales = vec![0.0f32; rows];
    let mut err_sq_sum = 0.0f64;
    let mut ref_sq_sum = 0.0f64;

    for r in 0..rows {
        let row_byte_off = r * cols * 2;
        let mut amax = 0.0f32;
        for c in 0..cols {
            let bits = u16::from_le_bytes([
                bf16_bytes[row_byte_off + c * 2],
                bf16_bytes[row_byte_off + c * 2 + 1],
            ]);
            let v = bf16_to_f32(bits).abs();
            if v > amax {
                amax = v;
            }
        }
        let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv_scale = 1.0 / scale;
        scales[r] = scale;

        let q_row = &mut q_out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let bits = u16::from_le_bytes([
                bf16_bytes[row_byte_off + c * 2],
                bf16_bytes[row_byte_off + c * 2 + 1],
            ]);
            let v = bf16_to_f32(bits);
            let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
            q_row[c] = q as u8;
            let deq = (q as f32) * scale;
            let diff = (v - deq) as f64;
            err_sq_sum += diff * diff;
            ref_sq_sum += (v as f64) * (v as f64);
        }
    }

    let rel_rms = if ref_sq_sum > 0.0 {
        (err_sq_sum / ref_sq_sum).sqrt() as f32
    } else {
        0.0
    };
    Ok((q_out, scales, rel_rms))
}

/// Adapter trait for writing the dflash2 section payload.
pub trait DFlash2SectionSink {
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<()>;
    fn finish(self, manifest: DFlash2Manifest) -> Result<()>;
}

/// In-memory standalone sink for unit tests.
#[derive(Debug, Default)]
pub struct StandaloneSectionBuffer {
    pub payload: Vec<u8>,
    pub manifest: Option<DFlash2Manifest>,
}

impl DFlash2SectionSink for &mut StandaloneSectionBuffer {
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.payload.extend_from_slice(bytes);
        Ok(())
    }

    fn finish(self, manifest: DFlash2Manifest) -> Result<()> {
        self.manifest = Some(manifest);
        Ok(())
    }
}

/// Standalone file sink: [magic DF2S][u32 ver=1][u64 json_len][json][payload].
pub struct StandaloneFileSink {
    file: File,
    payload: Vec<u8>,
}

impl StandaloneFileSink {
    pub fn create(path: &Path) -> Result<Self> {
        Ok(Self {
            file: File::create(path)?,
            payload: Vec::new(),
        })
    }
}

impl DFlash2SectionSink for StandaloneFileSink {
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.payload.extend_from_slice(bytes);
        Ok(())
    }

    fn finish(mut self, manifest: DFlash2Manifest) -> Result<()> {
        let json = serde_json::to_vec(&manifest)?;
        self.file.write_all(b"DF2S")?;
        self.file.write_all(&1u32.to_le_bytes())?;
        self.file.write_all(&(json.len() as u64).to_le_bytes())?;
        self.file.write_all(&json)?;
        self.file.write_all(&self.payload)?;
        self.file.flush()?;
        Ok(())
    }
}

/// Minimal single-file safetensors reader.
pub struct SingleSafetensors {
    mmap: Mmap,
    data_start: usize,
    entries: BTreeMap<String, SingleTensorMeta>,
}

#[derive(Debug, Clone)]
pub struct SingleTensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

impl SingleSafetensors {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: read-only mapping of an immutable source safetensors file.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 8 {
            return Err(PhError::Config("safetensors file too short".into()));
        }
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_start = 8 + header_len;
        if data_start > mmap.len() {
            return Err(PhError::Config(
                "safetensors header exceeds file length".into(),
            ));
        }
        let header_val: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])?;
        let obj = header_val
            .as_object()
            .ok_or_else(|| PhError::Config("safetensors header must be JSON object".into()))?;
        let mut entries = BTreeMap::new();
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"]
                .as_str()
                .ok_or_else(|| PhError::Config(format!("missing dtype for {k}")))?
                .to_string();
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .ok_or_else(|| PhError::Config(format!("missing shape for {k}")))?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as usize)
                .collect();
            let offs = v["data_offsets"]
                .as_array()
                .ok_or_else(|| PhError::Config(format!("missing data_offsets for {k}")))?;
            let start = offs[0].as_u64().unwrap_or(0) as usize;
            let end = offs[1].as_u64().unwrap_or(0) as usize;
            if data_start + end > mmap.len() || end < start {
                return Err(PhError::Config(format!(
                    "out-of-bounds data_offsets for {k}: {start}..{end}"
                )));
            }
            entries.insert(
                k.clone(),
                SingleTensorMeta {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(Self {
            mmap,
            data_start,
            entries,
        })
    }

    pub fn entries(&self) -> &BTreeMap<String, SingleTensorMeta> {
        &self.entries
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| PhError::Config(format!("missing tensor {name}")))?;
        Ok(&self.mmap[self.data_start + e.start..self.data_start + e.end])
    }
}

/// Convert a DFlash 2 checkpoint directory into a dflash2 section via sink.
pub fn convert_dflash2_dir<S: DFlash2SectionSink>(
    model_dir: &Path,
    mut sink: S,
) -> Result<DFlash2ConvertStats> {
    let config = DFlash2Config::from_dir(model_dir)?;
    let st = SingleSafetensors::open(&model_dir.join("model.safetensors"))?;

    let mut vram_keys = Vec::new();
    let mut host_keys = Vec::new();
    for name in st.entries().keys() {
        let role = classify_dflash2_tensor(name)?;
        match role {
            DFlash2TensorRole::Int8VramProj | DFlash2TensorRole::Bf16Vram => {
                vram_keys.push((name.clone(), role));
            }
            DFlash2TensorRole::Bf16HostPinned => {
                host_keys.push((name.clone(), role));
            }
        }
    }

    let mut manifest_tensors = BTreeMap::new();
    let mut cursor = 0usize;
    let mut int8_projs = 0usize;
    let mut bf16_vram_tensors = 0usize;
    let mut bf16_host_tensors = 0usize;
    let mut max_int8_rel_rms = 0.0f32;
    let zero_pad = [0u8; DFLASH2_TENSOR_ALIGN];

    fn emit_tensor<S: DFlash2SectionSink>(
        sink: &mut S,
        cursor: &mut usize,
        manifest_tensors: &mut BTreeMap<String, DFlash2TensorEntry>,
        zero_pad: &[u8; DFLASH2_TENSOR_ALIGN],
        name: String,
        dtype: &str,
        shape: Vec<usize>,
        tier: DFlash2Tier,
        bytes: &[u8],
    ) -> Result<()> {
        let aligned = align_up(*cursor, DFLASH2_TENSOR_ALIGN);
        if aligned > *cursor {
            sink.write_bytes(&zero_pad[..aligned - *cursor])?;
            *cursor = aligned;
        }
        let offset = *cursor;
        sink.write_bytes(bytes)?;
        *cursor += bytes.len();
        manifest_tensors.insert(
            name.clone(),
            DFlash2TensorEntry {
                name,
                dtype: dtype.to_string(),
                shape,
                tier,
                offset,
                size: bytes.len(),
            },
        );
        Ok(())
    }

    for (name, role) in &vram_keys {
        let meta = &st.entries()[name];
        if meta.dtype != "BF16" {
            return Err(PhError::Config(format!(
                "expected BF16 source tensor for {name}, got {}",
                meta.dtype
            )));
        }
        let raw = st.bytes(name)?;
        match role {
            DFlash2TensorRole::Int8VramProj => {
                if meta.shape.len() != 2 {
                    return Err(PhError::Config(format!(
                        "expected 2D projection for {name}, got {:?}",
                        meta.shape
                    )));
                }
                let (rows, cols) = (meta.shape[0], meta.shape[1]);
                let (q_bytes, scales, rel_rms) = quantize_bf16_per_row_i8(raw, rows, cols)?;
                if rel_rms > max_int8_rel_rms {
                    max_int8_rel_rms = rel_rms;
                }
                let scale_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
                emit_tensor(
                    &mut sink,
                    &mut cursor,
                    &mut manifest_tensors,
                    &zero_pad,
                    name.clone(),
                    DFLASH2_DTYPE_I8,
                    vec![rows, cols],
                    DFlash2Tier::Vram,
                    &q_bytes,
                )?;
                emit_tensor(
                    &mut sink,
                    &mut cursor,
                    &mut manifest_tensors,
                    &zero_pad,
                    format!("{name}.scale"),
                    DFLASH2_DTYPE_F32,
                    vec![rows],
                    DFlash2Tier::Vram,
                    &scale_bytes,
                )?;
                int8_projs += 1;
            }
            DFlash2TensorRole::Bf16Vram => {
                emit_tensor(
                    &mut sink,
                    &mut cursor,
                    &mut manifest_tensors,
                    &zero_pad,
                    name.clone(),
                    DFLASH2_DTYPE_BF16,
                    meta.shape.clone(),
                    DFlash2Tier::Vram,
                    raw,
                )?;
                bf16_vram_tensors += 1;
            }
            DFlash2TensorRole::Bf16HostPinned => unreachable!(),
        }
    }

    let vram_bytes = align_up(cursor, DFLASH2_TENSOR_ALIGN);
    if vram_bytes > cursor {
        sink.write_bytes(&zero_pad[..vram_bytes - cursor])?;
        cursor = vram_bytes;
    }

    for (name, _role) in &host_keys {
        let meta = &st.entries()[name];
        if meta.dtype != "BF16" {
            return Err(PhError::Config(format!(
                "expected BF16 source tensor for {name}, got {}",
                meta.dtype
            )));
        }
        let raw = st.bytes(name)?;
        emit_tensor(
            &mut sink,
            &mut cursor,
            &mut manifest_tensors,
            &zero_pad,
            name.clone(),
            DFLASH2_DTYPE_BF16,
            meta.shape.clone(),
            DFlash2Tier::HostPinned,
            raw,
        )?;
        bf16_host_tensors += 1;
    }

    let total_payload_bytes = align_up(cursor, DFLASH2_TENSOR_ALIGN);
    if total_payload_bytes > cursor {
        sink.write_bytes(&zero_pad[..total_payload_bytes - cursor])?;
    }
    let host_pinned_bytes = total_payload_bytes - vram_bytes;
    let emitted_tensors = manifest_tensors.len();

    let manifest = DFlash2Manifest {
        config,
        tensors: manifest_tensors,
        vram_bytes,
        host_pinned_bytes,
        total_payload_bytes,
    };
    sink.finish(manifest)?;

    Ok(DFlash2ConvertStats {
        source_tensors: st.entries().len(),
        emitted_tensors,
        int8_projs,
        bf16_vram_tensors,
        bf16_host_tensors,
        vram_bytes,
        host_pinned_bytes,
        total_payload_bytes,
        max_int8_rel_rms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_multiplier_defaults_explicitly_to_one() {
        let j = r#"{
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 2048, "intermediate_size": 6144, "vocab_size": 248320,
            "num_hidden_layers": 5, "num_attention_heads": 16, "num_key_value_heads": 8,
            "head_dim": 128, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "sliding_window": 2048,
            "dflash_config": {
                "block_size": 4, "target_layer_ids": [19,23,27,31,35], "mask_token_id": 248070,
                "conv_kernel_size": 2, "conv_group_size": 64, "selector_rank": 256, "selector_top_k": 32
            }
        }"#;
        let cfg = DFlash2Config::from_json_str(j).unwrap();
        assert_eq!(cfg.output_multiplier, DFLASH2_DEFAULT_OUTPUT_MULTIPLIER);
        let j2 = j.replace("32", "32, \"output_multiplier\": 0.5");
        let cfg2 = DFlash2Config::from_json_str(&j2).unwrap();
        assert_eq!(cfg2.output_multiplier, 0.5);
    }
}
