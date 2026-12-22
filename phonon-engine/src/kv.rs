//! Per-layer KV cache for QSA attention (NVFP4 default + BF16 debug switch)
//! and FP8 compressed indexer key cache (PLAN.md §9.2, design doc §5.5).
//!
//! # Pinned NVFP4 KV Recipe (`vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py`)
//! - Quantized per 16 elements along `head_dim` (256 -> 16 groups per head):
//!   - `scale = clamp(amax / 6.0, 2^-9, 448.0)` -> E4M3FN byte
//!   - `codes[i] = f32_to_e2m1(clamp(x[i] / e4m3_to_f32(scale), -6.0, 6.0))`
//! - Total NVFP4 storage per (token, kv_head): `head_dim / 2 + head_dim / 16` (= 144 bytes).

use phonon_codecs::{GROUP, e2m1, e4m3_to_f32};

use crate::dense::round_bf16;
use crate::experts::{f32_to_e2m1, f32_to_e4m3};
use crate::loader::KvMode;

/// Quantize one head vector `x` (length `head_dim`, multiple of 16) into NVFP4
/// `(codes [head_dim/2], scales [head_dim/16])`.
pub fn kv_nvfp4_quantize_head(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(x.len() % GROUP, 0, "head_dim must be a multiple of 16");
    let groups = x.len() / GROUP;
    let mut codes = vec![0u8; x.len() / 2];
    let mut scales = vec![0u8; groups];
    let min_scale = 2.0f32.powi(-9);

    for g in 0..groups {
        let slice = &x[g * GROUP..(g + 1) * GROUP];
        let mut amax = 0.0f32;
        for &v in slice {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let s_clamped = (amax / 6.0).clamp(min_scale, 448.0);
        let s_byte = f32_to_e4m3(s_clamped);
        scales[g] = s_byte;
        let s_val = e4m3_to_f32(s_byte);
        let inv = if s_val > 0.0 { 1.0 / s_val } else { 0.0 };

        for b in 0..8 {
            let n0 = f32_to_e2m1((slice[2 * b] * inv).clamp(-6.0, 6.0));
            let n1 = f32_to_e2m1((slice[2 * b + 1] * inv).clamp(-6.0, 6.0));
            codes[g * 8 + b] = (n0 & 0x0F) | ((n1 & 0x0F) << 4);
        }
    }
    (codes, scales)
}

/// Dequantize one NVFP4 head vector into `out` (length `head_dim`).
pub fn kv_nvfp4_dequantize_head(codes: &[u8], scales: &[u8], out: &mut [f32]) {
    let groups = scales.len();
    assert_eq!(out.len(), groups * GROUP);
    assert_eq!(codes.len(), groups * 8);
    for g in 0..groups {
        let s = e4m3_to_f32(scales[g]);
        for b in 0..8 {
            let byte = codes[g * 8 + b];
            out[g * GROUP + 2 * b] = e2m1(byte & 0x0F) * s;
            out[g * GROUP + 2 * b + 1] = e2m1((byte >> 4) & 0x0F) * s;
        }
    }
}

/// Per-layer KV cache (main K/V + FP8 compressed indexer K).
#[derive(Debug, Clone)]
pub struct KvCache {
    pub mode: KvMode,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub seq_len: usize,
    // NVFP4 storage: per token, per kv_head: codes [head_dim/2] + scales [head_dim/16]
    k_codes: Vec<u8>,
    k_scales: Vec<u8>,
    v_codes: Vec<u8>,
    v_scales: Vec<u8>,
    // BF16 debug storage (stored as BF16-rounded f32 for fast CPU reads)
    k_bf16: Vec<f32>,
    v_bf16: Vec<f32>,
    // Indexer FP8 compressed key cache (groups of compress_ratio = 4)
    pub compress_ratio: usize,
    pub indexer_head_dim: usize,
    pub raw_idx_k: Vec<f32>,
    pub raw_idx_pos: Vec<[u32; 3]>,
    pub compressed_idx_k_fp8: Vec<u8>,
}

impl KvCache {
    pub fn new(
        mode: KvMode,
        num_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        compress_ratio: usize,
        indexer_head_dim: usize,
    ) -> Self {
        let (k_codes, k_scales, v_codes, v_scales, k_bf16, v_bf16) = match mode {
            KvMode::Nvfp4 => {
                let code_cap = max_seq_len * num_kv_heads * (head_dim / 2);
                let scale_cap = max_seq_len * num_kv_heads * (head_dim / GROUP);
                (
                    vec![0u8; code_cap],
                    vec![0u8; scale_cap],
                    vec![0u8; code_cap],
                    vec![0u8; scale_cap],
                    Vec::new(),
                    Vec::new(),
                )
            }
            KvMode::Bf16 => {
                let cap = max_seq_len * num_kv_heads * head_dim;
                (
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    vec![0.0f32; cap],
                    vec![0.0f32; cap],
                )
            }
        };
        Self {
            mode,
            num_kv_heads,
            head_dim,
            max_seq_len,
            seq_len: 0,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
            k_bf16,
            v_bf16,
            compress_ratio,
            indexer_head_dim,
            raw_idx_k: Vec::new(),
            raw_idx_pos: Vec::new(),
            compressed_idx_k_fp8: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.raw_idx_k.clear();
        self.raw_idx_pos.clear();
        self.compressed_idx_k_fp8.clear();
    }

    /// Append one token's post-RoPE K and V (`[num_kv_heads * head_dim]` each) at `pos = self.seq_len`.
    pub fn append_token(&mut self, k: &[f32], v: &[f32]) {
        assert!(self.seq_len < self.max_seq_len, "KV cache overflow");
        assert_eq!(k.len(), self.num_kv_heads * self.head_dim);
        assert_eq!(v.len(), self.num_kv_heads * self.head_dim);
        let pos = self.seq_len;

        match self.mode {
            KvMode::Nvfp4 => {
                let c_stride = self.head_dim / 2;
                let s_stride = self.head_dim / GROUP;
                for h in 0..self.num_kv_heads {
                    let slot = pos * self.num_kv_heads + h;
                    let (kc, ks) =
                        kv_nvfp4_quantize_head(&k[h * self.head_dim..(h + 1) * self.head_dim]);
                    let (vc, vs) =
                        kv_nvfp4_quantize_head(&v[h * self.head_dim..(h + 1) * self.head_dim]);
                    self.k_codes[slot * c_stride..(slot + 1) * c_stride].copy_from_slice(&kc);
                    self.k_scales[slot * s_stride..(slot + 1) * s_stride].copy_from_slice(&ks);
                    self.v_codes[slot * c_stride..(slot + 1) * c_stride].copy_from_slice(&vc);
                    self.v_scales[slot * s_stride..(slot + 1) * s_stride].copy_from_slice(&vs);
                }
            }
            KvMode::Bf16 => {
                let base = pos * self.num_kv_heads * self.head_dim;
                for i in 0..self.num_kv_heads * self.head_dim {
                    self.k_bf16[base + i] = round_bf16(k[i]);
                    self.v_bf16[base + i] = round_bf16(v[i]);
                }
            }
        }
        self.seq_len += 1;
    }

    /// Read K vector for `(pos, kv_head)` into `out` (length `head_dim`).
    pub fn read_k(&self, pos: usize, kv_head: usize, out: &mut [f32]) {
        assert!(pos < self.seq_len);
        match self.mode {
            KvMode::Nvfp4 => {
                let c_stride = self.head_dim / 2;
                let s_stride = self.head_dim / GROUP;
                let slot = pos * self.num_kv_heads + kv_head;
                kv_nvfp4_dequantize_head(
                    &self.k_codes[slot * c_stride..(slot + 1) * c_stride],
                    &self.k_scales[slot * s_stride..(slot + 1) * s_stride],
                    out,
                );
            }
            KvMode::Bf16 => {
                let base = (pos * self.num_kv_heads + kv_head) * self.head_dim;
                out.copy_from_slice(&self.k_bf16[base..base + self.head_dim]);
            }
        }
    }

    /// Read V vector for `(pos, kv_head)` into `out` (length `head_dim`).
    pub fn read_v(&self, pos: usize, kv_head: usize, out: &mut [f32]) {
        assert!(pos < self.seq_len);
        match self.mode {
            KvMode::Nvfp4 => {
                let c_stride = self.head_dim / 2;
                let s_stride = self.head_dim / GROUP;
                let slot = pos * self.num_kv_heads + kv_head;
                kv_nvfp4_dequantize_head(
                    &self.v_codes[slot * c_stride..(slot + 1) * c_stride],
                    &self.v_scales[slot * s_stride..(slot + 1) * s_stride],
                    out,
                );
            }
            KvMode::Bf16 => {
                let base = (pos * self.num_kv_heads + kv_head) * self.head_dim;
                out.copy_from_slice(&self.v_bf16[base..base + self.head_dim]);
            }
        }
    }

    /// Push one raw indexer K vector (length `indexer_head_dim`); every `compress_ratio`
    /// tokens, mean-pool, apply `k_layernorm` + RoPE, and append plain FP8 E4M3 bytes.
    pub fn push_indexer_key(
        &mut self,
        k_raw: &[f32],
        pos_3d: [u32; 3],
        norm_and_rope: impl FnOnce(&[f32], [u32; 3]) -> Vec<f32>,
    ) {
        self.raw_idx_k.extend_from_slice(k_raw);
        self.raw_idx_pos.push(pos_3d);
        if self.raw_idx_pos.len() == self.compress_ratio {
            let d = self.indexer_head_dim;
            let mut mean = vec![0.0f32; d];
            let inv = 1.0 / (self.compress_ratio as f32);
            for t in 0..self.compress_ratio {
                for i in 0..d {
                    mean[i] += self.raw_idx_k[t * d + i] * inv;
                }
            }
            let first_pos = self.raw_idx_pos[0];
            let normed = norm_and_rope(&mean, first_pos);
            for &v in &normed {
                self.compressed_idx_k_fp8.push(f32_to_e4m3(v));
            }
            self.raw_idx_k.clear();
            self.raw_idx_pos.clear();
        }
    }

    pub fn num_compressed_indexer_blocks(&self) -> usize {
        self.compressed_idx_k_fp8
            .len()
            .checked_div(self.indexer_head_dim)
            .unwrap_or(0)
    }
}

// ---------------------------------------------------------------------------
// Resident VRAM KV cache for QSA (v0.5.0: 47.5 MiB @ 8K, 760 MiB @ 128K NVFP4)
// ---------------------------------------------------------------------------

use phonon_kernels::{DeviceBuf, alloc_bytes};

use crate::{EngineError, EngineResult};

/// Resident GPU KV cache for one QSA layer.
pub struct KvCacheGpu {
    pub mode: KvMode,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub seq_len: usize,
    pub k_codes: Option<DeviceBuf>,
    pub k_scales: Option<DeviceBuf>,
    pub v_codes: Option<DeviceBuf>,
    pub v_scales: Option<DeviceBuf>,
    pub k_bf16: Option<DeviceBuf>,
    pub v_bf16: Option<DeviceBuf>,
    /// Compressed FP8 E4M3 indexer keys: [(max_seq_len + 3) / 4, 128] bytes.
    pub idx_k_fp8: DeviceBuf,
    /// Trailing incomplete block raw indexer keys: [4, 128] f32.
    pub idx_k_raw_tail: DeviceBuf,
    pub total_vram_bytes: usize,
}

impl KvCacheGpu {
    pub fn new(
        mode: KvMode,
        num_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
    ) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let slots = max_seq_len * num_kv_heads;
        let idx_blocks = max_seq_len.div_ceil(4).max(1);
        let idx_fp8_bytes = idx_blocks * 128;
        let idx_tail_bytes = 4 * 128 * 4;
        let idx_k_fp8 = alloc_bytes(idx_fp8_bytes).map_err(map_err)?;
        let idx_k_raw_tail = alloc_bytes(idx_tail_bytes).map_err(map_err)?;
        let idx_bytes = idx_fp8_bytes + idx_tail_bytes;
        match mode {
            KvMode::Nvfp4 => {
                let c_bytes = slots * (head_dim / 2);
                let s_bytes = slots * (head_dim / GROUP);
                let k_codes = alloc_bytes(c_bytes).map_err(map_err)?;
                let k_scales = alloc_bytes(s_bytes).map_err(map_err)?;
                let v_codes = alloc_bytes(c_bytes).map_err(map_err)?;
                let v_scales = alloc_bytes(s_bytes).map_err(map_err)?;
                Ok(Self {
                    mode,
                    num_kv_heads,
                    head_dim,
                    max_seq_len,
                    seq_len: 0,
                    k_codes: Some(k_codes),
                    k_scales: Some(k_scales),
                    v_codes: Some(v_codes),
                    v_scales: Some(v_scales),
                    k_bf16: None,
                    v_bf16: None,
                    idx_k_fp8,
                    idx_k_raw_tail,
                    total_vram_bytes: 2 * (c_bytes + s_bytes) + idx_bytes,
                })
            }
            KvMode::Bf16 => {
                let b_bytes = slots * head_dim * 2;
                let k_bf16 = alloc_bytes(b_bytes).map_err(map_err)?;
                let v_bf16 = alloc_bytes(b_bytes).map_err(map_err)?;
                Ok(Self {
                    mode,
                    num_kv_heads,
                    head_dim,
                    max_seq_len,
                    seq_len: 0,
                    k_codes: None,
                    k_scales: None,
                    v_codes: None,
                    v_scales: None,
                    k_bf16: Some(k_bf16),
                    v_bf16: Some(v_bf16),
                    idx_k_fp8,
                    idx_k_raw_tail,
                    total_vram_bytes: 2 * b_bytes + idx_bytes,
                })
            }
        }
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }
}
