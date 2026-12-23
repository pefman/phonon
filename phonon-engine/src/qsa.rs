//! Qwen4 Sparse Attention (QSA) + weight-free QSA Indexer (10 of 40 layers).
//!
//! # Pinned Semantics (`cpu/qsa.py`, `cpu/qsa_indexer.py`, `qwen3_next.py:456-475`)
//! - `q_proj` produces `[T, num_heads, 2 * head_dim]` -> split per head into
//!   `q [T, num_heads, head_dim]` and `gate [T, num_heads, head_dim]`.
//! - Per-head `GemmaRMSNorm` on `q` (`q_norm`) and `k` (`k_norm`), followed by
//!   partial mRoPE (`partial_rotary_factor = 0.25`, `rope_theta = 1e7`).
//! - Append `(k, v)` to `KvCache` (NVFP4 quantize-on-write or BF16 debug).
//! - When `seq_len <= indexer_budget` (2048), dense causal GQA runs over all
//!   past+self tokens; when `seq_len > indexer_budget`, the indexer selects the
//!   top-`block_topk` (512) compressed blocks of `compress_ratio` (4) tokens.
//! - Output gate: `attn_out * sigmoid(gate)` -> fed into `o_proj`.

use phonon_codecs::e4m3_to_f32;

use crate::dense::{gemma_rmsnorm_cpu, rope_partial_mrope_cpu, sigmoid};
use crate::kv::KvCache;

#[derive(Debug, Clone, Copy)]
pub struct QsaConfig {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f32,
    pub rope_theta: f64,
    pub mrope_section: [usize; 3],
    pub mrope_interleaved: bool,
    pub rms_norm_eps: f32,
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_budget: usize,
}

impl QsaConfig {
    pub const fn qwen4_default() -> Self {
        Self {
            num_heads: 16,
            num_kv_heads: 2,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            rope_theta: 1e7,
            mrope_section: [11, 11, 10],
            mrope_interleaved: true,
            rms_norm_eps: 1e-6,
            indexer_n_heads: 4,
            indexer_head_dim: 128,
            indexer_compress_ratio: 4,
            indexer_budget: 2048,
        }
    }

    pub const fn block_topk(&self) -> usize {
        self.indexer_budget / self.indexer_compress_ratio
    }
}

/// Select top-`block_topk` compressed KV blocks from plain FP8 E4M3 indexer keys.
/// Returns sorted block indices in `0..num_blocks`.
pub fn indexer_select_blocks(
    q_heads: &[f32],
    compressed_k_fp8: &[u8],
    n_heads: usize,
    head_dim: usize,
    num_blocks: usize,
    block_topk: usize,
) -> Vec<usize> {
    if num_blocks <= block_topk {
        return (0..num_blocks).collect();
    }
    let mut scores: Vec<(usize, f32)> = Vec::with_capacity(num_blocks);
    for b in 0..num_blocks {
        let kb = &compressed_k_fp8[b * head_dim..(b + 1) * head_dim];
        let mut total = 0.0f32;
        for h in 0..n_heads {
            let qh = &q_heads[h * head_dim..(h + 1) * head_dim];
            let mut dot = 0.0f32;
            for i in 0..head_dim {
                dot += qh[i] * e4m3_to_f32(kb[i]);
            }
            if dot > 0.0 {
                total += dot;
            }
        }
        scores.push((b, total));
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut selected: Vec<usize> = scores
        .into_iter()
        .take(block_topk)
        .map(|(b, _)| b)
        .collect();
    selected.sort_unstable();
    selected
}

/// Run the QSA attention core (Q/gate split -> QK GemmaRMSNorm -> partial mRoPE ->
/// KV cache update -> causal GQA -> sigmoid output gate).
///
/// Inputs:
/// - `q_gate`: `[T, num_heads * 2 * head_dim]` (interleaved per head: `[q_h, gate_h]`)
/// - `k_raw`, `v_raw`: `[T, num_kv_heads * head_dim]`
/// - `positions_3d`: `[T]` 3-axis mRoPE positions (for 1D text, `[p, p, p]`)
///
/// Returns `[T, num_heads * head_dim]` ready for `o_proj`.
#[allow(clippy::too_many_arguments)]
pub fn qsa_core_forward(
    cfg: &QsaConfig,
    kv: &mut KvCache,
    q_gate: &[f32],
    k_raw: &[f32],
    v_raw: &[f32],
    q_norm_w: &[f32],
    k_norm_w: &[f32],
    positions_3d: &[[u32; 3]],
    t: usize,
) -> Vec<f32> {
    let nh = cfg.num_heads;
    let nkv = cfg.num_kv_heads;
    let hd = cfg.head_dim;
    assert_eq!(q_gate.len(), t * nh * 2 * hd);
    assert_eq!(k_raw.len(), t * nkv * hd);
    assert_eq!(v_raw.len(), t * nkv * hd);
    assert_eq!(positions_3d.len(), t);

    // 1. Split q_gate per head: [T, nh, 2, hd] -> q [T, nh, hd], gate [T, nh, hd].
    let mut q = vec![0.0f32; t * nh * hd];
    let mut gate = vec![0.0f32; t * nh * hd];
    for tok in 0..t {
        for h in 0..nh {
            let src = (tok * nh + h) * (2 * hd);
            let dst = (tok * nh + h) * hd;
            q[dst..dst + hd].copy_from_slice(&q_gate[src..src + hd]);
            gate[dst..dst + hd].copy_from_slice(&q_gate[src + hd..src + 2 * hd]);
        }
    }

    // 2. Per-head GemmaRMSNorm on q and k.
    let mut q = gemma_rmsnorm_cpu(&q, q_norm_w, t * nh, hd, cfg.rms_norm_eps);
    let mut k = gemma_rmsnorm_cpu(k_raw, k_norm_w, t * nkv, hd, cfg.rms_norm_eps);

    // 3. Partial mRoPE on q and k.
    rope_partial_mrope_cpu(
        &mut q,
        t,
        nh,
        hd,
        positions_3d,
        cfg.partial_rotary_factor,
        cfg.rope_theta,
        cfg.mrope_section,
        cfg.mrope_interleaved,
    );
    rope_partial_mrope_cpu(
        &mut k,
        t,
        nkv,
        hd,
        positions_3d,
        cfg.partial_rotary_factor,
        cfg.rope_theta,
        cfg.mrope_section,
        cfg.mrope_interleaved,
    );

    // 4. Append all t tokens to KV cache.
    let start_pos = kv.seq_len;
    for tok in 0..t {
        let k_tok = &k[tok * nkv * hd..(tok + 1) * nkv * hd];
        let v_tok = &v_raw[tok * nkv * hd..(tok + 1) * nkv * hd];
        kv.append_token(k_tok, v_tok);
    }

    // 5. Causal GQA attention + sigmoid output gate.
    let scale = (hd as f32).powf(-0.5);
    let heads_per_kv = nh / nkv;
    let mut out = vec![0.0f32; t * nh * hd];
    let mut k_buf = vec![0.0f32; hd];
    let mut v_buf = vec![0.0f32; hd];

    for tok in 0..t {
        let causal_len = start_pos + tok + 1;
        for h in 0..nh {
            let kvh = h / heads_per_kv;
            let qh = &q[(tok * nh + h) * hd..(tok * nh + h + 1) * hd];

            // Compute attention logits over 0..causal_len.
            let mut logits = Vec::with_capacity(causal_len);
            let mut max_l = f32::NEG_INFINITY;
            for p in 0..causal_len {
                kv.read_k(p, kvh, &mut k_buf);
                let mut dot = 0.0f32;
                for i in 0..hd {
                    dot += qh[i] * k_buf[i];
                }
                let l = dot * scale;
                if l > max_l {
                    max_l = l;
                }
                logits.push(l);
            }

            // Softmax
            let mut sum_exp = 0.0f32;
            for l in &mut logits {
                *l = (*l - max_l).exp();
                sum_exp += *l;
            }
            let inv_sum = 1.0 / sum_exp;

            // Weighted sum of V
            let o_dst = &mut out[(tok * nh + h) * hd..(tok * nh + h + 1) * hd];
            for p in 0..causal_len {
                let w = logits[p] * inv_sum;
                kv.read_v(p, kvh, &mut v_buf);
                for i in 0..hd {
                    o_dst[i] += w * v_buf[i];
                }
            }

            // Apply sigmoid output gate
            let g_src = &gate[(tok * nh + h) * hd..(tok * nh + h + 1) * hd];
            for i in 0..hd {
                o_dst[i] *= sigmoid(g_src[i]);
            }
        }
    }

    out
}

// ---------------------------------------------------------------------------
// GPU QSA workspace & weights (v0.5.0)
// ---------------------------------------------------------------------------

use phonon_kernels::{
    CudaStream, DeviceBuf, PinnedBuf, alloc_bytes, alloc_pinned_bytes, copy_d2h_async,
    copy_h2d_async, create_stream, qsa_gqa_dev, qsa_gqa_pos_dev, qsa_prep_and_kv_append_dev,
    qsa_prep_and_kv_append_pos_dev, stream_sync, upload_f32,
};

use crate::kv::KvCacheGpu;
use crate::loader::KvMode;
use crate::{EngineError, EngineResult};

pub struct QsaWeightsGpu {
    pub q_norm_w: DeviceBuf,
    pub k_norm_w: DeviceBuf,
    pub idx_q_norm_w: Option<DeviceBuf>,
    pub idx_k_norm_w: Option<DeviceBuf>,
}

impl QsaWeightsGpu {
    pub fn upload(q_norm_w: &[f32], k_norm_w: &[f32]) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        Ok(Self {
            q_norm_w: upload_f32(q_norm_w).map_err(map_err)?,
            k_norm_w: upload_f32(k_norm_w).map_err(map_err)?,
            idx_q_norm_w: None,
            idx_k_norm_w: None,
        })
    }

    pub fn upload_with_indexer(
        q_norm_w: &[f32],
        k_norm_w: &[f32],
        idx_q_norm_w: &[f32],
        idx_k_norm_w: &[f32],
    ) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        Ok(Self {
            q_norm_w: upload_f32(q_norm_w).map_err(map_err)?,
            k_norm_w: upload_f32(k_norm_w).map_err(map_err)?,
            idx_q_norm_w: Some(upload_f32(idx_q_norm_w).map_err(map_err)?),
            idx_k_norm_w: Some(upload_f32(idx_k_norm_w).map_err(map_err)?),
        })
    }
}

pub struct QsaGpuWorkspace {
    pub max_chunk_tokens: usize,
    pub max_splits: usize,
    pub stream: CudaStream,
    q_gate_dev: DeviceBuf,
    k_raw_dev: DeviceBuf,
    v_raw_dev: DeviceBuf,
    q_rot_dev: DeviceBuf,
    gate_dev: DeviceBuf,
    out_dev: DeviceBuf,
    partial_acc_dev: DeviceBuf,
    partial_m_dev: DeviceBuf,
    partial_l_dev: DeviceBuf,
    pinned_out: PinnedBuf,
    /// Indexer workspace (allocated lazily when sparse indexer is used).
    pub idx_qk_dev: Option<DeviceBuf>,
    idx_q_bf16_dev: Option<DeviceBuf>,
    idx_scores_dev: Option<DeviceBuf>,
    idx_scores_stride: usize,
    idx_sel_blocks_dev: Option<DeviceBuf>,
    idx_sel_counts_dev: Option<DeviceBuf>,
    idx_enabled: bool,
}

impl QsaGpuWorkspace {
    pub fn new(cfg: QsaConfig, max_chunk_tokens: usize) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let stream = create_stream().map_err(map_err)?;
        let max_splits = 64usize;
        let q_elems = max_chunk_tokens * cfg.num_heads * cfg.head_dim;
        let kv_elems = max_chunk_tokens * cfg.num_kv_heads * cfg.head_dim;
        Ok(Self {
            max_chunk_tokens,
            max_splits,
            stream,
            q_gate_dev: alloc_bytes(q_elems * 2 * 4).map_err(map_err)?,
            k_raw_dev: alloc_bytes(kv_elems * 4).map_err(map_err)?,
            v_raw_dev: alloc_bytes(kv_elems * 4).map_err(map_err)?,
            q_rot_dev: alloc_bytes(q_elems * 4).map_err(map_err)?,
            gate_dev: alloc_bytes(q_elems * 4).map_err(map_err)?,
            out_dev: alloc_bytes(q_elems * 4).map_err(map_err)?,
            partial_acc_dev: alloc_bytes(8 * cfg.num_heads * max_splits * cfg.head_dim * 4)
                .map_err(map_err)?,
            partial_m_dev: alloc_bytes(8 * cfg.num_heads * max_splits * 4).map_err(map_err)?,
            partial_l_dev: alloc_bytes(8 * cfg.num_heads * max_splits * 4).map_err(map_err)?,
            pinned_out: alloc_pinned_bytes(q_elems * 4).map_err(map_err)?,
            idx_qk_dev: None,
            idx_q_bf16_dev: None,
            idx_scores_dev: None,
            idx_scores_stride: 0,
            idx_sel_blocks_dev: None,
            idx_sel_counts_dev: None,
            idx_enabled: std::env::var("PHONON_NO_QSA_INDEXER").ok().as_deref() != Some("1"),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_chunk(
        &mut self,
        cfg: &QsaConfig,
        kv: &mut KvCacheGpu,
        w: &QsaWeightsGpu,
        q_gate: &[f32],
        k_raw: &[f32],
        v_raw: &[f32],
        start_pos: usize,
        t: usize,
    ) -> EngineResult<Vec<f32>> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        assert!(
            t <= self.max_chunk_tokens,
            "QSA chunk {t} > max {}",
            self.max_chunk_tokens
        );
        if start_pos + t > kv.max_seq_len {
            return Err(EngineError::Invalid(format!(
                "QSA KV cache overflow: pos {} + {} > max_seq_len {}",
                start_pos, t, kv.max_seq_len
            )));
        }
        let as_bytes = |s: &[f32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
        };

        copy_h2d_async(&mut self.q_gate_dev, 0, as_bytes(q_gate), &self.stream).map_err(map_err)?;
        copy_h2d_async(&mut self.k_raw_dev, 0, as_bytes(k_raw), &self.stream).map_err(map_err)?;
        copy_h2d_async(&mut self.v_raw_dev, 0, as_bytes(v_raw), &self.stream).map_err(map_err)?;

        let rotary_dim = ((cfg.head_dim as f32) * cfg.partial_rotary_factor).round() as usize;
        let is_bf16 = kv.mode == KvMode::Bf16;

        qsa_prep_and_kv_append_dev(
            &self.q_gate_dev,
            &self.k_raw_dev,
            &self.v_raw_dev,
            &w.q_norm_w,
            &w.k_norm_w,
            &mut self.q_rot_dev,
            &mut self.gate_dev,
            kv.k_codes.as_mut(),
            kv.k_scales.as_mut(),
            kv.v_codes.as_mut(),
            kv.v_scales.as_mut(),
            kv.k_bf16.as_mut(),
            kv.v_bf16.as_mut(),
            start_pos,
            t,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            rotary_dim,
            cfg.rope_theta,
            cfg.rms_norm_eps,
            is_bf16,
            &self.stream,
        )
        .map_err(map_err)?;

        kv.seq_len = start_pos + t;

        qsa_gqa_dev(
            &self.q_rot_dev,
            &self.gate_dev,
            kv.k_codes.as_ref(),
            kv.k_scales.as_ref(),
            kv.v_codes.as_ref(),
            kv.v_scales.as_ref(),
            kv.k_bf16.as_ref(),
            kv.v_bf16.as_ref(),
            &mut self.partial_acc_dev,
            &mut self.partial_m_dev,
            &mut self.partial_l_dev,
            &mut self.out_dev,
            start_pos,
            t,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            self.max_splits,
            is_bf16,
            &self.stream,
        )
        .map_err(map_err)?;

        let out_elems = t * cfg.num_heads * cfg.head_dim;
        let out_bytes = out_elems * 4;
        copy_d2h_async(
            &self.out_dev,
            0,
            &mut self.pinned_out.as_mut_slice()[..out_bytes],
            &self.stream,
        )
        .map_err(map_err)?;
        stream_sync(&self.stream).map_err(map_err)?;

        let out_slice = unsafe {
            std::slice::from_raw_parts(self.pinned_out.as_ptr() as *const f32, out_elems)
        };
        Ok(out_slice.to_vec())
    }

    /// Single-row (t=1) QSA decode step on row row_idx of batched [B, ...] tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_row_dev(
        &mut self,
        cfg: &QsaConfig,
        kv: &mut KvCacheGpu,
        w: &QsaWeightsGpu,
        q_gate_dev: &DeviceBuf,
        k_raw_dev: &DeviceBuf,
        v_raw_dev: &DeviceBuf,
        out_dev: &mut DeviceBuf,
        start_pos: usize,
        row_idx: usize,
        stream: &CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        if start_pos + 1 > kv.max_seq_len {
            return Err(EngineError::Invalid(format!(
                "QSA KV cache overflow: pos {} + 1 > max_seq_len {}",
                start_pos, kv.max_seq_len
            )));
        }
        let rotary_dim = ((cfg.head_dim as f32) * cfg.partial_rotary_factor).round() as usize;
        let is_bf16 = kv.mode == KvMode::Bf16;

        phonon_kernels::qsa_prep_and_kv_append_row_dev(
            q_gate_dev,
            k_raw_dev,
            v_raw_dev,
            &w.q_norm_w,
            &w.k_norm_w,
            &mut self.q_rot_dev,
            &mut self.gate_dev,
            kv.k_codes.as_mut(),
            kv.k_scales.as_mut(),
            kv.v_codes.as_mut(),
            kv.v_scales.as_mut(),
            kv.k_bf16.as_mut(),
            kv.v_bf16.as_mut(),
            row_idx,
            start_pos,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            rotary_dim,
            cfg.rope_theta,
            cfg.rms_norm_eps,
            is_bf16,
            stream,
        )
        .map_err(map_err)?;

        kv.seq_len = start_pos + 1;

        phonon_kernels::qsa_gqa_row_dev(
            &self.q_rot_dev,
            &self.gate_dev,
            kv.k_codes.as_ref(),
            kv.k_scales.as_ref(),
            kv.v_codes.as_ref(),
            kv.v_scales.as_ref(),
            kv.k_bf16.as_ref(),
            kv.v_bf16.as_ref(),
            &mut self.partial_acc_dev,
            &mut self.partial_m_dev,
            &mut self.partial_l_dev,
            out_dev,
            row_idx,
            start_pos,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            self.max_splits,
            is_bf16,
            stream,
        )
        .map_err(map_err)
    }

    pub fn forward_chunk_dev(
        &mut self,
        cfg: &QsaConfig,
        kv: &mut KvCacheGpu,
        w: &QsaWeightsGpu,
        q_gate_dev: &DeviceBuf,
        k_raw_dev: &DeviceBuf,
        v_raw_dev: &DeviceBuf,
        out_dev: &mut DeviceBuf,
        start_pos: usize,
        t: usize,
        stream: &CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        assert!(
            t <= self.max_chunk_tokens,
            "QSA chunk {t} > max {}",
            self.max_chunk_tokens
        );
        if start_pos + t > kv.max_seq_len {
            return Err(EngineError::Invalid(format!(
                "QSA KV cache overflow: pos {} + {} > max_seq_len {}",
                start_pos, t, kv.max_seq_len
            )));
        }
        let rotary_dim = ((cfg.head_dim as f32) * cfg.partial_rotary_factor).round() as usize;
        let is_bf16 = kv.mode == KvMode::Bf16;

        qsa_prep_and_kv_append_dev(
            q_gate_dev,
            k_raw_dev,
            v_raw_dev,
            &w.q_norm_w,
            &w.k_norm_w,
            &mut self.q_rot_dev,
            &mut self.gate_dev,
            kv.k_codes.as_mut(),
            kv.k_scales.as_mut(),
            kv.v_codes.as_mut(),
            kv.v_scales.as_mut(),
            kv.k_bf16.as_mut(),
            kv.v_bf16.as_mut(),
            start_pos,
            t,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            rotary_dim,
            cfg.rope_theta,
            cfg.rms_norm_eps,
            is_bf16,
            stream,
        )
        .map_err(map_err)?;

        kv.seq_len = start_pos + t;

        qsa_gqa_dev(
            &self.q_rot_dev,
            &self.gate_dev,
            kv.k_codes.as_ref(),
            kv.k_scales.as_ref(),
            kv.v_codes.as_ref(),
            kv.v_scales.as_ref(),
            kv.k_bf16.as_ref(),
            kv.v_bf16.as_ref(),
            &mut self.partial_acc_dev,
            &mut self.partial_m_dev,
            &mut self.partial_l_dev,
            out_dev,
            start_pos,
            t,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            self.max_splits,
            is_bf16,
            stream,
        )
        .map_err(map_err)
    }

    pub fn indexer_enabled(&self) -> bool {
        self.idx_enabled
    }

    pub fn ensure_indexer_qk_buf(&mut self, cfg: &QsaConfig) -> EngineResult<&mut DeviceBuf> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        if self.idx_qk_dev.is_none() {
            let dim = (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim; // 640
            self.idx_qk_dev = Some(alloc_bytes(self.max_chunk_tokens * dim * 4).map_err(map_err)?);
        }
        Ok(self.idx_qk_dev.as_mut().unwrap())
    }

    /// QSA forward with native GPU sparse indexer (budget = 2048, Top-512 blocks of 4 tokens).
    /// Expects idx_qk_dev to already contain index_qk_proj(block_in) [t, 640].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_chunk_indexed_dev(
        &mut self,
        cfg: &QsaConfig,
        kv: &mut KvCacheGpu,
        w: &QsaWeightsGpu,
        q_gate_dev: &DeviceBuf,
        k_raw_dev: &DeviceBuf,
        v_raw_dev: &DeviceBuf,
        out_dev: &mut DeviceBuf,
        start_pos: usize,
        t: usize,
        stream: &CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        assert!(
            t <= self.max_chunk_tokens,
            "QSA chunk {t} > max {}",
            self.max_chunk_tokens
        );
        if start_pos + t > kv.max_seq_len {
            return Err(EngineError::Invalid(format!(
                "QSA KV cache overflow: pos {} + {} > max_seq_len {}",
                start_pos, t, kv.max_seq_len
            )));
        }
        let rotary_dim = ((cfg.head_dim as f32) * cfg.partial_rotary_factor).round() as usize;
        let is_bf16 = kv.mode == KvMode::Bf16;

        let use_sparse = self.idx_enabled
            && t >= 16
            && cfg.num_heads == 16
            && cfg.num_kv_heads == 2
            && cfg.head_dim == 256
            && (start_pos + t) > cfg.indexer_budget
            && w.idx_q_norm_w.is_some()
            && w.idx_k_norm_w.is_some();

        if let (Some(iq_nw), Some(ik_nw), Some(idx_qk)) = (
            w.idx_q_norm_w.as_ref(),
            w.idx_k_norm_w.as_ref(),
            self.idx_qk_dev.as_ref(),
        ) {
            if use_sparse && self.idx_q_bf16_dev.is_none() {
                self.idx_q_bf16_dev = Some(
                    alloc_bytes(
                        self.max_chunk_tokens * cfg.indexer_n_heads * cfg.indexer_head_dim * 2,
                    )
                    .map_err(map_err)?,
                );
            }
            phonon_kernels::qsa_indexer_prep_and_append_dev(
                idx_qk,
                iq_nw,
                ik_nw,
                if use_sparse {
                    self.idx_q_bf16_dev.as_mut()
                } else {
                    None
                },
                &mut kv.idx_k_fp8,
                &mut kv.idx_k_raw_tail,
                start_pos,
                t,
                rotary_dim,
                cfg.rope_theta,
                cfg.rms_norm_eps,
                stream,
            )
            .map_err(map_err)?;
        }

        qsa_prep_and_kv_append_dev(
            q_gate_dev,
            k_raw_dev,
            v_raw_dev,
            &w.q_norm_w,
            &w.k_norm_w,
            &mut self.q_rot_dev,
            &mut self.gate_dev,
            kv.k_codes.as_mut(),
            kv.k_scales.as_mut(),
            kv.v_codes.as_mut(),
            kv.v_scales.as_mut(),
            kv.k_bf16.as_mut(),
            kv.v_bf16.as_mut(),
            start_pos,
            t,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            rotary_dim,
            cfg.rope_theta,
            cfg.rms_norm_eps,
            is_bf16,
            stream,
        )
        .map_err(map_err)?;

        kv.seq_len = start_pos + t;

        if use_sparse {
            const STRIP_CAP: usize = 64;
            const MAX_SEL: usize = 520;
            let max_groups = self.max_chunk_tokens.div_ceil(8);
            let need_stride = kv.max_seq_len.div_ceil(4).max(1);
            if self.idx_scores_dev.is_none() || self.idx_scores_stride < need_stride {
                self.idx_scores_dev =
                    Some(alloc_bytes(STRIP_CAP * need_stride * 4).map_err(map_err)?);
                self.idx_scores_stride = need_stride;
            }
            if self.idx_sel_blocks_dev.is_none() {
                self.idx_sel_blocks_dev =
                    Some(alloc_bytes(max_groups * MAX_SEL * 4).map_err(map_err)?);
                self.idx_sel_counts_dev = Some(alloc_bytes(max_groups * 4).map_err(map_err)?);
            }
            phonon_kernels::qsa_gqa_sparse_prefill_dev(
                &self.q_rot_dev,
                &self.gate_dev,
                kv.k_codes.as_ref(),
                kv.k_scales.as_ref(),
                kv.v_codes.as_ref(),
                kv.v_scales.as_ref(),
                kv.k_bf16.as_ref(),
                kv.v_bf16.as_ref(),
                self.idx_q_bf16_dev.as_ref().unwrap(),
                &kv.idx_k_fp8,
                self.idx_scores_dev.as_mut().unwrap(),
                self.idx_sel_blocks_dev.as_mut().unwrap(),
                self.idx_sel_counts_dev.as_mut().unwrap(),
                out_dev,
                start_pos,
                t,
                cfg.num_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                cfg.block_topk(),
                MAX_SEL,
                self.idx_scores_stride,
                STRIP_CAP,
                is_bf16,
                stream,
            )
            .map_err(map_err)
        } else {
            qsa_gqa_dev(
                &self.q_rot_dev,
                &self.gate_dev,
                kv.k_codes.as_ref(),
                kv.k_scales.as_ref(),
                kv.v_codes.as_ref(),
                kv.v_scales.as_ref(),
                kv.k_bf16.as_ref(),
                kv.v_bf16.as_ref(),
                &mut self.partial_acc_dev,
                &mut self.partial_m_dev,
                &mut self.partial_l_dev,
                out_dev,
                start_pos,
                t,
                cfg.num_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                self.max_splits,
                is_bf16,
                stream,
            )
            .map_err(map_err)
        }
    }

    /// Graph-safe QSA forward for T in 1..=4 reading start_pos from a 4-byte device scalar.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_chunk_pos_dev(
        &mut self,
        cfg: &QsaConfig,
        kv: &mut KvCacheGpu,
        w: &QsaWeightsGpu,
        q_gate_dev: &DeviceBuf,
        k_raw_dev: &DeviceBuf,
        v_raw_dev: &DeviceBuf,
        out_dev: &mut DeviceBuf,
        start_pos_dev: &DeviceBuf,
        start_pos_host: usize,
        t: usize,
        stream: &CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        assert!(
            (1..=8).contains(&t),
            "forward_chunk_pos_dev supports T in 1..=8, got {t}"
        );
        if start_pos_host + t > kv.max_seq_len {
            return Err(EngineError::Invalid(format!(
                "QSA KV cache overflow: pos {} + {} > max_seq_len {}",
                start_pos_host, t, kv.max_seq_len
            )));
        }
        let rotary_dim = ((cfg.head_dim as f32) * cfg.partial_rotary_factor).round() as usize;
        let is_bf16 = kv.mode == KvMode::Bf16;

        qsa_prep_and_kv_append_pos_dev(
            q_gate_dev,
            k_raw_dev,
            v_raw_dev,
            &w.q_norm_w,
            &w.k_norm_w,
            &mut self.q_rot_dev,
            &mut self.gate_dev,
            kv.k_codes.as_mut(),
            kv.k_scales.as_mut(),
            kv.v_codes.as_mut(),
            kv.v_scales.as_mut(),
            kv.k_bf16.as_mut(),
            kv.v_bf16.as_mut(),
            start_pos_dev,
            t,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            rotary_dim,
            cfg.rope_theta,
            cfg.rms_norm_eps,
            is_bf16,
            stream,
        )
        .map_err(map_err)?;

        kv.seq_len = start_pos_host + t;

        qsa_gqa_pos_dev(
            &self.q_rot_dev,
            &self.gate_dev,
            kv.k_codes.as_ref(),
            kv.k_scales.as_ref(),
            kv.v_codes.as_ref(),
            kv.v_scales.as_ref(),
            kv.k_bf16.as_ref(),
            kv.v_bf16.as_ref(),
            &mut self.partial_acc_dev,
            &mut self.partial_m_dev,
            &mut self.partial_l_dev,
            out_dev,
            start_pos_dev,
            t,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            self.max_splits,
            is_bf16,
            stream,
        )
        .map_err(map_err)
    }
}
