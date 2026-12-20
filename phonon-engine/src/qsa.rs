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
    let mut selected: Vec<usize> = scores.into_iter().take(block_topk).map(|(b, _)| b).collect();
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
