//! Position-Learning Enhancement (PLE) + 128-shard FP8 N-gram lookup (layer 1 only).
//!
//! # Pinned Semantics (`nvidia/ple_layer.py`, `common/ops/ple.py`, `cpu/model_state.py`)
//! - `ngram_size = 3`, `heads_per_ngram = 8` -> `num_heads = (3 - 1) * 8 = 16`.
//! - Initial `ngram_context` (length 2) is filled with `eos_token_id = 248044`.
//! - Hash per token `t` and head `h in 0..16` (`order = h / 8 + 2` in {2, 3}):
//!   - Walk predecessors `shift = 1..=2`, clamping all older tokens to `eos_token_id`
//!     once an EOS boundary is crossed.
//!   - `mixed = (tok[t] * mult[0]) ^ xor_{shift < order}(pred[shift] * mult[shift])` (wrapping i64).
//!   - `id[h] = offset[h] + mixed.rem_euclid(vocab_size[h])`.
//! - Shard lookup: `shard = id / shard_rows`, `row = id % shard_rows`, decode 128 FP8 E4M3
//!   bytes * `embedding_weight_scale` -> `[T, 2048]` (hook `ple_ple_embedding`).
//! - `key_proj [8192, 2048]` + `value_proj [2048, 2048]` -> `kv [T, 10240]` (hook `ple_kv_proj`).
//! - `ple_gate`: per stream `s in 0..4`, `GemmaRMSNorm` on key & query, `d = dot / sqrt(H)`,
//!   `g = sigmoid(sign(d) * sqrt(max(|d|, 1e-6)))`, `gated = g * value`, `conv_in = GemmaRMSNorm(gated)`.
//! - Dilated causal depthwise `conv1d` (`kernel = 4`, `dilation = 3`, `state_len = 9`) + `SiLU`,
//!   added to `gated + hidden_states` -> `[T, 8192]` (hook `ple_ple`).

use phonon_codecs::e4m3_to_f32;

use crate::dense::{gemma_rmsnorm_cpu, sigmoid, silu};

/// Persistent PLE state for one sequence.
#[derive(Debug, Clone)]
pub struct PleState {
    pub hc_hidden_size: usize,
    pub conv_kernel: usize,
    pub dilation: usize,
    pub conv_state_len: usize,
    pub eos_token_id: u32,
    pub ngram_context_len: usize,
    /// Last `ngram_context_len` tokens (oldest..newest), initialized to `eos_token_id`.
    pub ngram_context: Vec<u32>,
    /// Causal conv history: `[hc_hidden_size, conv_state_len]` (oldest..newest).
    pub conv_state: Vec<f32>,
}

impl PleState {
    pub fn new(
        hc_hidden_size: usize,
        conv_kernel: usize,
        ngram_size: usize,
        eos_token_id: u32,
    ) -> Self {
        let dilation = ngram_size;
        let conv_state_len = (conv_kernel - 1) * dilation;
        let ngram_context_len = ngram_size - 1;
        Self {
            hc_hidden_size,
            conv_kernel,
            dilation,
            conv_state_len,
            eos_token_id,
            ngram_context_len,
            ngram_context: vec![eos_token_id; ngram_context_len],
            conv_state: vec![0.0f32; hc_hidden_size * conv_state_len],
        }
    }

    pub fn reset(&mut self) {
        self.ngram_context.fill(self.eos_token_id);
        self.conv_state.fill(0.0);
    }

    /// Update `ngram_context` after processing a chunk of `input_ids`.
    pub fn advance_ngram_context(&mut self, input_ids: &[u32]) {
        let clen = self.ngram_context_len;
        if clen == 0 || input_ids.is_empty() {
            return;
        }
        if input_ids.len() >= clen {
            self.ngram_context
                .copy_from_slice(&input_ids[input_ids.len() - clen..]);
        } else {
            let keep = clen - input_ids.len();
            self.ngram_context.copy_within(input_ids.len().., 0);
            self.ngram_context[keep..].copy_from_slice(input_ids);
        }
    }
}

/// Compute global n-gram table row IDs `[T * num_heads]` for one sequence chunk.
#[allow(clippy::too_many_arguments)]
pub fn compute_ngram_ids(
    input_ids: &[u32],
    context: &[u32],
    eos_token_id: u32,
    heads_per_ngram: usize,
    multipliers: &[i64],
    vocab_sizes: &[i64],
    offsets: &[i64],
) -> Vec<u64> {
    let ctx_len = context.len();
    let num_heads = ctx_len * heads_per_ngram;
    assert_eq!(vocab_sizes.len(), num_heads);
    assert_eq!(offsets.len(), num_heads);
    assert!(multipliers.len() > ctx_len);

    let mut out = vec![0u64; input_ids.len() * num_heads];
    let eos_i64 = eos_token_id as i64;

    for (t, &tok) in input_ids.iter().enumerate() {
        let base_term = (tok as i64).wrapping_mul(multipliers[0]);
        let mut mixed = vec![base_term; num_heads];
        let mut crossed = false;

        for shift in 1..=ctx_len {
            let raw_cand = if t >= shift {
                input_ids[t - shift] as i64
            } else {
                context[ctx_len - shift + t] as i64
            };
            let cand = if crossed { eos_i64 } else { raw_cand };
            if cand == eos_i64 {
                crossed = true;
            }
            let term = cand.wrapping_mul(multipliers[shift]);
            for h in 0..num_heads {
                let order = h / heads_per_ngram + 2;
                if order > shift {
                    mixed[h] ^= term;
                }
            }
        }

        for h in 0..num_heads {
            let rem = mixed[h].rem_euclid(vocab_sizes[h]);
            out[t * num_heads + h] = (rem + offsets[h]) as u64;
        }
    }
    out
}

/// Look up FP8 E4M3 n-gram embeddings across sharded tables and dequantize by `weight_scale`.
/// Returns `[T * num_heads * head_dim]`.
pub fn lookup_ngram_embeddings<'a>(
    ids: &[u64],
    num_heads: usize,
    shard_rows: usize,
    head_dim: usize,
    weight_scale: f32,
    read_shard: impl Fn(usize) -> &'a [u8],
) -> Vec<f32> {
    assert_eq!(ids.len() % num_heads, 0);
    let mut out = vec![0.0f32; ids.len() * head_dim];
    for (idx, &gid) in ids.iter().enumerate() {
        let shard_idx = (gid as usize) / shard_rows;
        let row_in_shard = (gid as usize) % shard_rows;
        let shard = read_shard(shard_idx);
        let src = &shard[row_in_shard * head_dim..(row_in_shard + 1) * head_dim];
        let dst = &mut out[idx * head_dim..(idx + 1) * head_dim];
        for i in 0..head_dim {
            dst[i] = e4m3_to_f32(src[i]) * weight_scale;
        }
    }
    out
}

/// PLE gate (`common/ops/ple.py::_ple_gate_kernel`).
/// Returns `(gated_output [T, HC*H], conv_input [T, HC*H])`.
#[allow(clippy::too_many_arguments)]
pub fn ple_gate_cpu(
    key: &[f32],
    value: &[f32],
    hidden: &[f32],
    norm_key_w: &[f32],
    norm_query_w: &[f32],
    norm_conv_w: &[f32],
    t: usize,
    hc_count: usize,
    hidden_size: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let hdim = hc_count * hidden_size;
    assert_eq!(key.len(), t * hdim);
    assert_eq!(value.len(), t * hidden_size);
    assert_eq!(hidden.len(), t * hdim);

    let inv_sqrt_h = 1.0 / (hidden_size as f32).sqrt();
    let mut gated = vec![0.0f32; t * hdim];
    let mut conv_in = vec![0.0f32; t * hdim];

    for tok in 0..t {
        let v_tok = &value[tok * hidden_size..(tok + 1) * hidden_size];
        for s in 0..hc_count {
            let offs = s * hidden_size;
            let base = tok * hdim + offs;
            let k_n = gemma_rmsnorm_cpu(
                &key[base..base + hidden_size],
                &norm_key_w[offs..offs + hidden_size],
                1,
                hidden_size,
                eps,
            );
            let q_n = gemma_rmsnorm_cpu(
                &hidden[base..base + hidden_size],
                &norm_query_w[offs..offs + hidden_size],
                1,
                hidden_size,
                eps,
            );

            let mut dot = 0.0f32;
            for i in 0..hidden_size {
                dot += k_n[i] * q_n[i];
            }
            let d = dot * inv_sqrt_h;
            let sign = if d > 0.0 {
                1.0f32
            } else if d < 0.0 {
                -1.0f32
            } else {
                0.0f32
            };
            let g = sigmoid(sign * d.abs().max(1e-6).sqrt());

            let g_slice = &mut gated[base..base + hidden_size];
            for i in 0..hidden_size {
                g_slice[i] = g * v_tok[i];
            }

            let c_n = gemma_rmsnorm_cpu(
                g_slice,
                &norm_conv_w[offs..offs + hidden_size],
                1,
                hidden_size,
                eps,
            );
            conv_in[base..base + hidden_size].copy_from_slice(&c_n);
        }
    }

    (gated, conv_in)
}

/// Run `t` tokens through the PLE dilated causal depthwise conv1d (`kernel = 4`, `dilation = 3`)
/// and return `gated + silu(conv(conv_input)) + outer_residual` (`[T, HC*H]`).
pub fn ple_dilated_conv_seq(
    state: &mut PleState,
    conv_input: &[f32],
    conv_weight: &[f32],
    gated: &[f32],
    outer_residual: &[f32],
    t: usize,
) -> Vec<f32> {
    let ch = state.hc_hidden_size;
    let klen = state.conv_kernel;
    let dil = state.dilation;
    let slen = state.conv_state_len;
    assert_eq!(conv_input.len(), t * ch);
    assert_eq!(conv_weight.len(), ch * klen);
    assert_eq!(gated.len(), t * ch);
    assert_eq!(outer_residual.len(), t * ch);

    let mut out = vec![0.0f32; t * ch];
    for tok in 0..t {
        let base = tok * ch;
        for c in 0..ch {
            let w_row = &conv_weight[c * klen..(c + 1) * klen];
            let s_row = &mut state.conv_state[c * slen..(c + 1) * slen];
            let x_cur = conv_input[base + c];

            // History slots tapped at offsets 0, dil, 2*dil, ..., plus current token for klen-1.
            let mut acc = 0.0f32;
            for k in 0..(klen - 1) {
                acc += s_row[k * dil] * w_row[k];
            }
            acc += x_cur * w_row[klen - 1];

            out[base + c] = outer_residual[base + c] + gated[base + c] + silu(acc);

            // Shift conv_state left by 1 and push x_cur at the newest end.
            if slen > 0 {
                s_row.copy_within(1.., 0);
                s_row[slen - 1] = x_cur;
            }
        }
    }
    out
}
