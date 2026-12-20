//! Gated DeltaNet (GDN) linear-attention layer (30 of 40 layers in Qwen4-35B-A3B).
//!
//! # Pinned Semantics (`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`,
//! `vllm/third_party/flash_linear_attention/ops/fused_recurrent.py`)
//! - Inputs per token (after dense projections):
//!   - `qkv` `[2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim]` (= 8192)
//!   - `a` `[num_v_heads]` (= 32), `b` `[num_v_heads]` (= 32), `z` `[num_v_heads * head_v_dim]` (= 4096)
//! - Causal depthwise `conv1d` (kernel 4, zero-padded history of length `kernel - 1 = 3`) + `SiLU`.
//! - Split `qkv_conv` -> `Q [num_k_heads, head_k_dim]`, `K [num_k_heads, head_k_dim]`, `V [num_v_heads, head_v_dim]`.
//! - L2-normalize Q and K per head: `u / sqrt(sum(u^2) + 1e-6)`; scale Q by `1 / sqrt(head_k_dim)`.
//! - GQA repeat: value head `hv` uses key/query head `hk = hv / (num_v_heads / num_k_heads)` (2:1 in Qwen4).
//! - Gating per value head `hv`:
//!   - `g = -exp(A_log[hv]) * softplus(a[hv] + dt_bias[hv])`
//!   - `beta = sigmoid(b[hv])`
//! - Delta-rule recurrence on persistent f32 state `S[hv, head_k_dim, head_v_dim]`:
//!   1. `S *= exp(g)`
//!   2. `v_pred[j] = sum_i S[i, j] * k[i]`
//!   3. `delta[j] = beta * (v[j] - v_pred[j])`
//!   4. `S[i, j] += k[i] * delta[j]`
//!   5. `o[j] = sum_i S[i, j] * q_scaled[i]`
//! - Output gate (`RMSNormGated`, `norm_before_gate = true`, `output_gate_type = "sigmoid"`):
//!   `o_gated[hv, j] = RMSNorm(o[hv], norm.weight, eps)[j] * sigmoid(z[hv, j])`.

use crate::dense::{rmsnorm_cpu, sigmoid, silu};

#[derive(Debug, Clone, Copy)]
pub struct GdnConfig {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel: usize,
    pub rms_norm_eps: f32,
}

impl GdnConfig {
    pub const fn qwen4_default() -> Self {
        Self {
            num_k_heads: 16,
            num_v_heads: 32,
            head_k_dim: 128,
            head_v_dim: 128,
            conv_kernel: 4,
            rms_norm_eps: 1e-6,
        }
    }

    pub const fn qkv_dim(&self) -> usize {
        2 * self.num_k_heads * self.head_k_dim + self.num_v_heads * self.head_v_dim
    }

    pub const fn value_dim(&self) -> usize {
        self.num_v_heads * self.head_v_dim
    }
}

/// Persistent per-layer recurrent state for one sequence.
#[derive(Debug, Clone)]
pub struct GdnState {
    pub cfg: GdnConfig,
    /// Circular/shift causal conv history: `[qkv_dim, conv_kernel - 1]` (oldest..newest).
    pub conv_state: Vec<f32>,
    /// Delta-rule state: `[num_v_heads, head_k_dim, head_v_dim]` in f32.
    pub ssm_state: Vec<f32>,
}

impl GdnState {
    pub fn new(cfg: GdnConfig) -> Self {
        let hist = cfg.conv_kernel.saturating_sub(1);
        Self {
            cfg,
            conv_state: vec![0.0f32; cfg.qkv_dim() * hist],
            ssm_state: vec![0.0f32; cfg.num_v_heads * cfg.head_k_dim * cfg.head_v_dim],
        }
    }

    pub fn reset(&mut self) {
        self.conv_state.fill(0.0);
        self.ssm_state.fill(0.0);
    }
}

/// Non-projection GDN layer weights (already decoded to f32).
pub struct GdnWeights<'a> {
    /// `[qkv_dim, conv_kernel]` row-major (weight[c, 0..kernel], oldest..newest).
    pub conv1d_weight: &'a [f32],
    /// `[num_v_heads]`
    pub a_log: &'a [f32],
    /// `[num_v_heads]`
    pub dt_bias: &'a [f32],
    /// `[head_v_dim]`
    pub norm_weight: &'a [f32],
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Run one token through the GDN core (causal conv1d + delta rule + sigmoid gated RMSNorm).
/// Returns `[value_dim]` ready for `out_proj`.
pub fn gdn_core_step(
    state: &mut GdnState,
    qkv: &[f32],
    a: &[f32],
    b: &[f32],
    z: &[f32],
    w: &GdnWeights<'_>,
) -> Vec<f32> {
    let cfg = state.cfg;
    let qkv_dim = cfg.qkv_dim();
    let klen = cfg.conv_kernel;
    let hist = klen - 1;
    assert_eq!(qkv.len(), qkv_dim);
    assert_eq!(a.len(), cfg.num_v_heads);
    assert_eq!(b.len(), cfg.num_v_heads);
    assert_eq!(z.len(), cfg.value_dim());

    // 1. Causal depthwise conv1d + SiLU + state shift.
    let mut qkv_act = vec![0.0f32; qkv_dim];
    for c in 0..qkv_dim {
        let w_row = &w.conv1d_weight[c * klen..(c + 1) * klen];
        let s_row = &mut state.conv_state[c * hist..(c + 1) * hist];
        let mut acc = 0.0f32;
        for t in 0..hist {
            acc += s_row[t] * w_row[t];
        }
        acc += qkv[c] * w_row[hist];
        qkv_act[c] = silu(acc);

        // Shift history left by 1 and push current qkv[c].
        for t in 0..hist.saturating_sub(1) {
            s_row[t] = s_row[t + 1];
        }
        if hist > 0 {
            s_row[hist - 1] = qkv[c];
        }
    }

    // 2. Split Q, K, V and L2-normalize Q and K per head.
    let q_size = cfg.num_k_heads * cfg.head_k_dim;
    let k_size = q_size;
    let q_raw = &qkv_act[0..q_size];
    let k_raw = &qkv_act[q_size..q_size + k_size];
    let v_raw = &qkv_act[q_size + k_size..];

    let mut q_norm = vec![0.0f32; q_size];
    let mut k_norm = vec![0.0f32; k_size];
    let q_scale = (cfg.head_k_dim as f32).powf(-0.5);
    for h in 0..cfg.num_k_heads {
        let base = h * cfg.head_k_dim;
        let qh = &q_raw[base..base + cfg.head_k_dim];
        let kh = &k_raw[base..base + cfg.head_k_dim];
        let q_inv = 1.0 / (qh.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
        let k_inv = 1.0 / (kh.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
        for i in 0..cfg.head_k_dim {
            q_norm[base + i] = qh[i] * q_inv * q_scale;
            k_norm[base + i] = kh[i] * k_inv;
        }
    }

    // 3. Delta-rule recurrence per value head.
    let dk = cfg.head_k_dim;
    let dv = cfg.head_v_dim;
    let heads_per_k = cfg.num_v_heads / cfg.num_k_heads;
    let mut out_raw = vec![0.0f32; cfg.value_dim()];

    for hv in 0..cfg.num_v_heads {
        let hk = hv / heads_per_k;
        let qh = &q_norm[hk * dk..(hk + 1) * dk];
        let kh = &k_norm[hk * dk..(hk + 1) * dk];
        let vh = &v_raw[hv * dv..(hv + 1) * dv];

        let g = -w.a_log[hv].exp() * softplus(a[hv] + w.dt_bias[hv]);
        let decay = g.exp();
        let beta = sigmoid(b[hv]);

        let s_base = hv * dk * dv;
        let s = &mut state.ssm_state[s_base..s_base + dk * dv];

        // S *= decay
        for val in s.iter_mut() {
            *val *= decay;
        }

        // v_pred[j] = sum_i S[i, j] * k[i]
        let mut v_pred = vec![0.0f32; dv];
        for i in 0..dk {
            let ki = kh[i];
            let s_row = &s[i * dv..(i + 1) * dv];
            for j in 0..dv {
                v_pred[j] += s_row[j] * ki;
            }
        }

        // delta[j] = beta * (v[j] - v_pred[j]); S[i, j] += k[i] * delta[j]
        let mut delta = vec![0.0f32; dv];
        for j in 0..dv {
            delta[j] = beta * (vh[j] - v_pred[j]);
        }
        for i in 0..dk {
            let ki = kh[i];
            let s_row = &mut s[i * dv..(i + 1) * dv];
            for j in 0..dv {
                s_row[j] += ki * delta[j];
            }
        }

        // o[j] = sum_i S[i, j] * q_scaled[i]
        let o_slice = &mut out_raw[hv * dv..(hv + 1) * dv];
        for i in 0..dk {
            let qi = qh[i];
            let s_row = &s[i * dv..(i + 1) * dv];
            for j in 0..dv {
                o_slice[j] += s_row[j] * qi;
            }
        }
    }

    // 4. Gated RMSNorm: RMSNorm(o_raw, norm_weight, eps) * sigmoid(z) per value head.
    let mut normed = rmsnorm_cpu(&out_raw, w.norm_weight, cfg.num_v_heads, dv, cfg.rms_norm_eps);
    for i in 0..normed.len() {
        normed[i] *= sigmoid(z[i]);
    }
    normed
}

/// Run a sequence of `t` tokens through GDN core (prefill = T-step recurrence).
pub fn gdn_core_seq(
    state: &mut GdnState,
    qkv: &[f32],
    a: &[f32],
    b: &[f32],
    z: &[f32],
    t: usize,
    w: &GdnWeights<'_>,
) -> Vec<f32> {
    let cfg = state.cfg;
    let qd = cfg.qkv_dim();
    let vd = cfg.value_dim();
    let nh = cfg.num_v_heads;
    let mut out = Vec::with_capacity(t * vd);
    for tok in 0..t {
        let step_out = gdn_core_step(
            state,
            &qkv[tok * qd..(tok + 1) * qd],
            &a[tok * nh..(tok + 1) * nh],
            &b[tok * nh..(tok + 1) * nh],
            &z[tok * vd..(tok + 1) * vd],
            w,
        );
        out.extend_from_slice(&step_out);
    }
    out
}
