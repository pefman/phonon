//! MoE router (softmax top-8 renormalized) + W4A4 routed experts + gated shared expert.
//!
//! # Pinned Semantics (`vllm/model_executor/models/qwen3_next.py:137-255`, `nvidia/model.py`)
//! - `mlp.gate.weight [256, 2048]` -> raw router logits `[T, 256]` (T3b hook `router_l{NNN}`).
//! - `FusedMoEFactory` uses `scoring_func = "softmax"` and `renormalize = norm_topk_prob = True`
//!   (note: `config.json`'s `output_gate_type = "sigmoid"` applies to attention/GDN output gates,
//!   not the MoE router).
//! - Routed experts execute through W4A4 NVFP4 (`experts::quantize_activation` + `w4a4_expert_gpu`).
//! - Shared expert (`gate/up [512, 2048]`, `down [2048, 512]`) is scaled by
//!   `sigmoid(x @ shared_expert_gate.weight^T)` and added to the routed expert sum.

use crate::EngineResult;
use crate::dense::{gemm_f32_cpu, sigmoid, silu_and_mul_cpu};
use crate::experts::{quantize_activation, w4a4_expert_gpu};

/// Compute raw router gate logits `[T, num_experts]` from `x [T, hidden]` and `gate_w [num_experts, hidden]`.
pub fn router_logits_cpu(
    x: &[f32],
    gate_w: &[f32],
    t: usize,
    num_experts: usize,
    hidden: usize,
) -> Vec<f32> {
    gemm_f32_cpu(x, gate_w, t, num_experts, hidden)
}

/// Softmax over `logits` -> select top-`k` experts (ties broken by ascending expert ID)
/// -> optionally renormalize top-`k` weights to sum to 1.0.
pub fn topk_softmax(logits: &[f32], k: usize, renormalize: bool) -> (Vec<u32>, Vec<f32>) {
    assert!(k <= logits.len());
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, (l - max_l).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for (_, p) in &mut probs {
        *p *= inv;
    }

    // Sort descending by probability, tie-break ascending by expert index.
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut ids = Vec::with_capacity(k);
    let mut weights = Vec::with_capacity(k);
    let mut top_sum = 0.0f32;
    for &(id, p) in probs.iter().take(k) {
        ids.push(id as u32);
        weights.push(p);
        top_sum += p;
    }
    if renormalize && top_sum > 0.0 {
        for w in &mut weights {
            *w /= top_sum;
        }
    }
    (ids, weights)
}

/// One expert's NVFP4 projection slices + scales.
pub struct ExpertProjView<'a> {
    pub codes: &'a [u8],
    pub scales_tiled: &'a [u8],
    pub scale2: f32,
    pub input_scale: f32,
}

/// Output of an MoE forward pass for one or more tokens.
#[derive(Debug, Clone)]
pub struct MoeOut {
    pub out: Vec<f32>,
    pub router_logits: Vec<f32>,
    pub selected: Vec<Vec<u32>>,
}

/// Evaluate one routed W4A4 expert on a single token vector `x [hidden]`.
pub fn eval_w4a4_expert(
    x: &[f32],
    gate: &ExpertProjView<'_>,
    up: &ExpertProjView<'_>,
    down: &ExpertProjView<'_>,
    hidden: usize,
    inter: usize,
) -> EngineResult<Vec<f32>> {
    let k16_in = hidden / 16;
    let k16_mid = inter / 16;
    let q_gate = quantize_activation(x, gate.input_scale);
    let g = w4a4_expert_gpu(
        &q_gate,
        gate.codes,
        gate.scales_tiled,
        inter,
        k16_in,
        gate.scale2,
    )?;
    let q_up = if (up.input_scale - gate.input_scale).abs() == 0.0 {
        q_gate
    } else {
        quantize_activation(x, up.input_scale)
    };
    let u = w4a4_expert_gpu(&q_up, up.codes, up.scales_tiled, inter, k16_in, up.scale2)?;
    let mid = silu_and_mul_cpu(&g, &u);
    let q_down = quantize_activation(&mid, down.input_scale);
    w4a4_expert_gpu(
        &q_down,
        down.codes,
        down.scales_tiled,
        hidden,
        k16_mid,
        down.scale2,
    )
}

/// Evaluate the dense shared expert on `x [t, hidden]` using f32 weights (oracle/small path)
/// and add its `sigmoid(x @ shared_gate^T)`-gated output into `out [t, hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn add_shared_expert_f32(
    x: &[f32],
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
    shared_gate_w: &[f32],
    t: usize,
    hidden: usize,
    inter: usize,
    out: &mut [f32],
) {
    let g = gemm_f32_cpu(x, gate_w, t, inter, hidden);
    let u = gemm_f32_cpu(x, up_w, t, inter, hidden);
    let mid = silu_and_mul_cpu(&g, &u);
    let d = gemm_f32_cpu(&mid, down_w, t, hidden, inter);
    let sg = gemm_f32_cpu(x, shared_gate_w, t, 1, hidden);
    for tok in 0..t {
        let s = sigmoid(sg[tok]);
        for h in 0..hidden {
            out[tok * hidden + h] += s * d[tok * hidden + h];
        }
    }
}
