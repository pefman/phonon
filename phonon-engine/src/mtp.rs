//! Multi-Token Prediction (MTP) speculative decoding head for Qwen4-35B-A3B-NVFP4.
//!
//! Reference semantics (vllm/models/qwen4_exp/cpu/mtp.py):
//! 1. Input: shifted token_ids [T] + target pre-final-mixer 4-stream hidden_states [T, 8192].
//! 2. e = fc_embedding(GemmaRMSNorm_2048(embed(token_ids))) -> [T, 2048].
//! 3. h = fc_hidden(GemmaRMSNorm_8192(hidden_states).view(T*4, 2048)).view(T, 8192).
//! 4. h += broadcast_4(e).
//! 5. One QSA layer (mtp.layers.0.self_attn, its own KvCacheGpu) + attn_hyper_connection.
//! 6. One 256-expert NVFP4 MoE layer + shared expert (mtp.layers.0.mlp) + mlp_hyper_connection.
//! 7. multi_hidden = post-MLP h [T, 8192]; sample_hidden = mtp.hyper_connection_mixer.mix(multi_hidden);
//!    draft_logits = shared main lm_head(sample_hidden) [T, vocab_size].

use phonon_codecs::bf16::bf16_bytes_to_f32;
use phonon_kernels::{DeviceBuf, alloc_bytes, upload_bytes, upload_f32};

use crate::kv::KvCacheGpu;
use crate::loader::{EngineWeights, KvMode};
use crate::moe_gpu::ExpertSlotLayout;
use crate::qsa::{QsaConfig, QsaWeightsGpu};
use crate::{EngineError, EngineResult};

pub const MTP_MAX_DRAFT: usize = 3;

/// Per-generation MTP speculative decoding statistics.
#[derive(Debug, Clone, Default)]
pub struct MtpStats {
    pub verify_steps: u64,
    pub draft_tokens_total: u64,
    pub accepted_tokens_total: u64,
    pub drafted_per_pos: [u64; MTP_MAX_DRAFT],
    pub accepted_per_pos: [u64; MTP_MAX_DRAFT],
    pub draft_ms: f64,
    pub verify_ms: f64,
}

impl MtpStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.draft_tokens_total == 0 {
            0.0
        } else {
            self.accepted_tokens_total as f64 / self.draft_tokens_total as f64
        }
    }
    pub fn mean_tokens_per_step(&self) -> f64 {
        if self.verify_steps == 0 {
            0.0
        } else {
            (self.accepted_tokens_total + self.verify_steps) as f64 / self.verify_steps as f64
        }
    }
    pub fn pos_acceptance_rate(&self, pos: usize) -> f64 {
        if pos >= MTP_MAX_DRAFT || self.drafted_per_pos[pos] == 0 {
            0.0
        } else {
            self.accepted_per_pos[pos] as f64 / self.drafted_per_pos[pos] as f64
        }
    }
}

/// Resident VRAM weights for the single Qwen4 MTP layer (~534 MiB total).
pub struct MtpWeightsGpu {
    pub pre_fc_norm_embedding_w: DeviceBuf,
    pub pre_fc_norm_hidden_w: DeviceBuf,
    pub fc_embedding: DeviceBuf,
    pub fc_hidden: DeviceBuf,
    pub attn_hc_norm: DeviceBuf,
    pub attn_hc_down: DeviceBuf,
    pub attn_hc_up: DeviceBuf,
    pub attn_hc_inject: DeviceBuf,
    pub q_proj: DeviceBuf,
    pub k_proj: DeviceBuf,
    pub v_proj: DeviceBuf,
    pub o_proj: DeviceBuf,
    pub qsa_norms: QsaWeightsGpu,
    pub mlp_hc_norm: DeviceBuf,
    pub mlp_hc_down: DeviceBuf,
    pub mlp_hc_up: DeviceBuf,
    pub mlp_hc_inject: DeviceBuf,
    pub router_gate: DeviceBuf,
    pub shared_gate: DeviceBuf,
    pub shared_up: DeviceBuf,
    pub shared_down: DeviceBuf,
    pub shared_expert_gate: DeviceBuf,
    pub final_hc_norm: DeviceBuf,
    pub final_hc_down: DeviceBuf,
    pub final_hc_up: DeviceBuf,
    pub experts_vram: DeviceBuf,
    pub gate_up_scale2: Vec<f32>,
    pub down_scale2: Vec<f32>,
    pub gate_up_in_scale: Vec<f32>,
    pub down_in_scale: Vec<f32>,
    pub total_vram_bytes: usize,
}

fn load_bf16_vram(
    weights: &EngineWeights,
    name: &str,
    total: &mut usize,
) -> EngineResult<DeviceBuf> {
    let (_rec, bytes) = weights.mtp_tensor_bytes(name)?;
    let buf = upload_bytes(bytes).map_err(|e| EngineError::Cuda(format!("upload {name}: {e}")))?;
    *total += bytes.len();
    Ok(buf)
}

fn load_f32_norm_vram(
    weights: &EngineWeights,
    name: &str,
    total: &mut usize,
) -> EngineResult<DeviceBuf> {
    let (_rec, bytes) = weights.mtp_tensor_bytes(name)?;
    let f32v = bf16_bytes_to_f32(bytes);
    let buf =
        upload_f32(&f32v).map_err(|e| EngineError::Cuda(format!("upload f32 {name}: {e}")))?;
    *total += f32v.len() * 4;
    Ok(buf)
}

fn load_f32_vec(weights: &EngineWeights, name: &str) -> EngineResult<Vec<f32>> {
    let (_rec, bytes) = weights.mtp_tensor_bytes(name)?;
    if bytes.len() % 4 != 0 {
        return Err(EngineError::Invalid(format!(
            "{name}: byte len {} not multiple of 4",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

impl MtpWeightsGpu {
    pub fn load(
        weights: &EngineWeights,
        hidden: usize,
        inter: usize,
        num_experts: usize,
    ) -> EngineResult<Self> {
        let mut total = 0usize;
        let pre_fc_norm_embedding_w =
            load_f32_norm_vram(weights, "mtp.pre_fc_norm_embedding.weight", &mut total)?;
        let pre_fc_norm_hidden_w =
            load_f32_norm_vram(weights, "mtp.pre_fc_norm_hidden.weight", &mut total)?;
        let fc_embedding = load_bf16_vram(weights, "mtp.fc_embedding.weight", &mut total)?;
        let fc_hidden = load_bf16_vram(weights, "mtp.fc_hidden.weight", &mut total)?;
        let attn_hc_norm = load_bf16_vram(
            weights,
            "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
            &mut total,
        )?;
        let attn_hc_down = load_bf16_vram(
            weights,
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            &mut total,
        )?;
        let attn_hc_up = load_bf16_vram(
            weights,
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
            &mut total,
        )?;
        let attn_hc_inject = load_bf16_vram(
            weights,
            "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
            &mut total,
        )?;
        let q_proj = load_bf16_vram(weights, "mtp.layers.0.self_attn.q_proj.weight", &mut total)?;
        let k_proj = load_bf16_vram(weights, "mtp.layers.0.self_attn.k_proj.weight", &mut total)?;
        let v_proj = load_bf16_vram(weights, "mtp.layers.0.self_attn.v_proj.weight", &mut total)?;
        let o_proj = load_bf16_vram(weights, "mtp.layers.0.self_attn.o_proj.weight", &mut total)?;
        let (_qr, q_bytes) = weights.mtp_tensor_bytes("mtp.layers.0.self_attn.q_norm.weight")?;
        let qn = bf16_bytes_to_f32(q_bytes);
        let (_kr, k_bytes) = weights.mtp_tensor_bytes("mtp.layers.0.self_attn.k_norm.weight")?;
        let kn = bf16_bytes_to_f32(k_bytes);
        let qsa_norms = QsaWeightsGpu::upload(&qn, &kn)?;
        total += (qn.len() + kn.len()) * 4;
        let mlp_hc_norm = load_bf16_vram(
            weights,
            "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
            &mut total,
        )?;
        let mlp_hc_down = load_bf16_vram(
            weights,
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
            &mut total,
        )?;
        let mlp_hc_up = load_bf16_vram(
            weights,
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
            &mut total,
        )?;
        let mlp_hc_inject = load_bf16_vram(
            weights,
            "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
            &mut total,
        )?;
        let router_gate = load_bf16_vram(weights, "mtp.layers.0.mlp.gate.weight", &mut total)?;
        let shared_gate = load_bf16_vram(
            weights,
            "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
            &mut total,
        )?;
        let shared_up = load_bf16_vram(
            weights,
            "mtp.layers.0.mlp.shared_expert.up_proj.weight",
            &mut total,
        )?;
        let shared_down = load_bf16_vram(
            weights,
            "mtp.layers.0.mlp.shared_expert.down_proj.weight",
            &mut total,
        )?;
        let shared_expert_gate = load_bf16_vram(
            weights,
            "mtp.layers.0.mlp.shared_expert_gate.weight",
            &mut total,
        )?;
        let final_hc_norm = load_bf16_vram(
            weights,
            "mtp.hyper_connection_mixer.hc_norm.weight",
            &mut total,
        )?;
        let final_hc_down = load_bf16_vram(
            weights,
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            &mut total,
        )?;
        let final_hc_up = load_bf16_vram(
            weights,
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
            &mut total,
        )?;
        let layout = ExpertSlotLayout::for_dims(hidden, inter);
        let (_, gu_w_all) =
            weights.mtp_tensor_bytes("mtp.layers.0.mlp.experts.gate_up_proj.weight")?;
        let (_, gu_s_all) =
            weights.mtp_tensor_bytes("mtp.layers.0.mlp.experts.gate_up_proj.weight_scale")?;
        let (_, dn_w_all) =
            weights.mtp_tensor_bytes("mtp.layers.0.mlp.experts.down_proj.weight")?;
        let (_, dn_s_all) =
            weights.mtp_tensor_bytes("mtp.layers.0.mlp.experts.down_proj.weight_scale")?;
        let gate_up_scale2 = load_f32_vec(
            weights,
            "mtp.layers.0.mlp.experts.gate_up_proj.weight_scale_2",
        )?;
        let down_scale2 =
            load_f32_vec(weights, "mtp.layers.0.mlp.experts.down_proj.weight_scale_2")?;
        let gate_up_in_scale =
            load_f32_vec(weights, "mtp.layers.0.mlp.experts.gate_up_proj.input_scale")?;
        let down_in_scale =
            load_f32_vec(weights, "mtp.layers.0.mlp.experts.down_proj.input_scale")?;
        let gc_len = layout.up_codes_off - layout.gate_codes_off;
        let gs_len = layout.up_scales_off - layout.gate_scales_off;
        let dc_len = layout.down_scales_off - layout.down_codes_off;
        let ds_len = layout.stride_bytes - layout.down_scales_off;
        let gu_w_per_exp = gu_w_all.len() / num_experts;
        let gu_s_per_exp = gu_s_all.len() / num_experts;
        let dn_w_per_exp = dn_w_all.len() / num_experts;
        let dn_s_per_exp = dn_s_all.len() / num_experts;
        let mut packed = vec![0u8; num_experts * layout.stride_bytes];
        for e in 0..num_experts {
            let dst = &mut packed[e * layout.stride_bytes..(e + 1) * layout.stride_bytes];
            let gu_w = &gu_w_all[e * gu_w_per_exp..(e + 1) * gu_w_per_exp];
            let gu_s = &gu_s_all[e * gu_s_per_exp..(e + 1) * gu_s_per_exp];
            let dn_w = &dn_w_all[e * dn_w_per_exp..(e + 1) * dn_w_per_exp];
            let dn_s = &dn_s_all[e * dn_s_per_exp..(e + 1) * dn_s_per_exp];
            let half_gu_w = gu_w.len() / 2;
            let half_gu_s = gu_s.len() / 2;
            dst[layout.gate_codes_off..layout.gate_codes_off + half_gu_w.min(gc_len)]
                .copy_from_slice(&gu_w[..half_gu_w.min(gc_len)]);
            dst[layout.up_codes_off..layout.up_codes_off + half_gu_w.min(gc_len)]
                .copy_from_slice(&gu_w[half_gu_w..half_gu_w + half_gu_w.min(gc_len)]);
            dst[layout.gate_scales_off..layout.gate_scales_off + half_gu_s.min(gs_len)]
                .copy_from_slice(&gu_s[..half_gu_s.min(gs_len)]);
            dst[layout.up_scales_off..layout.up_scales_off + half_gu_s.min(gs_len)]
                .copy_from_slice(&gu_s[half_gu_s..half_gu_s + half_gu_s.min(gs_len)]);
            dst[layout.down_codes_off..layout.down_codes_off + dn_w.len().min(dc_len)]
                .copy_from_slice(&dn_w[..dn_w.len().min(dc_len)]);
            dst[layout.down_scales_off..layout.down_scales_off + dn_s.len().min(ds_len)]
                .copy_from_slice(&dn_s[..dn_s.len().min(ds_len)]);
        }
        let experts_vram = upload_bytes(&packed)
            .map_err(|e| EngineError::Cuda(format!("upload mtp experts: {e}")))?;
        total += packed.len();
        Ok(Self {
            pre_fc_norm_embedding_w,
            pre_fc_norm_hidden_w,
            fc_embedding,
            fc_hidden,
            attn_hc_norm,
            attn_hc_down,
            attn_hc_up,
            attn_hc_inject,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            qsa_norms,
            mlp_hc_norm,
            mlp_hc_down,
            mlp_hc_up,
            mlp_hc_inject,
            router_gate,
            shared_gate,
            shared_up,
            shared_down,
            shared_expert_gate,
            final_hc_norm,
            final_hc_down,
            final_hc_up,
            experts_vram,
            gate_up_scale2,
            down_scale2,
            gate_up_in_scale,
            down_in_scale,
            total_vram_bytes: total,
        })
    }
}

pub struct MtpRuntime {
    pub weights: MtpWeightsGpu,
    pub kv: KvCacheGpu,
    pub draft_len: usize,
    pub verify_h_dev: DeviceBuf,
    pub chain_h_dev: DeviceBuf,
    pub emb_norm_dev: DeviceBuf,
    pub emb_proj_dev: DeviceBuf,
    pub verify_logits_dev: DeviceBuf,
    pub verify_ids_dev: DeviceBuf,
    pub verify_lps_dev: DeviceBuf,
    pub total_vram_bytes: usize,
}

impl MtpRuntime {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        weights: MtpWeightsGpu,
        kv_mode: KvMode,
        qsa_cfg: QsaConfig,
        max_seq_len: usize,
        prefill_chunk: usize,
        hidden: usize,
        hc_count: usize,
        vocab_size: usize,
        draft_len: usize,
    ) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let hdim = hc_count * hidden;
        let max_t = MTP_MAX_DRAFT + 1;
        let kv = KvCacheGpu::new(kv_mode, qsa_cfg.num_kv_heads, qsa_cfg.head_dim, max_seq_len)?;
        let verify_h_dev = alloc_bytes(max_t * hdim * 4).map_err(map_err)?;
        let chain_h_dev = alloc_bytes(hdim * 4).map_err(map_err)?;
        let emb_norm_dev = alloc_bytes(prefill_chunk * hidden * 4).map_err(map_err)?;
        let emb_proj_dev = alloc_bytes(prefill_chunk * hidden * 4).map_err(map_err)?;
        let verify_logits_dev = alloc_bytes(max_t * vocab_size * 4).map_err(map_err)?;
        let verify_ids_dev = alloc_bytes(max_t * 5 * 4).map_err(map_err)?;
        let verify_lps_dev = alloc_bytes(max_t * 5 * 4).map_err(map_err)?;
        let scratch_bytes = verify_h_dev.len_bytes()
            + chain_h_dev.len_bytes()
            + emb_norm_dev.len_bytes()
            + emb_proj_dev.len_bytes()
            + verify_logits_dev.len_bytes()
            + verify_ids_dev.len_bytes()
            + verify_lps_dev.len_bytes();
        let total_vram_bytes = weights.total_vram_bytes + kv.total_vram_bytes + scratch_bytes;
        Ok(Self {
            weights,
            kv,
            draft_len: draft_len.clamp(1, MTP_MAX_DRAFT),
            verify_h_dev,
            chain_h_dev,
            emb_norm_dev,
            emb_proj_dev,
            verify_logits_dev,
            verify_ids_dev,
            verify_lps_dev,
            total_vram_bytes,
        })
    }
    pub fn reset(&mut self) {
        self.kv.reset();
    }
}

pub fn logits_to_top_p_probs(logits: &[f32], temperature: f32, top_p: f32) -> Vec<f32> {
    let temp = temperature.max(1e-5);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&l| ((l - max_l) / temp).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
    }
    if top_p < 1.0 {
        let mut idx: Vec<usize> = (0..probs.len()).collect();
        idx.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        let mut cum = 0.0f32;
        let mut keep_n = 0usize;
        for &i in &idx {
            cum += probs[i];
            keep_n += 1;
            if cum >= top_p {
                break;
            }
        }
        for &i in &idx[keep_n..] {
            probs[i] = 0.0;
        }
        let renorm: f32 = probs.iter().sum();
        if renorm > 0.0 {
            let inv = 1.0 / renorm;
            for p in &mut probs {
                *p *= inv;
            }
        }
    }
    probs
}

pub fn next_uniform_f32(rng_state: &mut u64) -> f32 {
    let mut x = *rng_state;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *rng_state = x;
    ((x >> 40) as f32) / ((1u32 << 24) as f32)
}

pub fn sample_from_probs(probs: &[f32], rng_state: &mut u64) -> (u32, f32) {
    let u = next_uniform_f32(rng_state);
    let mut acc = 0.0f32;
    let mut chosen = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            acc += p;
            chosen = i;
            if acc >= u {
                break;
            }
        }
    }
    (chosen as u32, probs[chosen].max(1e-30).ln())
}

pub fn speculative_reject_step(
    p: &[f32],
    q: &[f32],
    draft_tok: u32,
    rng_state: &mut u64,
) -> (bool, u32, f32) {
    let d = draft_tok as usize;
    let pd = p[d];
    let qd = q[d];
    let accept_prob = if qd <= 0.0 {
        if pd > 0.0 { 1.0 } else { 0.0 }
    } else {
        (pd / qd).min(1.0)
    };
    if next_uniform_f32(rng_state) < accept_prob {
        return (true, draft_tok, pd.max(1e-30).ln());
    }
    let mut diff = vec![0.0f32; p.len()];
    let mut sum = 0.0f32;
    for i in 0..p.len() {
        let v = (p[i] - q[i]).max(0.0);
        diff[i] = v;
        sum += v;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in &mut diff {
            *v *= inv;
        }
        let (tok, _) = sample_from_probs(&diff, rng_state);
        (false, tok, p[tok as usize].max(1e-30).ln())
    } else {
        let (tok, lp) = sample_from_probs(p, rng_state);
        (false, tok, lp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejection_sampling_matches_target_distribution() {
        let p = [0.40f32, 0.30, 0.20, 0.10];
        let q = [0.15f32, 0.45, 0.30, 0.10];
        let mut counts = [0u64; 4];
        let n = 400_000u64;
        let mut rng = 0x1234_5678_9abc_def0u64;
        for _ in 0..n {
            let (d, _) = sample_from_probs(&q, &mut rng);
            let (_, emitted, _) = speculative_reject_step(&p, &q, d, &mut rng);
            counts[emitted as usize] += 1;
        }
        let mut chi2 = 0.0f64;
        for i in 0..4 {
            let expected = n as f64 * p[i] as f64;
            let diff = counts[i] as f64 - expected;
            chi2 += diff * diff / expected;
        }
        assert!(chi2 < 16.0, "chi2={chi2:.2} counts={counts:?}");
    }
}
