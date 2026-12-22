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
    let mut normed = rmsnorm_cpu(
        &out_raw,
        w.norm_weight,
        cfg.num_v_heads,
        dv,
        cfg.rms_norm_eps,
    );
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

// ---------------------------------------------------------------------------
// GPU GDN state & workspace (v0.5.0)
// ---------------------------------------------------------------------------

use phonon_kernels::{
    CudaStream, DeviceBuf, PinnedBuf, alloc_bytes, alloc_pinned_bytes, copy_d2h_async,
    copy_h2d_async, create_stream, gdn_conv1d_silu_dev, gdn_recurrence_gated_norm_dev, gdn_recurrence_gated_norm_exact_dev,
    memset_zero_async, stream_sync, upload_f32,
};

use crate::{EngineError, EngineResult};

/// Resident GPU recurrent state for one GDN layer (~2.09 MiB VRAM; 30 layers = 62.8 MiB).
pub struct GdnStateGpu {
    pub cfg: GdnConfig,
    pub conv_state: DeviceBuf,
    pub ssm_state: DeviceBuf,
    pub conv_snaps: Vec<DeviceBuf>,
    pub ssm_snaps: Vec<DeviceBuf>,
}

impl GdnStateGpu {
    pub fn new(cfg: GdnConfig, stream: &CudaStream) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let hist = cfg.conv_kernel.saturating_sub(1);
        let mut conv_state = alloc_bytes(cfg.qkv_dim() * hist * 4).map_err(map_err)?;
        let mut ssm_state =
            alloc_bytes(cfg.num_v_heads * cfg.head_k_dim * cfg.head_v_dim * 4).map_err(map_err)?;
        let c_len = conv_state.len_bytes();
        let s_len = ssm_state.len_bytes();
        memset_zero_async(&mut conv_state, 0, c_len, stream).map_err(map_err)?;
        memset_zero_async(&mut ssm_state, 0, s_len, stream).map_err(map_err)?;
        Ok(Self {
            cfg,
            conv_state,
            ssm_state,
            conv_snaps: Vec::new(),
            ssm_snaps: Vec::new(),
        })
    }

    pub fn reset(&mut self, stream: &CudaStream) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let c_len = self.conv_state.len_bytes();
        let s_len = self.ssm_state.len_bytes();
        memset_zero_async(&mut self.conv_state, 0, c_len, stream).map_err(map_err)?;
        memset_zero_async(&mut self.ssm_state, 0, s_len, stream).map_err(map_err)?;
        Ok(())
    }

    pub fn alloc_mtp_snaps(&mut self, slots: usize, stream: &CudaStream) -> EngineResult<usize> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let c_len = self.conv_state.len_bytes();
        let s_len = self.ssm_state.len_bytes();
        self.conv_snaps.clear();
        self.ssm_snaps.clear();
        let mut total = 0usize;
        for _ in 0..slots {
            let mut cs = alloc_bytes(c_len).map_err(map_err)?;
            let mut ss = alloc_bytes(s_len).map_err(map_err)?;
            memset_zero_async(&mut cs, 0, c_len, stream).map_err(map_err)?;
            memset_zero_async(&mut ss, 0, s_len, stream).map_err(map_err)?;
            total += c_len + s_len;
            self.conv_snaps.push(cs);
            self.ssm_snaps.push(ss);
        }
        Ok(total)
    }

    pub fn commit_mtp_snap(&mut self, accepted_idx: usize) {
        std::mem::swap(&mut self.conv_state, &mut self.conv_snaps[accepted_idx]);
        std::mem::swap(&mut self.ssm_state, &mut self.ssm_snaps[accepted_idx]);
    }

    pub fn alloc_shared_mtp_snaps(
        cfg: GdnConfig,
        slots: usize,
        stream: &CudaStream,
    ) -> EngineResult<(Vec<DeviceBuf>, Vec<DeviceBuf>, usize)> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let hist = cfg.conv_kernel.saturating_sub(1);
        let c_len = cfg.qkv_dim() * hist * 4;
        let s_len = cfg.num_v_heads * cfg.head_k_dim * cfg.head_v_dim * 4;
        let mut conv_snaps = Vec::with_capacity(slots);
        let mut ssm_snaps = Vec::with_capacity(slots);
        let mut total = 0usize;
        for _ in 0..slots {
            let mut cs = alloc_bytes(c_len).map_err(map_err)?;
            let mut ss = alloc_bytes(s_len).map_err(map_err)?;
            memset_zero_async(&mut cs, 0, c_len, stream).map_err(map_err)?;
            memset_zero_async(&mut ss, 0, s_len, stream).map_err(map_err)?;
            total += c_len + s_len;
            conv_snaps.push(cs);
            ssm_snaps.push(ss);
        }
        Ok((conv_snaps, ssm_snaps, total))
    }
}

/// Resident GPU non-projection weights for one GDN layer (~128 KiB VRAM).
pub struct GdnWeightsGpu {
    pub conv1d_weight: DeviceBuf,
    pub a_log: DeviceBuf,
    pub dt_bias: DeviceBuf,
    pub norm_weight: DeviceBuf,
}

impl GdnWeightsGpu {
    pub fn upload(w: &GdnWeights<'_>) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        Ok(Self {
            conv1d_weight: upload_f32(w.conv1d_weight).map_err(map_err)?,
            a_log: upload_f32(w.a_log).map_err(map_err)?,
            dt_bias: upload_f32(w.dt_bias).map_err(map_err)?,
            norm_weight: upload_f32(w.norm_weight).map_err(map_err)?,
        })
    }
}

/// Persistent GPU scratch workspace shared across all 30 GDN layers.
pub struct GdnGpuWorkspace {
    pub max_chunk_tokens: usize,
    pub stream: CudaStream,
    qkv_in_dev: DeviceBuf,
    qkv_act_dev: DeviceBuf,
    a_dev: DeviceBuf,
    b_dev: DeviceBuf,
    z_dev: DeviceBuf,
    out_dev: DeviceBuf,
    pinned_out: PinnedBuf,
}

impl GdnGpuWorkspace {
    pub fn new(cfg: GdnConfig, max_chunk_tokens: usize) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let stream = create_stream().map_err(map_err)?;
        let qkv_bytes = max_chunk_tokens * cfg.qkv_dim() * 4;
        let v_bytes = max_chunk_tokens * cfg.value_dim() * 4;
        let ab_bytes = max_chunk_tokens * cfg.num_v_heads * 4;
        Ok(Self {
            max_chunk_tokens,
            stream,
            qkv_in_dev: alloc_bytes(qkv_bytes).map_err(map_err)?,
            qkv_act_dev: alloc_bytes(qkv_bytes).map_err(map_err)?,
            a_dev: alloc_bytes(ab_bytes).map_err(map_err)?,
            b_dev: alloc_bytes(ab_bytes).map_err(map_err)?,
            z_dev: alloc_bytes(v_bytes).map_err(map_err)?,
            out_dev: alloc_bytes(v_bytes).map_err(map_err)?,
            pinned_out: alloc_pinned_bytes(v_bytes).map_err(map_err)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_seq(
        &mut self,
        state: &mut GdnStateGpu,
        w: &GdnWeightsGpu,
        qkv: &[f32],
        a: &[f32],
        b: &[f32],
        z: &[f32],
        t: usize,
    ) -> EngineResult<Vec<f32>> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let cfg = state.cfg;
        assert!(
            t <= self.max_chunk_tokens,
            "GDN chunk {t} > max {}",
            self.max_chunk_tokens
        );
        let as_bytes = |s: &[f32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
        };

        copy_h2d_async(&mut self.qkv_in_dev, 0, as_bytes(qkv), &self.stream).map_err(map_err)?;
        copy_h2d_async(&mut self.a_dev, 0, as_bytes(a), &self.stream).map_err(map_err)?;
        copy_h2d_async(&mut self.b_dev, 0, as_bytes(b), &self.stream).map_err(map_err)?;
        copy_h2d_async(&mut self.z_dev, 0, as_bytes(z), &self.stream).map_err(map_err)?;

        gdn_conv1d_silu_dev(
            &self.qkv_in_dev,
            &mut state.conv_state,
            &w.conv1d_weight,
            &mut self.qkv_act_dev,
            t,
            cfg.qkv_dim(),
            &self.stream,
        )
        .map_err(map_err)?;

        gdn_recurrence_gated_norm_dev(
            &self.qkv_act_dev,
            &self.a_dev,
            &self.b_dev,
            &self.z_dev,
            &w.a_log,
            &w.dt_bias,
            &w.norm_weight,
            &mut state.ssm_state,
            &mut self.out_dev,
            t,
            cfg.num_k_heads,
            cfg.num_v_heads,
            cfg.head_k_dim,
            cfg.head_v_dim,
            cfg.rms_norm_eps,
            &self.stream,
        )
        .map_err(map_err)?;

        let out_elems = t * cfg.value_dim();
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

    /// Device-to-device GDN forward on caller-supplied stream (zero H2D/D2H/sync).
    #[allow(clippy::too_many_arguments)]

    /// Single-row (t=1) GDN step on row row_idx of batched [B, ...] tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_row_dev(
        &mut self,
        state: &mut GdnStateGpu,
        w: &GdnWeightsGpu,
        qkv_dev: &DeviceBuf,
        a_dev: &DeviceBuf,
        b_dev: &DeviceBuf,
        z_dev: &DeviceBuf,
        out_dev: &mut DeviceBuf,
        row_idx: usize,
        stream: &CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let cfg = state.cfg;
        phonon_kernels::gdn_conv1d_silu_row_dev(
            qkv_dev,
            &mut state.conv_state,
            &w.conv1d_weight,
            &mut self.qkv_act_dev,
            row_idx,
            cfg.qkv_dim(),
            stream,
        )
        .map_err(map_err)?;

        phonon_kernels::gdn_recurrence_gated_norm_row_dev(
            &self.qkv_act_dev,
            a_dev,
            b_dev,
            z_dev,
            &w.a_log,
            &w.dt_bias,
            &w.norm_weight,
            &mut state.ssm_state,
            out_dev,
            row_idx,
            cfg.num_k_heads,
            cfg.num_v_heads,
            cfg.head_k_dim,
            cfg.head_v_dim,
            cfg.rms_norm_eps,
            stream,
        )
        .map_err(map_err)
    }

    pub fn forward_seq_dev(
        &mut self,
        state: &mut GdnStateGpu,
        w: &GdnWeightsGpu,
        qkv_dev: &DeviceBuf,
        a_dev: &DeviceBuf,
        b_dev: &DeviceBuf,
        z_dev: &DeviceBuf,
        out_dev: &mut DeviceBuf,
        t: usize,
        stream: &CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let cfg = state.cfg;
        assert!(
            t <= self.max_chunk_tokens,
            "GDN chunk {t} > max {}",
            self.max_chunk_tokens
        );
        gdn_conv1d_silu_dev(
            qkv_dev,
            &mut state.conv_state,
            &w.conv1d_weight,
            &mut self.qkv_act_dev,
            t,
            cfg.qkv_dim(),
            stream,
        )
        .map_err(map_err)?;

        gdn_recurrence_gated_norm_dev(
            &self.qkv_act_dev,
            a_dev,
            b_dev,
            z_dev,
            &w.a_log,
            &w.dt_bias,
            &w.norm_weight,
            &mut state.ssm_state,
            out_dev,
            t,
            cfg.num_k_heads,
            cfg.num_v_heads,
            cfg.head_k_dim,
            cfg.head_v_dim,
            cfg.rms_norm_eps,
            stream,
        )
        .map_err(map_err)
    }

    #[allow(clippy::too_many_arguments)]

    pub fn forward_seq_exact_dev(
        &mut self,
        state: &mut GdnStateGpu,
        w: &GdnWeightsGpu,
        qkv_dev: &DeviceBuf,
        a_dev: &DeviceBuf,
        b_dev: &DeviceBuf,
        z_dev: &DeviceBuf,
        out_dev: &mut DeviceBuf,
        t: usize,
        stream: &CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let cfg = state.cfg;
        assert!(
            t <= self.max_chunk_tokens,
            "GDN chunk {t} > max {}",
            self.max_chunk_tokens
        );
        gdn_conv1d_silu_dev(
            qkv_dev,
            &mut state.conv_state,
            &w.conv1d_weight,
            &mut self.qkv_act_dev,
            t,
            cfg.qkv_dim(),
            stream,
        )
        .map_err(map_err)?;

        gdn_recurrence_gated_norm_exact_dev(
            &self.qkv_act_dev,
            a_dev,
            b_dev,
            z_dev,
            &w.a_log,
            &w.dt_bias,
            &w.norm_weight,
            &mut state.ssm_state,
            out_dev,
            t,
            cfg.num_k_heads,
            cfg.num_v_heads,
            cfg.head_k_dim,
            cfg.head_v_dim,
            cfg.rms_norm_eps,
            stream,
        )
        .map_err(map_err)
    }

    #[allow(clippy::too_many_arguments)]

    /// Multi-token GDN step writing snapshots into external shared snapshot buffers
    /// (for dynamic MTP across multiple SeqSlots without duplicating snapshot VRAM).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_chunk_dev_snap_ext(
        &mut self,
        state: &GdnStateGpu,
        conv_snaps: &mut [DeviceBuf],
        ssm_snaps: &mut [DeviceBuf],
        w: &GdnWeightsGpu,
        qkv_dev: &DeviceBuf,
        a_dev: &DeviceBuf,
        b_dev: &DeviceBuf,
        z_dev: &DeviceBuf,
        out_dev: &mut DeviceBuf,
        t: usize,
        stream: &CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let cfg = state.cfg;
        assert!(t >= 1 && t <= conv_snaps.len() && t <= ssm_snaps.len());
        let qkv_dim = cfg.qkv_dim();

        for tok in 0..t {
            if tok == 0 {
                phonon_kernels::gdn_conv1d_silu_step_dev(
                    qkv_dev,
                    0,
                    &state.conv_state,
                    &mut conv_snaps[0],
                    &w.conv1d_weight,
                    &mut self.qkv_act_dev,
                    qkv_dim,
                    stream,
                )
                .map_err(map_err)?;
                phonon_kernels::gdn_decode_split_step_dev(
                    &self.qkv_act_dev,
                    a_dev,
                    b_dev,
                    z_dev,
                    0,
                    &w.a_log,
                    &w.dt_bias,
                    &w.norm_weight,
                    &state.ssm_state,
                    &mut ssm_snaps[0],
                    out_dev,
                    cfg.num_k_heads,
                    cfg.num_v_heads,
                    cfg.rms_norm_eps,
                    stream,
                )
                .map_err(map_err)?;
            } else {
                let (c_left, c_right) = conv_snaps.split_at_mut(tok);
                phonon_kernels::gdn_conv1d_silu_step_dev(
                    qkv_dev,
                    tok,
                    &c_left[tok - 1],
                    &mut c_right[0],
                    &w.conv1d_weight,
                    &mut self.qkv_act_dev,
                    qkv_dim,
                    stream,
                )
                .map_err(map_err)?;
                let (s_left, s_right) = ssm_snaps.split_at_mut(tok);
                phonon_kernels::gdn_decode_split_step_dev(
                    &self.qkv_act_dev,
                    a_dev,
                    b_dev,
                    z_dev,
                    tok,
                    &w.a_log,
                    &w.dt_bias,
                    &w.norm_weight,
                    &s_left[tok - 1],
                    &mut s_right[0],
                    out_dev,
                    cfg.num_k_heads,
                    cfg.num_v_heads,
                    cfg.rms_norm_eps,
                    stream,
                )
                .map_err(map_err)?;
            }
        }
        Ok(())
    }

    pub fn forward_chunk_dev_snap(
        &mut self,
        state: &mut GdnStateGpu,
        w: &GdnWeightsGpu,
        qkv_dev: &DeviceBuf,
        a_dev: &DeviceBuf,
        b_dev: &DeviceBuf,
        z_dev: &DeviceBuf,
        out_dev: &mut DeviceBuf,
        t: usize,
        stream: &CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let cfg = state.cfg;
        assert!(t >= 1 && t <= state.conv_snaps.len() && t <= state.ssm_snaps.len());
        let qkv_dim = cfg.qkv_dim();

        for tok in 0..t {
            if tok == 0 {
                phonon_kernels::gdn_conv1d_silu_step_dev(
                    qkv_dev,
                    0,
                    &state.conv_state,
                    &mut state.conv_snaps[0],
                    &w.conv1d_weight,
                    &mut self.qkv_act_dev,
                    qkv_dim,
                    stream,
                )
                .map_err(map_err)?;
                phonon_kernels::gdn_decode_split_step_dev(
                    &self.qkv_act_dev,
                    a_dev,
                    b_dev,
                    z_dev,
                    0,
                    &w.a_log,
                    &w.dt_bias,
                    &w.norm_weight,
                    &state.ssm_state,
                    &mut state.ssm_snaps[0],
                    out_dev,
                    cfg.num_k_heads,
                    cfg.num_v_heads,
                    cfg.rms_norm_eps,
                    stream,
                )
                .map_err(map_err)?;
            } else {
                let (c_left, c_right) = state.conv_snaps.split_at_mut(tok);
                phonon_kernels::gdn_conv1d_silu_step_dev(
                    qkv_dev,
                    tok,
                    &c_left[tok - 1],
                    &mut c_right[0],
                    &w.conv1d_weight,
                    &mut self.qkv_act_dev,
                    qkv_dim,
                    stream,
                )
                .map_err(map_err)?;
                let (s_left, s_right) = state.ssm_snaps.split_at_mut(tok);
                phonon_kernels::gdn_decode_split_step_dev(
                    &self.qkv_act_dev,
                    a_dev,
                    b_dev,
                    z_dev,
                    tok,
                    &w.a_log,
                    &w.dt_bias,
                    &w.norm_weight,
                    &s_left[tok - 1],
                    &mut s_right[0],
                    out_dev,
                    cfg.num_k_heads,
                    cfg.num_v_heads,
                    cfg.rms_norm_eps,
                    stream,
                )
                .map_err(map_err)?;
            }
        }
        Ok(())
    }
}
