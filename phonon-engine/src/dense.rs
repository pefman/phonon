//! Dense math ops: CPU reference oracles and CUDA dispatch.
//!
//! Includes GemmaRMSNorm (grouped & ungrouped), standard RMSNorm, partial mRoPE,
//! f32/BF16 linear projections, SiLU-mul, and 4-stream hyper-connection mix/combine.

use phonon_codecs::bf16_to_f32;
use phonon_kernels::DeviceBuf;

use crate::{EngineError, EngineResult};

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Convert raw little-endian BF16 bytes into `Vec<f32>`.
pub fn bf16_slice_to_f32(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 2, 0);
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for ch in bytes.chunks_exact(2) {
        out.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
    }
    out
}

/// Round an f32 to BF16 precision (matches PyTorch BF16 intermediate rounding).
#[inline]
pub fn round_bf16(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

/// GemmaRMSNorm (offset-by-1 affine weight):
/// `out[r, i] = x[r, i] * rsqrt(mean(x[r]^2) + eps) * (1.0 + w[i])`.
pub fn gemma_rmsnorm_cpu(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(w.len(), dim);
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let orow = &mut out[r * dim..(r + 1) * dim];
        let mean_sq: f32 = xr.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        for i in 0..dim {
            orow[i] = xr[i] * inv_rms * (1.0 + w[i]);
        }
    }
    out
}

/// GroupedGemmaRMSNorm (`common/hyperconnection.py`):
/// normalizes each `group_size` chunk independently, then scales by `1.0 + w[i]`
/// where `w` has length `dim = num_groups * group_size`.
pub fn grouped_gemma_rmsnorm_cpu(
    x: &[f32],
    w: &[f32],
    rows: usize,
    dim: usize,
    group_size: usize,
    eps: f32,
) -> Vec<f32> {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(w.len(), dim);
    assert_eq!(dim % group_size, 0);
    let num_groups = dim / group_size;
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        for g in 0..num_groups {
            let base = r * dim + g * group_size;
            let w_base = g * group_size;
            let xr = &x[base..base + group_size];
            let mean_sq: f32 = xr.iter().map(|&v| v * v).sum::<f32>() / (group_size as f32);
            let inv_rms = 1.0 / (mean_sq + eps).sqrt();
            for i in 0..group_size {
                out[base + i] = xr[i] * inv_rms * (1.0 + w[w_base + i]);
            }
        }
    }
    out
}

/// Standard RMSNorm: `out[r, i] = x[r, i] * rsqrt(mean(x[r]^2) + eps) * w[i]`.
pub fn rmsnorm_cpu(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(w.len(), dim);
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let orow = &mut out[r * dim..(r + 1) * dim];
        let mean_sq: f32 = xr.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        for i in 0..dim {
            orow[i] = xr[i] * inv_rms * w[i];
        }
    }
    out
}

/// Partial mRoPE (NeoX split-half convention) in place on `x` of shape `[T, n_heads, head_dim]`.
///
/// Rotates only the first `rotary_dim = (head_dim as f32 * partial_rotary_factor) as usize`
/// dimensions; the remaining `head_dim - rotary_dim` dimensions are untouched.
/// For 1D text positions, pass `pos_3d = [p, p, p]` (all 3 mRoPE axes equal).
pub fn rope_partial_mrope_cpu(
    x: &mut [f32],
    t: usize,
    n_heads: usize,
    head_dim: usize,
    positions_3d: &[[u32; 3]],
    partial_rotary_factor: f32,
    theta: f64,
    mrope_section: [usize; 3],
    interleaved: bool,
) {
    assert_eq!(x.len(), t * n_heads * head_dim);
    assert_eq!(positions_3d.len(), t);
    let rotary_dim = ((head_dim as f32) * partial_rotary_factor).round() as usize;
    let half = rotary_dim / 2;
    assert_eq!(mrope_section.iter().sum::<usize>(), half);

    // Build axis map for each channel in 0..half (matches cpu/qsa_indexer.py::_mrope_axes).
    let mut axes = vec![0usize; half];
    if interleaved {
        for c in 0..half {
            if c % 3 == 1 && c < mrope_section[1] * 3 {
                axes[c] = 1;
            } else if c % 3 == 2 && c < mrope_section[2] * 3 {
                axes[c] = 2;
            } else {
                axes[c] = 0;
            }
        }
    } else {
        let mut idx = 0;
        for (ax, &cnt) in mrope_section.iter().enumerate() {
            for _ in 0..cnt {
                axes[idx] = ax;
                idx += 1;
            }
        }
    }

    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / (rotary_dim as f64)))
        .collect();

    for tok in 0..t {
        let pos = positions_3d[tok];
        let mut cos_v = vec![0.0f32; half];
        let mut sin_v = vec![0.0f32; half];
        for i in 0..half {
            let angle = (pos[axes[i]] as f64) * inv_freq[i];
            cos_v[i] = angle.cos() as f32;
            sin_v[i] = angle.sin() as f32;
        }
        for h in 0..n_heads {
            let base = (tok * n_heads + h) * head_dim;
            for i in 0..half {
                let x1 = x[base + i];
                let x2 = x[base + half + i];
                x[base + i] = x1 * cos_v[i] - x2 * sin_v[i];
                x[base + half + i] = x2 * cos_v[i] + x1 * sin_v[i];
            }
        }
    }
}

/// CPU f32 GEMM: `C[m, n] = A[m, k] @ B[n, k]^T`.
pub fn gemm_f32_cpu(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), n * k);
    let mut c = vec![0.0f32; m * n];
    for r in 0..m {
        let ar = &a[r * k..(r + 1) * k];
        for col in 0..n {
            let br = &b[col * k..(col + 1) * k];
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += ar[i] * br[i];
            }
            c[r * n + col] = acc;
        }
    }
    c
}

/// CPU BF16-weight linear projection: `C[m, n] = A_f32[m, k] @ B_bf16[n, k]^T`.
pub fn linear_bf16_cpu(a: &[f32], b_bf16: &[u8], m: usize, n: usize, k: usize) -> Vec<f32> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b_bf16.len(), n * k * 2);
    let mut c = vec![0.0f32; m * n];
    for r in 0..m {
        let ar = &a[r * k..(r + 1) * k];
        for col in 0..n {
            let row_bytes = &b_bf16[col * k * 2..(col + 1) * k * 2];
            let mut acc = 0.0f32;
            for i in 0..k {
                let w = bf16_to_f32(u16::from_le_bytes([row_bytes[2 * i], row_bytes[2 * i + 1]]));
                acc += ar[i] * w;
            }
            c[r * n + col] = acc;
        }
    }
    c
}

/// CPU SiLU(gate) * up.
pub fn silu_and_mul_cpu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    assert_eq!(gate.len(), up.len());
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| silu(g) * u)
        .collect()
}

/// GatedResidual hyper-connection `mix` (`common/hyperconnection.py:213-232`).
///
/// Inputs:
/// - `hyper_input`: `[T, hc_count * hidden]`
/// - `hc_norm_w`: `[hc_count * hidden]` (with `hc_per_branch_norm = true`)
/// - `mix_down_w`: `[lowrank, hc_count * hidden]`
/// - `mix_up_w`: `[hc_count * hidden, lowrank]`
///
/// Returns `(mixed_input [T, hidden], hyper_input_normed [T, hc_count * hidden])`.
#[allow(clippy::too_many_arguments)]
pub fn hc_mix_cpu(
    hyper_input: &[f32],
    hc_norm_w: &[f32],
    mix_down_w: &[f32],
    mix_up_w: &[f32],
    t: usize,
    hc_count: usize,
    hidden: usize,
    lowrank: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let hdim = hc_count * hidden;
    let normed = grouped_gemma_rmsnorm_cpu(hyper_input, hc_norm_w, t, hdim, hidden, eps);

    // gate_down = silu((normed @ mix_down_w^T) / hc_count)
    let mut gate_down = gemm_f32_cpu(&normed, mix_down_w, t, lowrank, hdim);
    let inv_hc = 1.0 / (hc_count as f32);
    for v in &mut gate_down {
        *v = silu(*v * inv_hc);
    }

    // gate_up = sigmoid(gate_down @ mix_up_w^T)
    let mut gate_up = gemm_f32_cpu(&gate_down, mix_up_w, t, hdim, lowrank);
    for v in &mut gate_up {
        *v = sigmoid(*v);
    }

    // mixed[tok, h] = mean_{s in 0..hc_count} (gate_up[tok, s, h] * normed[tok, s, h])
    let mut mixed = vec![0.0f32; t * hidden];
    for tok in 0..t {
        for h in 0..hidden {
            let mut sum = 0.0f32;
            for s in 0..hc_count {
                let idx = tok * hdim + s * hidden + h;
                sum += gate_up[idx] * normed[idx];
            }
            mixed[tok * hidden + h] = sum * inv_hc;
        }
    }
    (mixed, normed)
}

/// GatedResidual hyper-connection `combine` (`common/hyperconnection.py:234-252`).
///
/// `injection = 2.0 * sigmoid((hyper_input_normed @ block_inject_w^T) / hc_count)`
/// `out[tok, s, h] = hyper_input[tok, s, h] + block_output[tok, h] * injection[tok, s]`.
#[allow(clippy::too_many_arguments)]
pub fn hc_combine_cpu(
    hyper_input: &[f32],
    hyper_input_normed: &[f32],
    block_output: &[f32],
    block_inject_w: &[f32],
    t: usize,
    hc_count: usize,
    hidden: usize,
) -> Vec<f32> {
    let hdim = hc_count * hidden;
    assert_eq!(hyper_input.len(), t * hdim);
    assert_eq!(hyper_input_normed.len(), t * hdim);
    assert_eq!(block_output.len(), t * hidden);
    assert_eq!(block_inject_w.len(), hc_count * hdim);

    let inv_hc = 1.0 / (hc_count as f32);
    let mut inj = gemm_f32_cpu(hyper_input_normed, block_inject_w, t, hc_count, hdim);
    for v in &mut inj {
        *v = 2.0 * sigmoid(*v * inv_hc);
    }

    let mut out = hyper_input.to_vec();
    for tok in 0..t {
        for s in 0..hc_count {
            let w = inj[tok * hc_count + s];
            let base = tok * hdim + s * hidden;
            let b_base = tok * hidden;
            for h in 0..hidden {
                out[base + h] += block_output[b_base + h] * w;
            }
        }
    }
    out
}

/// GPU-dispatched f32 GEMM (falls back to CPU under `phonon_no_cuda`).
pub fn gemm_f32_gpu(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> EngineResult<Vec<f32>> {
    if !phonon_kernels::has_cuda() {
        return Ok(gemm_f32_cpu(a, b, m, n, k));
    }
    let mut c = vec![0.0f32; m * n];
    phonon_kernels::gemm_f32_host(a, b, &mut c, m, n, k)
        .map_err(|e| EngineError::Cuda(e.to_string()))?;
    Ok(c)
}

/// GPU-dispatched GemmaRMSNorm (falls back to CPU under `phonon_no_cuda`).
pub fn gemma_rmsnorm_gpu(
    x: &[f32],
    w: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
) -> EngineResult<Vec<f32>> {
    if !phonon_kernels::has_cuda() {
        return Ok(gemma_rmsnorm_cpu(x, w, rows, dim, eps));
    }
    let mut out = vec![0.0f32; rows * dim];
    phonon_kernels::gemma_rmsnorm_host(x, w, &mut out, rows, dim, eps)
        .map_err(|e| EngineError::Cuda(e.to_string()))?;
    Ok(out)
}

/// GPU-dispatched SiLU-mul (falls back to CPU under `phonon_no_cuda`).
pub fn silu_and_mul_gpu(gate: &[f32], up: &[f32]) -> EngineResult<Vec<f32>> {
    if !phonon_kernels::has_cuda() {
        return Ok(silu_and_mul_cpu(gate, up));
    }
    let mut out = vec![0.0f32; gate.len()];
    phonon_kernels::silu_mul_host(gate, up, &mut out)
        .map_err(|e| EngineError::Cuda(e.to_string()))?;
    Ok(out)
}

/// Run a resident-VRAM BF16-weight linear projection: `a_host [m, k] @ w_bf16_dev [n, k]^T -> [m, n]`.
pub fn linear_bf16_gpu_dev(
    a_host: &[f32],
    w_bf16_dev: &DeviceBuf,
    m: usize,
    n: usize,
    k: usize,
) -> EngineResult<Vec<f32>> {
    let a_dev = phonon_kernels::upload_f32(a_host).map_err(|e| EngineError::Cuda(e.to_string()))?;
    let mut c_dev =
        phonon_kernels::alloc_bytes(m * n * 4).map_err(|e| EngineError::Cuda(e.to_string()))?;
    phonon_kernels::linear_bf16_w_dev(&a_dev, w_bf16_dev, &mut c_dev, m, n, k)
        .map_err(|e| EngineError::Cuda(e.to_string()))?;
    let mut out = vec![0.0f32; m * n];
    phonon_kernels::download_f32(&c_dev, &mut out).map_err(|e| EngineError::Cuda(e.to_string()))?;
    Ok(out)
}

/// Persistent GPU scratch workspace for hyper-connection hc_mix and hc_combine (v0.3.0 Task 7b).
pub struct HcWorkspace {
    hc_count: usize,
    hidden: usize,
    lowrank: usize,
    max_chunk_tokens: usize,
    stream: phonon_kernels::CudaStream,
    hyper_in_dev: phonon_kernels::DeviceBuf,
    normed_dev: phonon_kernels::DeviceBuf,
    gate_down_dev: phonon_kernels::DeviceBuf,
    gate_up_dev: phonon_kernels::DeviceBuf,
    mixed_out_dev: phonon_kernels::DeviceBuf,
    block_out_dev: phonon_kernels::DeviceBuf,
    inj_dev: phonon_kernels::DeviceBuf,
    combine_out_dev: phonon_kernels::DeviceBuf,
    pinned_io: phonon_kernels::PinnedBuf,
}

impl HcWorkspace {
    pub fn new(
        hc_count: usize,
        hidden: usize,
        lowrank: usize,
        max_chunk_tokens: usize,
    ) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let hdim = hc_count * hidden;
        Ok(Self {
            hc_count,
            hidden,
            lowrank,
            max_chunk_tokens,
            stream: phonon_kernels::create_stream().map_err(map_err)?,
            hyper_in_dev: phonon_kernels::alloc_bytes(max_chunk_tokens * hdim * 4)
                .map_err(map_err)?,
            normed_dev: phonon_kernels::alloc_bytes(max_chunk_tokens * hdim * 4)
                .map_err(map_err)?,
            gate_down_dev: phonon_kernels::alloc_bytes(max_chunk_tokens * lowrank * 4)
                .map_err(map_err)?,
            gate_up_dev: phonon_kernels::alloc_bytes(max_chunk_tokens * hdim * 4)
                .map_err(map_err)?,
            mixed_out_dev: phonon_kernels::alloc_bytes(max_chunk_tokens * hidden * 4)
                .map_err(map_err)?,
            block_out_dev: phonon_kernels::alloc_bytes(max_chunk_tokens * hidden * 4)
                .map_err(map_err)?,
            inj_dev: phonon_kernels::alloc_bytes(max_chunk_tokens * hc_count * 4)
                .map_err(map_err)?,
            combine_out_dev: phonon_kernels::alloc_bytes(max_chunk_tokens * hdim * 4)
                .map_err(map_err)?,
            pinned_io: phonon_kernels::alloc_pinned_bytes(max_chunk_tokens * hdim * 4)
                .map_err(map_err)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_gpu(
        &mut self,
        hyper_input: &[f32],
        hc_norm_bf16: &phonon_kernels::DeviceBuf,
        mix_down_bf16: &phonon_kernels::DeviceBuf,
        mix_up_bf16: &phonon_kernels::DeviceBuf,
        t: usize,
        eps: f32,
    ) -> EngineResult<(Vec<f32>, Vec<f32>)> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let hdim = self.hc_count * self.hidden;
        let mut mixed_all = vec![0.0f32; t * self.hidden];
        let mut normed_all = vec![0.0f32; t * hdim];

        let mut start = 0;
        while start < t {
            let ct = (t - start).min(self.max_chunk_tokens);
            let hi = &hyper_input[start * hdim..(start + ct) * hdim];
            let hi_bytes = unsafe {
                std::slice::from_raw_parts(hi.as_ptr() as *const u8, std::mem::size_of_val(hi))
            };
            self.pinned_io.as_mut_slice()[..hi_bytes.len()].copy_from_slice(hi_bytes);
            phonon_kernels::copy_h2d_async(
                &mut self.hyper_in_dev,
                0,
                &self.pinned_io.as_slice()[..hi_bytes.len()],
                &self.stream,
            )
            .map_err(map_err)?;

            phonon_kernels::hc_mix_bf16_dev(
                &self.hyper_in_dev,
                hc_norm_bf16,
                mix_down_bf16,
                mix_up_bf16,
                &mut self.normed_dev,
                &mut self.gate_down_dev,
                &mut self.gate_up_dev,
                &mut self.mixed_out_dev,
                ct,
                self.hc_count,
                self.hidden,
                self.lowrank,
                eps,
                &self.stream,
            )
            .map_err(map_err)?;

            let mix_bytes = ct * self.hidden * 4;
            phonon_kernels::copy_d2h_async(
                &self.mixed_out_dev,
                0,
                &mut self.pinned_io.as_mut_slice()[..mix_bytes],
                &self.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::stream_sync(&self.stream).map_err(map_err)?;
            let mix_f32 = unsafe {
                std::slice::from_raw_parts(self.pinned_io.as_ptr() as *const f32, ct * self.hidden)
            };
            mixed_all[start * self.hidden..(start + ct) * self.hidden].copy_from_slice(mix_f32);

            let norm_bytes = ct * hdim * 4;
            phonon_kernels::copy_d2h_async(
                &self.normed_dev,
                0,
                &mut self.pinned_io.as_mut_slice()[..norm_bytes],
                &self.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::stream_sync(&self.stream).map_err(map_err)?;
            let norm_f32 = unsafe {
                std::slice::from_raw_parts(self.pinned_io.as_ptr() as *const f32, ct * hdim)
            };
            normed_all[start * hdim..(start + ct) * hdim].copy_from_slice(norm_f32);

            start += ct;
        }
        Ok((mixed_all, normed_all))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_fp8_gpu(
        &mut self,
        hyper_input: &[f32],
        hc_norm_bf16: &phonon_kernels::DeviceBuf,
        mix_down_fp8: &phonon_kernels::DeviceBuf,
        mix_down_scales_off: usize,
        mix_up_fp8: &phonon_kernels::DeviceBuf,
        mix_up_scales_off: usize,
        t: usize,
        eps: f32,
    ) -> EngineResult<(Vec<f32>, Vec<f32>)> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let hdim = self.hc_count * self.hidden;
        let mut mixed_all = vec![0.0f32; t * self.hidden];
        let mut normed_all = vec![0.0f32; t * hdim];
        let mut start = 0;
        while start < t {
            let ct = (t - start).min(self.max_chunk_tokens);
            let hi = &hyper_input[start * hdim..(start + ct) * hdim];
            let hi_bytes = unsafe {
                std::slice::from_raw_parts(hi.as_ptr() as *const u8, std::mem::size_of_val(hi))
            };
            self.pinned_io.as_mut_slice()[..hi_bytes.len()].copy_from_slice(hi_bytes);
            phonon_kernels::copy_h2d_async(
                &mut self.hyper_in_dev,
                0,
                &self.pinned_io.as_slice()[..hi_bytes.len()],
                &self.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::hc_mix_fp8_row_dev(
                &self.hyper_in_dev,
                hc_norm_bf16,
                mix_down_fp8,
                mix_down_scales_off,
                mix_up_fp8,
                mix_up_scales_off,
                &mut self.normed_dev,
                &mut self.gate_down_dev,
                &mut self.gate_up_dev,
                &mut self.mixed_out_dev,
                ct,
                self.hc_count,
                self.hidden,
                self.lowrank,
                eps,
                &self.stream,
            )
            .map_err(map_err)?;
            let mix_bytes = ct * self.hidden * 4;
            phonon_kernels::copy_d2h_async(
                &self.mixed_out_dev,
                0,
                &mut self.pinned_io.as_mut_slice()[..mix_bytes],
                &self.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::stream_sync(&self.stream).map_err(map_err)?;
            let mix_f32 = unsafe {
                std::slice::from_raw_parts(self.pinned_io.as_ptr() as *const f32, ct * self.hidden)
            };
            mixed_all[start * self.hidden..(start + ct) * self.hidden].copy_from_slice(mix_f32);
            let norm_bytes = ct * hdim * 4;
            phonon_kernels::copy_d2h_async(
                &self.normed_dev,
                0,
                &mut self.pinned_io.as_mut_slice()[..norm_bytes],
                &self.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::stream_sync(&self.stream).map_err(map_err)?;
            let norm_f32 = unsafe {
                std::slice::from_raw_parts(self.pinned_io.as_ptr() as *const f32, ct * hdim)
            };
            normed_all[start * hdim..(start + ct) * hdim].copy_from_slice(norm_f32);
            start += ct;
        }
        Ok((mixed_all, normed_all))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_fp8_gpu(
        &mut self,
        hyper_input: &[f32],
        hyper_input_normed: &[f32],
        block_output: &[f32],
        block_inject_fp8: &phonon_kernels::DeviceBuf,
        block_inject_scales_off: usize,
        t: usize,
    ) -> EngineResult<Vec<f32>> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let hdim = self.hc_count * self.hidden;
        let mut out_all = vec![0.0f32; t * hdim];
        let mut start = 0;
        while start < t {
            let ct = (t - start).min(self.max_chunk_tokens);
            let hi = &hyper_input[start * hdim..(start + ct) * hdim];
            let hn = &hyper_input_normed[start * hdim..(start + ct) * hdim];
            let bo = &block_output[start * self.hidden..(start + ct) * self.hidden];
            let hi_b = unsafe {
                std::slice::from_raw_parts(hi.as_ptr() as *const u8, std::mem::size_of_val(hi))
            };
            let hn_b = unsafe {
                std::slice::from_raw_parts(hn.as_ptr() as *const u8, std::mem::size_of_val(hn))
            };
            let bo_b = unsafe {
                std::slice::from_raw_parts(bo.as_ptr() as *const u8, std::mem::size_of_val(bo))
            };
            self.pinned_io.as_mut_slice()[..hi_b.len()].copy_from_slice(hi_b);
            phonon_kernels::copy_h2d_async(
                &mut self.hyper_in_dev,
                0,
                &self.pinned_io.as_slice()[..hi_b.len()],
                &self.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::stream_sync(&self.stream).map_err(map_err)?;
            self.pinned_io.as_mut_slice()[..hn_b.len()].copy_from_slice(hn_b);
            phonon_kernels::copy_h2d_async(
                &mut self.normed_dev,
                0,
                &self.pinned_io.as_slice()[..hn_b.len()],
                &self.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::stream_sync(&self.stream).map_err(map_err)?;
            self.pinned_io.as_mut_slice()[..bo_b.len()].copy_from_slice(bo_b);
            phonon_kernels::copy_h2d_async(
                &mut self.block_out_dev,
                0,
                &self.pinned_io.as_slice()[..bo_b.len()],
                &self.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::hc_combine_fp8_row_dev(
                &self.hyper_in_dev,
                &self.normed_dev,
                &self.block_out_dev,
                block_inject_fp8,
                block_inject_scales_off,
                &mut self.combine_out_dev,
                ct,
                self.hc_count,
                self.hidden,
                &self.stream,
            )
            .map_err(map_err)?;
            let out_b = ct * hdim * 4;
            phonon_kernels::copy_d2h_async(
                &self.combine_out_dev,
                0,
                &mut self.pinned_io.as_mut_slice()[..out_b],
                &self.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::stream_sync(&self.stream).map_err(map_err)?;
            let out_f32 = unsafe {
                std::slice::from_raw_parts(self.pinned_io.as_ptr() as *const f32, ct * hdim)
            };
            out_all[start * hdim..(start + ct) * hdim].copy_from_slice(out_f32);
            start += ct;
        }
        Ok(out_all)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_gpu(
        &mut self,
        hyper_input: &[f32],
        hyper_input_normed: &[f32],
        block_output: &[f32],
        block_inject_bf16: &phonon_kernels::DeviceBuf,
        t: usize,
    ) -> EngineResult<Vec<f32>> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let hdim = self.hc_count * self.hidden;
        let mut out_all = vec![0.0f32; t * hdim];

        let mut start = 0;
        while start < t {
            let ct = (t - start).min(self.max_chunk_tokens);
            let hi = &hyper_input[start * hdim..(start + ct) * hdim];
            let hn = &hyper_input_normed[start * hdim..(start + ct) * hdim];
            let bo = &block_output[start * self.hidden..(start + ct) * self.hidden];

            let hi_b = unsafe {
                std::slice::from_raw_parts(hi.as_ptr() as *const u8, std::mem::size_of_val(hi))
            };
            let hn_b = unsafe {
                std::slice::from_raw_parts(hn.as_ptr() as *const u8, std::mem::size_of_val(hn))
            };
            let bo_b = unsafe {
                std::slice::from_raw_parts(bo.as_ptr() as *const u8, std::mem::size_of_val(bo))
            };

            self.pinned_io.as_mut_slice()[..hi_b.len()].copy_from_slice(hi_b);
            phonon_kernels::copy_h2d_async(
                &mut self.hyper_in_dev,
                0,
                &self.pinned_io.as_slice()[..hi_b.len()],
                &self.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::stream_sync(&self.stream).map_err(map_err)?;

            self.pinned_io.as_mut_slice()[..hn_b.len()].copy_from_slice(hn_b);
            phonon_kernels::copy_h2d_async(
                &mut self.normed_dev,
                0,
                &self.pinned_io.as_slice()[..hn_b.len()],
                &self.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::stream_sync(&self.stream).map_err(map_err)?;

            self.pinned_io.as_mut_slice()[..bo_b.len()].copy_from_slice(bo_b);
            phonon_kernels::copy_h2d_async(
                &mut self.block_out_dev,
                0,
                &self.pinned_io.as_slice()[..bo_b.len()],
                &self.stream,
            )
            .map_err(map_err)?;

            phonon_kernels::hc_combine_bf16_dev(
                &self.hyper_in_dev,
                &self.normed_dev,
                &self.block_out_dev,
                block_inject_bf16,
                &mut self.inj_dev,
                &mut self.combine_out_dev,
                ct,
                self.hc_count,
                self.hidden,
                &self.stream,
            )
            .map_err(map_err)?;

            let out_bytes = ct * hdim * 4;
            phonon_kernels::copy_d2h_async(
                &self.combine_out_dev,
                0,
                &mut self.pinned_io.as_mut_slice()[..out_bytes],
                &self.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::stream_sync(&self.stream).map_err(map_err)?;
            let out_f32 = unsafe {
                std::slice::from_raw_parts(self.pinned_io.as_ptr() as *const f32, ct * hdim)
            };
            out_all[start * hdim..(start + ct) * hdim].copy_from_slice(out_f32);

            start += ct;
        }
        Ok(out_all)
    }

    /// Device-to-device hc_mix on caller-supplied stream (zero H2D/D2H/sync).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_dev(
        &mut self,
        hyper_in_dev: &phonon_kernels::DeviceBuf,
        hc_norm_bf16: &phonon_kernels::DeviceBuf,
        mix_down_bf16: &phonon_kernels::DeviceBuf,
        mix_up_bf16: &phonon_kernels::DeviceBuf,
        normed_dev: &mut phonon_kernels::DeviceBuf,
        mixed_out_dev: &mut phonon_kernels::DeviceBuf,
        t: usize,
        eps: f32,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        phonon_kernels::hc_mix_bf16_dev(
            hyper_in_dev,
            hc_norm_bf16,
            mix_down_bf16,
            mix_up_bf16,
            normed_dev,
            &mut self.gate_down_dev,
            &mut self.gate_up_dev,
            mixed_out_dev,
            t,
            self.hc_count,
            self.hidden,
            self.lowrank,
            eps,
            stream,
        )
        .map_err(map_err)
    }

    /// Device-to-device hc_mix reading from an element offset in hyper_in_dev (e.g. final_hc_mixer).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_offset_dev(
        &mut self,
        hyper_in_dev: &phonon_kernels::DeviceBuf,
        hyper_in_elem_offset: usize,
        hc_norm_bf16: &phonon_kernels::DeviceBuf,
        mix_down_bf16: &phonon_kernels::DeviceBuf,
        mix_up_bf16: &phonon_kernels::DeviceBuf,
        normed_dev: &mut phonon_kernels::DeviceBuf,
        mixed_out_dev: &mut phonon_kernels::DeviceBuf,
        t: usize,
        eps: f32,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        phonon_kernels::hc_mix_bf16_offset_dev(
            hyper_in_dev,
            hyper_in_elem_offset,
            hc_norm_bf16,
            mix_down_bf16,
            mix_up_bf16,
            normed_dev,
            &mut self.gate_down_dev,
            &mut self.gate_up_dev,
            mixed_out_dev,
            t,
            self.hc_count,
            self.hidden,
            self.lowrank,
            eps,
            stream,
        )
        .map_err(map_err)
    }

    /// Device-to-device hc_combine on caller-supplied stream (zero H2D/D2H/sync).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_dev(
        &mut self,
        hyper_in_dev: &phonon_kernels::DeviceBuf,
        normed_dev: &phonon_kernels::DeviceBuf,
        block_out_dev: &phonon_kernels::DeviceBuf,
        block_inject_bf16: &phonon_kernels::DeviceBuf,
        out_dev: &mut phonon_kernels::DeviceBuf,
        t: usize,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        phonon_kernels::hc_combine_bf16_dev(
            hyper_in_dev,
            normed_dev,
            block_out_dev,
            block_inject_bf16,
            &mut self.inj_dev,
            out_dev,
            t,
            self.hc_count,
            self.hidden,
            stream,
        )
        .map_err(map_err)
    }

    /// Fused device-to-device shared_expert_add + hc_combine on caller-supplied stream.
    #[allow(clippy::too_many_arguments)]
    pub fn shared_add_hc_combine_dev(
        &mut self,
        hyper_in_dev: &phonon_kernels::DeviceBuf,
        normed_dev: &phonon_kernels::DeviceBuf,
        block_out_dev: &mut phonon_kernels::DeviceBuf,
        shared_down_dev: &phonon_kernels::DeviceBuf,
        shared_gate_dev: &phonon_kernels::DeviceBuf,
        block_inject_bf16: &phonon_kernels::DeviceBuf,
        out_dev: &mut phonon_kernels::DeviceBuf,
        t: usize,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        phonon_kernels::shared_add_hc_combine_bf16_dev(
            hyper_in_dev,
            normed_dev,
            block_out_dev,
            shared_down_dev,
            shared_gate_dev,
            block_inject_bf16,
            &mut self.inj_dev,
            out_dev,
            t,
            self.hc_count,
            self.hidden,
            stream,
        )
        .map_err(map_err)
    }
}

/// Persistent GPU scratch workspace for BF16-weight dense linear layers (zero per-call cudaMalloc/cudaFree).
pub struct LinearWorkspace {
    stream: phonon_kernels::CudaStream,
    a_dev: phonon_kernels::DeviceBuf,
    c_dev: phonon_kernels::DeviceBuf,
    pinned_io: phonon_kernels::PinnedBuf,
}

impl LinearWorkspace {
    pub fn new(init_a_bytes: usize, init_c_bytes: usize) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let io_bytes = init_a_bytes.max(init_c_bytes);
        Ok(Self {
            stream: phonon_kernels::create_stream().map_err(map_err)?,
            a_dev: phonon_kernels::alloc_bytes(init_a_bytes).map_err(map_err)?,
            c_dev: phonon_kernels::alloc_bytes(init_c_bytes).map_err(map_err)?,
            pinned_io: phonon_kernels::alloc_pinned_bytes(io_bytes).map_err(map_err)?,
        })
    }

    pub fn linear_bf16(
        &mut self,
        a_host: &[f32],
        w_bf16_dev: &DeviceBuf,
        m: usize,
        n: usize,
        k: usize,
    ) -> EngineResult<Vec<f32>> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let a_bytes = m * k * 4;
        let c_bytes = m * n * 4;
        if a_bytes > self.a_dev.len_bytes() {
            self.a_dev = phonon_kernels::alloc_bytes(a_bytes).map_err(map_err)?;
        }
        if c_bytes > self.c_dev.len_bytes() {
            self.c_dev = phonon_kernels::alloc_bytes(c_bytes).map_err(map_err)?;
        }
        let need_io = a_bytes.max(c_bytes);
        if need_io > self.pinned_io.len_bytes() {
            self.pinned_io = phonon_kernels::alloc_pinned_bytes(need_io).map_err(map_err)?;
        }
        let a_slice = unsafe { std::slice::from_raw_parts(a_host.as_ptr() as *const u8, a_bytes) };
        self.pinned_io.as_mut_slice()[..a_bytes].copy_from_slice(a_slice);
        phonon_kernels::copy_h2d_async(
            &mut self.a_dev,
            0,
            &self.pinned_io.as_slice()[..a_bytes],
            &self.stream,
        )
        .map_err(map_err)?;
        phonon_kernels::linear_bf16_w_dev_async(
            &self.a_dev,
            w_bf16_dev,
            &mut self.c_dev,
            m,
            n,
            k,
            &self.stream,
        )
        .map_err(map_err)?;
        phonon_kernels::copy_d2h_async(
            &self.c_dev,
            0,
            &mut self.pinned_io.as_mut_slice()[..c_bytes],
            &self.stream,
        )
        .map_err(map_err)?;
        phonon_kernels::stream_sync(&self.stream).map_err(map_err)?;
        let out_f32 =
            unsafe { std::slice::from_raw_parts(self.pinned_io.as_ptr() as *const f32, m * n) };
        Ok(out_f32.to_vec())
    }
}

/// Persistent unified GPU activation workspace for zero-round-trip chained forward passes (v0.6.0).
pub struct ChainWorkspace {
    pub max_chunk_tokens: usize,
    pub stream: phonon_kernels::CudaStream,
    pub emb_dev: phonon_kernels::DeviceBuf,
    pub hidden_a_dev: phonon_kernels::DeviceBuf,
    pub hidden_b_dev: phonon_kernels::DeviceBuf,
    pub normed_dev: phonon_kernels::DeviceBuf,
    pub block_in_dev: phonon_kernels::DeviceBuf,
    pub block_out_dev: phonon_kernels::DeviceBuf,
    // PLE scratch (layer 1)
    pub ple_emb_dev: phonon_kernels::DeviceBuf,
    pub ple_key_dev: phonon_kernels::DeviceBuf,
    pub ple_val_dev: phonon_kernels::DeviceBuf,
    pub ple_gated_dev: phonon_kernels::DeviceBuf,
    pub ple_conv_in_dev: phonon_kernels::DeviceBuf,
    // Attention projection scratch (shared by GDN and QSA)
    pub attn_qkv_dev: phonon_kernels::DeviceBuf, // [T, 8192] (GDN qkv or QSA q_gate)
    pub attn_a_dev: phonon_kernels::DeviceBuf,   // [T, 512]  (GDN a [32] or QSA k [512])
    pub attn_b_dev: phonon_kernels::DeviceBuf,   // [T, 512]  (GDN b [32] or QSA v [512])
    pub attn_z_dev: phonon_kernels::DeviceBuf,   // [T, 4096] (GDN z)
    pub attn_core_dev: phonon_kernels::DeviceBuf, // [T, 4096] (GDN/QSA core out)
    // Router & shared expert scratch
    pub router_logits_dev: phonon_kernels::DeviceBuf,
    pub routed_ids_dev: phonon_kernels::DeviceBuf,
    pub routed_weights_dev: phonon_kernels::DeviceBuf,
    pub shared_gate_dev: phonon_kernels::DeviceBuf,
    pub shared_up_dev: phonon_kernels::DeviceBuf,
    pub shared_mid_dev: phonon_kernels::DeviceBuf,
    pub shared_down_dev: phonon_kernels::DeviceBuf,
    pub shared_sgate_dev: phonon_kernels::DeviceBuf,
    // Final logits & greedy top-5
    pub logits_dev: phonon_kernels::DeviceBuf,
    pub batch_logits_dev: Option<phonon_kernels::DeviceBuf>,
    pub batch_ids_dev: Option<phonon_kernels::DeviceBuf>,
    pub batch_lps_dev: Option<phonon_kernels::DeviceBuf>,
    pub argmax_scratch_dev: phonon_kernels::DeviceBuf,
    pub argmax_ids_dev: phonon_kernels::DeviceBuf,
    pub argmax_lps_dev: phonon_kernels::DeviceBuf,
    // Pinned host staging buffers
    pub pinned_io: phonon_kernels::PinnedBuf,
    pub pinned_ple_io: phonon_kernels::PinnedBuf,
    pub pinned_router_ids: phonon_kernels::MappedPinnedBuf,
    pub pinned_router_weights: phonon_kernels::MappedPinnedBuf,
    pub pinned_top5: phonon_kernels::PinnedBuf,
    pub pinned_verify_top5: phonon_kernels::PinnedBuf,
    pub pos_dev: phonon_kernels::DeviceBuf,
    pub pinned_pos: phonon_kernels::PinnedBuf,
    pub router_done_ev: phonon_kernels::CudaEvent,
    // Stage 4 / Phase 2 W6: per-layer T=1 and T=4 verify CUDA graphs (PHONON_CUDA_GRAPHS=0 disables).
    pub cuda_graphs_enabled: bool,
    pub dev_moe_enabled: bool,
    pub decode_gdn_pre_router: Vec<Option<phonon_kernels::CudaGraphExec>>,
    pub decode_shared: Vec<Option<phonon_kernels::CudaGraphExec>>,
    pub decode_post_moe: Vec<Option<phonon_kernels::CudaGraphExec>>,
    pub decode_final_fast: Option<phonon_kernels::CudaGraphExec>,
    pub verify_shared: std::collections::HashMap<usize, Vec<Option<phonon_kernels::CudaGraphExec>>>,
    pub verify_post_moe:
        std::collections::HashMap<usize, Vec<Option<phonon_kernels::CudaGraphExec>>>,
    pub verify_final_fast: std::collections::HashMap<usize, phonon_kernels::CudaGraphExec>,
}

impl ChainWorkspace {
    pub fn new(
        max_chunk_tokens: usize,
        hc_count: usize,
        hidden: usize,
        num_experts: usize,
        top_k: usize,
        shared_inter: usize,
        vocab_size: usize,
    ) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let hdim = hc_count * hidden;
        let t = max_chunk_tokens;
        let io_bytes = (t * hdim * 4).max(vocab_size * 4);
        // Top5Partial in dense.cu: 2 floats + 5 u32 + 5 floats = 48 bytes; 64 blocks = 3072 bytes (alloc 4096)
        Ok(Self {
            max_chunk_tokens: t,
            stream: phonon_kernels::create_stream().map_err(map_err)?,
            emb_dev: phonon_kernels::alloc_bytes(t * hidden * 4).map_err(map_err)?,
            hidden_a_dev: phonon_kernels::alloc_bytes(t * hdim * 4).map_err(map_err)?,
            hidden_b_dev: phonon_kernels::alloc_bytes(t * hdim * 4).map_err(map_err)?,
            normed_dev: phonon_kernels::alloc_bytes(t * hdim * 4).map_err(map_err)?,
            block_in_dev: phonon_kernels::alloc_bytes(t * hidden * 4).map_err(map_err)?,
            block_out_dev: phonon_kernels::alloc_bytes(t * hidden * 4).map_err(map_err)?,
            ple_emb_dev: phonon_kernels::alloc_bytes(t * hidden * 4).map_err(map_err)?,
            ple_key_dev: phonon_kernels::alloc_bytes(t * hdim * 4).map_err(map_err)?,
            ple_val_dev: phonon_kernels::alloc_bytes(t * hidden * 4).map_err(map_err)?,
            ple_gated_dev: phonon_kernels::alloc_bytes(t * hdim * 4).map_err(map_err)?,
            ple_conv_in_dev: phonon_kernels::alloc_bytes(t * hdim * 4).map_err(map_err)?,
            attn_qkv_dev: phonon_kernels::alloc_bytes(t * 8192 * 4).map_err(map_err)?,
            attn_a_dev: phonon_kernels::alloc_bytes(t * 512 * 4).map_err(map_err)?,
            attn_b_dev: phonon_kernels::alloc_bytes(t * 512 * 4).map_err(map_err)?,
            attn_z_dev: phonon_kernels::alloc_bytes(t * 4096 * 4).map_err(map_err)?,
            attn_core_dev: phonon_kernels::alloc_bytes(t * 4096 * 4).map_err(map_err)?,
            router_logits_dev: phonon_kernels::alloc_bytes(t * num_experts * 4).map_err(map_err)?,
            routed_ids_dev: phonon_kernels::alloc_bytes(t * top_k * 4).map_err(map_err)?,
            routed_weights_dev: phonon_kernels::alloc_bytes(t * top_k * 4).map_err(map_err)?,
            shared_gate_dev: phonon_kernels::alloc_bytes(t * shared_inter * 4).map_err(map_err)?,
            shared_up_dev: phonon_kernels::alloc_bytes(t * shared_inter * 4).map_err(map_err)?,
            shared_mid_dev: phonon_kernels::alloc_bytes(t * shared_inter * 4).map_err(map_err)?,
            shared_down_dev: phonon_kernels::alloc_bytes(t * hidden * 4).map_err(map_err)?,
            shared_sgate_dev: phonon_kernels::alloc_bytes(t * 4).map_err(map_err)?,
            logits_dev: phonon_kernels::alloc_bytes(vocab_size * 4).map_err(map_err)?,
            batch_logits_dev: None,
            batch_ids_dev: None,
            batch_lps_dev: None,
            argmax_scratch_dev: phonon_kernels::alloc_bytes(131072).map_err(map_err)?,
            argmax_ids_dev: phonon_kernels::alloc_bytes(5 * 4).map_err(map_err)?,
            argmax_lps_dev: phonon_kernels::alloc_bytes(5 * 4).map_err(map_err)?,
            pinned_io: phonon_kernels::alloc_pinned_bytes(io_bytes).map_err(map_err)?,
            pinned_ple_io: phonon_kernels::alloc_pinned_bytes(8 * hidden * 4).map_err(map_err)?,
            pinned_router_ids: phonon_kernels::alloc_pinned_mapped_cached_bytes(t * top_k * 4)
                .map_err(map_err)?,
            pinned_router_weights: phonon_kernels::alloc_pinned_mapped_cached_bytes(t * top_k * 4)
                .map_err(map_err)?,
            pinned_top5: phonon_kernels::alloc_pinned_bytes(64).map_err(map_err)?,
            pinned_verify_top5: phonon_kernels::alloc_pinned_bytes(512).map_err(map_err)?,
            pos_dev: phonon_kernels::alloc_bytes(16).map_err(map_err)?,
            pinned_pos: phonon_kernels::alloc_pinned_bytes(16).map_err(map_err)?,
            router_done_ev: phonon_kernels::create_event().map_err(map_err)?,
            cuda_graphs_enabled: std::env::var("PHONON_CUDA_GRAPHS").ok().as_deref() != Some("0"),
            dev_moe_enabled: std::env::var("PHONON_NO_DEV_MOE").ok().as_deref() != Some("1"),
            decode_gdn_pre_router: Vec::new(),
            decode_shared: Vec::new(),
            decode_post_moe: Vec::new(),
            decode_final_fast: None,
            verify_shared: std::collections::HashMap::new(),
            verify_post_moe: std::collections::HashMap::new(),
            verify_final_fast: std::collections::HashMap::new(),
        })
    }

    /// Allocate multi-row LM-head output + argmax buffers for continuous batching (max_running > 1).
    pub fn alloc_batch_buffers(
        &mut self,
        max_running: usize,
        vocab_size: usize,
    ) -> EngineResult<usize> {
        if max_running <= 1 {
            return Ok(0);
        }
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let logits_bytes = max_running * vocab_size * 4;
        let ids_bytes = max_running * 5 * 4;
        let lps_bytes = max_running * 5 * 4;
        self.batch_logits_dev = Some(phonon_kernels::alloc_bytes(logits_bytes).map_err(map_err)?);
        self.batch_ids_dev = Some(phonon_kernels::alloc_bytes(ids_bytes).map_err(map_err)?);
        self.batch_lps_dev = Some(phonon_kernels::alloc_bytes(lps_bytes).map_err(map_err)?);
        Ok(logits_bytes + ids_bytes + lps_bytes)
    }
}

/// A dense weight matrix resident in VRAM (BF16 for Format v1, or INT8_ROW /
/// FP8_E4M3_ROW for Format v2) or HostOnly when GPU upload is disabled.
pub enum DenseMat {
    HostOnly,
    Vram(phonon_kernels::DeviceBuf),
    VramInt8Row {
        buf: phonon_kernels::DeviceBuf,
        scales_off: usize,
    },
    VramFp8Row {
        buf: phonon_kernels::DeviceBuf,
        scales_off: usize,
    },
}

impl DenseMat {
    /// Return the underlying BF16 DeviceBuf (for tensors that stay BF16 in both v1 and v2).
    pub fn bf16_buf(&self) -> EngineResult<&phonon_kernels::DeviceBuf> {
        match self {
            DenseMat::Vram(b) => Ok(b),
            _ => Err(EngineError::Invalid("expected BF16 VRAM matrix".into())),
        }
    }

    /// Dispatch device-to-device linear projection c = a @ W^T on stream.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_dev_async(
        &self,
        a_dev: &phonon_kernels::DeviceBuf,
        c_dev: &mut phonon_kernels::DeviceBuf,
        m: usize,
        n: usize,
        k: usize,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        match self {
            DenseMat::Vram(b) => {
                phonon_kernels::linear_bf16_w_dev_async(a_dev, b, c_dev, m, n, k, stream)
                    .map_err(map_err)
            }
            DenseMat::VramInt8Row { buf, scales_off } => phonon_kernels::linear_int8_row_dev_async(
                a_dev,
                buf,
                *scales_off,
                c_dev,
                m,
                n,
                k,
                stream,
            )
            .map_err(map_err),
            DenseMat::VramFp8Row { buf, scales_off } => phonon_kernels::linear_fp8_row_dev_async(
                a_dev,
                buf,
                *scales_off,
                c_dev,
                m,
                n,
                k,
                stream,
            )
            .map_err(map_err),
            DenseMat::HostOnly => Err(EngineError::Invalid(
                "DenseMat::HostOnly cannot run linear_dev_async".into(),
            )),
        }
    }
}

/// Dispatch 4 projections sharing the same input a_dev in one fused INT8_ROW decode launch
/// when m <= 16 and all 4 matrices are VramInt8Row, falling back to 4 separate launches otherwise.
#[allow(clippy::too_many_arguments)]
pub fn linear_fused4_dev_async(
    a_dev: &phonon_kernels::DeviceBuf,
    p0: (&DenseMat, &mut phonon_kernels::DeviceBuf, usize),
    p1: (&DenseMat, &mut phonon_kernels::DeviceBuf, usize),
    p2: (&DenseMat, &mut phonon_kernels::DeviceBuf, usize),
    p3: (&DenseMat, &mut phonon_kernels::DeviceBuf, usize),
    m: usize,
    k: usize,
    stream: &phonon_kernels::CudaStream,
) -> EngineResult<()> {
    if (k & 15) == 0
        && let (
            DenseMat::VramInt8Row {
                buf: b0,
                scales_off: s0,
            },
            DenseMat::VramInt8Row {
                buf: b1,
                scales_off: s1,
            },
            DenseMat::VramInt8Row {
                buf: b2,
                scales_off: s2,
            },
            DenseMat::VramInt8Row {
                buf: b3,
                scales_off: s3,
            },
        ) = (p0.0, p1.0, p2.0, p3.0)
    {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        return phonon_kernels::linear_int8_row_fused4_dev_async(
            a_dev,
            (b0, *s0, p0.1, p0.2),
            (b1, *s1, p1.1, p1.2),
            (b2, *s2, p2.1, p2.2),
            Some((b3, *s3, p3.1, p3.2)),
            m,
            k,
            stream,
        )
        .map_err(map_err);
    }
    p0.0.linear_dev_async(a_dev, p0.1, m, p0.2, k, stream)?;
    p1.0.linear_dev_async(a_dev, p1.1, m, p1.2, k, stream)?;
    p2.0.linear_dev_async(a_dev, p2.1, m, p2.2, k, stream)?;
    p3.0.linear_dev_async(a_dev, p3.1, m, p3.2, k, stream)?;
    Ok(())
}

/// Dispatch 3 projections sharing the same input a_dev in one fused INT8_ROW decode launch
/// when m <= 16 and all 3 matrices are VramInt8Row, falling back to 3 separate launches otherwise.
#[allow(clippy::too_many_arguments)]
pub fn linear_fused3_dev_async(
    a_dev: &phonon_kernels::DeviceBuf,
    p0: (&DenseMat, &mut phonon_kernels::DeviceBuf, usize),
    p1: (&DenseMat, &mut phonon_kernels::DeviceBuf, usize),
    p2: (&DenseMat, &mut phonon_kernels::DeviceBuf, usize),
    m: usize,
    k: usize,
    stream: &phonon_kernels::CudaStream,
) -> EngineResult<()> {
    if (k & 15) == 0
        && let (
            DenseMat::VramInt8Row {
                buf: b0,
                scales_off: s0,
            },
            DenseMat::VramInt8Row {
                buf: b1,
                scales_off: s1,
            },
            DenseMat::VramInt8Row {
                buf: b2,
                scales_off: s2,
            },
        ) = (p0.0, p1.0, p2.0)
    {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        return phonon_kernels::linear_int8_row_fused4_dev_async(
            a_dev,
            (b0, *s0, p0.1, p0.2),
            (b1, *s1, p1.1, p1.2),
            (b2, *s2, p2.1, p2.2),
            None,
            m,
            k,
            stream,
        )
        .map_err(map_err);
    }
    p0.0.linear_dev_async(a_dev, p0.1, m, p0.2, k, stream)?;
    p1.0.linear_dev_async(a_dev, p1.1, m, p1.2, k, stream)?;
    p2.0.linear_dev_async(a_dev, p2.1, m, p2.2, k, stream)?;
    Ok(())
}

/// Dispatch fused shared_expert_gate_up_silu_sgate_dev for BF16 or INT8_ROW weights.
#[allow(clippy::too_many_arguments)]
pub fn shared_expert_gate_up_silu_sgate_mat_dev(
    x_dev: &phonon_kernels::DeviceBuf,
    gate: &DenseMat,
    up: &DenseMat,
    sgate: &DenseMat,
    mid_out_dev: &mut phonon_kernels::DeviceBuf,
    sgate_out_dev: &mut phonon_kernels::DeviceBuf,
    t: usize,
    inter: usize,
    hidden: usize,
    stream: &phonon_kernels::CudaStream,
) -> EngineResult<()> {
    let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
    match (gate, up, sgate) {
        (DenseMat::Vram(g), DenseMat::Vram(u), DenseMat::Vram(s)) => {
            phonon_kernels::shared_expert_gate_up_silu_sgate_dev(
                x_dev,
                g,
                u,
                s,
                mid_out_dev,
                sgate_out_dev,
                t,
                inter,
                hidden,
                stream,
            )
            .map_err(map_err)
        }
        (
            DenseMat::VramInt8Row {
                buf: g,
                scales_off: gs,
            },
            DenseMat::VramInt8Row {
                buf: u,
                scales_off: us,
            },
            DenseMat::VramInt8Row {
                buf: s,
                scales_off: ss,
            },
        ) => phonon_kernels::shared_expert_gate_up_silu_sgate_int8_row_dev(
            x_dev,
            g,
            *gs,
            u,
            *us,
            s,
            *ss,
            mid_out_dev,
            sgate_out_dev,
            t,
            inter,
            hidden,
            stream,
        )
        .map_err(map_err),
        _ => Err(EngineError::Invalid(
            "mismatched codecs for fused shared expert gate/up/sgate".into(),
        )),
    }
}

impl HcWorkspace {
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_mat_dev(
        &mut self,
        hyper_in_dev: &phonon_kernels::DeviceBuf,
        hc_norm: &DenseMat,
        mix_down: &DenseMat,
        mix_up: &DenseMat,
        normed_dev: &mut phonon_kernels::DeviceBuf,
        mixed_out_dev: &mut phonon_kernels::DeviceBuf,
        t: usize,
        eps: f32,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let hn = hc_norm.bf16_buf()?;
        match (mix_down, mix_up) {
            (DenseMat::Vram(md), DenseMat::Vram(mu)) => self.hc_mix_dev(
                hyper_in_dev,
                hn,
                md,
                mu,
                normed_dev,
                mixed_out_dev,
                t,
                eps,
                stream,
            ),
            (
                DenseMat::VramFp8Row {
                    buf: md,
                    scales_off: mds,
                },
                DenseMat::VramFp8Row {
                    buf: mu,
                    scales_off: mus,
                },
            ) => phonon_kernels::hc_mix_fp8_row_dev(
                hyper_in_dev,
                hn,
                md,
                *mds,
                mu,
                *mus,
                normed_dev,
                &mut self.gate_down_dev,
                &mut self.gate_up_dev,
                mixed_out_dev,
                t,
                self.hc_count,
                self.hidden,
                self.lowrank,
                eps,
                stream,
            )
            .map_err(map_err),
            _ => Err(EngineError::Invalid(
                "unsupported HC mix codec combination".into(),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_mat_offset_dev(
        &mut self,
        hyper_in_dev: &phonon_kernels::DeviceBuf,
        hyper_in_elem_offset: usize,
        hc_norm: &DenseMat,
        mix_down: &DenseMat,
        mix_up: &DenseMat,
        normed_dev: &mut phonon_kernels::DeviceBuf,
        mixed_out_dev: &mut phonon_kernels::DeviceBuf,
        t: usize,
        eps: f32,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let hn = hc_norm.bf16_buf()?;
        match (mix_down, mix_up) {
            (DenseMat::Vram(md), DenseMat::Vram(mu)) => self.hc_mix_offset_dev(
                hyper_in_dev,
                hyper_in_elem_offset,
                hn,
                md,
                mu,
                normed_dev,
                mixed_out_dev,
                t,
                eps,
                stream,
            ),
            (
                DenseMat::VramFp8Row {
                    buf: md,
                    scales_off: mds,
                },
                DenseMat::VramFp8Row {
                    buf: mu,
                    scales_off: mus,
                },
            ) => phonon_kernels::hc_mix_fp8_row_offset_dev(
                hyper_in_dev,
                hyper_in_elem_offset,
                hn,
                md,
                *mds,
                mu,
                *mus,
                normed_dev,
                &mut self.gate_down_dev,
                &mut self.gate_up_dev,
                mixed_out_dev,
                t,
                self.hc_count,
                self.hidden,
                self.lowrank,
                eps,
                stream,
            )
            .map_err(map_err),
            _ => Err(EngineError::Invalid(
                "unsupported HC mix offset codec combination".into(),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_mat_dev(
        &mut self,
        hyper_in_dev: &phonon_kernels::DeviceBuf,
        normed_dev: &phonon_kernels::DeviceBuf,
        block_out_dev: &phonon_kernels::DeviceBuf,
        block_inject: &DenseMat,
        out_dev: &mut phonon_kernels::DeviceBuf,
        t: usize,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        match block_inject {
            DenseMat::Vram(bi) => self.hc_combine_dev(
                hyper_in_dev,
                normed_dev,
                block_out_dev,
                bi,
                out_dev,
                t,
                stream,
            ),
            DenseMat::VramFp8Row {
                buf: bi,
                scales_off: bis,
            } => phonon_kernels::hc_combine_fp8_row_dev(
                hyper_in_dev,
                normed_dev,
                block_out_dev,
                bi,
                *bis,
                out_dev,
                t,
                self.hc_count,
                self.hidden,
                stream,
            )
            .map_err(map_err),
            _ => Err(EngineError::Invalid("unsupported HC combine codec".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_and_mix_mat_offset_inplace_dev(
        &mut self,
        hyper_io_dev: &mut phonon_kernels::DeviceBuf,
        hyper_elem_offset: usize,
        normed_io_dev: &mut phonon_kernels::DeviceBuf,
        block_out_dev: &phonon_kernels::DeviceBuf,
        attn_block_inject: &DenseMat,
        next_hc_norm: &DenseMat,
        mix_down: &DenseMat,
        mix_up: &DenseMat,
        mixed_out_dev: &mut phonon_kernels::DeviceBuf,
        mlp_inject: Option<(&DenseMat, &mut phonon_kernels::DeviceBuf, usize)>,
        t: usize,
        eps: f32,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<bool> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let hn = next_hc_norm.bf16_buf()?;
        if let (
            DenseMat::VramFp8Row {
                buf: ai,
                scales_off: ais,
            },
            DenseMat::VramFp8Row {
                buf: md,
                scales_off: mds,
            },
            DenseMat::VramFp8Row {
                buf: mu,
                scales_off: mus,
            },
        ) = (attn_block_inject, mix_down, mix_up)
        {
            let mlp_arg = match mlp_inject {
                Some((
                    DenseMat::VramFp8Row {
                        buf: mi,
                        scales_off: mis,
                    },
                    out_buf,
                    toff,
                )) => Some((mi, *mis, out_buf, toff)),
                Some(_) => return Ok(false),
                None => None,
            };
            phonon_kernels::hc_combine_and_mix_fp8_row_offset_dev(
                hyper_io_dev,
                hyper_elem_offset,
                normed_io_dev,
                block_out_dev,
                ai,
                *ais,
                hn,
                md,
                *mds,
                mu,
                *mus,
                &mut self.gate_down_dev,
                &mut self.gate_up_dev,
                mixed_out_dev,
                mlp_arg,
                t,
                self.hc_count,
                self.hidden,
                self.lowrank,
                eps,
                stream,
            )
            .map_err(map_err)?;
            return Ok(true);
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_mat_offset_inplace_dev(
        &mut self,
        hyper_io_dev: &mut phonon_kernels::DeviceBuf,
        hyper_elem_offset: usize,
        normed_dev: &phonon_kernels::DeviceBuf,
        block_out_dev: &phonon_kernels::DeviceBuf,
        block_inject: &DenseMat,
        t: usize,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        match block_inject {
            DenseMat::VramFp8Row {
                buf: bi,
                scales_off: bis,
            } => phonon_kernels::hc_combine_fp8_row_offset_inplace_dev(
                hyper_io_dev,
                hyper_elem_offset,
                normed_dev,
                block_out_dev,
                bi,
                *bis,
                t,
                self.hc_count,
                self.hidden,
                stream,
            )
            .map_err(map_err),
            _ => Err(EngineError::Invalid(
                "unsupported HC combine offset inplace codec".into(),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_compute_inj_mat_dev(
        &mut self,
        normed_dev: &phonon_kernels::DeviceBuf,
        block_inject: &DenseMat,
        s_inj_out_dev: &mut phonon_kernels::DeviceBuf,
        out_tok_offset: usize,
        t: usize,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        match block_inject {
            DenseMat::VramFp8Row {
                buf: bi,
                scales_off: bis,
            } => phonon_kernels::hc_compute_inj_fp8_row_dev(
                normed_dev,
                bi,
                *bis,
                s_inj_out_dev,
                out_tok_offset,
                t,
                self.hc_count,
                self.hidden,
                stream,
            )
            .map_err(map_err),
            _ => Err(EngineError::Invalid(
                "unsupported HC compute inj codec".into(),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shared_add_hc_combine_mat_dev(
        &mut self,
        hyper_in_dev: &phonon_kernels::DeviceBuf,
        normed_dev: &phonon_kernels::DeviceBuf,
        block_out_dev: &mut phonon_kernels::DeviceBuf,
        shared_down_dev: &phonon_kernels::DeviceBuf,
        shared_gate_dev: &phonon_kernels::DeviceBuf,
        block_inject: &DenseMat,
        out_dev: &mut phonon_kernels::DeviceBuf,
        t: usize,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        match block_inject {
            DenseMat::Vram(bi) => self.shared_add_hc_combine_dev(
                hyper_in_dev,
                normed_dev,
                block_out_dev,
                shared_down_dev,
                shared_gate_dev,
                bi,
                out_dev,
                t,
                stream,
            ),
            DenseMat::VramFp8Row {
                buf: bi,
                scales_off: bis,
            } => phonon_kernels::shared_add_hc_combine_fp8_row_dev(
                hyper_in_dev,
                normed_dev,
                block_out_dev,
                shared_down_dev,
                shared_gate_dev,
                bi,
                *bis,
                out_dev,
                t,
                self.hc_count,
                self.hidden,
                stream,
            )
            .map_err(map_err),
            _ => Err(EngineError::Invalid(
                "unsupported shared_add HC combine codec".into(),
            )),
        }
    }
}
