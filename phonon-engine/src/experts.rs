//! W4A4 NVFP4 expert quantization, CPU oracle, and GPU dispatch.
//!
//! # Pinned ModelOpt NVFP4 W4A4 Recipe (`vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py`)
//! - Checkpoint stores `input_scale` (= `1 / input_global_scale`) and `scale2`
//!   (= `weight_scale_2 = 1 / weight_global_scale`).
//! - Activation quantization per group `g` of 16 elements along K:
//!   1. `vec_max = max(|x[g*16..(g+1)*16]|)`
//!   2. `sa = f32_to_e4m3(clamp((vec_max / 6.0) / input_scale, -448.0, 448.0))`
//!   3. `denom = e4m3_to_f32(sa) * input_scale`
//!   4. `qa[i] = f32_to_e2m1(clamp(x[i] / denom, -6.0, 6.0))` (0 when `denom == 0`)
//! - W4A4 dot product:
//!   `y[n] = (input_scale * scale2) * sum_g (e4m3(sa[g]) * e4m3(sw[n,g]) * sum_{i=0..15} e2m1(qa[g,i]) * e2m1(qw[n,g,i]))`

use phonon_codecs::{GROUP, e2m1, e4m3_to_f32, untile_scales};

use crate::{EngineError, EngineResult};

/// Quantized 1D activation vector in NVFP4 (group size 16).
#[derive(Debug, Clone)]
pub struct ActQuant {
    /// Packed E2M1 nibbles: `k16 * 8` bytes (low nibble = even index, high = odd).
    pub codes: Vec<u8>,
    /// Per-16-element E4M3FN scales: `k16` bytes.
    pub scales: Vec<u8>,
    pub k16: usize,
    pub input_scale: f32,
}

/// Round `x` to nearest FP8 E4M3FN byte (1 sign, 4 exp bias 7, 3 mantissa;
/// no infinities, max finite = 448.0, 0x7F/0xFF = NaN).
pub fn f32_to_e4m3(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign: u8 = if x.is_sign_negative() { 0x80 } else { 0 };
    let ax = x.abs();
    if ax == 0.0 {
        return sign;
    }
    if ax >= 448.0 {
        return sign | 0x7E; // max finite E4M3FN = 448.0
    }
    // Brute-force nearest of the 127 positive finite E4M3FN values? Even faster:
    // direct IEEE rounding on f32 bits, ties-to-even!
    let bits = ax.to_bits();
    let f_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let f_man = bits & 0x7FFFFF;

    if f_exp < -6 {
        // Subnormal E4M3: value = man * 2^-9, man in 0..=7.
        let scaled = ax * 512.0; // 2^9
        let rounded = round_ties_to_even(scaled) as u32;
        if rounded >= 8 {
            return sign | 0x08; // smallest normal (exp=1, man=0 = 2^-6)
        }
        return sign | (rounded as u8);
    }

    // Normal E4M3: exp_bits = f_exp + 7 in 1..=15.
    // Mantissa has 3 bits (top 3 of 23-bit f32 mantissa), round bit at bit 19.
    let exp_bits = (f_exp + 7) as u32;
    let top3 = f_man >> 20;
    let rem = f_man & 0xFFFFF;
    let half = 0x80000;
    let inc = rem > half || (rem == half && (top3 & 1) == 1);
    let mut raw = (exp_bits << 3) | top3;
    if inc {
        raw += 1;
    }
    if raw >= 0x7F {
        raw = 0x7E; // clamp to 448.0 (never produce NaN from finite)
    }
    sign | (raw as u8)
}

#[inline]
fn round_ties_to_even(x: f32) -> f32 {
    x.round_ties_even()
}

/// Round `x` (already clamped to `[-6.0, 6.0]`) to an E2M1 4-bit nibble
/// using round-to-nearest-even across `{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`.
pub fn f32_to_e2m1(x: f32) -> u8 {
    let sign: u8 = if x.is_sign_negative() { 0x08 } else { 0 };
    let ax = x.abs();
    // Midpoints between {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    // 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0.
    // Ties-to-even (even code indices: 0, 2, 4, 6):
    let code: u8 = if ax <= 0.25 {
        0 // 0.0 (even)
    } else if ax < 0.75 {
        1 // 0.5 (odd)
    } else if ax <= 1.25 {
        2 // 1.0 (even)
    } else if ax < 1.75 {
        3 // 1.5 (odd)
    } else if ax <= 2.5 {
        4 // 2.0 (even)
    } else if ax < 3.5 {
        5 // 3.0 (odd)
    } else if ax <= 5.0 {
        6 // 4.0 (even)
    } else {
        7 // 6.0 (odd)
    };
    sign | code
}

/// Dynamically quantize a 1D activation vector `x` (length `k = k16 * 16`) into
/// NVFP4 using the checkpoint's `input_scale` (= `1 / input_global_scale`).
pub fn quantize_activation(x: &[f32], input_scale: f32) -> ActQuant {
    assert_eq!(
        x.len() % GROUP,
        0,
        "activation length must be a multiple of 16"
    );
    let k16 = x.len() / GROUP;
    let global_scale = if input_scale > 0.0 {
        1.0 / input_scale
    } else {
        1.0
    };
    let mut codes = vec![0u8; k16 * 8];
    let mut scales = vec![0u8; k16];

    for g in 0..k16 {
        let slice = &x[g * GROUP..(g + 1) * GROUP];
        let mut amax = 0.0f32;
        for &v in slice {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let s_f = (global_scale * (amax / 6.0)).clamp(-448.0, 448.0);
        let s_byte = f32_to_e4m3(s_f);
        scales[g] = s_byte;

        let s_val = e4m3_to_f32(s_byte);
        let denom = s_val * input_scale;
        let inv = if denom != 0.0 { 1.0 / denom } else { 0.0 };

        for b in 0..8 {
            let v0 = (slice[2 * b] * inv).clamp(-6.0, 6.0);
            let v1 = (slice[2 * b + 1] * inv).clamp(-6.0, 6.0);
            let n0 = f32_to_e2m1(v0);
            let n1 = f32_to_e2m1(v1);
            codes[g * 8 + b] = (n0 & 0x0F) | ((n1 & 0x0F) << 4);
        }
    }

    ActQuant {
        codes,
        scales,
        k16,
        input_scale,
    }
}

/// CPU reference oracle for one W4A4 NVFP4 expert projection:
/// `y = W_nvfp4 @ x_nvfp4`, returning `n` f32 outputs.
pub fn w4a4_expert_cpu(
    q: &ActQuant,
    w_codes: &[u8],
    w_scales_tiled: &[u8],
    n: usize,
    k16: usize,
    scale2: f32,
) -> Vec<f32> {
    assert_eq!(q.k16, k16);
    let k2 = k16 * 8;
    assert!(w_codes.len() >= n * k2);
    let w_scales = untile_scales(w_scales_tiled, n, k16);
    let alpha = q.input_scale * scale2;
    let mut out = vec![0.0f32; n];

    for r in 0..n {
        let w_row = &w_codes[r * k2..(r + 1) * k2];
        let ws_row = &w_scales[r * k16..(r + 1) * k16];
        let mut acc = 0.0f32;
        for g in 0..k16 {
            let sa = e4m3_to_f32(q.scales[g]);
            let sw = e4m3_to_f32(ws_row[g]);
            let mut gdot = 0.0f32;
            let base = g * 8;
            for b in 0..8 {
                let ab = q.codes[base + b];
                let wb = w_row[base + b];
                gdot += e2m1(ab & 0x0F) * e2m1(wb & 0x0F);
                gdot += e2m1((ab >> 4) & 0x0F) * e2m1((wb >> 4) & 0x0F);
            }
            acc += gdot * (sa * sw);
        }
        out[r] = acc * alpha;
    }
    out
}

/// Execute one W4A4 NVFP4 expert projection on the GPU when CUDA is available,
/// falling back to the CPU oracle under `phonon_no_cuda`.
pub fn w4a4_expert_gpu(
    q: &ActQuant,
    w_codes: &[u8],
    w_scales_tiled: &[u8],
    n: usize,
    k16: usize,
    scale2: f32,
) -> EngineResult<Vec<f32>> {
    if !phonon_kernels::has_cuda() {
        return Ok(w4a4_expert_cpu(q, w_codes, w_scales_tiled, n, k16, scale2));
    }
    let alpha = q.input_scale * scale2;
    let mut out = vec![0.0f32; n];
    phonon_kernels::w4a4_expert_host(
        &q.codes,
        &q.scales,
        w_codes,
        w_scales_tiled,
        &mut out,
        n,
        k16,
        alpha,
    )
    .map_err(|e| EngineError::Cuda(e.to_string()))?;
    Ok(out)
}
