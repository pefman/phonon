//! IQ4_NL 4.5 bpw codec (CODEC_IQ4_NL = 262) for the PLE n-gram embedding table.
//!
//! Block layout (32 elements -> 18 bytes = 4.5 bits/weight):
//!   - bytes 0..2:  IEEE-754 binary16 (FP16) little-endian signed scale d
//!   - bytes 2..18: 16 packed bytes holding 32 4-bit codebook indices:
//!                  byte 2 + j has low nibble = element 2*j, high nibble = element 2*j + 1.
//! Dequantization: out[i] = f16_to_f32(d) * (IQ4_NL_KVALUES[idx[i]] as f32).

use crate::e4m3::e4m3_to_f32;

pub const IQ4_NL_BLOCK: usize = 32;
pub const IQ4_NL_BLOCK_BYTES: usize = 18;

/// Standard 16-entry non-linear signed codebook for Gaussian-distributed weights.
pub const IQ4_NL_KVALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

const KVALUES_F32: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

/// Midpoints between consecutive codebook entries for fast O(1) nearest-index lookup.
const MIDPOINTS: [f32; 15] = [
    -115.5, -93.5, -74.0, -57.0, -42.0, -28.5, -16.0, -4.5, 7.0, 19.0, 31.5, 45.5, 61.0, 79.0,
    101.0,
];

/// Byte length of one IQ4_NL row of `cols` elements (cols must be a multiple of 32).
#[inline]
pub fn iq4_nl_row_bytes(cols: usize) -> usize {
    assert_eq!(cols % IQ4_NL_BLOCK, 0);
    (cols / IQ4_NL_BLOCK) * IQ4_NL_BLOCK_BYTES
}

/// Convert IEEE-754 binary16 bits to f32.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        let f32_mant = if mant == 0 {
            0
        } else {
            (mant << 13) | 0x400000
        };
        return f32::from_bits(sign | (0xFF << 23) | f32_mant);
    }
    let f32_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Convert f32 to IEEE-754 binary16 bits (round-to-nearest-even, clamps overflow to +-65504).
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 255 {
        // NaN or Inf
        return if mant != 0 {
            sign | 0x7E00
        } else {
            sign | 0x7C00
        };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        // Clamp to max finite f16 (65504.0)
        return sign | 0x7BFF;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal
        let full_mant = mant | 0x80_0000;
        let shift = (-14 - unbiased) + 13;
        let half = 1u32 << (shift - 1);
        let shifted = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        let round = if rem > half || (rem == half && (shifted & 1) != 0) {
            1
        } else {
            0
        };
        return sign | ((shifted + round) as u16);
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    let round = if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        1u16
    } else {
        0u16
    };
    let combined = h_exp + h_mant + round;
    if combined >= 0x7C00 {
        return sign | 0x7BFF;
    }
    sign | combined
}

#[inline]
fn nearest_iq4_idx(v: f32) -> u8 {
    // Binary search over 15 sorted midpoints (4 comparisons)
    let mut lo = 0usize;
    let mut hi = 15usize;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if v > MIDPOINTS[mid] {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo as u8
}

/// Quantize one 32-element f32 block into 18 IQ4_NL bytes using weighted-MSE scale search.
pub fn quantize_iq4_nl_block(x: &[f32; 32], out: &mut [u8; 18]) {
    let mut max_abs = 0.0f32;
    let mut max_val = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
            max_val = v;
        }
    }
    if max_abs == 0.0 {
        out.fill(0);
        return;
    }
    // Initial scale places the largest-magnitude element at -127.
    let mut d = max_val / -127.0;
    let mut best_d = d;
    let mut best_err = f32::INFINITY;
    let mut idxs = [0u8; 32];
    let mut best_idxs = [0u8; 32];

    // 2 rounds of alternating nearest-code + x^2-weighted least-squares scale refinement.
    for _ in 0..3 {
        let d_f16 = f16_to_f32(f32_to_f16(d));
        if d_f16 == 0.0 {
            break;
        }
        let inv_d = 1.0 / d_f16;
        let mut err = 0.0f32;
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for i in 0..32 {
            let idx = nearest_iq4_idx(x[i] * inv_d);
            idxs[i] = idx;
            let q = KVALUES_F32[idx as usize];
            let diff = x[i] - d_f16 * q;
            let w = x[i] * x[i] + 1e-8;
            err += w * diff * diff;
            num += w * x[i] * q;
            den += w * q * q;
        }
        if err < best_err {
            best_err = err;
            best_d = d_f16;
            best_idxs = idxs;
        }
        if den > 0.0 {
            d = num / den;
        } else {
            break;
        }
    }

    let d_bits = f32_to_f16(best_d);
    out[0..2].copy_from_slice(&d_bits.to_le_bytes());
    for j in 0..16 {
        out[2 + j] = (best_idxs[2 * j] & 0x0F) | ((best_idxs[2 * j + 1] & 0x0F) << 4);
    }
}

/// Quantize one row of FP8 E4M3 bytes (len multiple of 32) into IQ4_NL bytes.
pub fn quantize_iq4_nl_row_from_e4m3(fp8_row: &[u8], out_row: &mut [u8]) {
    let cols = fp8_row.len();
    assert_eq!(cols % IQ4_NL_BLOCK, 0);
    assert_eq!(out_row.len(), iq4_nl_row_bytes(cols));
    let n_blocks = cols / IQ4_NL_BLOCK;
    let mut blk = [0.0f32; 32];
    for b in 0..n_blocks {
        let src = &fp8_row[b * 32..(b + 1) * 32];
        for i in 0..32 {
            blk[i] = e4m3_to_f32(src[i]);
        }
        let dst: &mut [u8; 18] = (&mut out_row[b * 18..(b + 1) * 18]).try_into().unwrap();
        quantize_iq4_nl_block(&blk, dst);
    }
}

/// Dequantize one IQ4_NL row into `out` (scaled by `extra_scale`).
#[inline]
pub fn iq4_nl_dequant_row(bytes: &[u8], out: &mut [f32], extra_scale: f32) {
    let cols = out.len();
    debug_assert_eq!(cols % IQ4_NL_BLOCK, 0);
    debug_assert_eq!(bytes.len(), iq4_nl_row_bytes(cols));
    let n_blocks = cols / IQ4_NL_BLOCK;
    for b in 0..n_blocks {
        let blk = &bytes[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * extra_scale;
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let packed = blk[2 + j];
            dst[2 * j] = d * KVALUES_F32[(packed & 0x0F) as usize];
            dst[2 * j + 1] = d * KVALUES_F32[(packed >> 4) as usize];
        }
    }
}
