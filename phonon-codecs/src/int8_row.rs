//! Per-row symmetric INT8 codec (CODEC_INT8_ROW = 260).
//!
//! On-disk layout for a 2D weight matrix [rows, cols]:
//!   - codes:  rows * cols bytes of i8 (row-major)
//!   - pad:    zero bytes to 16-byte alignment
//!   - scales: rows * 4 bytes of f32 LE (per-row scale = max(|row|) / 127.0, clamped >= 1e-12)

use crate::bf16::bf16_to_f32;

/// Byte offset of the f32 scales array within a CODEC_INT8_ROW tensor.
#[inline]
pub fn int8_row_scales_offset(rows: usize, cols: usize) -> usize {
    let codes = rows * cols;
    (codes + 15) & !15
}

/// Total byte length of a CODEC_INT8_ROW tensor of shape [rows, cols].
#[inline]
pub fn int8_row_byte_len(rows: usize, cols: usize) -> usize {
    int8_row_scales_offset(rows, cols) + rows * 4
}

/// Quantize row-major f32 [rows, cols] to CODEC_INT8_ROW bytes (RTN, ties-to-even).
pub fn quantize_int8_row_f32(w: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(w.len(), rows * cols);
    let scales_off = int8_row_scales_offset(rows, cols);
    let mut out = vec![0u8; scales_off + rows * 4];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut max_abs = 0.0f32;
        for &v in row {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = (max_abs / 127.0).max(1e-12);
        let inv_scale = 1.0 / scale;
        let dst = &mut out[r * cols..(r + 1) * cols];
        for (c, &v) in row.iter().enumerate() {
            let q = (v * inv_scale).round_ties_even().clamp(-127.0, 127.0) as i8;
            dst[c] = q as u8;
        }
        let soff = scales_off + r * 4;
        out[soff..soff + 4].copy_from_slice(&scale.to_le_bytes());
    }
    out
}

/// Quantize raw little-endian BF16 [rows, cols] to CODEC_INT8_ROW bytes.
pub fn quantize_int8_row_bf16(bf16_bytes: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(bf16_bytes.len(), rows * cols * 2);
    let scales_off = int8_row_scales_offset(rows, cols);
    let mut out = vec![0u8; scales_off + rows * 4];
    let mut row_f32 = vec![0.0f32; cols];
    for r in 0..rows {
        let src = &bf16_bytes[r * cols * 2..(r + 1) * cols * 2];
        let mut max_abs = 0.0f32;
        for (c, ch) in src.as_chunks::<2>().0.iter().enumerate() {
            let v = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            row_f32[c] = v;
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = (max_abs / 127.0).max(1e-12);
        let inv_scale = 1.0 / scale;
        let dst = &mut out[r * cols..(r + 1) * cols];
        for (c, &v) in row_f32.iter().enumerate() {
            let q = (v * inv_scale).round_ties_even().clamp(-127.0, 127.0) as i8;
            dst[c] = q as u8;
        }
        let soff = scales_off + r * 4;
        out[soff..soff + 4].copy_from_slice(&scale.to_le_bytes());
    }
    out
}

/// Dequantize CODEC_INT8_ROW bytes into row-major f32 [rows * cols].
pub fn dequant_int8_row(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let scales_off = int8_row_scales_offset(rows, cols);
    assert_eq!(bytes.len(), scales_off + rows * 4);
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let soff = scales_off + r * 4;
        let scale = f32::from_le_bytes([
            bytes[soff],
            bytes[soff + 1],
            bytes[soff + 2],
            bytes[soff + 3],
        ]);
        let src = &bytes[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for (c, &b) in src.iter().enumerate() {
            dst[c] = (b as i8) as f32 * scale;
        }
    }
    out
}
