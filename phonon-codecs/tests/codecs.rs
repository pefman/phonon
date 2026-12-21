//! Codec mirrors: E2M1 table, E4M3FN hand values, NVFP4 tiling round-trips,
//! nibble-order pin, synthetic dequant, BF16 mirror.
//!
//! Rulings (see .superpowers/sdd ledger):
//! - Nibble order: low nibble = even element (pinned by
//!   `nibble_order_low_first_pinned`).
//! - `dequant_synthetic_known`: the plan's nibble list `[1, 8, 4, 0]` is a
//!   slip — −1.0 is nibble 10 (sign 1, magnitude index 2); nibble 8 is −0.0.
//!   The pinned *outputs* `[1.0, -2.0, 4.0, 0.0, …]` are normative →
//!   codes `[0xA1, 0x04, 0x00 × 6]`.

use phonon_codecs::e4m3::e4m3_to_f32;
use phonon_codecs::nvfp4::{Nvfp4View, dequant, tile_scales, untile_scales};
use phonon_codecs::{bf16_bytes_to_f32, bf16_to_f32, e2m1};

/// Deterministic pseudo-random bytes: LCG (Knuth multiplier), high byte.
fn lcg_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push((state >> 56) as u8);
    }
    out
}

/// scales_tiled for a 1×1 tile grid holding one scale byte at [0], zero-pad
/// to the full 128×4 tile (n=1, k16=1 → out len 128*4 = 512).
fn single_scale_tiled(scale_byte: u8) -> Vec<u8> {
    let mut tiled = vec![0u8; 128 * 4];
    tiled[0] = scale_byte;
    tiled
}

#[test]
fn e2m1_table() {
    let mag = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for i in 0..8u8 {
        assert_eq!(e2m1(i), mag[i as usize], "nibble {i}");
    }
    // Negatives: sign bit = nibble >> 3, same magnitudes.
    for i in 0..8u8 {
        let neg = e2m1(8 + i);
        assert_eq!(neg.abs(), mag[i as usize], "nibble {}", 8 + i);
    }
    // nibble 8 = -0.0: sign must be pinned, not just magnitude.
    assert!(e2m1(8).is_sign_negative(), "nibble 8 is -0.0");
    assert_eq!(e2m1(15), -6.0, "nibble 15 = -6.0");
    assert_eq!(e2m1(9), -0.5, "nibble 9 = -0.5");
}

#[test]
fn e4m3_hand_values() {
    assert_eq!(e4m3_to_f32(0x00), 0.0, "0x00 = +0.0");
    assert_eq!(e4m3_to_f32(0x38), 1.0, "0x38 = 1.0 (exp 7, man 0)");
    assert_eq!(e4m3_to_f32(0x3C), 1.5, "0x3C = 1.5 (exp 7, man 4)");
    assert_eq!(
        e4m3_to_f32(0x01),
        2.0f32.powi(-9),
        "0x01 = subnormal 1 × 2^-9"
    );
    assert_eq!(e4m3_to_f32(0x7E), 448.0, "0x7E = max normal 448");
    assert!(e4m3_to_f32(0x7F).is_nan(), "0x7F = NaN");
    assert!(e4m3_to_f32(0xFF).is_nan(), "0xFF = NaN");
    assert_eq!(e4m3_to_f32(0xB8), -1.0, "0xB8 = -1.0");
}

#[test]
fn nibble_order_low_first_pinned() {
    // codes = [0x21]: low nibble 1 → e2m1(1) = 0.5; high nibble 2 → 1.0.
    // Scale 0x38 = 1.0, scale2 = 1.0 → out = [0.5, 1.0, ...].
    let codes = [0x21u8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
    let view = Nvfp4View {
        codes: &codes,
        scales_tiled: &single_scale_tiled(0x38),
        n: 1,
        k16: 1,
        scale2: 1.0,
    };
    let mut out = [0.0f32; 16];
    dequant(&view, &mut out);
    assert_eq!(out[0], 0.5, "low nibble = element 0");
    assert_eq!(out[1], 1.0, "high nibble = element 1");
}

#[test]
fn tile_untile_roundtrip_nonmultiples() {
    // n=130, k16=33 → grid 2×9 tiles → out 256×36 = 9216 bytes.
    let rows = lcg_bytes(130 * 33, 4242);
    let tiled = tile_scales(&rows, 130, 33);
    assert_eq!(tiled.len(), 256 * 36, "padded tile grid size");
    let back = untile_scales(&tiled, 130, 33);
    assert_eq!(back.len(), rows.len());
    assert_eq!(back, rows, "tile/untile round-trip");
    // Padding must be zeros: row 130 (≥ n) lives in tile-row 1; its columns
    // 33..36 of the last 4-col group are pad cells.
    let out_cols = 36;
    for ic in 33..36 {
        assert_eq!(tiled[130 * out_cols + ic], 0, "pad cell (130, {ic})");
    }
}

#[test]
fn tile_known_single_tile() {
    // n=128, k16=4 → exactly one 128×4 tile; tiled == input.
    let rows = lcg_bytes(128 * 4, 7);
    let tiled = tile_scales(&rows, 128, 4);
    assert_eq!(tiled.len(), 512);
    assert_eq!(tiled, rows, "single tile is the identity");
}

#[test]
fn dequant_synthetic_known() {
    // Elements [0.5, -1.0, 2.0, 0.0, 0.0, …] × scale 1.0 × scale2 2.0
    // → [1.0, -2.0, 4.0, 0.0, 0.0, …].
    // Nibbles (low-first): [1, 10, 4, 0, 0, …] → codes [0xA1, 0x04, 0×6].
    let codes = [0xA1u8, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
    let view = Nvfp4View {
        codes: &codes,
        scales_tiled: &single_scale_tiled(0x38),
        n: 1,
        k16: 1,
        scale2: 2.0,
    };
    let mut out = [0.0f32; 16];
    dequant(&view, &mut out);
    assert_eq!(out[0], 1.0, "0.5 × 2.0");
    assert_eq!(out[1], -2.0, "-1.0 × 2.0");
    assert_eq!(out[2], 4.0, "2.0 × 2.0");
    for (i, v) in out.iter().enumerate().skip(3) {
        assert_eq!(*v, 0.0, "element {i} is zero");
    }
}

#[test]
fn bf16_mirror() {
    assert_eq!(bf16_to_f32(0x3F80), 1.0);
    assert_eq!(bf16_to_f32(0x4000), 2.0);
    assert_eq!(bf16_to_f32(0x0000), 0.0);
    assert!(bf16_to_f32(0x7FC0).is_nan(), "NaN bits stay NaN");
    assert_eq!(bf16_to_f32(0xBF80), -1.0);
    // LE byte pairs: [0x00, 0x3F] → 0x3F00 → 0.5.
    let v = bf16_bytes_to_f32(&[0x00, 0x3F, 0x00, 0x40]);
    assert_eq!(v, vec![0.5, 2.0]);
}

#[test]
fn quantize_nvfp4_roundtrip() {
    let n = 128;
    let k = 64;
    let mut w = vec![0.0f32; n * k];
    let mut seed: u64 = 0x1234_5678_9abc_def0;
    for v in &mut w {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((seed >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
        *v = u * 0.25;
    }
    let q = phonon_codecs::quantize_nvfp4_f32(&w, n, k);
    assert_eq!(q.codes.len(), n * (k / 2));
    assert_eq!(q.scales_tiled.len(), 128 * 4);
    assert!(q.scale2.is_finite() && q.scale2 > 0.0);
    let mut dq = vec![0.0f32; n * k];
    phonon_codecs::dequant(
        &phonon_codecs::Nvfp4View {
            codes: &q.codes,
            scales_tiled: &q.scales_tiled,
            n,
            k16: k / 16,
            scale2: q.scale2,
        },
        &mut dq,
    );
    let mut dot = 0.0f64;
    let mut nw = 0.0f64;
    let mut nd = 0.0f64;
    for (&a, &b) in w.iter().zip(dq.iter()) {
        assert!(b.is_finite());
        dot += (a as f64) * (b as f64);
        nw += (a as f64) * (a as f64);
        nd += (b as f64) * (b as f64);
    }
    let cos = dot / (nw.sqrt() * nd.sqrt());
    assert!(cos > 0.995, "NVFP4 roundtrip cosine too low: {cos}");
    // All-zero matrix edge case
    let z = phonon_codecs::quantize_nvfp4_f32(&vec![0.0f32; 16 * 16], 16, 16);
    assert!(z.codes.iter().all(|&b| b == 0));
}

#[test]
fn int8_row_roundtrip() {
    let rows = 5;
    let cols = 19; // non-multiple of 16 to test 16B scale alignment
    let mut w = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let v = ((r * 31 + c * 17) as f32 * 0.13).sin() * (r as f32 + 0.5);
            w.push(v);
        }
    }
    let bytes = phonon_codecs::quantize_int8_row_f32(&w, rows, cols);
    assert_eq!(bytes.len(), phonon_codecs::int8_row_byte_len(rows, cols));
    assert_eq!(phonon_codecs::int8_row_scales_offset(rows, cols) % 16, 0);
    let deq = phonon_codecs::dequant_int8_row(&bytes, rows, cols);
    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&a, &b) in w.iter().zip(deq.iter()) {
        err_sq += ((a - b) as f64).powi(2);
        ref_sq += (a as f64).powi(2);
    }
    let rel_rms = (err_sq / ref_sq).sqrt();
    assert!(rel_rms < 0.015, "int8_row rel_rms too high: {rel_rms}");
}

#[test]
fn fp8_row_roundtrip() {
    let rows = 4;
    let cols = 64;
    let mut w = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let v = if c == 0 {
                10.0
            } else {
                ((r * 13 + c * 7) as f32 * 0.21).sin() * 0.1
            };
            w.push(v);
        }
    }
    let bytes = phonon_codecs::quantize_fp8_row_f32(&w, rows, cols);
    assert_eq!(bytes.len(), phonon_codecs::fp8_row_byte_len(rows, cols));
    let deq = phonon_codecs::dequant_fp8_row(&bytes, rows, cols);
    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&a, &b) in w.iter().zip(deq.iter()) {
        err_sq += ((a - b) as f64).powi(2);
        ref_sq += (a as f64).powi(2);
    }
    let rel_rms = (err_sq / ref_sq).sqrt();
    assert!(rel_rms < 0.04, "fp8_row rel_rms too high: {rel_rms}");
}

#[test]
fn iq4_nl_roundtrip() {
    let cols = 128;
    let mut fp8 = vec![0u8; cols];
    let mut orig = vec![0.0f32; cols];
    for i in 0..cols {
        let v = ((i as f32) * 0.37).sin() * 1.5;
        fp8[i] = phonon_codecs::f32_to_e4m3(v);
        orig[i] = phonon_codecs::e4m3_to_f32(fp8[i]);
    }
    let mut packed = vec![0u8; phonon_codecs::iq4_nl_row_bytes(cols)];
    phonon_codecs::quantize_iq4_nl_row_from_e4m3(&fp8, &mut packed);
    assert_eq!(packed.len(), 72);
    let mut deq = vec![0.0f32; cols];
    phonon_codecs::iq4_nl_dequant_row(&packed, &mut deq, 1.0);
    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&a, &b) in orig.iter().zip(deq.iter()) {
        err_sq += ((a - b) as f64).powi(2);
        ref_sq += (a as f64).powi(2);
    }
    let rel_rms = (err_sq / ref_sq).sqrt();
    assert!(rel_rms < 0.12, "iq4_nl rel_rms too high: {rel_rms}");
}
