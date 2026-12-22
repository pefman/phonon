// Reference loops index several parallel arrays by design.
#![allow(clippy::needless_range_loop)]
use phonon_codecs::{e2m1, e4m3_to_f32, tile_scales};
use phonon_engine::experts::{
    ActQuant, f32_to_e2m1, f32_to_e4m3, quantize_activation, w4a4_expert_cpu, w4a4_expert_gpu,
};

#[test]
fn w4a4_oracle_hand_computed() {
    // n = 2, K = 16 (k16 = 1).
    // Act nibbles: all 2 (= 1.0f32), act scale = 0x38 (= 1.0f32), input_scale = 0.25.
    // Row 0 weight nibbles: all 4 (= 2.0f32), weight scale = 0x40 (= 2.0f32).
    // Row 1 weight nibbles: alternating 0x3 (1.5) and 0xB (-1.5) -> dot = 0.0.
    // scale2 = 0.5.
    let q = ActQuant {
        codes: vec![0x22u8; 8],
        scales: vec![0x38u8; 1],
        k16: 1,
        input_scale: 0.25,
    };
    let mut w_codes = vec![0x44u8; 8];
    w_codes.extend_from_slice(&[0xB3u8; 8]); // low=3 (+1.5), high=11 (-1.5)
    let w_scales_raw = vec![0x40u8, 0x38u8]; // 2.0, 1.0
    let w_scales_tiled = tile_scales(&w_scales_raw, 2, 1);

    let y = w4a4_expert_cpu(&q, &w_codes, &w_scales_tiled, 2, 1, 0.5);
    // Row 0: 16 * (1.0 * 2.0) * (1.0 * 2.0) * (0.25 * 0.5) = 32 * 2 * 0.125 = 8.0
    assert!((y[0] - 8.0).abs() < 1e-6, "got {}", y[0]);
    assert!(y[1].abs() < 1e-6, "got {}", y[1]);
}

#[test]
fn w4a4_quantize_activation_groups() {
    // Hand-checkable 16-element group with exact E2M1 values and input_scale = 1.0/6.0.
    let mut x = [0.0f32; 16];
    for i in 0..16 {
        x[i] = ((i as f32) - 7.5) * 0.5; // range [-3.75, +3.75]
    }
    let input_scale = 0.01f32;
    let q = quantize_activation(&x, input_scale);
    assert_eq!(q.k16, 1);

    // Dequantize and check round-trip error bound.
    let sa = e4m3_to_f32(q.scales[0]) * input_scale;
    for i in 0..16 {
        let byte = q.codes[i / 2];
        let nib = if i % 2 == 0 {
            byte & 0x0F
        } else {
            (byte >> 4) & 0x0F
        };
        let dq = e2m1(nib) * sa;
        let err = (dq - x[i]).abs();
        // Max E2M1 step is 2.0 (between 4 and 6), half-step = 1.0 * sa.
        assert!(
            err <= 1.05 * sa,
            "idx {i}: x={} dq={} err={} sa={}",
            x[i],
            dq,
            err,
            sa
        );
    }

    // Spot-check f32_to_e4m3 and f32_to_e2m1 exactness.
    assert_eq!(e4m3_to_f32(f32_to_e4m3(1.0)), 1.0);
    assert_eq!(e4m3_to_f32(f32_to_e4m3(448.0)), 448.0);
    assert_eq!(e4m3_to_f32(f32_to_e4m3(1000.0)), 448.0);
    assert_eq!(e2m1(f32_to_e2m1(-6.0)), -6.0);
    assert_eq!(e2m1(f32_to_e2m1(1.5)), 1.5);
}

#[test]
fn w4a4_gpu_oracle_parity() {
    // Test both canonical Qwen4 expert shapes: gate/up (K=2048, k16=128) and down (K=512, k16=32).
    for &(n, k16) in &[(16usize, 128usize), (16usize, 32usize)] {
        let k = k16 * 16;
        let mut x = vec![0.0f32; k];
        for i in 0..k {
            x[i] = ((i * 37 % 101) as f32 - 50.0) * 0.03;
        }
        let input_scale = 0.002f32;
        let scale2 = 0.0003f32;
        let q = quantize_activation(&x, input_scale);

        let mut w_codes = vec![0u8; n * k16 * 8];
        for (i, b) in w_codes.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xFF) as u8;
        }
        let mut w_scales_raw = vec![0u8; n * k16];
        for (i, s) in w_scales_raw.iter_mut().enumerate() {
            // Valid positive finite E4M3 scales in [0.125, 16.0]
            *s = (0x20 + ((i * 13) % 48)) as u8;
        }
        let w_scales_tiled = tile_scales(&w_scales_raw, n, k16);

        let cpu = w4a4_expert_cpu(&q, &w_codes, &w_scales_tiled, n, k16, scale2);
        let gpu = w4a4_expert_gpu(&q, &w_codes, &w_scales_tiled, n, k16, scale2)
            .expect("w4a4_expert_gpu");

        for r in 0..n {
            let diff = (cpu[r] - gpu[r]).abs();
            let tol = 1e-4 * cpu[r].abs().max(1e-3);
            assert!(
                diff <= tol,
                "shape ({n},{k16}) row {r}: cpu={} gpu={} diff={diff}",
                cpu[r],
                gpu[r]
            );
        }
    }
}
