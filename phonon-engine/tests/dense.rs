use phonon_engine::dense::{
    gemma_rmsnorm_cpu, gemma_rmsnorm_gpu, gemm_f32_cpu, gemm_f32_gpu, grouped_gemma_rmsnorm_cpu,
    hc_combine_cpu, hc_mix_cpu, linear_bf16_cpu, linear_bf16_gpu_dev, rope_partial_mrope_cpu,
    silu_and_mul_cpu, silu_and_mul_gpu,
};

#[test]
fn dense_rmsnorm_hand_computed() {
    // x = [1, 1, 1, 1, 1, 1, 1, 1], mean_sq = 1, inv_rms = 1 / sqrt(1 + 1e-6)
    // w = [0, 1, 0, 1, 0, 1, 0, 1] -> (1 + w) = [1, 2, 1, 2, ...]
    let x = vec![1.0f32; 8];
    let w = vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let cpu = gemma_rmsnorm_cpu(&x, &w, 1, 8, 1e-6);
    let gpu = gemma_rmsnorm_gpu(&x, &w, 1, 8, 1e-6).unwrap();
    for i in 0..8 {
        let want = (1.0 + w[i]) / (1.0f32 + 1e-6).sqrt();
        assert!((cpu[i] - want).abs() < 1e-5);
        assert!((gpu[i] - cpu[i]).abs() < 1e-5);
    }
}

#[test]
fn dense_rope_partial_mrope_hand_computed() {
    // 1 head, head_dim = 8, partial = 0.5 -> rotary_dim = 4, half = 2.
    // Position 0 -> identity; Position 1 -> rotates first 4 dims, leaves dims 4..8 untouched.
    let mut x = vec![
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, // pos 0
        1.0, 0.0, 0.0, 1.0, 9.0, 10.0, 11.0, 12.0, // pos 1
    ];
    let orig = x.clone();
    rope_partial_mrope_cpu(&mut x, 2, 1, 8, &[[0, 0, 0], [1, 1, 1]], 0.5, 10000.0, [1, 1, 0], true);

    // pos 0 unchanged
    for i in 0..8 {
        assert!((x[i] - orig[i]).abs() < 1e-6);
    }
    // pos 1: dims 4..8 untouched
    for i in 4..8 {
        assert_eq!(x[8 + i], orig[8 + i]);
    }
    // pos 1: pair 0 (idx 0 & 2): inv_freq[0] = 1.0 -> cos(1), sin(1)
    assert!((x[8 + 0] - 1.0f32.cos()).abs() < 1e-5);
    assert!((x[8 + 2] - 1.0f32.sin()).abs() < 1e-5);
}

#[test]
fn dense_gemm_and_silu_parity() {
    let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
    let b = vec![1.0, 0.0, -1.0, 2.0, 1.0, 0.0]; // 2x3 (B^T is 3x2)
    let cpu = gemm_f32_cpu(&a, &b, 2, 2, 3);
    let gpu = gemm_f32_gpu(&a, &b, 2, 2, 3).unwrap();
    // Row 0: [1-3, 2+2] = [-2, 4]; Row 1: [4-6, 8+5] = [-2, 13]
    assert_eq!(cpu, vec![-2.0, 4.0, -2.0, 13.0]);
    for i in 0..4 {
        assert!((gpu[i] - cpu[i]).abs() < 1e-4);
    }

    let gate = vec![-2.0, -0.5, 0.0, 1.5];
    let up = vec![1.0, 2.0, 3.0, 4.0];
    let s_cpu = silu_and_mul_cpu(&gate, &up);
    let s_gpu = silu_and_mul_gpu(&gate, &up).unwrap();
    for i in 0..4 {
        assert!((s_cpu[i] - s_gpu[i]).abs() < 1e-5);
    }
}

#[test]
fn dense_hc_mix_and_combine_hand_computed() {
    // 4 streams, hidden = 2, lowrank = 2, all weights zero ->
    // hc_norm_w = 0 -> (1+0)=1; mix_down = 0 -> silu(0)=0; mix_up = 0 -> sigmoid(0)=0.5;
    // mixed = mean_s(0.5 * normed_s); block_inject = 0 -> 2*sigmoid(0) = 1.0 -> out = hyper_input + block_out.
    let hyper_input = vec![1.0f32; 8];
    let hc_norm_w = vec![0.0f32; 8];
    let mix_down = vec![0.0f32; 2 * 8];
    let mix_up = vec![0.0f32; 8 * 2];
    let block_inj = vec![0.0f32; 4 * 8];

    let (mixed, normed) = hc_mix_cpu(&hyper_input, &hc_norm_w, &mix_down, &mix_up, 1, 4, 2, 2, 1e-6);
    assert_eq!(mixed.len(), 2);
    assert_eq!(normed.len(), 8);
    // normed is ~1.0, gate is 0.5 -> mixed ~ 0.5
    assert!((mixed[0] - 0.5).abs() < 1e-4);
    assert!((mixed[1] - 0.5).abs() < 1e-4);

    let grouped = grouped_gemma_rmsnorm_cpu(&hyper_input, &hc_norm_w, 1, 8, 2, 1e-6);
    assert_eq!(grouped, normed);

    let block_out = vec![3.0, -2.0];
    let combined = hc_combine_cpu(&hyper_input, &normed, &block_out, &block_inj, 1, 4, 2);
    for s in 0..4 {
        assert!((combined[s * 2] - 4.0).abs() < 1e-5);
        assert!((combined[s * 2 + 1] - (-1.0)).abs() < 1e-5);
    }
}

#[test]
fn dense_linear_bf16_gpu_dev_parity() {
    if !phonon_kernels::has_cuda() {
        return;
    }
    let (m, n, k) = (2usize, 16usize, 64usize);
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
    // Build BF16 bytes from simple exact-in-bf16 floats (multiples of 0.25)
    let mut b_bytes = Vec::with_capacity(n * k * 2);
    for i in 0..n * k {
        let v = ((i % 9) as f32 - 4.0) * 0.25;
        let bf16 = (v.to_bits() >> 16) as u16;
        b_bytes.extend_from_slice(&bf16.to_le_bytes());
    }
    let cpu = linear_bf16_cpu(&a, &b_bytes, m, n, k);
    let b_dev = phonon_kernels::upload_bytes(&b_bytes).unwrap();
    let gpu = linear_bf16_gpu_dev(&a, &b_dev, m, n, k).unwrap();
    for i in 0..m * n {
        assert!((cpu[i] - gpu[i]).abs() < 1e-4, "idx {i}: cpu={} gpu={}", cpu[i], gpu[i]);
    }
}
