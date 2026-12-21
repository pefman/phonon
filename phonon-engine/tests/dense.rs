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


#[test]
fn hc_mix_and_combine_gpu_match_cpu() {
    if !phonon_kernels::has_cuda() {
        return;
    }
    let hc = 4usize;
    let hidden = 64usize;
    let hdim = hc * hidden;
    let lowrank = 32usize;
    let eps = 1e-6f32;

    let to_bf16_bytes = |vals: &[f32]| -> (Vec<u8>, Vec<f32>) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        let mut round = Vec::with_capacity(vals.len());
        for &v in vals {
            let b = ((v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1))) >> 16) as u16;
            bytes.extend_from_slice(&b.to_le_bytes());
            round.push(phonon_codecs::bf16_to_f32(b));
        }
        (bytes, round)
    };

    let (wn_b, wn_f) = to_bf16_bytes(&(0..hdim).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect::<Vec<_>>());
    let (wd_b, wd_f) = to_bf16_bytes(&(0..lowrank * hdim).map(|i| ((i % 23) as f32 - 11.0) * 0.02).collect::<Vec<_>>());
    let (wu_b, wu_f) = to_bf16_bytes(&(0..hdim * lowrank).map(|i| ((i % 19) as f32 - 9.0) * 0.02).collect::<Vec<_>>());
    let (wi_b, wi_f) = to_bf16_bytes(&(0..hc * hdim).map(|i| ((i % 13) as f32 - 6.0) * 0.03).collect::<Vec<_>>());

    let d_wn = phonon_kernels::upload_bytes(&wn_b).unwrap();
    let d_wd = phonon_kernels::upload_bytes(&wd_b).unwrap();
    let d_wu = phonon_kernels::upload_bytes(&wu_b).unwrap();
    let d_wi = phonon_kernels::upload_bytes(&wi_b).unwrap();
    let mut ws = phonon_engine::dense::HcWorkspace::new(hc, hidden, lowrank, 16).unwrap();

    for &t in &[1usize, 5usize] {
        let hyper_in: Vec<f32> = (0..t * hdim).map(|i| ((i % 29) as f32 - 14.0) * 0.1).collect();
        let block_out: Vec<f32> = (0..t * hidden).map(|i| ((i % 31) as f32 - 15.0) * 0.1).collect();

        let (cpu_mix, cpu_norm) = phonon_engine::dense::hc_mix_cpu(&hyper_in, &wn_f, &wd_f, &wu_f, t, hc, hidden, lowrank, eps);
        let (gpu_mix, gpu_norm) = ws.hc_mix_gpu(&hyper_in, &d_wn, &d_wd, &d_wu, t, eps).unwrap();

        let rel = |a: &[f32], b: &[f32]| -> f32 {
            let num: f64 = a.iter().zip(b).map(|(&x, &y)| ((x - y) as f64).powi(2)).sum();
            let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
            (num / den.max(1e-12)).sqrt() as f32
        };
        assert!(rel(&gpu_mix, &cpu_mix) <= 1e-5, "hc_mix T={t} mismatch");
        assert!(rel(&gpu_norm, &cpu_norm) <= 1e-5, "hc_norm T={t} mismatch");

        let cpu_comb = phonon_engine::dense::hc_combine_cpu(&hyper_in, &cpu_norm, &block_out, &wi_f, t, hc, hidden);
        let gpu_comb = ws.hc_combine_gpu(&hyper_in, &gpu_norm, &block_out, &d_wi, t).unwrap();
        assert!(rel(&gpu_comb, &cpu_comb) <= 1e-5, "hc_combine T={t} mismatch");
    }
}

#[test]
fn router_topk_softmax_and_chaining_ops_gpu_match_cpu() {
    if !phonon_kernels::has_cuda() {
        return;
    }
    use phonon_engine::moe::topk_softmax;
    let t = 8usize;
    let ne = 256usize;
    let tk = 8usize;
    let logits: Vec<f32> = (0..t * ne).map(|i| ((i * 53 % 200) as f32 - 100.0) * 0.05).collect();
    let stream = phonon_kernels::create_stream().unwrap();
    let l_dev = phonon_kernels::upload_f32(&logits).unwrap();
    let mut ids_dev = phonon_kernels::alloc_bytes(t * tk * 4).unwrap();
    let mut w_dev = phonon_kernels::alloc_bytes(t * tk * 4).unwrap();
    phonon_kernels::router_topk_softmax_dev(&l_dev, &mut ids_dev, &mut w_dev, t, ne, tk, true, &stream).unwrap();
    phonon_kernels::stream_sync(&stream).unwrap();
    let mut ids_gpu = vec![0u8; t * tk * 4];
    phonon_kernels::download_bytes(&ids_dev, &mut ids_gpu).unwrap();
    let ids_u32: Vec<u32> = ids_gpu.chunks_exact(4).map(|c| u32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
    let mut w_gpu = vec![0.0f32; t * tk];
    phonon_kernels::download_f32(&w_dev, &mut w_gpu).unwrap();
    for tok in 0..t {
        let (c_ids, c_w) = topk_softmax(&logits[tok*ne..(tok+1)*ne], tk, true);
        assert_eq!(&ids_u32[tok*tk..(tok+1)*tk], &c_ids[..], "tok {tok} ids mismatch");
        for k in 0..tk {
            assert!((w_gpu[tok*tk + k] - c_w[k]).abs() < 1e-6, "tok {tok} k {k} weight mismatch");
        }
    }
}

#[test]
fn linear_bf16_warp_and_cublas_parity() {
    if !phonon_kernels::has_cuda() {
        return;
    }
    use phonon_engine::dense::linear_bf16_cpu;
    for &(m, n, k) in &[(1usize, 64usize, 2048usize), (5, 32, 2048), (11, 64, 512), (32, 128, 2048)] {
        let a: Vec<f32> = (0..m * k).map(|i| ((i * 31 % 100) as f32 - 50.0) * 0.01).collect();
        let w_f32: Vec<f32> = (0..n * k).map(|i| ((i * 17 % 100) as f32 - 50.0) * 0.01).collect();
        let mut w_bf16 = Vec::with_capacity(n * k * 2);
        for &v in &w_f32 {
            let bits = (v.to_bits() >> 16) as u16;
            w_bf16.extend_from_slice(&bits.to_le_bytes());
        }
        let c_cpu = linear_bf16_cpu(&a, &w_bf16, m, n, k);
        let a_dev = phonon_kernels::upload_f32(&a).unwrap();
        let w_dev = phonon_kernels::upload_bytes(&w_bf16).unwrap();
        let mut c_dev = phonon_kernels::alloc_bytes(m * n * 4).unwrap();
        let st = phonon_kernels::create_stream().unwrap();
        phonon_kernels::linear_bf16_w_dev_async(&a_dev, &w_dev, &mut c_dev, m, n, k, &st).unwrap();
        phonon_kernels::stream_sync(&st).unwrap();
        let mut c_gpu = vec![0.0f32; m * n];
        phonon_kernels::download_f32(&c_dev, &mut c_gpu).unwrap();
        let mut dsq = 0.0f64;
        let mut rsq = 0.0f64;
        for (x, y) in c_cpu.iter().zip(c_gpu.iter()) {
            let d = (*x - *y) as f64;
            dsq += d * d;
            rsq += (*x as f64) * (*x as f64);
        }
        let rel = (dsq / rsq.max(1e-12)).sqrt();
        eprintln!("linear_bf16 ({m}x{n}x{k}): rel_l2={rel:.6e}");
        let limit = if m >= 16 { 5e-3 } else { 1e-5 };
        assert!(rel < limit, "({m}x{n}x{k}) rel_l2={rel} >= {limit}");
    }
}
