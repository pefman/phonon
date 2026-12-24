use phonon_engine::dense::{
    gemm_f32_cpu, gemm_f32_gpu, gemma_rmsnorm_cpu, gemma_rmsnorm_gpu, grouped_gemma_rmsnorm_cpu,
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
    rope_partial_mrope_cpu(
        &mut x,
        2,
        1,
        8,
        &[[0, 0, 0], [1, 1, 1]],
        0.5,
        10000.0,
        [1, 1, 0],
        true,
    );

    // pos 0 unchanged
    for i in 0..8 {
        assert!((x[i] - orig[i]).abs() < 1e-6);
    }
    // pos 1: dims 4..8 untouched
    for i in 4..8 {
        assert_eq!(x[8 + i], orig[8 + i]);
    }
    // pos 1: pair 0 (idx 0 & 2): inv_freq[0] = 1.0 -> cos(1), sin(1)
    assert!((x[8] - 1.0f32.cos()).abs() < 1e-5);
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

    let (mixed, normed) = hc_mix_cpu(
        &hyper_input,
        &hc_norm_w,
        &mix_down,
        &mix_up,
        1,
        4,
        2,
        2,
        1e-6,
    );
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
        assert!(
            (cpu[i] - gpu[i]).abs() < 1e-4,
            "idx {i}: cpu={} gpu={}",
            cpu[i],
            gpu[i]
        );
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

    let (wn_b, wn_f) = to_bf16_bytes(
        &(0..hdim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect::<Vec<_>>(),
    );
    let (wd_b, wd_f) = to_bf16_bytes(
        &(0..lowrank * hdim)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.02)
            .collect::<Vec<_>>(),
    );
    let (wu_b, wu_f) = to_bf16_bytes(
        &(0..hdim * lowrank)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.02)
            .collect::<Vec<_>>(),
    );
    let (wi_b, wi_f) = to_bf16_bytes(
        &(0..hc * hdim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.03)
            .collect::<Vec<_>>(),
    );

    let d_wn = phonon_kernels::upload_bytes(&wn_b).unwrap();
    let d_wd = phonon_kernels::upload_bytes(&wd_b).unwrap();
    let d_wu = phonon_kernels::upload_bytes(&wu_b).unwrap();
    let d_wi = phonon_kernels::upload_bytes(&wi_b).unwrap();
    let mut ws = phonon_engine::dense::HcWorkspace::new(hc, hidden, lowrank, 16).unwrap();

    for &t in &[1usize, 5usize] {
        let hyper_in: Vec<f32> = (0..t * hdim)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.1)
            .collect();
        let block_out: Vec<f32> = (0..t * hidden)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.1)
            .collect();

        let (cpu_mix, cpu_norm) = phonon_engine::dense::hc_mix_cpu(
            &hyper_in, &wn_f, &wd_f, &wu_f, t, hc, hidden, lowrank, eps,
        );
        let (gpu_mix, gpu_norm) = ws
            .hc_mix_gpu(&hyper_in, &d_wn, &d_wd, &d_wu, t, eps)
            .unwrap();

        let rel = |a: &[f32], b: &[f32]| -> f32 {
            let num: f64 = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| ((x - y) as f64).powi(2))
                .sum();
            let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
            (num / den.max(1e-12)).sqrt() as f32
        };
        assert!(rel(&gpu_mix, &cpu_mix) <= 1e-5, "hc_mix T={t} mismatch");
        assert!(rel(&gpu_norm, &cpu_norm) <= 1e-5, "hc_norm T={t} mismatch");

        let cpu_comb = phonon_engine::dense::hc_combine_cpu(
            &hyper_in, &cpu_norm, &block_out, &wi_f, t, hc, hidden,
        );
        let gpu_comb = ws
            .hc_combine_gpu(&hyper_in, &gpu_norm, &block_out, &d_wi, t)
            .unwrap();
        assert!(
            rel(&gpu_comb, &cpu_comb) <= 1e-5,
            "hc_combine T={t} mismatch"
        );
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
    let logits: Vec<f32> = (0..t * ne)
        .map(|i| ((i * 53 % 200) as f32 - 100.0) * 0.05)
        .collect();
    let stream = phonon_kernels::create_stream().unwrap();
    let l_dev = phonon_kernels::upload_f32(&logits).unwrap();
    let mut ids_dev = phonon_kernels::alloc_bytes(t * tk * 4).unwrap();
    let mut w_dev = phonon_kernels::alloc_bytes(t * tk * 4).unwrap();
    phonon_kernels::router_topk_softmax_dev(
        &l_dev,
        &mut ids_dev,
        &mut w_dev,
        t,
        ne,
        tk,
        true,
        &stream,
    )
    .unwrap();
    phonon_kernels::stream_sync(&stream).unwrap();
    let mut ids_gpu = vec![0u8; t * tk * 4];
    phonon_kernels::download_bytes(&ids_dev, &mut ids_gpu).unwrap();
    let ids_u32: Vec<u32> = ids_gpu
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut w_gpu = vec![0.0f32; t * tk];
    phonon_kernels::download_f32(&w_dev, &mut w_gpu).unwrap();
    for tok in 0..t {
        let (c_ids, c_w) = topk_softmax(&logits[tok * ne..(tok + 1) * ne], tk, true);
        assert_eq!(
            &ids_u32[tok * tk..(tok + 1) * tk],
            &c_ids[..],
            "tok {tok} ids mismatch"
        );
        for k in 0..tk {
            assert!(
                (w_gpu[tok * tk + k] - c_w[k]).abs() < 1e-6,
                "tok {tok} k {k} weight mismatch"
            );
        }
    }
}

#[test]
fn linear_bf16_warp_and_cublas_parity() {
    if !phonon_kernels::has_cuda() {
        return;
    }
    use phonon_engine::dense::linear_bf16_cpu;
    for &(m, n, k) in &[
        (1usize, 64usize, 2048usize),
        (5, 32, 2048),
        (11, 64, 512),
        (32, 128, 2048),
    ] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 31 % 100) as f32 - 50.0) * 0.01)
            .collect();
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| ((i * 17 % 100) as f32 - 50.0) * 0.01)
            .collect();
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

#[test]
fn qwen4_dims_hc_mix_combine_and_shared_expert_fusion_match_cpu() {
    if !phonon_kernels::has_cuda() {
        return;
    }
    let hc = 4usize;
    let hidden = 2048usize;
    let hdim = hc * hidden;
    let lowrank = 256usize;
    let inter = 512usize;
    let eps = 1e-6f32;

    let to_bf16 = |vals: &[f32]| -> (Vec<u8>, Vec<f32>) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        let mut round = Vec::with_capacity(vals.len());
        for &v in vals {
            let b = ((v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1))) >> 16) as u16;
            bytes.extend_from_slice(&b.to_le_bytes());
            round.push(phonon_codecs::bf16_to_f32(b));
        }
        (bytes, round)
    };
    let rel = |a: &[f32], b: &[f32]| -> f64 {
        let num: f64 = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| ((x - y) as f64).powi(2))
            .sum();
        let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
        (num / den.max(1e-12)).sqrt()
    };

    let (wn_b, wn_f) = to_bf16(
        &(0..hdim)
            .map(|i| ((i * 17 % 31) as f32 - 15.0) * 0.03)
            .collect::<Vec<_>>(),
    );
    let (wd_b, wd_f) = to_bf16(
        &(0..lowrank * hdim)
            .map(|i| ((i * 23 % 29) as f32 - 14.0) * 0.01)
            .collect::<Vec<_>>(),
    );
    let (wu_b, wu_f) = to_bf16(
        &(0..hdim * lowrank)
            .map(|i| ((i * 19 % 27) as f32 - 13.0) * 0.01)
            .collect::<Vec<_>>(),
    );
    let (wi_b, wi_f) = to_bf16(
        &(0..hc * hdim)
            .map(|i| ((i * 13 % 25) as f32 - 12.0) * 0.01)
            .collect::<Vec<_>>(),
    );
    let (sg_b, sg_f) = to_bf16(
        &(0..inter * hidden)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.01)
            .collect::<Vec<_>>(),
    );
    let (su_b, su_f) = to_bf16(
        &(0..inter * hidden)
            .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.01)
            .collect::<Vec<_>>(),
    );
    let (ss_b, ss_f) = to_bf16(
        &(0..hidden)
            .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.02)
            .collect::<Vec<_>>(),
    );

    let d_wn = phonon_kernels::upload_bytes(&wn_b).unwrap();
    let d_wd = phonon_kernels::upload_bytes(&wd_b).unwrap();
    let d_wu = phonon_kernels::upload_bytes(&wu_b).unwrap();
    let d_wi = phonon_kernels::upload_bytes(&wi_b).unwrap();
    let d_sg = phonon_kernels::upload_bytes(&sg_b).unwrap();
    let d_su = phonon_kernels::upload_bytes(&su_b).unwrap();
    let d_ss = phonon_kernels::upload_bytes(&ss_b).unwrap();

    let mut ws = phonon_engine::dense::HcWorkspace::new(hc, hidden, lowrank, 16).unwrap();
    let st = phonon_kernels::create_stream().unwrap();

    for &t in &[1usize, 5usize, 11usize] {
        let hyper_in: Vec<f32> = (0..t * hdim)
            .map(|i| ((i * 29 % 41) as f32 - 20.0) * 0.05)
            .collect();
        let block_out: Vec<f32> = (0..t * hidden)
            .map(|i| ((i * 31 % 43) as f32 - 21.0) * 0.05)
            .collect();
        let shared_down: Vec<f32> = (0..t * hidden)
            .map(|i| ((i * 37 % 47) as f32 - 23.0) * 0.05)
            .collect();
        let shared_gate: Vec<f32> = (0..t).map(|i| (i as f32 - 2.0) * 0.3).collect();

        // 1. hc_mix
        let (cpu_mix, cpu_norm) = phonon_engine::dense::hc_mix_cpu(
            &hyper_in, &wn_f, &wd_f, &wu_f, t, hc, hidden, lowrank, eps,
        );
        let (gpu_mix, gpu_norm) = ws
            .hc_mix_gpu(&hyper_in, &d_wn, &d_wd, &d_wu, t, eps)
            .unwrap();
        let r_mix = rel(&gpu_mix, &cpu_mix);
        let r_norm = rel(&gpu_norm, &cpu_norm);
        eprintln!("T={t}: hc_mix rel_l2={r_mix:.3e}, hc_norm rel_l2={r_norm:.3e}");
        assert!(r_mix <= 1e-5, "hc_mix T={t} rel_l2={r_mix}");
        assert!(r_norm <= 1e-5, "hc_norm T={t} rel_l2={r_norm}");

        // 2. hc_combine
        let cpu_comb = phonon_engine::dense::hc_combine_cpu(
            &hyper_in, &cpu_norm, &block_out, &wi_f, t, hc, hidden,
        );
        let gpu_comb = ws
            .hc_combine_gpu(&hyper_in, &gpu_norm, &block_out, &d_wi, t)
            .unwrap();
        let r_comb = rel(&gpu_comb, &cpu_comb);
        eprintln!("T={t}: hc_combine rel_l2={r_comb:.3e}");
        assert!(r_comb <= 1e-5, "hc_combine T={t} rel_l2={r_comb}");

        // 3. fused shared_add + hc_combine
        let mut bo_added = block_out.clone();
        for tok in 0..t {
            let g = 1.0f32 / (1.0f32 + (-shared_gate[tok]).exp());
            for h in 0..hidden {
                bo_added[tok * hidden + h] += g * shared_down[tok * hidden + h];
            }
        }
        let cpu_scomb = phonon_engine::dense::hc_combine_cpu(
            &hyper_in, &cpu_norm, &bo_added, &wi_f, t, hc, hidden,
        );
        let d_hi = phonon_kernels::upload_f32(&hyper_in).unwrap();
        let d_nd = phonon_kernels::upload_f32(&gpu_norm).unwrap();
        let mut d_bo = phonon_kernels::upload_f32(&block_out).unwrap();
        let d_sd = phonon_kernels::upload_f32(&shared_down).unwrap();
        let d_sgate = phonon_kernels::upload_f32(&shared_gate).unwrap();
        let mut d_out = phonon_kernels::alloc_bytes(t * hdim * 4).unwrap();
        ws.shared_add_hc_combine_dev(
            &d_hi, &d_nd, &mut d_bo, &d_sd, &d_sgate, &d_wi, &mut d_out, t, &st,
        )
        .unwrap();
        phonon_kernels::stream_sync(&st).unwrap();
        let mut gpu_scomb = vec![0.0f32; t * hdim];
        phonon_kernels::download_f32(&d_out, &mut gpu_scomb).unwrap();
        let r_scomb = rel(&gpu_scomb, &cpu_scomb);
        eprintln!("T={t}: shared_add_hc_combine rel_l2={r_scomb:.3e}");
        assert!(
            r_scomb <= 1e-5,
            "shared_add_hc_combine T={t} rel_l2={r_scomb}"
        );

        // 4. fused shared_expert gate+up+silu+sgate
        let d_x = phonon_kernels::upload_f32(&gpu_mix).unwrap();
        let mut d_mid = phonon_kernels::alloc_bytes(t * inter * 4).unwrap();
        let mut d_so = phonon_kernels::alloc_bytes(t * 4).unwrap();
        phonon_kernels::shared_expert_gate_up_silu_sgate_dev(
            &d_x, &d_sg, &d_su, &d_ss, &mut d_mid, &mut d_so, t, inter, hidden, &st,
        )
        .unwrap();
        phonon_kernels::stream_sync(&st).unwrap();
        let mut gpu_mid = vec![0.0f32; t * inter];
        let mut gpu_so = vec![0.0f32; t];
        phonon_kernels::download_f32(&d_mid, &mut gpu_mid).unwrap();
        phonon_kernels::download_f32(&d_so, &mut gpu_so).unwrap();

        let cpu_g = phonon_engine::dense::gemm_f32_cpu(&gpu_mix, &sg_f, t, inter, hidden);
        let cpu_u = phonon_engine::dense::gemm_f32_cpu(&gpu_mix, &su_f, t, inter, hidden);
        let cpu_mid: Vec<f32> = cpu_g
            .iter()
            .zip(cpu_u.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let cpu_so = phonon_engine::dense::gemm_f32_cpu(&gpu_mix, &ss_f, t, 1, hidden);
        let r_mid = rel(&gpu_mid, &cpu_mid);
        let r_so = rel(&gpu_so, &cpu_so);
        eprintln!("T={t}: shared_expert mid rel_l2={r_mid:.3e}, sgate rel_l2={r_so:.3e}");
        assert!(r_mid <= 1e-5, "shared_expert mid T={t} rel_l2={r_mid}");
        assert!(r_so <= 1e-5, "shared_expert sgate T={t} rel_l2={r_so}");
    }
}

#[test]
fn int8_row_mma_bf16_verify_parity() {
    let st = phonon_kernels::create_stream().unwrap();
    let k = 2048usize;
    let n = 512usize;
    let inter = 512usize;
    let vocab = 2048usize;

    // Deterministic pseudo-random helper
    let mut seed: u64 = 0x1234_5678_9abc_def0;
    let mut next_f32 = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 2.0
    };
    let make_int8_blob = |rows: usize, cols: usize, next_f32: &mut dyn FnMut() -> f32| -> (phonon_kernels::DeviceBuf, usize, Vec<f32>) {
        let mut codes = vec![0i8; rows * cols];
        let mut scales = vec![0.0f32; rows];
        let mut ref_w = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let sc = 0.005 + (r % 17) as f32 * 0.001;
            scales[r] = sc;
            for c in 0..cols {
                let q = (next_f32() * 120.0).round().clamp(-127.0, 127.0) as i8;
                codes[r * cols + c] = q;
                ref_w[r * cols + c] = (q as f32) * sc;
            }
        }
        let scales_off = (rows * cols + 15) & !15;
        let mut blob = vec![0u8; scales_off + rows * 4];
        for i in 0..rows * cols {
            blob[i] = codes[i] as u8;
        }
        let sc_bytes = unsafe { std::slice::from_raw_parts(scales.as_ptr() as *const u8, rows * 4) };
        blob[scales_off..scales_off + rows * 4].copy_from_slice(sc_bytes);
        let mut dev = phonon_kernels::alloc_bytes(blob.len()).unwrap();
        phonon_kernels::copy_h2d_async(&mut dev, 0, &blob, &st).unwrap();
        (dev, scales_off, ref_w)
    };

    let mut x_all = vec![0.0f32; 8 * k];
    for v in &mut x_all { *v = next_f32() * 1.5; }
    let d_x = phonon_kernels::upload_f32(&x_all).unwrap();

    let (d_w0, off0, ref_w0) = make_int8_blob(n, k, &mut next_f32);
    let (d_w1, off1, ref_w1) = make_int8_blob(32, k, &mut next_f32);
    let (d_w2, off2, ref_w2) = make_int8_blob(32, k, &mut next_f32);
    let (d_w3, off3, ref_w3) = make_int8_blob(256, k, &mut next_f32);
    let (d_sg, off_sg, ref_sg) = make_int8_blob(inter, k, &mut next_f32);
    let (d_su, off_su, ref_su) = make_int8_blob(inter, k, &mut next_f32);
    let (d_ss, off_ss, ref_ss) = make_int8_blob(1, k, &mut next_f32);
    let (d_lm, off_lm, ref_lm) = make_int8_blob(vocab, k, &mut next_f32);
    phonon_kernels::stream_sync(&st).unwrap();

    let rel_l2 = |a: &[f32], b: &[f32]| -> f32 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y) as f64;
            num += d * d;
            den += (y as f64) * (y as f64);
        }
        (num.sqrt() / den.sqrt().max(1e-12)) as f32
    };

    // 1. linear_int8_row M=1..8 vs CPU FP32 AND bit-identical to M=1
    let mut m1_lin_rows = vec![0.0f32; 8 * n];
    for r in 0..8 {
        let d_xr = phonon_kernels::upload_f32(&x_all[r * k..(r + 1) * k]).unwrap();
        let mut d_c = phonon_kernels::alloc_bytes(n * 4).unwrap();
        phonon_kernels::linear_int8_row_dev_async(&d_xr, &d_w0, off0, &mut d_c, 1, n, k, &st).unwrap();
        phonon_kernels::stream_sync(&st).unwrap();
        phonon_kernels::download_f32(&d_c, &mut m1_lin_rows[r * n..(r + 1) * n]).unwrap();
    }
    for m in 1..=8 {
        let mut d_c = phonon_kernels::alloc_bytes(m * n * 4).unwrap();
        phonon_kernels::linear_int8_row_dev_async(&d_x, &d_w0, off0, &mut d_c, m, n, k, &st).unwrap();
        phonon_kernels::stream_sync(&st).unwrap();
        let mut got = vec![0.0f32; m * n];
        phonon_kernels::download_f32(&d_c, &mut got).unwrap();
        let cpu = phonon_engine::dense::gemm_f32_cpu(&x_all[..m * k], &ref_w0, m, n, k);
        let r = rel_l2(&got, &cpu);
        assert!(r < 1.5e-2, "linear M={m} rel_l2={r}");
        assert_eq!(got, &m1_lin_rows[..m * n], "linear M={m} not bit-identical to M=1!");
    }

    // 2. fused4 M=1..8 vs CPU FP32
    for m in [1usize, 2, 4, 8] {
        let mut d_c0 = phonon_kernels::alloc_bytes(m * n * 4).unwrap();
        let mut d_c1 = phonon_kernels::alloc_bytes(m * 32 * 4).unwrap();
        let mut d_c2 = phonon_kernels::alloc_bytes(m * 32 * 4).unwrap();
        let mut d_c3 = phonon_kernels::alloc_bytes(m * 256 * 4).unwrap();
        phonon_kernels::linear_int8_row_fused4_dev_async(
            &d_x,
            (&d_w0, off0, &mut d_c0, n),
            (&d_w1, off1, &mut d_c1, 32),
            (&d_w2, off2, &mut d_c2, 32),
            Some((&d_w3, off3, &mut d_c3, 256)),
            m, k, &st,
        ).unwrap();
        phonon_kernels::stream_sync(&st).unwrap();
        let mut g0 = vec![0.0f32; m * n];
        let mut g1 = vec![0.0f32; m * 32];
        let mut g2 = vec![0.0f32; m * 32];
        let mut g3 = vec![0.0f32; m * 256];
        phonon_kernels::download_f32(&d_c0, &mut g0).unwrap();
        phonon_kernels::download_f32(&d_c1, &mut g1).unwrap();
        phonon_kernels::download_f32(&d_c2, &mut g2).unwrap();
        phonon_kernels::download_f32(&d_c3, &mut g3).unwrap();
        assert_eq!(g0, &m1_lin_rows[..m * n], "fused4 c0 M={m} not bit-identical to linear M=1!");
        assert!(rel_l2(&g1, &phonon_engine::dense::gemm_f32_cpu(&x_all[..m * k], &ref_w1, m, 32, k)) < 1.5e-2);
        assert!(rel_l2(&g2, &phonon_engine::dense::gemm_f32_cpu(&x_all[..m * k], &ref_w2, m, 32, k)) < 1.5e-2);
        assert!(rel_l2(&g3, &phonon_engine::dense::gemm_f32_cpu(&x_all[..m * k], &ref_w3, m, 256, k)) < 1.5e-2);
    }

    // 3. shared_expert M=1..8 vs CPU FP32 AND bit-identical to M=1
    let mut m1_mid = vec![0.0f32; 8 * inter];
    let mut m1_sg = vec![0.0f32; 8];
    for r in 0..8 {
        let d_xr = phonon_kernels::upload_f32(&x_all[r * k..(r + 1) * k]).unwrap();
        let mut d_mid = phonon_kernels::alloc_bytes(inter * 4).unwrap();
        let mut d_so = phonon_kernels::alloc_bytes(4).unwrap();
        phonon_kernels::shared_expert_gate_up_silu_sgate_int8_row_dev(
            &d_xr, &d_sg, off_sg, &d_su, off_su, &d_ss, off_ss, &mut d_mid, &mut d_so, 1, inter, k, &st,
        ).unwrap();
        phonon_kernels::stream_sync(&st).unwrap();
        phonon_kernels::download_f32(&d_mid, &mut m1_mid[r * inter..(r + 1) * inter]).unwrap();
        phonon_kernels::download_f32(&d_so, &mut m1_sg[r..r + 1]).unwrap();
    }
    for m in [1usize, 2, 4, 8] {
        let mut d_mid = phonon_kernels::alloc_bytes(m * inter * 4).unwrap();
        let mut d_so = phonon_kernels::alloc_bytes(m * 4).unwrap();
        phonon_kernels::shared_expert_gate_up_silu_sgate_int8_row_dev(
            &d_x, &d_sg, off_sg, &d_su, off_su, &d_ss, off_ss, &mut d_mid, &mut d_so, m, inter, k, &st,
        ).unwrap();
        phonon_kernels::stream_sync(&st).unwrap();
        let mut g_mid = vec![0.0f32; m * inter];
        let mut g_so = vec![0.0f32; m];
        phonon_kernels::download_f32(&d_mid, &mut g_mid).unwrap();
        phonon_kernels::download_f32(&d_so, &mut g_so).unwrap();
        let cpu_g = phonon_engine::dense::gemm_f32_cpu(&x_all[..m * k], &ref_sg, m, inter, k);
        let cpu_u = phonon_engine::dense::gemm_f32_cpu(&x_all[..m * k], &ref_su, m, inter, k);
        let cpu_mid: Vec<f32> = cpu_g.iter().zip(cpu_u.iter()).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
        let cpu_so = phonon_engine::dense::gemm_f32_cpu(&x_all[..m * k], &ref_ss, m, 1, k);
        assert!(rel_l2(&g_mid, &cpu_mid) < 1e-2, "shared mid M={m}");
        assert!(rel_l2(&g_so, &cpu_so) < 2.5e-2, "shared sgate M={m} got={g_so:?} cpu={cpu_so:?}");
        assert_eq!(g_mid, &m1_mid[..m * inter], "shared mid M={m} not bit-identical to M=1!");
        assert_eq!(g_so, &m1_sg[..m], "shared sgate M={m} not bit-identical to M=1!");
    }

    // 4. lm_head_argmax_top5 M=1..8 vs CPU FP32 AND exact top-1 match with M=1
    let mut m1_ids = vec![0u32; 8 * 5];
    let mut d_scratch = phonon_kernels::alloc_bytes(131072).unwrap();
    for r in 0..8 {
        let d_xr = phonon_kernels::upload_f32(&x_all[r * k..(r + 1) * k]).unwrap();
        let mut d_ids = phonon_kernels::alloc_bytes(5 * 4).unwrap();
        let mut d_lps = phonon_kernels::alloc_bytes(5 * 4).unwrap();
        phonon_kernels::lm_head_int8_row_argmax_top5_dev(
            &d_xr, &d_lm, off_lm, &mut d_scratch, &mut d_ids, &mut d_lps, 1, vocab, k, &st,
        ).unwrap();
        phonon_kernels::stream_sync(&st).unwrap();
        let mut ids_bytes = [0u8; 20];
        phonon_kernels::copy_d2h_async(&d_ids, 0, &mut ids_bytes, &st).unwrap();
        phonon_kernels::stream_sync(&st).unwrap();
        for j in 0..5 {
            m1_ids[r * 5 + j] = u32::from_ne_bytes(ids_bytes[j * 4..(j + 1) * 4].try_into().unwrap());
        }
    }
    for m in [1usize, 2, 4, 8] {
        let mut d_ids = phonon_kernels::alloc_bytes(m * 5 * 4).unwrap();
        let mut d_lps = phonon_kernels::alloc_bytes(m * 5 * 4).unwrap();
        phonon_kernels::lm_head_int8_row_argmax_top5_dev(
            &d_x, &d_lm, off_lm, &mut d_scratch, &mut d_ids, &mut d_lps, m, vocab, k, &st,
        ).unwrap();
        let mut ids_bytes = vec![0u8; m * 20];
        phonon_kernels::copy_d2h_async(&d_ids, 0, &mut ids_bytes, &st).unwrap();
        phonon_kernels::stream_sync(&st).unwrap();
        let mut got_ids = vec![0u32; m * 5];
        for i in 0..m * 5 {
            got_ids[i] = u32::from_ne_bytes(ids_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
        }
        assert_eq!(got_ids, &m1_ids[..m * 5], "lm_head M={m} top5 ids not identical to M=1!");
        let cpu_logits = phonon_engine::dense::gemm_f32_cpu(&x_all[..m * k], &ref_lm, m, vocab, k);
        for r in 0..m {
            let best_cpu = cpu_logits[r * vocab..(r + 1) * vocab]
                .iter().enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
            assert_eq!(got_ids[r * 5], best_cpu, "lm_head M={m} row={r} top1 mismatch vs CPU!");
        }
    }
    println!("ALL 4 BF16 MMA KERNEL FAMILIES PASSED M=1..8 PARITY & BIT-IDENTICALITY!");
}
