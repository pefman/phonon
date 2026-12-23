use phonon_engine::dense::{sigmoid, silu};
use phonon_engine::gdn::{GdnConfig, GdnState, GdnWeights, gdn_core_seq, gdn_core_step};

#[test]
fn gdn_two_steps_hand_computed() {
    let cfg = GdnConfig {
        num_k_heads: 1,
        num_v_heads: 1,
        head_k_dim: 2,
        head_v_dim: 2,
        conv_kernel: 4,
        rms_norm_eps: 1e-6,
    };
    let qd = cfg.qkv_dim(); // 2*1*2 + 1*2 = 6
    // Conv weight = [0, 0, 0, 1] for every channel -> causal conv is identity on current token!
    let mut conv_w = vec![0.0f32; qd * 4];
    for c in 0..qd {
        conv_w[c * 4 + 3] = 1.0;
    }
    let a_log = vec![0.0f32]; // exp(0) = 1.0
    let dt_bias = vec![0.0f32];
    let norm_w = vec![1.0f32, 1.0];
    let w = GdnWeights {
        conv1d_weight: &conv_w,
        a_log: &a_log,
        dt_bias: &dt_bias,
        norm_weight: &norm_w,
    };

    let mut st = GdnState::new(cfg);
    // Step 0: q=[1,0], k=[1,0], v=[2,0], a=0, b=0 (beta=0.5), z=[0,0] (sigmoid=0.5)
    let qkv0 = vec![1.0, 0.0, 1.0, 0.0, 2.0, 0.0];
    let out0 = gdn_core_step(&mut st, &qkv0, &[0.0], &[0.0], &[0.0, 0.0], &w);

    // Hand math for step 0:
    // silu(1.0) > 0 -> after L2 norm, q_norm = [1/sqrt(2), 0], k_norm = [1, 0] (up to 1e-6 eps).
    // v_act = [silu(2.0), 0], S_0 = 0 -> delta = 0.5 * v_act -> S_1[0,0] = 0.5 * silu(2.0).
    // o = S_1^T @ q_norm = [0.5 * silu(2.0) / sqrt(2), 0].
    // RMSNorm([x, 0]) = [sqrt(2), 0] (since mean_sq = x^2 / 2, inv_rms = sqrt(2) / x), * sigmoid(0)=0.5 -> [sqrt(2)/2, 0]!
    let want0 = (2.0f32).sqrt() * 0.5;
    assert!(
        (out0[0] - want0).abs() < 1e-4,
        "out0[0]={} want={want0}",
        out0[0]
    );
    assert!(out0[1].abs() < 1e-5, "out0[1]={}", out0[1]);

    // Step 1: verify non-trivial state decay + update matches hand math.
    let qkv1 = vec![0.0, 1.0, 0.0, 1.0, 0.0, 2.0];
    let out1 = gdn_core_step(&mut st, &qkv1, &[0.0], &[0.0], &[0.0, 0.0], &w);
    // q1 = [0, 1/sqrt(2)] reads S[1, :], which is purely [0, 0.5*silu(2.0)] -> out1 = [0, sqrt(2)/2]!
    let _ = (sigmoid(0.0), silu(2.0));
    assert!(out1[0].abs() < 1e-5);
    assert!((out1[1] - want0).abs() < 1e-4);
}

#[test]
fn gdn_state_persists_across_calls() {
    let cfg = GdnConfig {
        num_k_heads: 2,
        num_v_heads: 4,
        head_k_dim: 4,
        head_v_dim: 4,
        conv_kernel: 4,
        rms_norm_eps: 1e-6,
    };
    let qd = cfg.qkv_dim();
    let vd = cfg.value_dim();
    let conv_w: Vec<f32> = (0..qd * 4).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let a_log = vec![-0.5, 0.1, -0.2, 0.3];
    let dt_bias = vec![0.2, -0.1, 0.0, 0.4];
    let norm_w = vec![1.1, 0.9, 1.0, 1.2];
    let w = GdnWeights {
        conv1d_weight: &conv_w,
        a_log: &a_log,
        dt_bias: &dt_bias,
        norm_weight: &norm_w,
    };

    let t = 5usize;
    let qkv: Vec<f32> = (0..t * qd)
        .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.05)
        .collect();
    let a: Vec<f32> = (0..t * 4).map(|i| ((i % 5) as f32 - 2.0) * 0.2).collect();
    let b: Vec<f32> = (0..t * 4).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
    let z: Vec<f32> = (0..t * vd).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();

    let mut st_seq = GdnState::new(cfg);
    let out_seq = gdn_core_seq(&mut st_seq, &qkv, &a, &b, &z, t, &w);

    let mut st_step = GdnState::new(cfg);
    let mut out_step = Vec::new();
    for tok in 0..t {
        let o = gdn_core_step(
            &mut st_step,
            &qkv[tok * qd..(tok + 1) * qd],
            &a[tok * 4..(tok + 1) * 4],
            &b[tok * 4..(tok + 1) * 4],
            &z[tok * vd..(tok + 1) * vd],
            &w,
        );
        out_step.extend_from_slice(&o);
    }

    assert_eq!(out_seq, out_step);
    assert_eq!(st_seq.ssm_state, st_step.ssm_state);
    assert_eq!(st_seq.conv_state, st_step.conv_state);
}

#[test]
fn gdn_gpu_matches_cpu_oracle() {
    if !phonon_kernels::has_cuda() {
        return;
    }
    use phonon_engine::gdn::{GdnGpuWorkspace, GdnStateGpu, GdnWeightsGpu};

    let cfg = GdnConfig::qwen4_default();
    let qkv_dim = cfg.qkv_dim();
    let v_dim = cfg.value_dim();

    let conv_w: Vec<f32> = (0..qkv_dim * cfg.conv_kernel)
        .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.03)
        .collect();
    let a_log: Vec<f32> = (0..cfg.num_v_heads)
        .map(|i| -1.0 - (i as f32) * 0.05)
        .collect();
    let dt_bias: Vec<f32> = (0..cfg.num_v_heads)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
        .collect();
    let norm_w: Vec<f32> = (0..cfg.head_v_dim)
        .map(|i| 0.8 + (i % 11) as f32 * 0.04)
        .collect();
    let w = GdnWeights {
        conv1d_weight: &conv_w,
        a_log: &a_log,
        dt_bias: &dt_bias,
        norm_weight: &norm_w,
    };

    let mut cpu_state = GdnState::new(cfg);
    let mut ws = GdnGpuWorkspace::new(cfg, 64).expect("GdnGpuWorkspace");
    let mut gpu_state = GdnStateGpu::new(cfg, &ws.stream).expect("GdnStateGpu");
    let w_gpu = GdnWeightsGpu::upload(&w).expect("GdnWeightsGpu");

    // Step 1: prefill chunk T = 16, Step 2: decode T = 1, Step 3: decode T = 1
    for (step, t) in [16usize, 1, 1].into_iter().enumerate() {
        let qkv: Vec<f32> = (0..t * qkv_dim)
            .map(|i| (((i * 13 + step * 7 + 5) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let a: Vec<f32> = (0..t * cfg.num_v_heads)
            .map(|i| (((i * 5 + step) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let b: Vec<f32> = (0..t * cfg.num_v_heads)
            .map(|i| (((i * 7 + step) % 17) as f32 - 8.0) * 0.1)
            .collect();
        let z: Vec<f32> = (0..t * v_dim)
            .map(|i| (((i * 11 + step * 3) % 23) as f32 - 11.0) * 0.08)
            .collect();

        let cpu_out = gdn_core_seq(&mut cpu_state, &qkv, &a, &b, &z, t, &w);
        let gpu_out = ws
            .forward_seq(&mut gpu_state, &w_gpu, &qkv, &a, &b, &z, t)
            .expect("gpu gdn");

        let mut num = 0.0f64;
        let mut den = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&c, &g) in cpu_out.iter().zip(gpu_out.iter()) {
            let d = (c - g).abs();
            if d > max_abs {
                max_abs = d;
            }
            num += (d as f64) * (d as f64);
            den += (c as f64) * (c as f64);
        }
        let rel_l2 = (num / den.max(1e-30)).sqrt();
        eprintln!("gdn_gpu step {step} (T={t}): rel_l2={rel_l2:.3e}, max_abs={max_abs:.3e}");
        assert!(
            rel_l2 < 1e-3, // TF32 MMA + FP16 scratch (~3e-4 rel L2)
            "GDN GPU mismatch step {step}: rel_l2={rel_l2}"
        );
    }
}

#[test]
fn gdn_gpu_chunkwise_and_decode_match_cpu_oracle_all_lengths() {
    if !phonon_kernels::has_cuda() {
        return;
    }
    use phonon_engine::gdn::{GdnGpuWorkspace, GdnStateGpu, GdnWeightsGpu};
    use phonon_kernels::download_f32;

    let cfg = GdnConfig::qwen4_default();
    let qkv_dim = cfg.qkv_dim();
    let v_dim = cfg.value_dim();

    let conv_w: Vec<f32> = (0..qkv_dim * cfg.conv_kernel)
        .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.03)
        .collect();
    let a_log: Vec<f32> = (0..cfg.num_v_heads)
        .map(|i| -1.0 - (i as f32) * 0.05)
        .collect();
    let dt_bias: Vec<f32> = (0..cfg.num_v_heads)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
        .collect();
    let norm_w: Vec<f32> = (0..cfg.head_v_dim)
        .map(|i| 0.8 + (i % 11) as f32 * 0.04)
        .collect();
    let w = GdnWeights {
        conv1d_weight: &conv_w,
        a_log: &a_log,
        dt_bias: &dt_bias,
        norm_weight: &norm_w,
    };

    let mut cpu_state = GdnState::new(cfg);
    let mut ws = GdnGpuWorkspace::new(cfg, 2048).expect("GdnGpuWorkspace");
    let mut gpu_state = GdnStateGpu::new(cfg, &ws.stream).expect("GdnStateGpu");
    let w_gpu = GdnWeightsGpu::upload(&w).expect("GdnWeightsGpu");

    // Test partial chunk (16, 100), exact chunk (64), macro-batch boundary (512),
    // multi-macro-batch (1024, 2048), small serial (5), and decode (1) chained on persistent state.
    for (step, t) in [16usize, 64, 100, 1, 5, 512, 1, 1024, 1, 2048, 1]
        .into_iter()
        .enumerate()
    {
        let qkv: Vec<f32> = (0..t * qkv_dim)
            .map(|i| (((i * 13 + step * 7 + 5) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let a: Vec<f32> = (0..t * cfg.num_v_heads)
            .map(|i| (((i * 5 + step) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let b: Vec<f32> = (0..t * cfg.num_v_heads)
            .map(|i| (((i * 7 + step) % 17) as f32 - 8.0) * 0.1)
            .collect();
        let z: Vec<f32> = (0..t * v_dim)
            .map(|i| (((i * 11 + step * 3) % 23) as f32 - 11.0) * 0.08)
            .collect();

        let cpu_out = gdn_core_seq(&mut cpu_state, &qkv, &a, &b, &z, t, &w);
        let gpu_out = ws
            .forward_seq(&mut gpu_state, &w_gpu, &qkv, &a, &b, &z, t)
            .expect("gpu gdn");

        let mut num = 0.0f64;
        let mut den = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&c, &g) in cpu_out.iter().zip(gpu_out.iter()) {
            let d = (c - g).abs();
            if d > max_abs {
                max_abs = d;
            }
            num += (d as f64) * (d as f64);
            den += (c as f64) * (c as f64);
        }
        let rel_l2 = (num / den.max(1e-30)).sqrt();

        // Also verify persistent ssm_state matches CPU oracle!
        let mut gpu_ssm = vec![0.0f32; cpu_state.ssm_state.len()];
        download_f32(&gpu_state.ssm_state, &mut gpu_ssm).expect("download ssm_state");
        let mut s_num = 0.0f64;
        let mut s_den = 0.0f64;
        for (&c, &g) in cpu_state.ssm_state.iter().zip(gpu_ssm.iter()) {
            let d = (c - g) as f64;
            s_num += d * d;
            s_den += (c as f64) * (c as f64);
        }
        let state_rel_l2 = (s_num / s_den.max(1e-30)).sqrt();

        eprintln!(
            "gdn_all step {step} (T={t}): out_rel_l2={rel_l2:.3e} max_abs={max_abs:.3e} state_rel_l2={state_rel_l2:.3e}"
        );
        assert!(
            rel_l2 < 1e-3, // TF32 MMA + FP16 scratch (~3e-4 rel L2)
            "GDN GPU out mismatch step {step} (T={t}): rel_l2={rel_l2}"
        );
        assert!(
            state_rel_l2 < 1e-3, // TF32 MMA + FP16 scratch (~3e-4 rel L2)
            "GDN GPU state mismatch step {step} (T={t}): state_rel_l2={state_rel_l2}"
        );
    }
}
