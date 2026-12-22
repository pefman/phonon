use phonon_engine::experts::f32_to_e4m3;
use phonon_engine::kv::{KvCache, kv_nvfp4_dequantize_head, kv_nvfp4_quantize_head};
use phonon_engine::loader::KvMode;
use phonon_engine::qsa::{QsaConfig, indexer_select_blocks, qsa_core_forward};
use phonon_engine::registry::Registry;

#[test]
fn kv_nvfp4_roundtrip_bound() {
    let x: Vec<f32> = (0..256)
        .map(|i| ((i * 29 % 97) as f32 - 48.0) * 0.05)
        .collect();
    let (codes, scales) = kv_nvfp4_quantize_head(&x);
    assert_eq!(codes.len(), 128);
    assert_eq!(scales.len(), 16);

    let mut dq = vec![0.0f32; 256];
    kv_nvfp4_dequantize_head(&codes, &scales, &mut dq);
    for g in 0..16 {
        let s = phonon_codecs::e4m3_to_f32(scales[g]);
        for i in 0..16 {
            let err = (dq[g * 16 + i] - x[g * 16 + i]).abs();
            assert!(
                err <= 1.05 * s,
                "group {g} elem {i}: err={err} > 1.05*s ({s})"
            );
        }
    }

    // BF16 debug switch stores BF16-rounded values directly without NVFP4 error.
    let mut kv_bf16 = KvCache::new(KvMode::Bf16, 1, 256, 8, 4, 128);
    kv_bf16.append_token(&x, &x);
    let mut out = vec![0.0f32; 256];
    kv_bf16.read_k(0, 0, &mut out);
    for i in 0..256 {
        assert!((out[i] - x[i]).abs() < 0.03);
    }
}

#[test]
fn qsa_causal_mask_small() {
    let cfg = QsaConfig {
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 16,
        partial_rotary_factor: 0.25, // rotary_dim = 4, half = 2
        rope_theta: 1e7,
        mrope_section: [1, 1, 0],
        mrope_interleaved: true,
        rms_norm_eps: 1e-6,
        indexer_n_heads: 4,
        indexer_head_dim: 16,
        indexer_compress_ratio: 4,
        indexer_budget: 2048,
    };
    let q_norm_w = vec![0.0f32; 16];
    let k_norm_w = vec![0.0f32; 16];

    // Token 0..3 prefill vs step-by-step decode must be bit-identical (proving causal mask!).
    let t = 3usize;
    let q_gate: Vec<f32> = (0..t * 2 * 32)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();
    let k: Vec<f32> = (0..t * 16).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let v: Vec<f32> = (0..t * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
    let pos = vec![[0, 0, 0], [1, 1, 1], [2, 2, 2]];

    let mut kv_batched = KvCache::new(KvMode::Bf16, 1, 16, 16, 4, 16);
    let out_batched = qsa_core_forward(
        &cfg,
        &mut kv_batched,
        &q_gate,
        &k,
        &v,
        &q_norm_w,
        &k_norm_w,
        &pos,
        t,
    );

    let mut kv_step = KvCache::new(KvMode::Bf16, 1, 16, 16, 4, 16);
    let mut out_step = Vec::new();
    for tok in 0..t {
        let o = qsa_core_forward(
            &cfg,
            &mut kv_step,
            &q_gate[tok * 64..(tok + 1) * 64],
            &k[tok * 16..(tok + 1) * 16],
            &v[tok * 16..(tok + 1) * 16],
            &q_norm_w,
            &k_norm_w,
            &pos[tok..tok + 1],
            1,
        );
        out_step.extend_from_slice(&o);
    }

    assert_eq!(out_batched.len(), out_step.len());
    for i in 0..out_batched.len() {
        assert!((out_batched[i] - out_step[i]).abs() < 1e-6);
    }
}

#[test]
fn indexer_selection_budget() {
    // 10 blocks, head_dim = 4, n_heads = 2, block_topk = 3.
    // Make blocks 2, 5, 9 have the largest positive dot products with q = [1, 0, 0, 0].
    let q = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let mut k_fp8 = vec![f32_to_e4m3(0.0); 10 * 4];
    for b in 0..10 {
        let val = match b {
            2 => 10.0,
            5 => 8.0,
            9 => 12.0,
            _ => 1.0,
        };
        k_fp8[b * 4] = f32_to_e4m3(val);
    }
    let selected = indexer_select_blocks(&q, &k_fp8, 2, 4, 10, 3);
    assert_eq!(selected, vec![2, 5, 9]);
}

#[test]
fn qsa_dump_width_shapes() {
    let reg = Registry::build();
    let cfg = QsaConfig::qwen4_default();
    assert_eq!(cfg.num_heads, reg.dims.num_attention_heads);
    assert_eq!(cfg.num_kv_heads, reg.dims.num_key_value_heads);
    assert_eq!(cfg.head_dim, reg.dims.head_dim);
    assert_eq!(cfg.block_topk(), reg.qsa_indexer.block_topk);
}

#[test]
fn qsa_gpu_matches_cpu_oracle_nvfp4_and_bf16_and_split_kv() {
    if !phonon_kernels::has_cuda() {
        return;
    }
    use phonon_engine::kv::KvCacheGpu;
    use phonon_engine::loader::KvMode;
    use phonon_engine::qsa::{QsaGpuWorkspace, QsaWeightsGpu};

    let cfg = QsaConfig::qwen4_default();
    let nh = cfg.num_heads;
    let nkv = cfg.num_kv_heads;
    let hd = cfg.head_dim;

    let q_nw: Vec<f32> = (0..hd).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let k_nw: Vec<f32> = (0..hd).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
    let w_gpu =
        QsaWeightsGpu::upload(&q_nw, &k_nw, &[0.0f32; 128], &[0.0f32; 128]).expect("QsaWeightsGpu");
    let mut ws = QsaGpuWorkspace::new(cfg, 512, 4096).expect("QsaGpuWorkspace");

    for mode in [KvMode::Nvfp4, KvMode::Bf16] {
        let mut cpu_kv = KvCache::new(mode, nkv, hd, 1024, 4, 128);
        let mut gpu_kv = KvCacheGpu::new(mode, nkv, hd, 1024).expect("KvCacheGpu");

        // Step 0: prefill 300 tokens (exercises direct kernel)
        // Step 1: decode 1 token at pos 300 (exercises split-KV kernel since causal_len=301 >= 256!)
        let mut pos = 0usize;
        for (step, t) in [300usize, 1].into_iter().enumerate() {
            let q_gate: Vec<f32> = (0..t * nh * 2 * hd)
                .map(|i| (((i * 17 + step * 11 + 3) % 43) as f32 - 21.0) * 0.06)
                .collect();
            let k_raw: Vec<f32> = (0..t * nkv * hd)
                .map(|i| (((i * 13 + step * 7 + 5) % 37) as f32 - 18.0) * 0.06)
                .collect();
            let v_raw: Vec<f32> = (0..t * nkv * hd)
                .map(|i| (((i * 19 + step * 5 + 1) % 31) as f32 - 15.0) * 0.06)
                .collect();
            let pos3d: Vec<[u32; 3]> = (0..t).map(|k| [(pos + k) as u32; 3]).collect();

            let cpu_out = qsa_core_forward(
                &cfg,
                &mut cpu_kv,
                &q_gate,
                &k_raw,
                &v_raw,
                &q_nw,
                &k_nw,
                &pos3d,
                t,
            );
            let gpu_out = ws
                .forward_chunk(&cfg, &mut gpu_kv, &w_gpu, &q_gate, &k_raw, &v_raw, pos, t)
                .expect("gpu qsa");
            pos += t;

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
            eprintln!(
                "qsa_gpu [{mode:?}] step {step} (T={t}, seq={pos}): rel_l2={rel_l2:.3e}, max_abs={max_abs:.3e}"
            );
            assert!(
                rel_l2 < 1e-4,
                "QSA GPU [{mode:?}] step {step} mismatch: rel_l2={rel_l2}"
            );
        }
    }
}

#[test]
fn qsa_gpu_short_decode_and_chunk2048_parity() {
    if !phonon_kernels::has_cuda() {
        return;
    }
    use phonon_engine::kv::KvCacheGpu;
    use phonon_engine::loader::KvMode;
    use phonon_engine::qsa::{QsaGpuWorkspace, QsaWeightsGpu};

    let cfg = QsaConfig::qwen4_default();
    let nh = cfg.num_heads;
    let nkv = cfg.num_kv_heads;
    let hd = cfg.head_dim;

    let q_nw: Vec<f32> = (0..hd).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let k_nw: Vec<f32> = (0..hd).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
    let w_gpu =
        QsaWeightsGpu::upload(&q_nw, &k_nw, &[0.0f32; 128], &[0.0f32; 128]).expect("QsaWeightsGpu");
    let mut ws = QsaGpuWorkspace::new(cfg, 2048, 8192).expect("QsaGpuWorkspace");

    // 1. Short-context decode (T=1, causal_len < 128) exercises direct_warp kernel.
    {
        let mut cpu_kv = KvCache::new(KvMode::Nvfp4, nkv, hd, 256, 4, 128);
        let mut gpu_kv = KvCacheGpu::new(KvMode::Nvfp4, nkv, hd, 256).expect("KvCacheGpu");
        let mut pos = 0usize;
        for (step, t) in [11usize, 1, 1, 32, 1].into_iter().enumerate() {
            let q_gate: Vec<f32> = (0..t * nh * 2 * hd)
                .map(|i| (((i * 17 + step * 11 + 3) % 43) as f32 - 21.0) * 0.06)
                .collect();
            let k_raw: Vec<f32> = (0..t * nkv * hd)
                .map(|i| (((i * 13 + step * 7 + 5) % 37) as f32 - 18.0) * 0.06)
                .collect();
            let v_raw: Vec<f32> = (0..t * nkv * hd)
                .map(|i| (((i * 19 + step * 5 + 1) % 31) as f32 - 15.0) * 0.06)
                .collect();
            let pos3d: Vec<[u32; 3]> = (0..t).map(|k| [(pos + k) as u32; 3]).collect();

            let cpu_out = qsa_core_forward(
                &cfg,
                &mut cpu_kv,
                &q_gate,
                &k_raw,
                &v_raw,
                &q_nw,
                &k_nw,
                &pos3d,
                t,
            );
            let gpu_out = ws
                .forward_chunk(&cfg, &mut gpu_kv, &w_gpu, &q_gate, &k_raw, &v_raw, pos, t)
                .expect("gpu qsa");
            pos += t;

            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (&c, &g) in cpu_out.iter().zip(gpu_out.iter()) {
                let d = (c - g) as f64;
                num += d * d;
                den += (c as f64) * (c as f64);
            }
            let rel_l2 = (num / den.max(1e-30)).sqrt();
            assert!(
                rel_l2 < 1e-4,
                "short step {step} (T={t}, pos={pos}): rel_l2={rel_l2}"
            );
        }
    }

    // 2. Chunked prefill (256 + 37 non-multiple-of-8) + split-KV decode T=1 vs CPU oracle.
    {
        let mut cpu_kv = KvCache::new(KvMode::Nvfp4, nkv, hd, 512, 4, 128);
        let mut gpu_kv = KvCacheGpu::new(KvMode::Nvfp4, nkv, hd, 512).expect("KvCacheGpu");
        let mut pos = 0usize;
        for (step, t) in [256usize, 37, 1].into_iter().enumerate() {
            let q_gate: Vec<f32> = (0..t * nh * 2 * hd)
                .map(|i| (((i * 17 + step * 11 + 3) % 43) as f32 - 21.0) * 0.05)
                .collect();
            let k_raw: Vec<f32> = (0..t * nkv * hd)
                .map(|i| (((i * 13 + step * 7 + 5) % 37) as f32 - 18.0) * 0.05)
                .collect();
            let v_raw: Vec<f32> = (0..t * nkv * hd)
                .map(|i| (((i * 19 + step * 5 + 1) % 31) as f32 - 15.0) * 0.05)
                .collect();
            let pos3d: Vec<[u32; 3]> = (0..t).map(|k| [(pos + k) as u32; 3]).collect();

            let cpu_out = qsa_core_forward(
                &cfg,
                &mut cpu_kv,
                &q_gate,
                &k_raw,
                &v_raw,
                &q_nw,
                &k_nw,
                &pos3d,
                t,
            );
            let gpu_out = ws
                .forward_chunk(&cfg, &mut gpu_kv, &w_gpu, &q_gate, &k_raw, &v_raw, pos, t)
                .expect("gpu qsa");
            pos += t;

            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (&c, &g) in cpu_out.iter().zip(gpu_out.iter()) {
                let d = (c - g) as f64;
                num += d * d;
                den += (c as f64) * (c as f64);
            }
            let rel_l2 = (num / den.max(1e-30)).sqrt();
            assert!(
                rel_l2 < 1e-4,
                "chunked step {step} (T={t}, pos={pos}): rel_l2={rel_l2}"
            );
        }
    }

    // 3. T=2048 GPU smoke + GPU-vs-GPU chunked parity (one T=2048 chunk vs four T=512 chunks).
    {
        let t_total = 2048usize;
        let q_gate: Vec<f32> = (0..t_total * nh * 2 * hd)
            .map(|i| (((i * 17 + 3) % 43) as f32 - 21.0) * 0.05)
            .collect();
        let k_raw: Vec<f32> = (0..t_total * nkv * hd)
            .map(|i| (((i * 13 + 5) % 37) as f32 - 18.0) * 0.05)
            .collect();
        let v_raw: Vec<f32> = (0..t_total * nkv * hd)
            .map(|i| (((i * 19 + 1) % 31) as f32 - 15.0) * 0.05)
            .collect();

        let mut kv_one = KvCacheGpu::new(KvMode::Nvfp4, nkv, hd, t_total).expect("kv_one");
        let out_one = ws
            .forward_chunk(
                &cfg,
                &mut kv_one,
                &w_gpu,
                &q_gate,
                &k_raw,
                &v_raw,
                0,
                t_total,
            )
            .expect("gpu T=2048");

        let mut kv_four = KvCacheGpu::new(KvMode::Nvfp4, nkv, hd, t_total).expect("kv_four");
        let mut out_four = Vec::with_capacity(out_one.len());
        for c in 0..4 {
            let p0 = c * 512;
            let o = ws
                .forward_chunk(
                    &cfg,
                    &mut kv_four,
                    &w_gpu,
                    &q_gate[p0 * nh * 2 * hd..(p0 + 512) * nh * 2 * hd],
                    &k_raw[p0 * nkv * hd..(p0 + 512) * nkv * hd],
                    &v_raw[p0 * nkv * hd..(p0 + 512) * nkv * hd],
                    p0,
                    512,
                )
                .expect("gpu T=512");
            out_four.extend_from_slice(&o);
        }

        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (&a, &b) in out_one.iter().zip(out_four.iter()) {
            let d = (a - b) as f64;
            num += d * d;
            den += (a as f64) * (a as f64);
        }
        let rel_l2 = (num / den.max(1e-30)).sqrt();
        assert!(
            rel_l2 < 1e-6,
            "T=2048 vs 4xT=512 parity mismatch: rel_l2={rel_l2}"
        );
    }
}
