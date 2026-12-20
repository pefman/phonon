use phonon_engine::experts::f32_to_e4m3;
use phonon_engine::kv::{kv_nvfp4_dequantize_head, kv_nvfp4_quantize_head, KvCache};
use phonon_engine::loader::KvMode;
use phonon_engine::qsa::{indexer_select_blocks, qsa_core_forward, QsaConfig};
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
            assert!(err <= 1.05 * s, "group {g} elem {i}: err={err} > 1.05*s ({s})");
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
    let q_gate: Vec<f32> = (0..t * 2 * 32).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let k: Vec<f32> = (0..t * 16).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let v: Vec<f32> = (0..t * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
    let pos = vec![[0, 0, 0], [1, 1, 1], [2, 2, 2]];

    let mut kv_batched = KvCache::new(KvMode::Bf16, 1, 16, 16, 4, 16);
    let out_batched = qsa_core_forward(
        &cfg, &mut kv_batched, &q_gate, &k, &v, &q_norm_w, &k_norm_w, &pos, t,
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
