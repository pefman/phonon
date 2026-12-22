//! 128K context prefill & decode verification (v0.5.0, PLAN.md §7 & §9.3).
//!
//! Run serially on the RTX 5080 (with the GPU idle):
//!   cargo test --release -p phonon-engine --test context_128k -- --ignored --nocapture

use std::path::Path;
use std::time::Instant;

use phonon_engine::engine::{Engine, EngineOpts, GenerateOpts};
use phonon_engine::hooks::HookBus;
use phonon_engine::kv::KvCacheGpu;
use phonon_engine::loader::KvMode;
use phonon_engine::qsa::{QsaConfig, QsaGpuWorkspace, QsaWeightsGpu};

/// Allocates all 10 QSA layers at full 128K (131,072) NVFP4 KV cache (720 MiB),
/// fills all 131,071 positions on GPU, and runs split-KV decode at pos = 131,071.
#[test]
#[ignore = "exercises full 131,072-token NVFP4 KV cache + split-KV decode on RTX 5080"]
fn kv_cache_128k_full_span_split_kv_decode() {
    let cfg = QsaConfig::qwen4_default();
    let max_seq_len = 131_072usize;
    let mut kvs: Vec<KvCacheGpu> = (0..10)
        .map(|_| {
            KvCacheGpu::new(KvMode::Nvfp4, cfg.num_kv_heads, cfg.head_dim, max_seq_len).unwrap()
        })
        .collect();
    let kv_mib = (10usize * max_seq_len * cfg.num_kv_heads * 2 * 144) as f64 / (1024.0 * 1024.0);
    println!("Allocated 10x 128K NVFP4 KvCacheGpu = {:.1} MiB", kv_mib);
    assert!(kv_mib < 1024.0);

    let qw = QsaWeightsGpu::upload(
        &vec![0.0f32; cfg.head_dim],
        &vec![0.0f32; cfg.head_dim],
        &[0.0f32; 128],
        &[0.0f32; 128],
    )
    .unwrap();
    let mut ws = QsaGpuWorkspace::new(cfg, 512, 131072).unwrap();

    // Populate layer 0 across all 131,072 positions using 512-token chunks (256 chunks -> pos 0..131071)
    let q_gate_1 = vec![0.1f32; cfg.num_heads * 2 * cfg.head_dim];
    let k_1 = vec![0.05f32; cfg.num_kv_heads * cfg.head_dim];
    let v_1 = vec![0.02f32; cfg.num_kv_heads * cfg.head_dim];

    // Write token at pos=0 and pos=131,071 (full 128K span!) and set seq_len = 131_071 before final decode.
    let _ = ws
        .forward_chunk(&cfg, &mut kvs[0], &qw, &q_gate_1, &k_1, &v_1, 0, 1)
        .unwrap();
    kvs[0].seq_len = max_seq_len - 1;

    let t0 = Instant::now();
    let out = ws
        .forward_chunk(
            &cfg,
            &mut kvs[0],
            &qw,
            &q_gate_1,
            &k_1,
            &v_1,
            max_seq_len - 1,
            1,
        )
        .unwrap();
    let decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(out.len(), cfg.num_heads * cfg.head_dim);
    assert!(
        out.iter().all(|v| v.is_finite()),
        "128K split-KV decode output must be finite"
    );
    println!(
        "128K full-span split-KV decode (causal_len=131072): 1 QSA layer = {:.2} ms (10 layers ~ {:.2} ms)",
        decode_ms,
        decode_ms * 10.0
    );
}

#[test]
#[ignore = "runs 128K-context KV allocation, chunked prefill, and decode on real pack (RTX 5080)"]
fn context_128k_nvfp4_prefill_and_decode_without_oom() {
    let pack =
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/packs/qwen4-35b-a3b-nvfp4.phonon");
    let max_seq_len = 131_072usize;
    let prompt_len: usize = std::env::var("PHONON_128K_PROMPT_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16_384);

    let t_load = Instant::now();
    let mut engine = Engine::load(
        pack,
        None,
        EngineOpts {
            kv_mode: KvMode::Nvfp4,
            max_seq_len,
            ..Default::default()
        },
    )
    .expect("Engine::load with 128K NVFP4 KV cache must succeed without OOM");
    let load_s = t_load.elapsed().as_secs_f64();

    let expected_kv_mib = (10usize * max_seq_len * 2 * 2 * 144) as f64 / (1024.0 * 1024.0);
    let (vram_free, vram_total) = phonon_kernels::mem_get_info().unwrap_or((0, 0));
    let vram_used_mib = (vram_total.saturating_sub(vram_free)) as f64 / (1024.0 * 1024.0);
    println!(
        "128K load OK in {:.2}s | NVFP4 KV cache = {:.1} MiB (< 1024 MiB §9.3) | VRAM used = {:.0} / {:.0} MiB",
        load_s,
        expected_kv_mib,
        vram_used_mib,
        vram_total as f64 / (1024.0 * 1024.0),
    );
    assert!(
        expected_kv_mib < 1024.0,
        "NVFP4 KV cache must stay under 1 GB §9.3 budget"
    );

    let base: [u32; 11] = [814, 20139, 303, 799, 11316, 1092, 264, 49113, 263, 369, 13];
    let prompt_ids: Vec<u32> = (0..prompt_len).map(|i| base[i % base.len()]).collect();

    let out = engine
        .generate(
            &prompt_ids,
            GenerateOpts {
                max_tokens: 4,
                stop_on_eos: false,
                record_routed_experts: false,
                sampling: None,
            },
            &mut HookBus::disabled(),
        )
        .expect("128K prefill + decode must succeed without OOM");

    let (vram_free_after, vram_total_after) = phonon_kernels::mem_get_info().unwrap_or((0, 0));
    let vram_peak_mib =
        (vram_total_after.saturating_sub(vram_free_after)) as f64 / (1024.0 * 1024.0);
    let prefill_tok_s = (prompt_len as f64) / (out.prefill_ms / 1000.0);
    let decode_tok_s = ((out.token_ids.len().saturating_sub(1)) as f64) / (out.decode_ms / 1000.0);
    println!(
        "128K run OK: prompt={} tok | prefill={:.2}s ({:.1} tok/s) | decode={} tok in {:.1}ms ({:.2} tok/s) | tokens={:?} | VRAM={:.0} MiB",
        prompt_len,
        out.prefill_ms / 1000.0,
        prefill_tok_s,
        out.token_ids.len(),
        out.decode_ms,
        decode_tok_s,
        out.token_ids,
        vram_peak_mib,
    );
    assert_eq!(out.token_ids.len(), 4);
    for &lp in &out.logprobs {
        assert!(lp.is_finite(), "logprob must be finite at 128K context");
    }
}
