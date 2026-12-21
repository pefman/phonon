use std::path::{Path, PathBuf};
use std::sync::Mutex;

use phonon_engine::engine::{Engine, EngineOpts, GenerateOpts, sample_greedy_top5};
use phonon_engine::hooks::HookBus;
use phonon_engine::loader::KvMode;

static REAL_PACK_LOCK: Mutex<()> = Mutex::new(());

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("phonon-engine lives at <repo>/phonon-engine")
        .to_path_buf()
}

#[test]
fn greedy_sampler_and_hook_bus_unit() {
    let logits = [-1.0f32, 3.0, 0.5, 2.0, -5.0, 1.0, 4.0];
    let (id, lp, top5) = sample_greedy_top5(&logits);
    assert_eq!(id, 6);
    assert_eq!(top5.len(), 5);
    assert_eq!(top5[0].0, 6);
    assert_eq!(top5[1].0, 1);
    assert!((top5[0].1 - lp).abs() < 1e-6);
    assert!(lp < 0.0 && lp > -1.0);

    let mut bus = HookBus::recording(2);
    bus.record("embed", &[11, 2048], &[1.0, 2.0]);
    bus.record("embed", &[1, 2048], &[3.0]);
    bus.record("embed", &[1, 2048], &[4.0]); // ignored (max_calls = 2)
    assert_eq!(bus.dumps()["embed"].len(), 2);
    assert_eq!(bus.get("embed", 0).unwrap().shape, vec![11, 2048]);
    assert_eq!(bus.get("embed", 1).unwrap().data, vec![3.0]);
}

#[test]
#[ignore = "loads the 44 GiB real pack onto the RTX 5080; run serially outside app.slice with no other GPU server running"]
fn engine_real_pack_smoke() {
    let _guard = REAL_PACK_LOCK.lock().unwrap();
    let root = repo_root();
    let pack_path = root.join("models/packs/qwen4-35b-a3b-nvfp4.phonon");
    let tok_dir = root.join("models/source/nvfp4-official/tokenizer-compat");
    let trace_path = root.join("tests/golden/vllm-0.36.0rc1.dev461-qwen4-nvfp4/trace.json");
    if !pack_path.is_file() || !trace_path.is_file() {
        eprintln!("skipping engine_real_pack_smoke: pack or trace absent");
        return;
    }

    let trace: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&trace_path).unwrap()).unwrap();
    let p0 = &trace["results"][0];
    let prompt_ids: Vec<u32> = p0["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let want_ids: Vec<u32> = p0["token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .take(4)
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let want_lps: Vec<f32> = p0["steps"]
        .as_array()
        .unwrap()
        .iter()
        .take(4)
        .map(|s| s[0]["logprob"].as_f64().unwrap() as f32)
        .collect();

    let opts = EngineOpts {
        kv_mode: KvMode::Nvfp4,
        max_seq_len: 8192,
        mlock_host: false, // keep RSS lean in test runs; page cache stays resident
        upload_dense_to_vram: true,
        ..EngineOpts::default()
    };
    let mut engine = Engine::load(&pack_path, Some(&tok_dir), opts).expect("load engine");
    let mut hooks = HookBus::recording(4);
    let out = engine
        .generate(
            &prompt_ids,
            GenerateOpts {
                max_tokens: 4,
                stop_on_eos: false,
                record_routed_experts: true,
                sampling: None,
            },
            &mut hooks,
        )
        .expect("generate 4 tokens");

    println!(
        "smoke: got_ids={:?} want_ids={:?} prefill={:.1}ms decode={:.1}ms",
        out.token_ids, want_ids, out.prefill_ms, out.decode_ms
    );
    for i in 0..4 {
        println!(
            "  step {i}: got_id={} lp={:.4} (want_id={} lp={:.4}, delta={:.4})",
            out.token_ids[i],
            out.logprobs[i],
            want_ids[i],
            want_lps[i],
            (out.logprobs[i] - want_lps[i]).abs()
        );
    }

    assert_eq!(
        out.token_ids, want_ids,
        "T1 smoke mismatch on first 4 tokens"
    );
    for i in 0..4 {
        let delta = (out.logprobs[i] - want_lps[i]).abs();
        assert!(delta <= 0.25, "T2 smoke step {i}: |delta| = {delta} > 0.25");
    }
}
