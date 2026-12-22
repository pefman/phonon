//! Capture real Qwen4-35B-A3B auxiliary hidden states (attn_in at layers
//! 19,20,23,24,27,28,31,32,35,36) from the v1 pack to empirically verify
//! the exact DFlash 2 tap point against scripts/dflash2_ref.py --verify-taps.
// Reference loops index several parallel arrays by design.
#![allow(clippy::needless_range_loop)]

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use phonon_engine::engine::{Engine, EngineOpts, GenerateOpts};
use phonon_engine::hooks::HookBus;
use phonon_engine::loader::KvMode;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("phonon-engine lives at <repo>/phonon-engine")
        .to_path_buf()
}

#[test]
#[ignore = "loads the 44 GiB v1 pack onto the RTX 5080; run under flock /tmp/phonon-gpu.lock"]
fn capture_dflash2_target_taps_v1() {
    let root = repo_root();
    let pack_path = root.join("models/packs/qwen4-35b-a3b-nvfp4.phonon");
    let tok_dir = root.join("models/source/nvfp4-official/tokenizer-compat");
    let trace_path = root.join("tests/golden/vllm-0.36.0rc1.dev461-qwen4-nvfp4/trace.json");
    let out_path = root.join("models/source/dflash2/target_taps_v1.bin");

    assert!(pack_path.is_file(), "missing {}", pack_path.display());
    assert!(trace_path.is_file(), "missing {}", trace_path.display());

    let trace: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&trace_path).unwrap()).unwrap();
    let results = trace["results"].as_array().unwrap();
    let num_prompts = results.len().min(3);
    let max_new = 16usize;

    let opts = EngineOpts {
        kv_mode: KvMode::Nvfp4,
        max_seq_len: 4096,
        mlock_host: false,
        upload_dense_to_vram: true,
        ..EngineOpts::default()
    };
    let mut engine = Engine::load(&pack_path, Some(&tok_dir), opts).expect("load v1 engine");

    let tap_layers: [usize; 10] = [19, 20, 23, 24, 27, 28, 31, 32, 35, 36];

    let mut out = File::create(&out_path).unwrap();
    out.write_all(b"DF2T").unwrap();
    out.write_all(&1u32.to_le_bytes()).unwrap();
    out.write_all(&(num_prompts as u32).to_le_bytes()).unwrap();
    out.write_all(&(tap_layers.len() as u32).to_le_bytes())
        .unwrap();
    for &li in &tap_layers {
        out.write_all(&(li as u32).to_le_bytes()).unwrap();
    }

    for pi in 0..num_prompts {
        let p = &results[pi];
        let prompt_ids: Vec<u32> = p["prompt_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();

        let mut hooks = HookBus::recording(max_new + 2);
        let out_gen = engine
            .generate(
                &prompt_ids,
                GenerateOpts {
                    max_tokens: max_new,
                    stop_on_eos: false,
                    record_routed_experts: false,
                    sampling: None,
                },
                &mut hooks,
            )
            .expect("generate");

        println!(
            "Prompt {pi}: prompt_len={} gen_len={} first_8={:?}",
            prompt_ids.len(),
            out_gen.token_ids.len(),
            &out_gen.token_ids[..out_gen.token_ids.len().min(8)]
        );

        out.write_all(&(prompt_ids.len() as u32).to_le_bytes())
            .unwrap();
        for &id in &prompt_ids {
            out.write_all(&id.to_le_bytes()).unwrap();
        }
        out.write_all(&(out_gen.token_ids.len() as u32).to_le_bytes())
            .unwrap();
        for &id in &out_gen.token_ids {
            out.write_all(&id.to_le_bytes()).unwrap();
        }

        // Write concatenated [prompt_len + gen_len - 1, 2048] per tap layer.
        // Call 0 = prefill (prompt_len rows); calls 1..gen_len-1 = decode steps (1 row each).
        for &li in &tap_layers {
            let tag = format!("l{li:03}_attn_in");
            let dumps = &hooks.dumps()[&tag];
            let mut all_rows: Vec<f32> = Vec::new();
            for d in dumps {
                all_rows.extend_from_slice(&d.data);
            }
            let total_rows = all_rows.len() / 2048;
            out.write_all(&(total_rows as u32).to_le_bytes()).unwrap();
            let raw: &[u8] = unsafe {
                std::slice::from_raw_parts(all_rows.as_ptr() as *const u8, all_rows.len() * 4)
            };
            out.write_all(raw).unwrap();
        }
    }
    out.flush().unwrap();
    println!("Wrote target tap dump to {}", out_path.display());
}
