//! Gates M1, M2, M3, M6 for MTP speculative decoding.
//!
//! Run on GPU (serially, under flock):
//!   cargo test --release -p phonon-engine --test mtp -- --ignored --nocapture --test-threads=1

use phonon_engine::engine::{Engine, EngineOpts, GenerateOpts};
use phonon_engine::hooks::HookBus;
use phonon_engine::loader::KvMode;
use phonon_engine::tiering::TierOpts;
use std::path::PathBuf;

fn default_pack_path() -> PathBuf {
    if let Ok(p) = std::env::var("PHONON_PACK") {
        return PathBuf::from(p);
    }
    let p = PathBuf::from("../models/packs/qwen4-35b-a3b-nvfp4.phonon");
    if p.exists() {
        p
    } else {
        PathBuf::from("./models/packs/qwen4-35b-a3b-nvfp4.phonon")
    }
}

fn default_golden_path() -> PathBuf {
    let p = PathBuf::from("../tests/golden/vllm-0.36.0rc1.dev461-qwen4-nvfp4/trace.json");
    if p.exists() {
        p
    } else {
        PathBuf::from("./tests/golden/vllm-0.36.0rc1.dev461-qwen4-nvfp4/trace.json")
    }
}

/// Gate M1: Bit-identity of linear_bf16_w for m=2,3,4 vs repeated m=1.
#[test]
#[ignore]
fn gate_m1_linear_bf16_bit_exact() {
    use phonon_kernels::{alloc_bytes, download_bytes, linear_bf16_w_dev, upload_bytes};

    let k = 2048usize;
    let n = 256usize;
    let m_max = 4usize;

    let mut x_host = vec![0.0f32; m_max * k];
    for (i, v) in x_host.iter_mut().enumerate() {
        *v = (((i * 2654435761) & 0xffff) as f32 / 32768.0) - 1.0;
    }
    let mut w_host = vec![0u16; n * k];
    for (i, v) in w_host.iter_mut().enumerate() {
        let f = ((((i * 1597334677) & 0xffff) as f32 / 32768.0) - 1.0) * 0.25;
        *v = (f.to_bits() >> 16) as u16;
    }

    let x_dev = upload_bytes(unsafe {
        std::slice::from_raw_parts(x_host.as_ptr() as *const u8, x_host.len() * 4)
    })
    .unwrap();
    let w_dev = upload_bytes(unsafe {
        std::slice::from_raw_parts(w_host.as_ptr() as *const u8, w_host.len() * 2)
    })
    .unwrap();

    let mut y_ref = vec![0.0f32; m_max * n];
    let mut y1_dev = alloc_bytes(n * 4).unwrap();
    for row in 0..m_max {
        let x1_dev = upload_bytes(unsafe {
            std::slice::from_raw_parts(x_host[row * k..].as_ptr() as *const u8, k * 4)
        })
        .unwrap();
        linear_bf16_w_dev(&x1_dev, &w_dev, &mut y1_dev, 1, n, k).unwrap();
        let mut tmp = vec![0.0f32; n];
        download_bytes(&y1_dev, unsafe {
            std::slice::from_raw_parts_mut(tmp.as_mut_ptr() as *mut u8, tmp.len() * 4)
        })
        .unwrap();
        y_ref[row * n..(row + 1) * n].copy_from_slice(&tmp);
    }

    let mut ym_dev = alloc_bytes(m_max * n * 4).unwrap();
    for m in 2..=4 {
        linear_bf16_w_dev(&x_dev, &w_dev, &mut ym_dev, m, n, k).unwrap();
        let mut got = vec![0.0f32; m_max * n];
        download_bytes(&ym_dev, unsafe {
            std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4)
        })
        .unwrap();
        for i in 0..(m * n) {
            assert_eq!(
                got[i].to_bits(),
                y_ref[i].to_bits(),
                "linear_bf16_w m={m} mismatch at idx {i}: got {} vs ref {}",
                got[i],
                y_ref[i]
            );
        }
    }
    eprintln!("Gate M1 linear_bf16_w m=2,3,4 vs m=1: BIT-EXACT PASS");
}

/// Gate M3 + M2: End-to-end greedy identity (MTP on draft=1,2,3 vs MTP off) on real pack.
/// Also exercises rollback (M2) on every rejected draft token across all 5 golden prompts.
#[test]
#[ignore]
fn gate_m3_greedy_identity_real_pack() {
    let pack = default_pack_path();
    let golden_path = default_golden_path();
    let raw = std::fs::read_to_string(&golden_path).expect("read golden.json");
    let g: serde_json::Value = serde_json::from_str(&raw).expect("parse golden.json");
    let results = g["results"].as_array().expect("results array");

    let prompts: Vec<(Vec<u32>, usize)> = results
        .iter()
        .map(|r| {
            let pids: Vec<u32> = r["prompt_token_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let n_gen = r["token_ids"].as_array().unwrap().len();
            (pids, n_gen)
        })
        .collect();

    // Baseline: MTP off
    let mut base_outputs: Vec<Vec<u32>> = Vec::new();
    {
        let mut eng = Engine::load(
            &pack,
            None,
            EngineOpts {
                max_seq_len: 2048,
                kv_mode: KvMode::Nvfp4,
                tier: TierOpts::default(),
                mtp: false,
                mtp_draft: 1,
                ..EngineOpts::default()
            },
        )
        .expect("load baseline");
        let mut hooks = HookBus::disabled();
        let mut total_tok = 0usize;
        let mut total_dec_ms = 0.0f64;
        for (pids, n_gen) in &prompts {
            let out = eng
                .generate(
                    pids,
                    GenerateOpts {
                        max_tokens: *n_gen,
                        stop_on_eos: false,
                        record_routed_experts: false,
                        sampling: None,
                    },
                    &mut hooks,
                )
                .expect("base generate");
            total_tok += out.token_ids.len().saturating_sub(1);
            total_dec_ms += out.decode_ms;
            base_outputs.push(out.token_ids);
        }
        eprintln!(
            "Baseline (MTP off): decode {:.1} tok/s ({} tok in {:.1} ms), vram_experts={}",
            total_tok as f64 / (total_dec_ms / 1000.0),
            total_tok,
            total_dec_ms,
            eng.residency_stats().vram_experts
        );
    }

    for draft_k in [1usize, 2, 3] {
        let mut eng = Engine::load(
            &pack,
            None,
            EngineOpts {
                max_seq_len: 2048,
                kv_mode: KvMode::Nvfp4,
                tier: TierOpts::default(),
                mtp: true,
                mtp_draft: draft_k,
                ..EngineOpts::default()
            },
        )
        .expect("load mtp");
        assert!(
            eng.mtp_active(),
            "expected MTP active for draft_k={draft_k}"
        );
        let mut hooks = HookBus::disabled();
        let mut total_tok = 0usize;
        let mut total_dec_ms = 0.0f64;
        let mut agg_prop = [0u64; 3];
        let mut agg_acc = [0u64; 3];
        let mut agg_steps = 0u64;
        let mut agg_draft_ms = 0.0f64;
        let mut agg_verify_ms = 0.0f64;
        for (pi, (pids, n_gen)) in prompts.iter().enumerate() {
            let out = eng
                .generate(
                    pids,
                    GenerateOpts {
                        max_tokens: *n_gen,
                        stop_on_eos: false,
                        record_routed_experts: false,
                        sampling: None,
                    },
                    &mut hooks,
                )
                .expect("mtp generate");
            assert_eq!(
                out.token_ids, base_outputs[pi],
                "Gate M3 FAILED on draft_k={draft_k} prompt {pi}: MTP-on diverged from MTP-off!"
            );
            total_tok += out.token_ids.len().saturating_sub(1);
            total_dec_ms += out.decode_ms;
            if let Some(ms) = out.mtp_stats {
                agg_steps += ms.verify_steps;
                agg_draft_ms += ms.draft_ms;
                agg_verify_ms += ms.verify_ms;
                for j in 0..draft_k {
                    agg_prop[j] += ms.drafted_per_pos[j];
                    agg_acc[j] += ms.accepted_per_pos[j];
                }
            }
        }
        let rates: Vec<String> = (0..draft_k)
            .map(|j| {
                format!(
                    "pos{j}={}/{}({:.1}%)",
                    agg_acc[j],
                    agg_prop[j],
                    if agg_prop[j] > 0 {
                        100.0 * agg_acc[j] as f64 / agg_prop[j] as f64
                    } else {
                        0.0
                    }
                )
            })
            .collect();
        let mean_acc = if agg_steps > 0 {
            agg_acc[..draft_k].iter().sum::<u64>() as f64 / agg_steps as f64
        } else {
            0.0
        };
        let res = eng.residency_stats();
        eprintln!(
            "MTP draft={draft_k}: BIT-EXACT PASS | decode {:.1} tok/s ({} tok in {:.1} ms) | mean_acc={:.2} [{}] | draft={:.1}ms verify={:.1}ms | mtp_vram={:.1}MiB vram_experts={}",
            total_tok as f64 / (total_dec_ms / 1000.0),
            total_tok,
            total_dec_ms,
            mean_acc,
            rates.join(" "),
            agg_draft_ms,
            agg_verify_ms,
            res.mtp_vram_bytes as f64 / (1024.0 * 1024.0),
            res.vram_experts
        );
    }
}

/// Gate M6: Simulated 12 GB (--max-vram 12G) auto-disables MTP cleanly when expert cache would drop below floor.
#[test]
#[ignore]
fn gate_m6_low_vram_auto_disable() {
    let pack = default_pack_path();
    let mut tier = TierOpts::default();
    tier.max_vram_mib = Some(12288);
    let eng = Engine::load(
        &pack,
        None,
        EngineOpts {
            max_seq_len: 8192,
            kv_mode: KvMode::Nvfp4,
            tier,
            mtp: true,
            mtp_draft: 1,
            ..EngineOpts::default()
        },
    )
    .expect("load 12GB simulated");
    let res = eng.residency_stats();
    eprintln!(
        "Gate M6 (max_vram=12G): mtp_active={} vram_experts={} mtp_vram={:.1}MiB",
        res.mtp_active,
        res.vram_experts,
        res.mtp_vram_bytes as f64 / (1024.0 * 1024.0)
    );
    assert!(
        res.vram_experts >= 1024 || !res.mtp_active,
        "12 GB cap must not leave expert cache below floor with MTP enabled"
    );
}
