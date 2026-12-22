//! End-to-end GPU tests for DFlash 2 speculative decoding on Format v2 pack:
//! 1. Exact greedy parity (dflash off vs dflash on at block=4,8) + real speed & acceptance
//! 2. Sampling (T > 0) stability and acceptance

use std::path::Path;
use std::time::Instant;

use phonon_engine::engine::{Engine, EngineOpts, GenerateOpts, SamplingOpts};
use phonon_engine::hooks::HookBus;
use phonon_engine::loader::KvMode;
use phonon_engine::tiering::TierOpts;

fn v2_pack_path() -> Option<std::path::PathBuf> {
    for p in [
        "models/packs/qwen4-35b-a3b-nvfp4-v2.phonon",
        "../models/packs/qwen4-35b-a3b-nvfp4-v2.phonon",
    ] {
        let pb = Path::new(p);
        if pb.exists() {
            return Some(pb.to_path_buf());
        }
    }
    None
}

fn tok_dir_path() -> Option<std::path::PathBuf> {
    for p in [
        "models/source/nvfp4-official",
        "../models/source/nvfp4-official",
    ] {
        let pb = Path::new(p);
        if pb.is_dir() {
            return Some(pb.to_path_buf());
        }
    }
    None
}

fn make_opts(dflash: Option<bool>, dflash_block: usize, max_running: usize) -> EngineOpts {
    EngineOpts {
        kv_mode: KvMode::Nvfp4,
        max_seq_len: 16384,
        mlock_host: false,
        upload_dense_to_vram: true,
        tier: TierOpts::default(),
        mtp: false,
        mtp_draft: 1,
        max_running,
        dflash,
        dflash_block,
    }
}

#[test]
#[ignore = "requires GPU + Format v2 pack with drafter section"]
fn dflash2_greedy_exactness_and_speed() {
    let pack = v2_pack_path().expect("v2 pack not found");
    let tok = tok_dir_path().expect("tokenizer dir not found");

    let prompts = [
        (
            "code",
            "Write a Rust function fn merge_sort<T: Ord + Clone>(slice: &[T]) -> Vec<T> with full implementation and unit tests:\n\nfn merge_sort",
        ),
        (
            "chat",
            "Explain in clear, practical terms how HTTP/2 multiplexing differs from HTTP/1.1 pipelining, and list three concrete trade-offs.",
        ),
        (
            "json",
            "Output a valid JSON array of 5 European capital cities with fields name, country, population, and latitude:\n[\n",
        ),
    ];

    let max_tokens = 128usize;

    let mut eng_off = Engine::load(&pack, Some(&tok), make_opts(Some(false), 8, 1))
        .expect("load dflash off");
    assert!(!eng_off.dflash_active());
    let mut hooks = HookBus::disabled();

    let mut baselines: Vec<(String, Vec<u32>, f64)> = Vec::new();
    for (label, prompt) in &prompts {
        eng_off.reset_state();
        let pids = eng_off.tokenizer().unwrap().encode_ids(prompt).unwrap();
        let t0 = Instant::now();
        let out = eng_off
            .generate(
                &pids,
                GenerateOpts {
                    max_tokens,
                    stop_on_eos: false,
                    record_routed_experts: false,
                    sampling: None,
                },
                &mut hooks,
            )
            .expect("generate off");
        let _elapsed = t0.elapsed().as_secs_f64();
        let dec_toks = out.token_ids.len().saturating_sub(1);
        let tok_s = dec_toks as f64 / (out.decode_ms / 1000.0);
        println!(
            "[OFF] {label:<5}: {} toks, prefill={:.1}ms, decode={:.1}ms ({:.1} tok/s)",
            out.token_ids.len(),
            out.prefill_ms,
            out.decode_ms,
            tok_s
        );
        baselines.push((label.to_string(), out.token_ids, tok_s));
    }
    drop(eng_off);

    for &block in &[8usize, 4usize] {
        let mut eng_on = Engine::load(&pack, Some(&tok), make_opts(Some(true), block, 1))
            .expect("load dflash on");
        assert!(eng_on.dflash_active());
        assert_eq!(eng_on.dflash_block(), block);

        for (i, (label, prompt)) in prompts.iter().enumerate() {
            eng_on.reset_state();
            let pids = eng_on.tokenizer().unwrap().encode_ids(prompt).unwrap();
            let out = eng_on
                .generate(
                    &pids,
                    GenerateOpts {
                        max_tokens,
                        stop_on_eos: false,
                        record_routed_experts: false,
                        sampling: None,
                    },
                    &mut hooks,
                )
                .expect("generate on");
            let dec_toks = out.token_ids.len().saturating_sub(1);
            let tok_s = dec_toks as f64 / (out.decode_ms / 1000.0);
            let st = out.dflash_stats.as_ref().expect("dflash_stats");
            let speedup = tok_s / baselines[i].2;
            println!(
                "[DFLASH b={block}] {label:<5}: {} toks, prefill={:.1}ms, decode={:.1}ms ({:.1} tok/s, {:.2}x), AL={:.2}/{block} (acc={:.1}%), draft={:.1}ms verify={:.1}ms rollback={:.1}ms",
                out.token_ids.len(),
                out.prefill_ms,
                out.decode_ms,
                tok_s,
                speedup,
                st.mean_accept_len(),
                st.accept_rate() * 100.0,
                st.draft_ms,
                st.verify_ms,
                st.rollback_ms,
            );

            let base = &baselines[i].1;
            let first_diff = out
                .token_ids
                .iter()
                .zip(base.iter())
                .position(|(a, b)| a != b);
            assert_eq!(
                first_diff, None,
                "DFlash b={block} greedy mismatch on '{label}' at pos {first_diff:?}: got {:?} vs base {:?}",
                first_diff.map(|p| out.token_ids[p]),
                first_diff.map(|p| base[p]),
            );
            assert_eq!(out.token_ids.len(), base.len());
        }

        if block == 8 {
            eng_on.reset_state();
            let pids = eng_on.tokenizer().unwrap().encode_ids(prompts[0].1).unwrap();
            let out = eng_on
                .generate(
                    &pids,
                    GenerateOpts {
                        max_tokens: 64,
                        stop_on_eos: false,
                        record_routed_experts: false,
                        sampling: Some(SamplingOpts {
                            temperature: 0.7,
                            top_p: 0.9,
                            seed: 12345,
                        }),
                    },
                    &mut hooks,
                )
                .expect("generate sampled");
            let st = out.dflash_stats.as_ref().unwrap();
            let dec_toks = out.token_ids.len().saturating_sub(1);
            let tok_s = dec_toks as f64 / (out.decode_ms / 1000.0);
            println!(
                "[DFLASH b=8 T=0.7] code: {} toks ({:.1} tok/s), AL={:.2}/8 (acc={:.1}%)",
                out.token_ids.len(),
                tok_s,
                st.mean_accept_len(),
                st.accept_rate() * 100.0,
            );
            assert_eq!(out.token_ids.len(), 64);
        }
        drop(eng_on);
    }
}

