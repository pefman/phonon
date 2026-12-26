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
    if let Ok(p) = std::env::var("PHONON_PACK")
        && !p.is_empty()
    {
        let pb = std::path::PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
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
    if let Ok(p) = std::env::var("PHONON_TOKENIZER")
        && !p.is_empty()
    {
        let pb = std::path::PathBuf::from(p);
        if pb.is_dir() {
            return Some(pb);
        }
        if pb.is_file()
            && let Some(parent) = pb.parent()
        {
            return Some(parent.to_path_buf());
        }
    }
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

    let mut eng_off =
        Engine::load(&pack, Some(&tok), make_opts(Some(false), 8, 1)).expect("load dflash off");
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
                first_diff,
                None,
                "DFlash b={block} greedy mismatch on '{label}' at pos {first_diff:?}: got {:?} vs base {:?}",
                first_diff.map(|p| out.token_ids[p]),
                first_diff.map(|p| base[p]),
            );
            assert_eq!(out.token_ids.len(), base.len());
        }

        if block == 8 {
            eng_on.reset_state();
            let pids = eng_on
                .tokenizer()
                .unwrap()
                .encode_ids(prompts[0].1)
                .unwrap();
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
                            controls: Default::default(),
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

#[test]
#[ignore = "measures DFlash 2 acceptance length and speed across block=4..8 on tg128, chat-1k, code, json"]
fn dflash2_block_sweep_workloads() {
    let pack = v2_pack_path().expect("v2 pack not found");
    let tok = tok_dir_path().expect("tokenizer dir not found");

    let chat_wrap = |user: &str| -> String {
        format!(
            "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    };
    let chat_1k_filler = "In distributed systems, consensus protocols like Raft and Paxos ensure replicated state machines agree on a log of commands even when nodes crash or network partitions occur. Leader election, log replication, and safety invariants work together so committed entries are never lost. ".repeat(16);
    let workloads: [(&str, String, usize); 4] = [
        (
            "tg128",
            chat_wrap(
                "Write a clear, detailed technical explanation of how modern GPU memory hierarchies work, covering HBM, L2 cache, shared memory, and register files.",
            ),
            128,
        ),
        (
            "chat-1k",
            chat_wrap(&format!(
                "{chat_1k_filler}\nSummarize the three key properties of Raft consensus in bullet points with concrete examples."
            )),
            128,
        ),
        (
            "code",
            chat_wrap(
                "Implement a complete, self-contained thread-safe LRU cache in Rust using std::collections::HashMap and std::sync::Mutex, with get, put, len, and unit tests.",
            ),
            128,
        ),
        (
            "json",
            chat_wrap(
                "Generate a valid JSON object containing an array of 10 fictional European cities with fields: id, name, country, population, latitude, longitude, and a list of 3 landmarks.",
            ),
            128,
        ),
    ];

    let mut base_tps: Vec<f64> = Vec::new();
    let mut base_tokens: Vec<Vec<u32>> = Vec::new();
    {
        let mut eng =
            Engine::load(&pack, Some(&tok), make_opts(Some(false), 4, 1)).expect("load OFF");
        let mut hooks = HookBus::disabled();
        for (name, prompt, max_tok) in &workloads {
            let ids = eng
                .tokenizer()
                .expect("tok")
                .encode_ids(prompt)
                .expect("encode");
            let gen_opts = GenerateOpts {
                max_tokens: *max_tok,
                stop_on_eos: true,
                record_routed_experts: false,
                sampling: None,
            };
            let g = eng.generate(&ids, gen_opts, &mut hooks).expect("gen OFF");
            let tps =
                (g.token_ids.len().saturating_sub(1)) as f64 / (g.decode_ms / 1000.0).max(1e-6);
            println!(
                "[OFF] {:8} ({:4} prompt tok): {:3} gen tok, {:6.1} tok/s",
                name,
                ids.len(),
                g.token_ids.len(),
                tps
            );
            base_tps.push(tps);
            base_tokens.push(g.token_ids);
        }
    }

    for blk in 4..=8 {
        let mut eng =
            Engine::load(&pack, Some(&tok), make_opts(Some(true), blk, 1)).expect("load DFlash");
        let mut hooks = HookBus::disabled();
        for (idx, (name, prompt, max_tok)) in workloads.iter().enumerate() {
            let ids = eng
                .tokenizer()
                .expect("tok")
                .encode_ids(prompt)
                .expect("encode");
            let gen_opts = GenerateOpts {
                max_tokens: *max_tok,
                stop_on_eos: true,
                record_routed_experts: false,
                sampling: None,
            };
            let g = eng
                .generate(&ids, gen_opts, &mut hooks)
                .expect("gen DFlash");
            if g.token_ids != base_tokens[idx] {
                let pos = g
                    .token_ids
                    .iter()
                    .zip(&base_tokens[idx])
                    .position(|(a, b)| a != b)
                    .unwrap_or(0);
                println!(
                    "  [MISMATCH] {name} b={blk} first_diff_pos={pos}: got={} base={} top5={:?}",
                    g.token_ids[pos],
                    base_tokens[idx][pos],
                    g.top5.get(pos)
                );
            }
            let tps =
                (g.token_ids.len().saturating_sub(1)) as f64 / (g.decode_ms / 1000.0).max(1e-6);
            let st = g.dflash_stats.expect("stats");
            let al = st.mean_accept_len();
            let acc = st.accept_rate() * 100.0;
            println!(
                "[b={}] {:8}: {:6.1} tok/s ({:.2}x), AL={:.2}/{}, acc={:5.1}%, draft={:5.1}ms verify={:6.1}ms rb={:4.1}ms",
                blk,
                name,
                tps,
                tps / base_tps[idx],
                al,
                blk,
                acc,
                st.draft_ms,
                st.verify_ms,
                st.rollback_ms
            );
        }
    }
}

#[test]
#[ignore = "measures verify step latency at T=1,2,4,8 on code prompt"]
fn verify_t_sweep_profile() {
    let pack = v2_pack_path().expect("v2 pack not found");
    let tok = tok_dir_path().expect("tokenizer dir not found");
    let prompt = "<|im_start|>user
Implement a complete, self-contained thread-safe LRU cache in Rust using std::collections::HashMap and std::sync::Mutex, with get, put, len, and unit tests.<|im_end|>
<|im_start|>assistant
<think>

</think>

";
    let gen_opts = GenerateOpts {
        max_tokens: 96,
        stop_on_eos: true,
        record_routed_experts: false,
        sampling: None,
    };
    let t1_ms;
    {
        let mut eng =
            Engine::load(&pack, Some(&tok), make_opts(Some(false), 4, 1)).expect("load OFF");
        let ids = eng
            .tokenizer()
            .expect("tok")
            .encode_ids(prompt)
            .expect("encode");
        let mut hooks = HookBus::disabled();
        // warmup
        let _ = eng
            .generate(
                &ids,
                GenerateOpts {
                    max_tokens: 16,
                    ..gen_opts.clone()
                },
                &mut hooks,
            )
            .expect("warm");
        let g = eng
            .generate(&ids, gen_opts.clone(), &mut hooks)
            .expect("gen OFF");
        let n = g.token_ids.len().saturating_sub(1).max(1);
        t1_ms = g.decode_ms / n as f64;
        println!(
            "[SWEEP T=1] toks={} decode={:.1}ms t1={:.3}ms ({:.1} tok/s)",
            g.token_ids.len(),
            g.decode_ms,
            t1_ms,
            n as f64 / (g.decode_ms / 1000.0)
        );
    }
    for blk in [2usize, 4, 8] {
        let mut eng =
            Engine::load(&pack, Some(&tok), make_opts(Some(true), blk, 1)).expect("load DFlash");
        let ids = eng
            .tokenizer()
            .expect("tok")
            .encode_ids(prompt)
            .expect("encode");
        let mut hooks = HookBus::disabled();
        let _ = eng
            .generate(
                &ids,
                GenerateOpts {
                    max_tokens: 16,
                    ..gen_opts.clone()
                },
                &mut hooks,
            )
            .expect("warm");
        let g = eng
            .generate(&ids, gen_opts.clone(), &mut hooks)
            .expect("gen");
        let n = g.token_ids.len().saturating_sub(1).max(1);
        let st = g.dflash_stats.expect("stats");
        let steps = st.draft_steps.max(1) as f64;
        let v_ms = st.verify_ms / steps;
        let d_ms = st.draft_ms / steps;
        println!(
            "[SWEEP T={}] toks={} steps={} AL={:.2}/{} verify={:.3}ms ({:.2}x T1) draft={:.3}ms decode={:.1}ms ({:.1} tok/s)",
            blk,
            g.token_ids.len(),
            st.draft_steps,
            st.mean_accept_len(),
            blk,
            v_ms,
            v_ms / t1_ms,
            d_ms,
            g.decode_ms,
            n as f64 / (g.decode_ms / 1000.0)
        );
    }
}
