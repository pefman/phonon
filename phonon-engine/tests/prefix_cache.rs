//! GPU tests for the prompt-prefix cache: a request that reuses cached prefix state must
//! produce greedy output token-identical to a cold run of the same prompt.
//!
//! Run serially under the GPU lock:
//! cargo test --release -p phonon-engine --test prefix_cache -- --ignored --nocapture --test-threads=1

use std::path::{Path, PathBuf};

use phonon_engine::engine::{Engine, EngineOpts, GenerateOpts, PrefixCacheMode};
use phonon_engine::hooks::HookBus;
use phonon_engine::loader::KvMode;
use phonon_engine::tiering::TierOpts;

fn find(env: &str, candidates: &[&str], dir: bool) -> Option<PathBuf> {
    if let Ok(p) = std::env::var(env)
        && !p.is_empty()
    {
        let pb = PathBuf::from(p);
        if (dir && pb.is_dir()) || (!dir && pb.exists()) {
            return Some(pb);
        }
        if dir
            && pb.is_file()
            && let Some(parent) = pb.parent()
        {
            return Some(parent.to_path_buf());
        }
    }
    candidates
        .iter()
        .map(Path::new)
        .find(|p| if dir { p.is_dir() } else { p.exists() })
        .map(Path::to_path_buf)
}

fn load(dflash: bool) -> Engine {
    let pack = find(
        "PHONON_PACK",
        &[
            "models/packs/qwen4-35b-a3b-nvfp4-v2.phonon",
            "../models/packs/qwen4-35b-a3b-nvfp4-v2.phonon",
        ],
        false,
    )
    .expect("pack not found");
    let tok = find(
        "PHONON_TOKENIZER",
        &[
            "models/source/nvfp4-official",
            "../models/source/nvfp4-official",
        ],
        true,
    )
    .expect("tokenizer dir not found");
    Engine::load(
        &pack,
        Some(&tok),
        EngineOpts {
            kv_mode: KvMode::Nvfp4,
            max_seq_len: 16384,
            mlock_host: false,
            upload_dense_to_vram: true,
            tier: TierOpts::default(),
            max_running: 1,
            dflash: Some(dflash),
            dflash_block: 4,
        },
    )
    .expect("load engine")
}

fn long_text(seed: usize, lines: usize) -> String {
    let topics = [
        "the read_file tool returns the contents of a file at an absolute path",
        "the edit tool replaces an exact string in a file and fails if it is not unique",
        "the bash tool runs a shell command with a timeout in milliseconds",
        "the grep tool searches file contents with a regular expression",
        "the glob tool lists files matching a pattern sorted by modification time",
        "the todo tool tracks multi-step tasks with pending and completed states",
    ];
    let mut s = String::new();
    for i in 0..lines {
        s.push_str(&format!(
            "Rule {}.{}: {} (parameter set {}).\n",
            seed,
            i,
            topics[(i * 7 + seed) % topics.len()],
            (i * 31 + seed * 17) % 97
        ));
    }
    s
}

fn greedy(eng: &mut Engine, ids: &[u32], n: usize) -> Vec<u32> {
    let mut hooks = HookBus::disabled();
    eng.generate_streaming(
        ids,
        GenerateOpts {
            max_tokens: n,
            stop_on_eos: false,
            record_routed_experts: false,
            sampling: None,
        },
        &mut hooks,
        |_, _| true,
    )
    .expect("generate")
    .token_ids
}

fn check_engine(dflash: bool) {
    let mut eng = load(dflash);
    let chunk = eng.prefill_chunk_size();
    let tok = eng.tokenizer().unwrap();
    let system = long_text(1, 260);
    let turn1 = format!(
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nList the tools.<|im_end|>\n<|im_start|>assistant\n"
    );
    let turn2 = format!(
        "{turn1}The tools are read_file, edit and bash.<|im_end|>\n<|im_start|>user\nWhich tool searches file contents?<|im_end|>\n<|im_start|>assistant\n"
    );
    let other = format!(
        "<|im_start|>system\n{}{}<|im_end|>\n",
        &system[..system.len() / 2],
        long_text(2, 60)
    );
    let p1 = tok.encode_ids(&turn1).unwrap();
    let p2 = tok.encode_ids(&turn2).unwrap();
    let p3 = tok.encode_ids(&other).unwrap();
    assert!(
        p1.len() > 2 * chunk,
        "prompt too short: {} tokens",
        p1.len()
    );
    let n = 48;

    assert_eq!(
        eng.prefix_cache_mode(),
        PrefixCacheMode::Fast,
        "fast must be the default"
    );

    // Verify Off mode never reports cached tokens.
    eng.set_prefix_cache_mode(PrefixCacheMode::Off);
    let _ = greedy(&mut eng, &p1, 4);
    assert_eq!(eng.last_cached_tokens(), 0);

    // Cold references in Exact mode (fresh slot per prompt, cache miss).
    eng.set_prefix_cache_mode(PrefixCacheMode::Exact);
    eng.reset_slot(0);
    let cold1 = greedy(&mut eng, &p1, n);
    assert_eq!(eng.last_cached_tokens(), 0);
    eng.reset_slot(0);
    let cold2 = greedy(&mut eng, &p2, n);
    assert_eq!(eng.last_cached_tokens(), 0);
    eng.reset_slot(0);
    let cold3 = greedy(&mut eng, &p3, n);
    assert_eq!(eng.last_cached_tokens(), 0);

    // Exact mode: chunk-aligned restores must stay bit-identical to cold.
    eng.reset_slot(0);
    let warm1 = greedy(&mut eng, &p1, n);
    assert_eq!(eng.last_cached_tokens(), 0, "first request must miss");
    assert!(eng.prefix_snapshot_count() >= 2);
    let warm2 = greedy(&mut eng, &p2, n);
    let hit2 = eng.last_cached_tokens();
    let warm1b = greedy(&mut eng, &p1, n);
    let hit1b = eng.last_cached_tokens();
    let warm3 = greedy(&mut eng, &p3, n);
    let hit3 = eng.last_cached_tokens();
    eprintln!(
        "dflash={dflash} chunk={chunk} p1={} p2={} p3={} hit2={hit2} hit1b={hit1b} hit3={hit3}",
        p1.len(),
        p2.len(),
        p3.len()
    );
    assert!(hit2 >= chunk && hit2.is_multiple_of(chunk) && hit2 < p2.len());
    assert!(hit1b >= chunk && hit1b < p1.len());
    assert!(hit3.is_multiple_of(chunk) && hit3 < p3.len());
    assert_eq!(warm1, cold1, "turn1 (miss) diverged");
    assert_eq!(warm2, cold2, "turn2 (cache hit) diverged from cold run");
    assert_eq!(warm1b, cold1, "turn1 replay (cache hit) diverged");
    assert_eq!(warm3, cold3, "partial-prefix prompt diverged");

    // Any slot reset (e.g. batched scheduling) invalidates the cache.
    eng.reset_slot(0);
    let after_reset = greedy(&mut eng, &p2, n);
    assert_eq!(eng.last_cached_tokens(), 0);
    assert_eq!(after_reset, cold2);
}

#[test]
#[ignore = "requires GPU + Phonon pack"]
fn prefix_cache_exact_dflash_off() {
    check_engine(false);
}

#[test]
#[ignore = "requires GPU + Format v2 pack with drafter section"]
fn prefix_cache_exact_dflash_on() {
    check_engine(true);
}

fn log_softmax_and_argmax(logits: &[f32]) -> (Vec<f32>, u32) {
    let mut max_v = f32::NEG_INFINITY;
    let mut argmax = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_v {
            max_v = v;
            argmax = i;
        }
    }
    let sum_exp: f64 = logits.iter().map(|&v| ((v - max_v) as f64).exp()).sum();
    let log_z = max_v as f64 + sum_exp.ln();
    let lp = logits.iter().map(|&v| (v as f64 - log_z) as f32).collect();
    (lp, argmax as u32)
}

fn kld_nats(ref_lp: &[f32], test_lp: &[f32]) -> f64 {
    let mut kl = 0.0f64;
    for (&lc, &lw) in ref_lp.iter().zip(test_lp.iter()) {
        let pc = (lc as f64).exp();
        if pc > 1e-12 {
            kl += pc * (lc as f64 - lw as f64);
        }
    }
    kl.max(0.0)
}

fn eval_continuation_chunked_cold(
    eng: &mut Engine,
    prompt: &[u32],
    cont: &[u32],
    splits: &[usize],
) -> Vec<Vec<f32>> {
    eng.set_prefix_cache_mode(PrefixCacheMode::Off);
    eng.reset_state();
    let max_chunk = eng.prefill_chunk_size();
    let mut logits = Vec::new();
    let mut start = 0usize;
    for &end in splits.iter().chain(std::iter::once(&prompt.len())) {
        let end = end.min(prompt.len());
        while start < end {
            let step = (start + max_chunk).min(end);
            logits = eng
                .forward_logits(&prompt[start..step])
                .expect("chunk forward");
            start = step;
        }
    }
    let mut all = Vec::with_capacity(cont.len());
    for (i, &tid) in cont.iter().enumerate() {
        all.push(logits.clone());
        if i + 1 < cont.len() {
            logits = eng.forward_logits(&[tid]).expect("forward_logits");
        }
    }
    all
}

fn eval_continuation_logits(
    eng: &mut Engine,
    prompt: &[u32],
    cont: &[u32],
) -> (Vec<Vec<f32>>, usize) {
    let mut all = Vec::with_capacity(cont.len());
    let mut logits = eng
        .prefill_prompt_logits(prompt)
        .expect("prefill_prompt_logits");
    let cached = eng.last_cached_tokens();
    for (i, &tid) in cont.iter().enumerate() {
        all.push(logits.clone());
        if i + 1 < cont.len() {
            logits = eng.forward_logits(&[tid]).expect("forward_logits");
        }
    }
    (all, cached)
}

/// Fast mode (default): on multi-turn prompts with fixed reference continuations, verify:
/// 1) Snapshot + restore is bit-exact to continuing live in VRAM (KLD == 0.0),
/// 2) Warm fast-mode logits stay in the same quality class as cold (PPL ratio <= 1.010,
///    low KLD, high Top-1 agreement — matching the 40-layer W4A4 chunk-split floor).
#[test]
#[ignore = "requires GPU + Phonon pack"]
fn prefix_cache_fast_warm_vs_cold_quality() {
    let mut eng = load(false);
    assert_eq!(eng.prefix_cache_mode(), PrefixCacheMode::Fast);

    let cases: &[(&str, &str, &str, &str)] = &[
        (
            "You are a Rust systems programmer helping debug a high-throughput inference server.",
            "Explain how pinned host memory speeds up PCIe DMA transfers in 2 sentences.",
            "Now give a 3-bullet checklist for avoiding host memory fragmentation.",
            "- Pre-allocate fixed-size pinned host buffers once at startup and reuse them from a free list.\n- Avoid allocating or freeing large pinned regions per request on the hot path.\n- Cap the total number of retained snapshots and recycle oldest slots cleanly when full.",
        ),
        (
            "You are a concise mathematics tutor. Give clear, step-by-step solutions.",
            "Solve 3x + 7 = 22 and verify the answer.",
            "Now solve 5y - 4 = 3y + 10 using the same style.",
            "1. Subtract 3y from both sides: 2y - 4 = 10.\n2. Add 4 to both sides: 2y = 14.\n3. Divide both sides by 2: y = 7.\nVerification: 5(7) - 4 = 31 and 3(7) + 10 = 31.",
        ),
        (
            "You are a Linux kernel and networking engineer.",
            "What is the difference between epoll edge-triggered and level-triggered modes?",
            "When should a server prefer edge-triggered mode with non-blocking sockets?",
            "Edge-triggered mode is best when handling many concurrent connections with non-blocking I/O, because it reduces redundant wakeup notifications once you drain the socket buffer until EAGAIN.",
        ),
        (
            "You are a software architect reviewing an OpenAI-compatible HTTP API.",
            "List three invariants for Server-Sent Events streaming responses.",
            "How should usage token counts be reported at the end of a stream?",
            "When stream_options.include_usage is true, emit a final data chunk with an empty choices array and a populated usage object containing prompt_tokens, completion_tokens, and total_tokens right before data: [DONE].",
        ),
        (
            "You are a database internals specialist.",
            "Compare B+Tree and LSM-Tree write amplification briefly.",
            "Which one fits write-heavy time-series ingestion better, and why?",
            "An LSM-Tree fits write-heavy time-series ingestion better because sequential memtable flushes and append-only SSTables avoid random in-place page writes, sustaining much higher ingest throughput.",
        ),
        (
            "You are a coding assistant with access to read_file, edit, grep, glob, and bash tools.",
            "Which tool should be used to search file contents with a regex?",
            "Which tool replaces an exact string in a file, and what happens if it is not unique?",
            "The edit tool replaces an exact string in a file. If the target string appears more than once and is not unique, the edit tool fails with an error so you can provide more surrounding context.",
        ),
    ];

    let encoded: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)> = {
        let tok = eng.tokenizer().unwrap();
        cases
            .iter()
            .enumerate()
            .map(|(ci, (role, q1, q2, ans2))| {
                let ctx = long_text(ci + 10, 90);
                let turn1 = format!(
                    "<|im_start|>system\n{role}\n\nReference notes:\n{ctx}<|im_end|>\n<|im_start|>user\n{q1}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
                );
                let p1 = tok.encode_ids(&turn1).unwrap();
                let tail2 = tok
                    .encode_ids(&format!(
                        "<|im_end|>\n<|im_start|>user\n{q2}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
                    ))
                    .unwrap();
                let cont2 = tok.encode_ids(ans2).unwrap();
                (p1, tail2, cont2)
            })
            .collect()
    };

    let mut total_kld = 0.0f64;
    let mut top1_hits = 0usize;
    let mut total_steps = 0usize;
    let mut nll_cold = 0.0f64;
    let mut nll_warm = 0.0f64;
    let mut live_restore_max_kld = 0.0f64;
    let mut split_kld = 0.0f64;
    let mut split_top1 = 0usize;
    let mut nll_split = 0.0f64;
    let mut c512_kld = 0.0f64;
    let mut c512_top1 = 0usize;
    let mut nll_c512 = 0.0f64;

    for (ci, (p1, tail2, cont2)) in encoded.iter().enumerate() {
        // Turn 1 in Fast mode (writes chunk, prompt-end, and post-reply snapshots).
        eng.set_prefix_cache_mode(PrefixCacheMode::Fast);
        let reply1 = greedy(&mut eng, p1, 24);
        let mut p2 = p1.clone();
        p2.extend_from_slice(&reply1);
        p2.extend_from_slice(tail2);

        // Cold reference on fixed continuation.
        eng.set_prefix_cache_mode(PrefixCacheMode::Off);
        let (cold_logits, c_hit) = eval_continuation_logits(&mut eng, &p2, cont2);
        assert_eq!(c_hit, 0);

        // Warm Fast mode: run turn 1, then evaluate turn 2 from post-reply snapshot.
        eng.set_prefix_cache_mode(PrefixCacheMode::Fast);
        let _ = greedy(&mut eng, p1, 24);
        let (warm_logits, w_hit) = eval_continuation_logits(&mut eng, &p2, cont2);
        assert!(
            w_hit >= p1.len() && w_hit < p2.len(),
            "case {ci}: expected junction/post-reply hit, got {w_hit} (p1={} p2={})",
            p1.len(),
            p2.len()
        );

        // On case 0, also verify snapshot+restore is bit-exact (0.0 KLD) vs live continuation.
        if ci == 0 {
            eng.set_prefix_cache_mode(PrefixCacheMode::Off);
            let _ = greedy(&mut eng, p1, 24);
            let mut live_l = eng.forward_logits(&p2[w_hit..]).expect("live forward");
            for (s, &tid) in cont2.iter().enumerate() {
                let (llp, _) = log_softmax_and_argmax(&live_l);
                let (wlp, _) = log_softmax_and_argmax(&warm_logits[s]);
                live_restore_max_kld = live_restore_max_kld.max(kld_nats(&llp, &wlp));
                if s + 1 < cont2.len() {
                    live_l = eng.forward_logits(&[tid]).expect("live step");
                }
            }
        }

        // Cold-vs-cold baselines with prefix cache OFF:
        // (1) Pure chunk split at w_hit (no snapshot, no decode tokens in between).
        let split_logits = eval_continuation_chunked_cold(&mut eng, &p2, cont2, &[w_hit]);
        // (2) Fixed 512-token chunks vs default 2048-token chunks.
        let mut c512_splits = Vec::new();
        let mut pos = 512usize;
        while pos < p2.len() {
            c512_splits.push(pos);
            pos += 512;
        }
        let c512_logits = eval_continuation_chunked_cold(&mut eng, &p2, cont2, &c512_splits);

        let mut c_kld = 0.0f64;
        let mut c_top1 = 0usize;
        let mut cs_kld = 0.0f64;
        let mut cs_top1 = 0usize;
        let mut c5_kld = 0.0f64;
        let mut c5_top1 = 0usize;
        for (idx, &tid) in cont2.iter().enumerate() {
            let (clp, carg) = log_softmax_and_argmax(&cold_logits[idx]);
            let (wlp, warg) = log_softmax_and_argmax(&warm_logits[idx]);
            let (slp, sarg) = log_softmax_and_argmax(&split_logits[idx]);
            let (c5lp, c5arg) = log_softmax_and_argmax(&c512_logits[idx]);
            let kl = kld_nats(&clp, &wlp);
            let skl = kld_nats(&clp, &slp);
            let c5kl = kld_nats(&clp, &c5lp);
            c_kld += kl;
            total_kld += kl;
            cs_kld += skl;
            split_kld += skl;
            c5_kld += c5kl;
            c512_kld += c5kl;
            nll_cold += -(clp[tid as usize] as f64);
            nll_warm += -(wlp[tid as usize] as f64);
            nll_split += -(slp[tid as usize] as f64);
            nll_c512 += -(c5lp[tid as usize] as f64);
            if carg == warg {
                c_top1 += 1;
                top1_hits += 1;
            }
            if carg == sarg {
                cs_top1 += 1;
                split_top1 += 1;
            }
            if carg == c5arg {
                c5_top1 += 1;
                c512_top1 += 1;
            }
            total_steps += 1;
        }
        let n_t = cont2.len() as f64;
        eprintln!(
            "  case {ci}: p1={} p2={} hit={w_hit} toks={} | warm_fast kld={:.5} top1={:.1}% | cold_split kld={:.5} top1={:.1}% | cold_512 kld={:.5} top1={:.1}%",
            p1.len(),
            p2.len(),
            cont2.len(),
            c_kld / n_t,
            100.0 * c_top1 as f64 / n_t,
            cs_kld / n_t,
            100.0 * cs_top1 as f64 / n_t,
            c5_kld / n_t,
            100.0 * c5_top1 as f64 / n_t,
        );
    }

    let mean_kld = total_kld / total_steps as f64;
    let top1_pct = 100.0 * top1_hits as f64 / total_steps as f64;
    let ppl_cold = (nll_cold / total_steps as f64).exp();
    let ppl_warm = (nll_warm / total_steps as f64).exp();
    let ppl_ratio = ppl_warm / ppl_cold;
    let split_mean_kld = split_kld / total_steps as f64;
    let split_top1_pct = 100.0 * split_top1 as f64 / total_steps as f64;
    let ppl_split = (nll_split / total_steps as f64).exp();
    let c512_mean_kld = c512_kld / total_steps as f64;
    let c512_top1_pct = 100.0 * c512_top1 as f64 / total_steps as f64;
    let ppl_c512 = (nll_c512 / total_steps as f64).exp();
    eprintln!(
        "fast warm-vs-cold OVERALL: steps={total_steps} mean_kld={mean_kld:.6} top1={top1_pct:.2}% ({top1_hits}/{total_steps}) ppl_cold={ppl_cold:.4} ppl_warm={ppl_warm:.4} ppl_ratio={ppl_ratio:.5} live_vs_restore_max_kld={live_restore_max_kld:.10}"
    );
    eprintln!(
        "cold-split-at-hit OVERALL: steps={total_steps} mean_kld={split_mean_kld:.6} top1={split_top1_pct:.2}% ({split_top1}/{total_steps}) ppl_split={ppl_split:.4} ppl_ratio={:.5}",
        ppl_split / ppl_cold
    );
    eprintln!(
        "cold-chunk-512    OVERALL: steps={total_steps} mean_kld={c512_mean_kld:.6} top1={c512_top1_pct:.2}% ({c512_top1}/{total_steps}) ppl_c512={ppl_c512:.4} ppl_ratio={:.5}",
        ppl_c512 / ppl_cold
    );
    assert!(
        live_restore_max_kld < 1e-7,
        "snapshot restore differed from live continuation: max_kld={live_restore_max_kld}"
    );
    assert!(
        ppl_ratio <= 1.010,
        "warm-vs-cold PPL ratio {ppl_ratio:.5} exceeds 1.010"
    );
    assert!(
        mean_kld <= split_mean_kld + 0.02,
        "warm-vs-cold KLD {mean_kld:.6} exceeds cold-split baseline {split_mean_kld:.6} + 0.02"
    );
    assert!(
        top1_pct >= 85.0,
        "warm-vs-cold Top-1 {top1_pct:.2}% below 85.0%"
    );
}

/// Multi-conversation interleaving (A1 -> B1 -> A2 -> B2):
/// 1) Exact mode: disjoint sessions A and B both get warm hits after interleaving and produce
///    100% token-identical greedy output to cold runs.
/// 2) Fast mode: cross-session restore after slot 0 VRAM is completely overwritten by session B
///    is bit-exact to continuing session A live (KLD < 1e-7), and shared-system-prompt sessions
///    share the common prefix KV cleanly.
#[test]
#[ignore = "requires GPU + Phonon pack"]
fn prefix_cache_multi_session_interleaved() {
    let mut eng = load(false);
    let chunk = eng.prefill_chunk_size();
    let tok = eng.tokenizer().unwrap();

    // Two completely disjoint sessions (different system prompts, no shared prefix).
    let sys_a = long_text(101, 220);
    let sys_b = long_text(202, 220);
    let a1_str = format!(
        "<|im_start|>system\nSession A notes:\n{sys_a}<|im_end|>\n<|im_start|>user\nSummarize rule 1.<|im_end|>\n<|im_start|>assistant\n"
    );
    let b1_str = format!(
        "<|im_start|>system\nSession B notes:\n{sys_b}<|im_end|>\n<|im_start|>user\nSummarize rule 2.<|im_end|>\n<|im_start|>assistant\n"
    );
    let a2_str = format!(
        "{a1_str}Rule 1 requires verifying checksums.<|im_end|>\n<|im_start|>user\nGive one example.<|im_end|>\n<|im_start|>assistant\n"
    );
    let b2_str = format!(
        "{b1_str}Rule 2 requires bounded queues.<|im_end|>\n<|im_start|>user\nGive one example.<|im_end|>\n<|im_start|>assistant\n"
    );
    let a1 = tok.encode_ids(&a1_str).unwrap();
    let b1 = tok.encode_ids(&b1_str).unwrap();
    let a2 = tok.encode_ids(&a2_str).unwrap();
    let b2 = tok.encode_ids(&b2_str).unwrap();
    assert!(a1.len() > chunk && b1.len() > chunk);
    let n = 32;

    // Cold references in Exact mode (fresh slot per prompt, cache miss).
    eng.set_prefix_cache_mode(PrefixCacheMode::Exact);
    eng.reset_slot(0);
    let cold_a2 = greedy(&mut eng, &a2, n);
    assert_eq!(eng.last_cached_tokens(), 0);
    eng.reset_slot(0);
    let cold_b2 = greedy(&mut eng, &b2, n);
    assert_eq!(eng.last_cached_tokens(), 0);

    // 1. Exact mode: A1 -> B1 -> A2 -> B2 must hit warm for BOTH A2 and B2 and match cold bit-for-bit.
    eng.set_prefix_cache_mode(PrefixCacheMode::Exact);
    eng.reset_slot(0);
    let _ = greedy(&mut eng, &a1, 16);
    assert_eq!(eng.last_cached_tokens(), 0);
    let _ = greedy(&mut eng, &b1, 16);
    assert_eq!(eng.last_cached_tokens(), 0);
    let warm_a2 = greedy(&mut eng, &a2, n);
    let hit_a2 = eng.last_cached_tokens();
    let warm_b2 = greedy(&mut eng, &b2, n);
    let hit_b2 = eng.last_cached_tokens();
    eprintln!(
        "multi-session EXACT: a1={} b1={} hit_a2={hit_a2} hit_b2={hit_b2} stats={:?}",
        a1.len(),
        b1.len(),
        eng.prefix_cache_stats()
    );
    assert!(hit_a2 >= chunk && hit_a2.is_multiple_of(chunk));
    assert!(hit_b2 >= chunk && hit_b2.is_multiple_of(chunk));
    assert_eq!(warm_a2, cold_a2, "interleaved Exact A2 diverged from cold");
    assert_eq!(warm_b2, cold_b2, "interleaved Exact B2 diverged from cold");

    // 2. Fast mode: cross-session restore bit-exactness (live vs restore after B overwrites slot 0 VRAM).
    eng.set_prefix_cache_mode(PrefixCacheMode::Fast);
    eng.reset_slot(0);
    let tail_a = &a2[a1.len()..];
    // Run A1 and capture prompt-end snapshot, then continue LIVE in VRAM with tail_a.
    let _ = eng.prefill_prompt_logits(&a1).expect("prefill a1");
    assert_eq!(eng.last_cached_tokens(), 0);
    let live_a2_logits = eng.forward_logits(tail_a).expect("live tail_a");

    // Now run completely disjoint B1 to overwrite slot 0's VRAM KV + GDN + PLE state.
    let _ = eng.prefill_prompt_logits(&b1).expect("prefill b1");
    assert_eq!(eng.last_cached_tokens(), 0);

    // Now restore A1 from host radix cache (full KV + recurrent restore!) and prefill tail_a.
    let restored_a2_logits = eng.prefill_prompt_logits(&a2).expect("restored a2");
    let hit_a2_fast = eng.last_cached_tokens();
    assert_eq!(
        hit_a2_fast,
        a1.len(),
        "Fast mode must restore exact prompt-end of A1 after B1"
    );
    let (llp, larg) = log_softmax_and_argmax(&live_a2_logits);
    let (rlp, rarg) = log_softmax_and_argmax(&restored_a2_logits);
    let kl = kld_nats(&llp, &rlp);
    eprintln!(
        "multi-session FAST cross-session live_vs_restore: hit={hit_a2_fast} kld={kl:.10} argmax={larg}/{rarg}"
    );
    assert!(
        kl < 1e-7,
        "cross-session KV+recurrent restore diverged from live: kld={kl}"
    );
    assert_eq!(larg, rarg);

    // And B2 must ALSO hit warm after A2!
    let _ = eng.prefill_prompt_logits(&b2).expect("restored b2");
    let hit_b2_fast = eng.last_cached_tokens();
    assert_eq!(
        hit_b2_fast,
        b1.len(),
        "Fast mode must restore exact prompt-end of B1 after A2"
    );
}

/// LRU eviction under a tight RAM budget: when only one session fits, inserting session B
/// evicts session A cleanly while keeping B warm and staying within the configured budget.
#[test]
#[ignore = "requires GPU + Phonon pack"]
fn prefix_cache_lru_eviction() {
    let mut eng = load(false);
    let tok = eng.tokenizer().unwrap();
    let chunk = eng.prefill_chunk_size();

    let s1 = format!(
        "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\nPing 1.<|im_end|>\n<|im_start|>assistant\n",
        long_text(301, 160)
    );
    let s2 = format!(
        "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\nPing 2.<|im_end|>\n<|im_start|>assistant\n",
        long_text(402, 160)
    );
    let p1 = tok.encode_ids(&s1).unwrap();
    let p2 = tok.encode_ids(&s2).unwrap();
    assert!(p1.len() > chunk && p2.len() > chunk);
    let mut p1_follow = p1.clone();
    p1_follow.extend_from_slice(&tok.encode_ids("Ok.<|im_end|>\n").unwrap());
    let mut p2_follow = p2.clone();
    p2_follow.extend_from_slice(&tok.encode_ids("Ok.<|im_end|>\n").unwrap());

    eng.set_prefix_cache_mode(PrefixCacheMode::Fast);
    eng.reset_slot(0);
    // Measure exact memory of one session (1 prompt-end + chunk snapshots).
    let _ = eng.prefill_prompt_logits(&p1).expect("p1");
    let st1 = eng.prefix_cache_stats();
    eprintln!("eviction test after p1: {st1:?}");
    assert!(st1.ram_bytes > 0);

    // Tight budget: enough for 1 session's KV + leaf snapshot, NOT enough for 2 sessions.
    let tight_budget = st1.ram_bytes + 8 * 1024 * 1024;
    eng.set_prefix_cache_budgets(tight_budget, 0);

    // Insert session 2 -> must evict session 1 (LRU) to stay within budget.
    let _ = eng.prefill_prompt_logits(&p2).expect("p2");
    let st2 = eng.prefix_cache_stats();
    eprintln!("eviction test after p2 (budget={tight_budget}): {st2:?}");
    assert!(
        st2.evictions >= 1,
        "expected LRU eviction when second session exceeded tight budget"
    );
    assert!(
        st2.ram_bytes <= tight_budget,
        "ram_bytes {} exceeded tight budget {}",
        st2.ram_bytes,
        tight_budget
    );

    // Session 2 must hit warm; session 1 must have been evicted (miss).
    let _ = eng.prefill_prompt_logits(&p2_follow).expect("p2_follow");
    assert_eq!(eng.last_cached_tokens(), p2.len(), "p2 must stay warm");
    let _ = eng.prefill_prompt_logits(&p1_follow).expect("p1_follow");
    assert_eq!(
        eng.last_cached_tokens(),
        0,
        "evicted p1 must miss under tight budget"
    );
}

fn load_batched(max_running: usize, dflash: bool) -> Engine {
    let pack = find(
        "PHONON_PACK",
        &[
            "models/packs/qwen4-35b-a3b-nvfp4-v2.phonon",
            "../models/packs/qwen4-35b-a3b-nvfp4-v2.phonon",
        ],
        false,
    )
    .expect("pack not found");
    let tok = find(
        "PHONON_TOKENIZER",
        &[
            "models/source/nvfp4-official/tokenizer-compat",
            "models/source/nvfp4-official",
            "../models/source/nvfp4-official/tokenizer-compat",
            "../models/source/nvfp4-official",
        ],
        true,
    )
    .expect("tokenizer dir not found");
    Engine::load(
        &pack,
        Some(&tok),
        EngineOpts {
            kv_mode: KvMode::Nvfp4,
            max_seq_len: 16384,
            mlock_host: false,
            upload_dense_to_vram: true,
            tier: TierOpts::default(),
            max_running,
            dflash: Some(dflash),
            dflash_block: 4,
        },
    )
    .expect("load batched engine")
}

/// Prefill one slot from `start` to `prompt.len()` in aligned chunks of `chunk_limit`,
/// snapshotting each chunk end when `snapshot` is true, and return the first greedy token.
fn prefill_slot_aligned(
    eng: &mut Engine,
    slot_id: usize,
    prompt: &[u32],
    start: usize,
    chunk_limit: usize,
    snapshot: bool,
) -> u32 {
    let mut off = start;
    loop {
        let end = ((off / chunk_limit + 1) * chunk_limit).min(prompt.len());
        let is_last = end == prompt.len();
        let out = eng
            .prefill_slot_chunk(slot_id, &prompt[off..end], is_last, true)
            .expect("prefill_slot_chunk");
        if snapshot {
            eng.snapshot_slot_prefix(slot_id, end)
                .expect("snapshot_slot_prefix");
        }
        if is_last {
            let mut rng = 1u64;
            return Engine::sample_step_out(out.expect("last chunk out"), None, &mut rng).0;
        }
        off = end;
    }
}

/// Cold greedy reference for a single prompt on a batched engine using exact `chunk_limit` chunks.
fn cold_slot_greedy(
    eng: &mut Engine,
    slot_id: usize,
    prompt: &[u32],
    chunk_limit: usize,
    n_tokens: usize,
) -> Vec<u32> {
    eng.reset_slot(slot_id);
    let mut toks = Vec::with_capacity(n_tokens);
    let first = prefill_slot_aligned(eng, slot_id, prompt, 0, chunk_limit, false);
    toks.push(first);
    let mut rng = 1u64;
    for _ in 1..n_tokens {
        let last = *toks.last().unwrap();
        let outs = eng
            .decode_batch_step(&[(slot_id, last)], true)
            .expect("decode_batch_step");
        let tid = Engine::sample_step_out(outs.into_iter().next().unwrap(), None, &mut rng).0;
        toks.push(tid);
    }
    toks
}

/// Batched Exact mode (`--max-running 4`): concurrent slots sharing a full or partial prefix
/// restore from live sibling slots (including flushing deferred KV owned by another active slot),
/// decode concurrently in a batch, and produce greedy output 100% bit-identical to cold prefill.
#[test]
#[ignore = "requires GPU + Phonon pack"]
fn prefix_cache_batched_exact_bit_identical() {
    let mut eng = load_batched(4, false);
    let tok = eng.tokenizer().unwrap();
    let chunk = eng.prefill_chunk_size();

    let shared_a = long_text(501, 140);
    let shared_b = long_text(502, 140);
    let p_a = tok
        .encode_ids(&format!(
            "<|im_start|>system
{shared_a}{shared_b}<|im_end|>
<|im_start|>user
Summarize rule 501.0 in one sentence.<|im_end|>
<|im_start|>assistant
"
        ))
        .unwrap();
    let p_b = tok
        .encode_ids(&format!(
            "<|im_start|>system
{shared_a}{shared_b}<|im_end|>
<|im_start|>user
Summarize rule 502.3 in one sentence.<|im_end|>
<|im_start|>assistant
"
        ))
        .unwrap();
    let p_partial = tok
        .encode_ids(&format!(
            "<|im_start|>system
{shared_a}Extra override section.
<|im_end|>
<|im_start|>user
List two key rules.<|im_end|>
<|im_start|>assistant
"
        ))
        .unwrap();
    assert!(p_a.len() > 2 * chunk && p_b.len() > 2 * chunk && p_partial.len() > chunk);

    let n = 16usize;

    // 1. Cold references on same slot config.
    eng.set_prefix_cache_mode(PrefixCacheMode::Off);
    let cold_a = cold_slot_greedy(&mut eng, 0, &p_a, chunk, n);
    let cold_b = cold_slot_greedy(&mut eng, 1, &p_b, chunk, n);
    let cold_partial = cold_slot_greedy(&mut eng, 2, &p_partial, chunk, n);

    // 2. Concurrent warm run in Exact mode.
    eng.set_prefix_cache_mode(PrefixCacheMode::Exact);
    eng.reset_state();

    // Slot 0 prefills p_a (cold miss -> populates chunk-aligned nodes with deferred KV on slot 0).
    let hit_a = eng.begin_slot_prefix(0, &p_a).unwrap();
    assert_eq!(hit_a, 0, "first request must miss");
    let mut out_a = vec![prefill_slot_aligned(&mut eng, 0, &p_a, hit_a, chunk, true)];

    // While slot 0 is STILL active (deferred KV un-flushed, nodes pinned!), slot 1 restores p_b
    // from slot 0's cached prefix, and slot 2 restores p_partial (partial shared prefix).
    let hit_b = eng.begin_slot_prefix(1, &p_b).unwrap();
    assert!(
        hit_b >= 2 * chunk && hit_b.is_multiple_of(chunk) && hit_b < p_b.len(),
        "slot 1 expected chunk-aligned hit >= {}, got {}",
        2 * chunk,
        hit_b
    );
    let mut out_b = vec![prefill_slot_aligned(&mut eng, 1, &p_b, hit_b, chunk, true)];

    let hit_partial = eng.begin_slot_prefix(2, &p_partial).unwrap();
    assert!(
        hit_partial >= chunk && hit_partial.is_multiple_of(chunk) && hit_partial < p_partial.len(),
        "slot 2 expected partial prefix hit >= {}, got {}",
        chunk,
        hit_partial
    );
    let mut out_partial = vec![prefill_slot_aligned(
        &mut eng,
        2,
        &p_partial,
        hit_partial,
        chunk,
        true,
    )];

    // Concurrent B=3 batched decode across slots 0, 1, 2.
    let mut rng = 1u64;
    for _ in 1..n {
        let items = [
            (0, *out_a.last().unwrap()),
            (1, *out_b.last().unwrap()),
            (2, *out_partial.last().unwrap()),
        ];
        let outs = eng.decode_batch_step(&items, true).unwrap();
        out_a.push(Engine::sample_step_out(outs[0].clone(), None, &mut rng).0);
        out_b.push(Engine::sample_step_out(outs[1].clone(), None, &mut rng).0);
        out_partial.push(Engine::sample_step_out(outs[2].clone(), None, &mut rng).0);
    }

    assert_eq!(out_a, cold_a, "slot 0 (miss) diverged from cold");
    assert_eq!(
        out_b, cold_b,
        "slot 1 (warm sibling hit) diverged from cold"
    );
    assert_eq!(
        out_partial, cold_partial,
        "slot 2 (warm partial-prefix hit) diverged from cold"
    );

    // Finish slots (preserves prefix cache) and verify slot reuse + resident KV skip.
    eng.finish_slot_prefix(0, None, false).unwrap();
    eng.finish_slot_prefix(1, None, false).unwrap();
    eng.finish_slot_prefix(2, None, false).unwrap();

    // Replay p_a on slot 0 (resident KV hit) and p_b on slot 3 (fresh slot, full KV DMA restore).
    let hit_a2 = eng.begin_slot_prefix(0, &p_a).unwrap();
    let hit_b2 = eng.begin_slot_prefix(3, &p_b).unwrap();
    assert!(hit_a2 >= 2 * chunk && hit_b2 >= 2 * chunk);
    let mut out_a2 = vec![prefill_slot_aligned(&mut eng, 0, &p_a, hit_a2, chunk, true)];
    let mut out_b2 = vec![prefill_slot_aligned(&mut eng, 3, &p_b, hit_b2, chunk, true)];
    for _ in 1..n {
        let items = [(0, *out_a2.last().unwrap()), (3, *out_b2.last().unwrap())];
        let outs = eng.decode_batch_step(&items, true).unwrap();
        out_a2.push(Engine::sample_step_out(outs[0].clone(), None, &mut rng).0);
        out_b2.push(Engine::sample_step_out(outs[1].clone(), None, &mut rng).0);
    }
    assert_eq!(out_a2, cold_a, "slot 0 resident replay diverged");
    assert_eq!(out_b2, cold_b, "slot 3 cross-slot replay diverged");
    eprintln!(
        "batched exact pass: chunk={chunk} hit_b={hit_b} hit_partial={hit_partial} hit_a2={hit_a2} hit_b2={hit_b2}"
    );
}

/// Batched cancellation, slot reuse, Fast post-reply caching, and LRU eviction with pinned slots.
#[test]
#[ignore = "requires GPU + Phonon pack"]
fn prefix_cache_batched_cancel_eviction_and_fast() {
    let mut eng = load_batched(3, false);
    let tok = eng.tokenizer().unwrap();
    let chunk = eng.prefill_chunk_size();

    let sys1 = long_text(601, 180);
    let sys2 = long_text(602, 180);
    let p1 = tok
        .encode_ids(&format!(
            "<|im_start|>system
{sys1}<|im_end|>
<|im_start|>user
Question A.<|im_end|>
<|im_start|>assistant
"
        ))
        .unwrap();
    let p1_alt = tok
        .encode_ids(&format!(
            "<|im_start|>system
{sys1}<|im_end|>
<|im_start|>user
Question B.<|im_end|>
<|im_start|>assistant
"
        ))
        .unwrap();
    let p2 = tok
        .encode_ids(&format!(
            "<|im_start|>system
{sys2}<|im_end|>
<|im_start|>user
Question C.<|im_end|>
<|im_start|>assistant
"
        ))
        .unwrap();
    let follow_suffix = tok
        .encode_ids("<|im_end|>\n<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n")
        .unwrap();
    assert!(p1.len() > chunk && p2.len() > chunk);

    let n = 12usize;
    eng.set_prefix_cache_mode(PrefixCacheMode::Off);
    let cold1 = cold_slot_greedy(&mut eng, 0, &p1, chunk, n);
    let cold1_alt = cold_slot_greedy(&mut eng, 1, &p1_alt, chunk, n);

    // Exact mode: cancel slot 1 mid-prefill and slot 2 mid-decode; verify slot 0 is unaffected
    // and reused slot 1 produces bit-identical output.
    eng.set_prefix_cache_mode(PrefixCacheMode::Exact);
    eng.reset_state();

    let _ = eng.begin_slot_prefix(0, &p1).unwrap();
    let mut out0 = vec![prefill_slot_aligned(&mut eng, 0, &p1, 0, chunk, true)];

    // Slot 1 begins p2, runs only 1 chunk, then cancels mid-prefill.
    let _ = eng.begin_slot_prefix(1, &p2).unwrap();
    let _ = eng
        .prefill_slot_chunk(1, &p2[..chunk], false, true)
        .unwrap();
    eng.snapshot_slot_prefix(1, chunk).unwrap();
    eng.finish_slot_prefix(1, None, false).unwrap();

    // Slot 2 begins p1_alt (warm hit from slot 0), decodes 3 steps alongside slot 0, then cancels.
    let hit2 = eng.begin_slot_prefix(2, &p1_alt).unwrap();
    assert!(hit2 >= chunk);
    let mut out2 = vec![prefill_slot_aligned(
        &mut eng, 2, &p1_alt, hit2, chunk, true,
    )];

    let mut rng = 1u64;
    for _ in 1..4 {
        let outs = eng
            .decode_batch_step(
                &[(0, *out0.last().unwrap()), (2, *out2.last().unwrap())],
                true,
            )
            .unwrap();
        out0.push(Engine::sample_step_out(outs[0].clone(), None, &mut rng).0);
        out2.push(Engine::sample_step_out(outs[1].clone(), None, &mut rng).0);
    }
    // Cancel slot 2 mid-decode.
    eng.finish_slot_prefix(2, None, false).unwrap();

    // Immediately reuse cancelled slot 1 for p1_alt while tightening RAM budget so unpinned p2
    // gets evicted while pinned slot 0 + slot 1 stay intact!
    let st_before = eng.prefix_cache_stats();
    let hit1 = eng.begin_slot_prefix(1, &p1_alt).unwrap();
    assert!(hit1 >= chunk);
    let mut out1 = vec![prefill_slot_aligned(
        &mut eng, 1, &p1_alt, hit1, chunk, true,
    )];
    // Tighten budget to ~60% of current RAM -> forces eviction of unpinned p2, keeping pinned p1/p1_alt.
    eng.set_prefix_cache_budgets((st_before.ram_bytes * 6) / 10, 0);
    let st_after = eng.prefix_cache_stats();
    assert!(
        st_after.evictions > st_before.evictions,
        "expected eviction of unpinned p2 branch: before={st_before:?} after={st_after:?}"
    );

    // Finish decoding slot 0 and slot 1 concurrently.
    for step in 4..n {
        let mut items = vec![(0, *out0.last().unwrap())];
        if out1.len() < n {
            items.push((1, *out1.last().unwrap()));
        }
        let outs = eng.decode_batch_step(&items, true).unwrap();
        out0.push(Engine::sample_step_out(outs[0].clone(), None, &mut rng).0);
        if items.len() == 2 {
            out1.push(Engine::sample_step_out(outs[1].clone(), None, &mut rng).0);
        }
        let _ = step;
    }
    while out1.len() < n {
        let outs = eng
            .decode_batch_step(&[(1, *out1.last().unwrap())], true)
            .unwrap();
        out1.push(Engine::sample_step_out(outs[0].clone(), None, &mut rng).0);
    }

    assert_eq!(
        out0, cold1,
        "uninterrupted slot 0 diverged after sibling cancel + eviction"
    );
    assert_eq!(
        out1, cold1_alt,
        "reused slot 1 diverged after cancel + eviction"
    );

    eng.finish_slot_prefix(0, None, false).unwrap();
    eng.finish_slot_prefix(1, None, false).unwrap();

    // Fast mode: verify post-reply snapshot on batched slot lets follow-up turn hit beyond prompt_len.
    eng.set_prefix_cache_budgets(2 * 1024 * 1024 * 1024, 0);
    eng.set_prefix_cache_mode(PrefixCacheMode::Fast);
    eng.reset_state();

    let _ = eng.begin_slot_prefix(1, &p1).unwrap();
    let mut gen1 = vec![prefill_slot_aligned(&mut eng, 1, &p1, 0, chunk, true)];
    for _ in 1..8 {
        let outs = eng
            .decode_batch_step(&[(1, *gen1.last().unwrap())], true)
            .unwrap();
        gen1.push(Engine::sample_step_out(outs[0].clone(), None, &mut rng).0);
    }
    let mut full1 = p1.clone();
    full1.extend_from_slice(&gen1);
    eng.finish_slot_prefix(1, Some(&full1), false).unwrap();

    // Follow-up turn on a DIFFERENT slot (slot 2) extending p1 + fed reply tokens.
    let mut follow = p1.clone();
    follow.extend_from_slice(&gen1[..gen1.len() - 1]);
    follow.extend_from_slice(&follow_suffix);
    let hit_follow = eng.begin_slot_prefix(2, &follow).unwrap();
    assert_eq!(
        hit_follow,
        p1.len() + gen1.len() - 1,
        "Fast post-reply snapshot must cache prompt + fed reply across slots"
    );
    eprintln!(
        "batched cancel/eviction/fast pass: evictions={} fast_post_reply_hit={hit_follow} (prompt_len={})",
        st_after.evictions,
        p1.len()
    );
}

/// Batched Exact mode with DFlash 2 enabled (`--max-running 2`):
/// slot 0 runs DFlash solo -> slot 1 arrives with warm prefix hit (pauses DFlash, B=2 decode) ->
/// slot 1 finishes -> slot 0 resumes DFlash solo. Both slots stay 100% bit-identical to cold.
#[test]
#[ignore = "requires GPU + Phonon pack"]
fn prefix_cache_batched_dflash_transition() {
    let mut eng = load_batched(2, true);
    assert!(eng.dflash_enabled(), "DFlash 2 must be enabled on v2 pack");
    let tok = eng.tokenizer().unwrap();
    let chunk = eng.prefill_chunk_size();

    let shared = long_text(701, 200);
    let p0 = tok
        .encode_ids(&format!(
            "<|im_start|>system
{shared}<|im_end|>
<|im_start|>user
Explain rule 701.1 briefly.<|im_end|>
<|im_start|>assistant
"
        ))
        .unwrap();
    let p1 = tok
        .encode_ids(&format!(
            "<|im_start|>system
{shared}<|im_end|>
<|im_start|>user
Explain rule 701.5 briefly.<|im_end|>
<|im_start|>assistant
"
        ))
        .unwrap();
    assert!(p0.len() > chunk && p1.len() > chunk);

    let n = 20usize;
    eng.set_prefix_cache_mode(PrefixCacheMode::Off);
    let cold0 = cold_slot_greedy(&mut eng, 0, &p0, chunk, n);
    let cold1 = cold_slot_greedy(&mut eng, 1, &p1, chunk, n);

    eng.set_prefix_cache_mode(PrefixCacheMode::Exact);
    eng.reset_state();

    // Phase 1: Slot 0 solo with DFlash.
    let _ = eng.begin_slot_prefix(0, &p0).unwrap();
    let mut out0 = vec![prefill_slot_aligned(&mut eng, 0, &p0, 0, chunk, true)];
    let mut df_st = eng.dflash_prime_from_last_capture(0).expect("prime slot 0");
    let mut rng = 1u64;
    while out0.len() < 6 {
        let rem = 6 - out0.len();
        let emitted = eng
            .dflash_solo_decode_step(&mut df_st, *out0.last().unwrap(), rem, None, &mut rng)
            .expect("dflash solo phase 1");
        for (tid, _) in emitted {
            out0.push(tid);
        }
    }

    // Phase 2: Slot 1 arrives with warm prefix hit from slot 0; DFlash pauses -> B=2 decode.
    drop(df_st);
    let hit1 = eng.begin_slot_prefix(1, &p1).unwrap();
    assert!(hit1 >= chunk && hit1.is_multiple_of(chunk));
    let mut out1 = vec![prefill_slot_aligned(&mut eng, 1, &p1, hit1, chunk, true)];

    while out1.len() < n && out0.len() < 12 {
        let outs = eng
            .decode_batch_step(
                &[(0, *out0.last().unwrap()), (1, *out1.last().unwrap())],
                true,
            )
            .unwrap();
        out0.push(Engine::sample_step_out(outs[0].clone(), None, &mut rng).0);
        out1.push(Engine::sample_step_out(outs[1].clone(), None, &mut rng).0);
    }
    // Finish slot 1 (preserving cache).
    while out1.len() < n {
        let outs = eng
            .decode_batch_step(&[(1, *out1.last().unwrap())], true)
            .unwrap();
        out1.push(Engine::sample_step_out(outs[0].clone(), None, &mut rng).0);
    }
    eng.finish_slot_prefix(1, None, false).unwrap();

    // Phase 3: Slot 0 is solo again -> capture 1 B=1 step and resume DFlash!
    // Verify dflash_prime_from_last_capture rejects stale slot 1 capture first.
    assert!(
        eng.dflash_prime_from_last_capture(0).is_err(),
        "stale tap capture from slot 1 must be rejected for slot 0"
    );
    if out0.len() < n {
        let outs = eng
            .decode_batch_step(&[(0, *out0.last().unwrap())], true)
            .unwrap();
        out0.push(Engine::sample_step_out(outs[0].clone(), None, &mut rng).0);
    }
    let mut df_st2 = eng
        .dflash_prime_from_last_capture(0)
        .expect("re-prime slot 0 after B=1 step");
    while out0.len() < n {
        let rem = n - out0.len();
        let emitted = eng
            .dflash_solo_decode_step(&mut df_st2, *out0.last().unwrap(), rem, None, &mut rng)
            .expect("dflash solo phase 3");
        for (tid, _) in emitted {
            out0.push(tid);
        }
    }

    assert_eq!(
        out0, cold0,
        "slot 0 diverged across DFlash pause/resume with warm sibling"
    );
    assert_eq!(out1, cold1, "slot 1 (warm hit) diverged");
    eprintln!("batched dflash transition pass: hit1={hit1}");
}
