//! GPU tests for the prompt-prefix cache: a request that reuses cached prefix state must
//! produce greedy output token-identical to a cold run of the same prompt.
//!
//! Run serially under the GPU lock:
//! cargo test --release -p phonon-engine --test prefix_cache -- --ignored --nocapture --test-threads=1

use std::path::{Path, PathBuf};

use phonon_engine::engine::{Engine, EngineOpts, GenerateOpts};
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

    // Cold references with the cache disabled.
    eng.set_prefix_cache(false);
    let cold1 = greedy(&mut eng, &p1, n);
    let cold2 = greedy(&mut eng, &p2, n);
    let cold3 = greedy(&mut eng, &p3, n);
    assert_eq!(eng.last_cached_tokens(), 0);

    eng.set_prefix_cache(true);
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
