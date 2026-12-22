//! End-to-end GPU tests for chunk-aligned prefix KV + GDN + PLE caching:
//! Verifies 100% token-identical and bit-identical logprob greedy output with vs without
//! prefix cache across all three tiers:
//! 1. Tier 1 partial-KV hit (KV[0..C] stays in VRAM, GDN+PLE restored from Host RAM)
//! 2. Tier 1 full Host-RAM restore (Conv A -> Conv B -> Conv A follow-up)
//! 3. Tier 0 in-place VRAM hit (0-copy when slot ends at exact prefill_chunk multiple)
//!
//! Runs with DFlash 2 default-on (matching production defaults).

use std::path::Path;

use phonon_engine::engine::{Engine, EngineOpts, GenerateOpts};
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
        "models/source/nvfp4-official/tokenizer-compat",
        "../models/source/nvfp4-official/tokenizer-compat",
        "models/source/nvfp4-official",
        "../models/source/nvfp4-official",
    ] {
        let pb = Path::new(p);
        if pb.is_dir() && pb.join("tokenizer.json").exists() {
            return Some(pb.to_path_buf());
        }
    }
    None
}

#[test]
#[ignore = "requires GPU + Format v2 pack"]
fn prefix_cache_token_identical_all_tiers() {
    let pack = v2_pack_path().expect("v2 pack not found");
    let tok = tok_dir_path().expect("tokenizer dir not found");

    // Use deterministic prefill chunk size (256) so cuBLASLt split-K nondeterminism
    // cannot mask any prefix-cache bug; verifies 0-ULP bit-identical tokens & logprobs.
    unsafe {
        std::env::set_var("PHONON_PREFILL_CHUNK", "128");
    }

    let opts = EngineOpts {
        kv_mode: KvMode::Nvfp4,
        max_seq_len: 8192,
        mlock_host: false,
        upload_dense_to_vram: true,
        tier: TierOpts::default(),
        max_running: 1,
        dflash: None,
        ..Default::default()
    };

    let mut engine = Engine::load(&pack, Some(&tok), opts).expect("load engine");
    let chunk_sz = engine.prefill_chunk_size();
    assert_eq!(chunk_sz, 128);

    let gen_opts = GenerateOpts {
        max_tokens: 32,
        stop_on_eos: false,
        record_routed_experts: false,
        sampling: None,
    };

    // Build a shared document prefix longer than 2 prefill_chunks (> 512 tokens).
    let para = "The storage engine maintains an append-only write-ahead log backed by \
        memory-mapped segment files with CRC32C checksums on every record header, and a \
        background leveled compaction worker that merges immutable SSTables without blocking \
        readers. Hot-path allocations come from pre-allocated arenas.\n";
    let mut doc = String::from("System context:\n");
    while doc.len() < 4000 {
        doc.push_str(para);
    }
    let mut base_ids = engine
        .tokenizer()
        .expect("tok")
        .encode_ids(&doc)
        .expect("encode doc");
    assert!(
        base_ids.len() > 2 * chunk_sz + 32,
        "base_ids ({}) must exceed 2 * prefill_chunk",
        base_ids.len()
    );
    base_ids.truncate(2 * chunk_sz + 40);

    let follow_a = engine
        .tokenizer()
        .expect("tok")
        .encode_ids("\n\nQuestion 2: What happens if compaction crashes halfway through merging two levels?\nAnswer 2:")
        .expect("encode follow_a");
    let branch_a = engine
        .tokenizer()
        .expect("tok")
        .encode_ids("\n\nAlternative Question: How should the WAL handle partial trailing writes after power loss?\nAnswer:")
        .expect("encode branch_a");
    let pb = engine
        .tokenizer()
        .expect("tok")
        .encode_ids("Write a short haiku about autumn leaves falling in a quiet forest:\n")
        .expect("encode pb");

    let mut p2_branch = base_ids[..2 * chunk_sz + 16].to_vec();
    p2_branch.extend_from_slice(&branch_a);

    let mut p2_exact_chunk_ext = base_ids[..2 * chunk_sz].to_vec();
    p2_exact_chunk_ext.extend_from_slice(&follow_a);

    let mut hooks = HookBus::disabled();

    // --- Reference outputs with prefix cache DISABLED ---
    engine.set_prefix_cache_enabled(false);
    let ref_branch = engine
        .generate(&p2_branch, gen_opts, &mut hooks)
        .expect("ref branch");

    let ref_exact_ext = engine
        .generate(&p2_exact_chunk_ext, gen_opts, &mut hooks)
        .expect("ref exact ext");

    // --- Re-enable prefix cache and start clean ---
    engine.set_prefix_cache_enabled(true);
    engine.clear_prefix_cache();

    // Turn 1: cold prefill of base_ids (2*chunk_sz + 40) -> caches snapshot at 2*chunk_sz!
    let _g1 = engine
        .generate(&base_ids, gen_opts, &mut hooks)
        .expect("turn 1");

    // Test 1: Tier 1 partial-KV hit (KV[0..2*chunk_sz] stays in VRAM, GDN+PLE restored from Host RAM).
    let cached_partial = engine
        .generate(&p2_branch, gen_opts, &mut hooks)
        .expect("cached partial_kv");
    let st1 = engine.prefix_cache_stats();
    eprintln!("After Tier 1 partial-KV: {st1:?}");
    eprintln!("cached_partial lp0..4={:?}", &cached_partial.logprobs[..4]);
    assert!(st1.hits_partial_kv >= 1, "expected partial-KV hit: {st1:?}");
    assert_eq!(
        cached_partial.token_ids, ref_branch.token_ids,
        "Tier 1 partial-KV output must be 100% token-identical to uncached"
    );
    assert_eq!(
        cached_partial.logprobs, ref_branch.logprobs,
        "Tier 1 partial-KV logprobs must be bit-identical to uncached"
    );

    // Test 2: Tier 1 full Host-RAM restore (evict slot with Conv B, then return to Conv A).
    let _ = engine.generate(&pb, gen_opts, &mut hooks).expect("conv B");
    let cached_host = engine
        .generate(&p2_branch, gen_opts, &mut hooks)
        .expect("cached host");
    let st2 = engine.prefix_cache_stats();
    eprintln!("After Tier 1 full host restore: {st2:?}");
    assert!(st2.hits_host >= 1, "expected full host hit: {st2:?}");
    assert_eq!(
        cached_host.token_ids, ref_branch.token_ids,
        "Tier 1 full host output must be 100% token-identical to uncached"
    );
    assert_eq!(
        cached_host.logprobs, ref_branch.logprobs,
        "Tier 1 full host logprobs must be bit-identical to uncached"
    );

    // Test 3: Tier 0 in-place VRAM hit (slot ends at exact 2*chunk_sz via max_tokens=1).
    let gen_1 = GenerateOpts {
        max_tokens: 1,
        stop_on_eos: false,
        record_routed_experts: false,
        sampling: None,
    };
    let _ = engine
        .generate(&base_ids[..2 * chunk_sz], gen_1, &mut hooks)
        .expect("exact 2*chunk_sz prefill");
    let cached_inplace = engine
        .generate(&p2_exact_chunk_ext, gen_opts, &mut hooks)
        .expect("cached inplace");
    let st3 = engine.prefix_cache_stats();
    eprintln!("After Tier 0 in-place: {st3:?}");
    assert!(
        st3.hits_inplace >= 1,
        "expected Tier 0 in-place hit: {st3:?}"
    );
    assert_eq!(
        cached_inplace.token_ids, ref_exact_ext.token_ids,
        "Tier 0 in-place output must be 100% token-identical to uncached"
    );
    assert_eq!(
        cached_inplace.logprobs, ref_exact_ext.logprobs,
        "Tier 0 in-place logprobs must be bit-identical to uncached"
    );
}
