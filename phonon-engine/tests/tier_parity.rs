// Reference loops index several parallel arrays by design.
#![allow(clippy::needless_range_loop)]
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use phonon_engine::expert_pool::ExpertPool;
use phonon_engine::loader::{EngineWeights, KvMode, PlacementOpts};
use phonon_engine::moe_gpu::{ExpertSlotLayout, MoeWorkspace};
use phonon_engine::tiering::{ExpertTier, MIB, NgramMode, TierPlan};

static REAL_PACK_LOCK: Mutex<()> = Mutex::new(());

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("phonon-engine lives at <repo>/phonon-engine")
        .to_path_buf()
}

fn make_l0_plan(vram: &[usize], ram: &[usize]) -> TierPlan {
    let layout = ExpertSlotLayout::for_dims(2048, 512);
    let mut assignments = vec![vec![ExpertTier::Ssd; 256]; 1];
    let mut vram_order = Vec::new();
    let mut ram_order = Vec::new();
    let mut ssd_order = Vec::new();
    for &e in vram {
        assignments[0][e] = ExpertTier::Vram;
        vram_order.push((0, e));
    }
    for &e in ram {
        assignments[0][e] = ExpertTier::PinnedRam;
        ram_order.push((0, e));
    }
    for e in 0..256 {
        if assignments[0][e] == ExpertTier::Ssd {
            ssd_order.push((0, e));
        }
    }
    TierPlan {
        num_layers: 1,
        experts_per_layer: 256,
        expert_stride_bytes: layout.stride_bytes,
        assignments,
        n_vram_experts: vram_order.len(),
        n_ram_experts: ram_order.len(),
        n_ssd_experts: ssd_order.len(),
        vram_order,
        ram_order,
        ssd_order,
        vram_reserve_bytes: 1024 * MIB,
        kv_vram_budget_bytes: 48 * MIB,
        ngram_mode: NgramMode::Ssd,
        ngram_cache_mib: 64,
        ram_capped: true,
        warnings: Vec::new(),
    }
}

#[test]
#[ignore = "uses RTX 5080 + 44 GiB real pack; run serially with no other GPU server running"]
fn moe_layer0_tier_invariance_is_bit_identical() {
    let _guard = REAL_PACK_LOCK.lock().unwrap();
    if !phonon_kernels::has_cuda() {
        eprintln!("skipping tier_parity: built without CUDA");
        return;
    }
    let pack_path = repo_root().join("models/packs/qwen4-35b-a3b-nvfp4.phonon");
    if !pack_path.is_file() {
        eprintln!("skipping tier_parity: pack absent");
        return;
    }

    let weights = EngineWeights::open(
        &pack_path,
        &PlacementOpts {
            kv_mode: KvMode::Nvfp4,
            mlock_host: false,
        },
    )
    .expect("open real pack");

    let hidden = 2048usize;
    let inter = 512usize;
    let top_k = 8usize;
    let t = 2usize; // 2 tokens, 16 pairs, touching 12 distinct experts
    let layout = ExpertSlotLayout::for_dims(hidden, inter);
    let mut ws = MoeWorkspace::new(hidden, inter, top_k, 8, 16).expect("MoeWorkspace::new");

    // Deterministic input activations and routing covering experts 0..12
    let mlp_in: Vec<f32> = (0..t * hidden)
        .map(|i| (((i * 19 + 7) % 97) as f32 - 48.0) * 0.02)
        .collect();
    let routed_ids: Vec<u32> = vec![
        0, 1, 2, 3, 4, 5, 6, 7, // token 0
        2, 3, 6, 7, 8, 9, 10, 11, // token 1
    ];
    let routed_weights: Vec<f32> = (0..t * top_k)
        .map(|i| 0.08 + (i % 8) as f32 * 0.015)
        .collect();

    // Baseline: legacy mmap path
    let out_legacy = ws
        .forward_layer(&weights, 0, &mlp_in, &routed_ids, &routed_weights, t)
        .expect("legacy forward");

    // (a) 100% VRAM for all 12 active experts
    let all12: Vec<usize> = (0..12).collect();
    let pool_vram =
        ExpertPool::build(&weights, &make_l0_plan(&all12, &[]), layout).expect("pool_vram");
    let out_vram = ws
        .forward_layer_tiered(
            &weights,
            Some(&pool_vram),
            0,
            &mlp_in,
            &routed_ids,
            &routed_weights,
            t,
        )
        .expect("vram forward");

    // (b) 50/50 mixed VRAM (0..6) + PinnedRam (6..12)
    let pool_mix = ExpertPool::build(
        &weights,
        &make_l0_plan(&[0, 1, 2, 3, 4, 5], &[6, 7, 8, 9, 10, 11]),
        layout,
    )
    .expect("pool_mix");
    let out_mix = ws
        .forward_layer_tiered(
            &weights,
            Some(&pool_mix),
            0,
            &mlp_in,
            &routed_ids,
            &routed_weights,
            t,
        )
        .expect("mix forward");

    // (c) 100% PinnedRam
    let pool_ram =
        ExpertPool::build(&weights, &make_l0_plan(&[], &all12), layout).expect("pool_ram");
    let out_ram = ws
        .forward_layer_tiered(
            &weights,
            Some(&pool_ram),
            0,
            &mlp_in,
            &routed_ids,
            &routed_weights,
            t,
        )
        .expect("ram forward");

    // (d) 3-tier mixed: VRAM (0..4) + PinnedRam (4..8) + SSD (8..12)
    let pool_3tier = ExpertPool::build(
        &weights,
        &make_l0_plan(&[0, 1, 2, 3], &[4, 5, 6, 7]),
        layout,
    )
    .expect("pool_3tier");
    let out_3tier = ws
        .forward_layer_tiered(
            &weights,
            Some(&pool_3tier),
            0,
            &mlp_in,
            &routed_ids,
            &routed_weights,
            t,
        )
        .expect("3tier forward");

    for (name, cand) in [
        ("100% VRAM", &out_vram),
        ("50/50 VRAM+RAM", &out_mix),
        ("100% RAM", &out_ram),
        ("VRAM+RAM+SSD", &out_3tier),
    ] {
        let mut max_abs = 0.0f32;
        for (i, (&a, &b)) in out_legacy.iter().zip(cand.iter()).enumerate() {
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
            }
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{name} bit mismatch at {i}: legacy={a} cand={b}"
            );
        }
        eprintln!("tier_parity [{name}]: max_abs_diff = {max_abs} (bit-identical!)");
    }
}
