// Tests start from defaults and override a few fields for readability.
#![allow(clippy::field_reassign_with_default)]
use phonon_engine::EngineError;
use phonon_engine::loader::KvMode;
use phonon_engine::tiering::{
    DEFAULT_EXPERT_STRIDE_BYTES, ExpertProfile, ExpertTier, MIB, ModelMemDims, NgramMode,
    NgramModeOpt, SystemMemoryProbe, TierOpts, kv_vram_budget_bytes, plan_tiers,
};

fn qwen4_dims() -> ModelMemDims {
    ModelMemDims {
        num_layers: 40,
        experts_per_layer: 256,
        expert_stride_bytes: DEFAULT_EXPERT_STRIDE_BYTES,
        kv_vram_budget_bytes: kv_vram_budget_bytes(10, 2, 256, 8192, KvMode::Nvfp4),
        host_baseline_bytes: 1350 * MIB,
        ngram_section_bytes: 20_480_458_752,
    }
}

fn rtx5080_probe() -> SystemMemoryProbe {
    SystemMemoryProbe {
        vram_free_bytes: 9901 * MIB,
        vram_total_bytes: 15857 * MIB,
        phonon_vram_used_bytes: (4586 + 260) * MIB,
        ram_available_bytes: 53 * 1024 * MIB,
        ram_total_bytes: 62_500 * MIB,
        memlock_limit_bytes: None,
    }
}

#[test]
fn plan_rtx5080_auto_splits_vram_and_pinned_ram() {
    let plan =
        plan_tiers(&rtx5080_probe(), &qwen4_dims(), &TierOpts::default(), None).expect("5080 plan");
    assert_eq!(plan.total_experts(), 10240);
    // ~5230 experts in VRAM (~51%), remainder in PinnedRam, 0 SSD
    assert!(
        (5150..=5300).contains(&plan.n_vram_experts),
        "unexpected n_vram_experts={}",
        plan.n_vram_experts
    );
    assert_eq!(plan.n_vram_experts + plan.n_ram_experts, 10240);
    assert_eq!(plan.n_ssd_experts, 0);
    assert_eq!(plan.ngram_mode, NgramMode::Ram);

    // Layer-balanced uniform: every layer differs by at most 1 VRAM expert.
    let per_layer_vram: Vec<usize> = (0..40)
        .map(|l| {
            (0..256)
                .filter(|&e| plan.tier_of(l, e) == ExpertTier::Vram)
                .count()
        })
        .collect();
    let min_l = *per_layer_vram.iter().min().unwrap();
    let max_l = *per_layer_vram.iter().max().unwrap();
    assert!(
        max_l - min_l <= 1,
        "unbalanced layers: min={min_l} max={max_l}"
    );
}

#[test]
fn plan_12gb_16gb_floor_exercises_all_three_tiers_and_ssd_ngram() {
    let mut opts = TierOpts::default();
    opts.max_vram_mib = Some(12288);
    opts.max_ram_mib = Some(16384);
    let plan = plan_tiers(&rtx5080_probe(), &qwen4_dims(), &opts, None).expect("12/16 floor plan");
    assert!(
        (3000..=3600).contains(&plan.n_vram_experts),
        "unexpected floor VRAM experts: {}",
        plan.n_vram_experts
    );
    assert!(
        (5000..=5300).contains(&plan.n_ram_experts),
        "unexpected floor RAM experts: {}",
        plan.n_ram_experts
    );
    assert!(
        plan.n_ssd_experts > 1000,
        "expected SSD overflow, got {}",
        plan.n_ssd_experts
    );
    assert_eq!(
        plan.n_vram_experts + plan.n_ram_experts + plan.n_ssd_experts,
        10240
    );
    assert_eq!(plan.ngram_mode, NgramMode::Ssd);
    assert!(plan.ram_capped);
}

#[test]
fn plan_8gb_card_refuses_gracefully() {
    let probe = SystemMemoryProbe {
        vram_free_bytes: 200 * MIB,
        vram_total_bytes: 8192 * MIB,
        phonon_vram_used_bytes: (4586 + 260) * MIB,
        ram_available_bytes: 24 * 1024 * MIB,
        ram_total_bytes: 32 * 1024 * MIB,
        memlock_limit_bytes: None,
    };
    let err = plan_tiers(&probe, &qwen4_dims(), &TierOpts::default(), None).unwrap_err();
    assert!(
        matches!(err, EngineError::InsufficientVram(_)),
        "expected InsufficientVram, got {err:?}"
    );
}

#[test]
fn plan_tight_rlimit_memlock_clamps_ram_and_spills_to_ssd() {
    let mut probe = rtx5080_probe();
    probe.memlock_limit_bytes = Some(128 * MIB); // leaves 64 MiB usable -> ~37 experts
    let plan =
        plan_tiers(&probe, &qwen4_dims(), &TierOpts::default(), None).expect("tight memlock");
    assert!(
        plan.n_ram_experts <= 40,
        "expected <=40 pinned experts, got {}",
        plan.n_ram_experts
    );
    assert!(plan.n_ssd_experts > 4000);
    assert!(
        plan.ram_capped,
        "expected ram_capped when RLIMIT_MEMLOCK clamps RAM"
    );
    assert!(!plan.warnings.is_empty(), "expected RLIMIT_MEMLOCK warning");
}

#[test]
fn plan_all_vram_32gb_with_tight_memlock_needs_no_ram_experts() {
    let probe = SystemMemoryProbe {
        vram_free_bytes: 26 * 1024 * MIB,
        vram_total_bytes: 32 * 1024 * MIB,
        phonon_vram_used_bytes: (4586 + 260) * MIB,
        ram_available_bytes: 46 * 1024 * MIB,
        ram_total_bytes: 56 * 1024 * MIB,
        memlock_limit_bytes: Some(8 * MIB),
    };
    let plan = plan_tiers(&probe, &qwen4_dims(), &TierOpts::default(), None).expect("32gb plan");
    assert_eq!(plan.n_vram_experts, 10240);
    assert_eq!(plan.n_ram_experts, 0);
    assert_eq!(plan.n_ssd_experts, 0);
    assert!(plan.ram_capped);
    assert!(
        plan.warnings.is_empty(),
        "no RLIMIT_MEMLOCK warning needed when all experts fit in VRAM: {:?}",
        plan.warnings
    );
}

#[test]
fn plan_explicit_overrides_respected() {
    let mut opts = TierOpts::default();
    opts.vram_experts = Some(0);
    opts.ram_experts = Some(100);
    opts.ngram_mode = NgramModeOpt::Ssd;
    opts.vram_reserve_mib = 2048;
    let plan = plan_tiers(&rtx5080_probe(), &qwen4_dims(), &opts, None).expect("overrides");
    assert_eq!(plan.n_vram_experts, 0);
    assert_eq!(plan.n_ram_experts, 100);
    assert_eq!(plan.n_ssd_experts, 10140);
    assert_eq!(plan.ngram_mode, NgramMode::Ssd);
    assert_eq!(plan.vram_reserve_bytes, 2048 * MIB);
}

#[test]
fn expert_profile_roundtrip_and_hotness_ranking() {
    let mut prof = ExpertProfile::new(40, 256);
    prof.record(7, 42, 500);
    prof.record(0, 13, 300);
    prof.record(39, 255, 100);
    prof.record(1, 5, 100); // tie with (39, 255) -> (1, 5) wins deterministically

    let tmp = std::env::temp_dir().join("phonon_test_expert_profile.json");
    prof.save(&tmp).expect("save profile");
    let loaded = ExpertProfile::load(&tmp).expect("load profile");
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(prof, loaded);
    assert_eq!(loaded.total_count(), 1000);

    let mut opts = TierOpts::default();
    opts.vram_experts = Some(3);
    opts.ram_experts = Some(1);
    let plan =
        plan_tiers(&rtx5080_probe(), &qwen4_dims(), &opts, Some(&loaded)).expect("profile plan");
    assert_eq!(plan.vram_order, vec![(7, 42), (0, 13), (1, 5)]);
    assert_eq!(plan.ram_order, vec![(39, 255)]);
    assert_eq!(plan.tier_of(7, 42), ExpertTier::Vram);
    assert_eq!(plan.tier_of(0, 13), ExpertTier::Vram);
    assert_eq!(plan.tier_of(1, 5), ExpertTier::Vram);
    assert_eq!(plan.tier_of(39, 255), ExpertTier::PinnedRam);
    assert_eq!(plan.tier_of(0, 0), ExpertTier::Ssd);
}

#[test]
fn resolve_initial_profile_precedence() {
    use phonon_core::{ExpertProfileCalibration, ExpertProfileHeader};
    use phonon_engine::engine::resolve_initial_profile;
    use phonon_engine::tiering::{ExpertProfile, TierOpts};

    let dir = std::env::temp_dir().join(format!("phonon_prof_prec_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let pack_path = dir.join("model.phonon");
    let sidecar_path = dir.join("model.phonon.profile.json");
    let explicit_path = dir.join("explicit.profile.json");

    let mut sidecar = ExpertProfile::new(2, 4);
    sidecar.record(0, 0, 11);
    sidecar.save(&sidecar_path).unwrap();

    let mut explicit = ExpertProfile::new(2, 4);
    explicit.record(0, 0, 99);
    explicit.save(&explicit_path).unwrap();

    let embedded = ExpertProfileHeader::new(
        2,
        4,
        vec![vec![55, 0, 0, 0], vec![0, 0, 0, 0]],
        ExpertProfileCalibration {
            tokens: 10,
            mix: "test".into(),
            generator: "phonon 2.2.0".into(),
        },
    )
    .unwrap();

    // 1. Explicit --expert-profile wins over embedded and sidecar.
    let mut opts = TierOpts::default();
    opts.expert_profile = Some(explicit_path.clone());
    let p = resolve_initial_profile(&pack_path, Some(&embedded), &opts, false, false)
        .unwrap()
        .unwrap();
    assert_eq!(p.count(0, 0), 99);

    // 2. Embedded wins over sidecar.
    opts.expert_profile = None;
    let p = resolve_initial_profile(&pack_path, Some(&embedded), &opts, false, false)
        .unwrap()
        .unwrap();
    assert_eq!(p.count(0, 0), 55);

    // 3. Embedded still loads when sidecar is disabled.
    let p = resolve_initial_profile(&pack_path, Some(&embedded), &opts, false, true)
        .unwrap()
        .unwrap();
    assert_eq!(p.count(0, 0), 55);

    // 4. PHONON_NO_PACK_PROFILE falls through to sidecar.
    let p = resolve_initial_profile(&pack_path, Some(&embedded), &opts, true, false)
        .unwrap()
        .unwrap();
    assert_eq!(p.count(0, 0), 11);

    // 5. Both disabled -> None.
    assert!(
        resolve_initial_profile(&pack_path, Some(&embedded), &opts, true, true)
            .unwrap()
            .is_none()
    );

    // 6. --calibrate skips both embedded and sidecar.
    opts.calibrate = true;
    assert!(
        resolve_initial_profile(&pack_path, Some(&embedded), &opts, false, false)
            .unwrap()
            .is_none()
    );

    let _ = std::fs::remove_dir_all(&dir);
}
