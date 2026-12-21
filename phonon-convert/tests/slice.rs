//! Task 6: model map, classification, slice conversion (modelopt2pp core).
//!
//! `slice_synthetic_e2e` is the CI gate: fixture → plan (sliced) → convert →
//! verify → dequant against an independent from-scratch reference. The
//! real-pack tests are `#[ignore]`d and gated on `PP_PACK_DIR` (absolute
//! path; cargo runs test binaries with CWD = crate dir).

use std::path::PathBuf;
use std::sync::Mutex;

use phonon_codecs::nvfp4::{Nvfp4View, dequant};
use phonon_convert::model::{
    Proj, ScalePart, SectionKind, TensorKind, build_plan, classify, header_from, parse_expert_name,
};
use phonon_convert::{SafetensorsDir, convert_plan, parse_quant_config};
use phonon_mmap::Pack;

mod common;
use common::*;

/// The two real-pack tests each hold ~18 GiB of resident expert chunks while
/// the plan builder walks the 44 GB checkpoint. Serialize them: a parallel
/// `--ignored` run doubles the footprint (OOM-killed the box on 2026-12-20
/// when a resident model server was also holding ~39 GiB).
static REAL_PACK_LOCK: Mutex<()> = Mutex::new(());

/// One full pass over the synthetic fixture: classify, plan, convert, verify,
/// dequant expert 0 gate vs the independent reference, byte-stability.
#[test]
fn slice_synthetic_e2e() {
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path().join("model");
    build_synthetic_model(&model_dir).unwrap();

    // --- classification spot-checks (fixture's exact names) ----------------
    assert_eq!(
        classify("model.language_model.layers.0.mlp.experts.0.gate_proj.weight").unwrap(),
        (SectionKind::Experts, TensorKind::Nvfp4Codes)
    );
    assert_eq!(
        classify("model.language_model.layers.0.mlp.experts.1.up_proj.weight_scale").unwrap(),
        (SectionKind::Experts, TensorKind::Nvfp4Scale)
    );
    assert_eq!(
        classify("model.language_model.layers.0.mlp.experts.1.down_proj.weight_scale_2").unwrap(),
        (SectionKind::Experts, TensorKind::Nvfp4Scale2)
    );
    assert_eq!(
        classify("model.language_model.layers.0.mlp.experts.1.down_proj.input_scale").unwrap(),
        (SectionKind::Experts, TensorKind::Nvfp4InputScale)
    );
    assert_eq!(
        classify("model.language_model.embed_tokens.weight").unwrap(),
        (SectionKind::Dense, TensorKind::MirrorBf16)
    );
    assert_eq!(
        classify("lm_head.weight").unwrap(),
        (SectionKind::Dense, TensorKind::MirrorBf16)
    );
    assert_eq!(
        classify("model.language_model.layers.1.ple.ple_embedding.conv1d.weight").unwrap(),
        (SectionKind::Dense, TensorKind::MirrorBf16)
    );
    assert_eq!(
        classify("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")
            .unwrap(),
        (SectionKind::Ngram, TensorKind::MirrorFp8)
    );
    assert_eq!(
        classify("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets").unwrap(),
        (SectionKind::Dense, TensorKind::Skip)
    );
    assert_eq!(
        classify("model.language_model.layers.1.ple.ple_embedding.layer_multipliers").unwrap(),
        (SectionKind::Dense, TensorKind::Skip)
    );
    assert_eq!(
        classify("mtp.layers.0.mlp.experts.gate_up_proj").unwrap(),
        (SectionKind::Mtp, TensorKind::MtpNvfp4Experts)
    );
    assert_eq!(
        classify("mtp.layers.0.mlp.experts.down_proj").unwrap(),
        (SectionKind::Mtp, TensorKind::MtpNvfp4Experts)
    );
    assert_eq!(
        classify("mtp.fc_hidden.weight").unwrap(),
        (SectionKind::Mtp, TensorKind::MirrorBf16)
    );
    assert_eq!(
        classify("model.visual.patch_embed.weight").unwrap(),
        (SectionKind::Dense, TensorKind::Skip)
    );
    // parse_expert_name round-trips on a real expert name.
    assert_eq!(
        parse_expert_name("model.language_model.layers.3.mlp.experts.255.down_proj.input_scale"),
        Some((3, 255, Proj::Down, ScalePart::InputScale))
    );
    assert!(parse_expert_name("model.language_model.embed_tokens.weight").is_none());
    assert!(
        parse_expert_name("model.language_model.layers.0.mlp.experts.0.gate_proj.bogus").is_none()
    );

    // --- plan (sliced) + convert --------------------------------------------
    let qc_value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(model_dir.join("hf_quant_config.json")).unwrap())
            .unwrap();
    let qc = parse_quant_config(&qc_value).unwrap();
    let st = SafetensorsDir::open(&model_dir).unwrap();
    let slice = Some((0u32, 0u32)); // only layer 0, expert 0
    let dense_subset = vec!["model.language_model.embed_tokens.weight".to_string()];
    let plan = build_plan(&st, &qc, slice, Some(&dense_subset)).unwrap();

    // Section order pinned: dense, experts, mtp, ngram (sizes may be 0 when
    // sliced out — empty sections exercise the alignment path).
    let sections: Vec<&str> = plan.sections.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(sections, ["dense", "experts", "mtp", "ngram"]);
    let tiers: Vec<&str> = plan.sections.iter().map(|s| s.tier.as_str()).collect();
    assert_eq!(tiers, ["hot", "warm", "hot", "cold"]);

    // Sliced inventory: dense = embed_tokens only; experts = expert 0's
    // codes+scales records (scale2/input_scale are header-only); mtp/ngram
    // sliced out → no tensor records, size 0.
    assert_eq!(
        plan.dense_order,
        vec!["model.language_model.embed_tokens.weight"]
    );
    assert_eq!(plan.mtp_order.len(), 0);
    assert_eq!(plan.ngram_order.len(), 0);
    assert_eq!(plan.experts_layout.len(), 1);
    assert_eq!(
        (plan.experts_layout[0].layer, plan.experts_layout[0].expert),
        (0, 0)
    );
    let expert_records: Vec<&String> = plan
        .tensors
        .keys()
        .filter(|n| plan.tensors[*n].section == "experts")
        .collect();
    assert_eq!(expert_records.len(), 6); // gate/up/down × (codes, scales)

    let out = dir.path().join("synthetic.phonon");
    convert_plan(&st, &plan, &out).unwrap();

    // --- reader verifies everything -----------------------------------------
    let pack = Pack::open(&out).unwrap();
    let report = pack.verify().unwrap();
    assert_eq!(report.tensors, pack.header().tensors.len());
    assert_eq!(report.sections, 4);
    assert_eq!(report.experts, 1);
    let pack_sections: Vec<(&str, &str)> = pack
        .header()
        .sections
        .iter()
        .map(|s| (s.name.as_str(), s.tier.as_str()))
        .collect();
    assert_eq!(
        pack_sections,
        [
            ("dense", "hot"),
            ("experts", "warm"),
            ("mtp", "hot"),
            ("ngram", "cold")
        ]
    );

    // Dense byte mirror: embed_tokens bytes equal the source bytes.
    let rec = pack
        .tensor("model.language_model.embed_tokens.weight")
        .unwrap();
    assert_eq!(rec.section, "dense");
    let dense = pack.section("dense").unwrap();
    let src = st
        .tensor_bytes("model.language_model.embed_tokens.weight")
        .unwrap();
    assert_eq!(
        &dense[rec.offset..rec.offset + rec.size],
        src,
        "dense section must byte-mirror the source"
    );

    // Expert 0 gate dequant vs the independent reference. Offsets come from
    // the *resolved* pack header (convert_plan's fixed-point), not the plan's
    // zeroed ones; section-relative index = pack-absolute − experts offset.
    let exp_sec = pack
        .header()
        .sections
        .iter()
        .find(|s| s.name == "experts")
        .unwrap();
    let base = exp_sec.offset;
    let e = &pack.header().experts_layout[0];
    assert_eq!((e.layer, e.expert), (0, 0));
    let gate = &e.gate;
    let n = 4usize;
    let k16 = 1usize;
    let k = k16 * 16;
    // Write-order pin: (layer, expert) asc, contiguous gate|up:
    // gate_codes, up_codes, gate_scales, up_scales, down_codes, down_scales.
    // Fixture shapes make every projection 32 B codes + 512 B tiled scales.
    assert_eq!(gate.codes_off - base, 0);
    assert_eq!(e.up.codes_off - base, 32);
    assert_eq!(gate.scales_off - base, 64);
    assert_eq!(e.up.scales_off - base, 576);
    assert_eq!(e.down.codes_off - base, 1088);
    assert_eq!(e.down.scales_off - base, 1120);
    let sec = pack.section("experts").unwrap();
    let codes = &sec[gate.codes_off - base..gate.codes_off - base + gate.codes_len];
    let tiled = &sec[gate.scales_off - base..gate.scales_off - base + gate.scales_len];
    let untiled = phonon_codecs::nvfp4::untile_scales(tiled, n, k16);
    let mut got = vec![0.0f32; n * k];
    dequant(
        &Nvfp4View {
            codes,
            scales_tiled: tiled,
            n,
            k16,
            scale2: gate.scale2,
        },
        &mut got,
    );
    let ref_out = ref_dequant(codes, &ref_untile(tiled, n, k16), n, k16, gate.scale2);
    for i in 0..n * k {
        assert!(
            (got[i] - ref_out[i]).abs() <= 1e-6 * ref_out[i].abs().max(1.0),
            "gate element {i}: pack {} vs ref {}",
            got[i],
            ref_out[i]
        );
    }
    values_are_e2m1_representable(&got, &untiled, n, k16, gate.scale2);

    // scale2 / input_scale are exact f32 scalars read from the source bytes.
    let src_scale2 = st
        .tensor_bytes("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2")
        .unwrap();
    assert_eq!(src_scale2.len(), 4);
    assert_eq!(gate.scale2.to_le_bytes(), src_scale2[..]);
    let src_input = st
        .tensor_bytes("model.language_model.layers.0.mlp.experts.0.gate_proj.input_scale")
        .unwrap();
    assert_eq!(src_input.len(), 4);
    assert_eq!(gate.input_scale.to_le_bytes(), src_input[..]);
    // And the same for up/down.
    for (proj, p) in [("up", &e.up), ("down", &e.down)] {
        let b2 = st
            .tensor_bytes(&format!(
                "model.language_model.layers.0.mlp.experts.0.{proj}_proj.weight_scale_2"
            ))
            .unwrap();
        let bi = st
            .tensor_bytes(&format!(
                "model.language_model.layers.0.mlp.experts.0.{proj}_proj.input_scale"
            ))
            .unwrap();
        assert_eq!(p.scale2.to_le_bytes(), b2[..], "{proj} scale2");
        assert_eq!(p.input_scale.to_le_bytes(), bi[..], "{proj} input_scale");
    }

    // Byte-stability: same plan → identical file bytes.
    let out2 = dir.path().join("synthetic2.phonon");
    convert_plan(&st, &plan, &out2).unwrap();
    assert_eq!(
        std::fs::read(&out).unwrap(),
        std::fs::read(&out2).unwrap(),
        "two conversions of the same plan must be byte-identical"
    );
}

/// Real pack: full classification inventory + plan builder against the
/// 44 GB checkpoint. Gated on `PP_PACK_DIR`.
#[test]
#[ignore]
fn plan_inventory_real() {
    let dir = match std::env::var("PP_PACK_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => {
            eprintln!("PP_PACK_DIR unset — skipping real-pack inventory");
            return;
        }
    };
    let _guard = REAL_PACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let qc_value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("hf_quant_config.json")).unwrap()).unwrap();
    let qc = parse_quant_config(&qc_value).unwrap();
    let st = SafetensorsDir::open(&dir).unwrap();
    let plan = build_plan(&st, &qc, None, None).unwrap();

    // Counts pinned by the phase-1 recon (PLAN.md §3, verified 2026-12-20).
    let mut counts: std::collections::BTreeMap<(SectionKind, TensorKind), usize> =
        std::collections::BTreeMap::new();
    for name in st.names() {
        *counts.entry(classify(name).unwrap()).or_default() += 1;
    }
    // visual skip = 333; aux skip = 4 (heads_offsets, vocab_sizes,
    // layer_multipliers, ngram_embedding.weight_scale).
    assert_eq!(
        counts
            .get(&(SectionKind::Dense, TensorKind::Skip))
            .copied()
            .unwrap_or(0),
        333 + 4,
        "Skip count: {counts:?}"
    );
    assert_eq!(
        counts
            .get(&(SectionKind::Ngram, TensorKind::MirrorFp8))
            .copied()
            .unwrap_or(0),
        128
    );
    assert_eq!(
        counts
            .get(&(SectionKind::Mtp, TensorKind::MirrorBf16))
            .copied()
            .unwrap_or(0),
        31
    );
    // Expert quartets: 40 layers × 256 experts × 3 projections × 4 tensors
    // = 122,880 expert component tensors.
    let expert_total: usize = counts
        .iter()
        .filter(|((s, _), _)| *s == SectionKind::Experts)
        .map(|(_, c)| *c)
        .sum();
    assert_eq!(expert_total, 122_880, "expert component count: {counts:?}");
    // Dense = everything else minus the three above: 124,267 − 337 − 128 −
    // 31 − 122,880 = 891 MirrorBf16.
    assert_eq!(
        counts
            .get(&(SectionKind::Dense, TensorKind::MirrorBf16))
            .copied()
            .unwrap_or(0),
        891
    );
    // No non-Skip name starts with model.visual (zero visual leakage).
    for name in st.names() {
        if name.starts_with("model.visual.") {
            assert_eq!(
                classify(name).unwrap().1,
                TensorKind::Skip,
                "visual leakage: {name}"
            );
        }
    }

    // --- header_from: every name in the header is classifiable ----------------
    let header = header_from(&plan);
    // Tensor records = non-Skip names: 122,880 − 61,440 (scale2/input_scale
    // are header-only) = 61,440 expert records, + 891 dense + 31 mtp + 128
    // ngram = 62,490.
    assert_eq!(header.tensors.len(), 61_440 + 891 + 37 + 128);

    // --- section sizes vs index-computed expectation --------------------------
    // Expert members = codes len + *tiled* scales len. Real shapes are exact
    // tile multiples (gate/up [512,128], down [2048,32]), so tiled == untiled
    // byte counts and the expected sum is exact; still allow ±1 MiB slack per
    // the plan's inventory contract.
    let mut expect_experts: usize = 0;
    for name in st.names() {
        if classify(name).unwrap().0 != SectionKind::Experts {
            continue;
        }
        let info = st.tensor_info(name).unwrap();
        match classify(name).unwrap().1 {
            TensorKind::Nvfp4Codes => expect_experts += info.len,
            TensorKind::Nvfp4Scale => {
                // tiled length from the shape: [n, k16] → grid pad.
                let n = info.shape[0];
                let k16 = info.shape[1];
                let rows = n.div_ceil(128) * 128;
                let cols = k16.div_ceil(4) * 4;
                expect_experts += rows * cols;
            }
            _ => {} // scale2/input_scale: header-only, no section bytes
        }
    }
    let experts = plan.sections.iter().find(|s| s.name == "experts").unwrap();
    let delta = experts.size as i64 - expect_experts as i64;
    assert!(
        delta.abs() < 1_048_576,
        "experts section {} vs expected {expect_experts} (delta {delta})",
        experts.size
    );

    // --- experts_layout: one record per (layer, expert) -----------------------
    assert_eq!(plan.experts_layout.len(), 40 * 256);
    let first = &plan.experts_layout[0];
    assert_eq!((first.layer, first.expert), (0, 0));
    let last = plan.experts_layout.last().unwrap();
    assert_eq!((last.layer, last.expert), (39, 255));
    // Gate of expert (0,0): codes [512,1024] U8 → 524,288 B; scales
    // [512,128] E4M3 tiled → 65,536 B.
    assert_eq!(first.gate.codes_len, 512 * 1024);
    assert_eq!(first.gate.scales_len, 512 * 128);
    assert_eq!(first.up.codes_len, 512 * 1024);
    assert_eq!(first.up.scales_len, 512 * 128);
    assert_eq!(first.down.codes_len, 2048 * 256);
    assert_eq!(first.down.scales_len, 2048 * 32);
    // scale2/input_scale are real f32s from the source.
    assert!(first.gate.scale2.is_finite() && first.gate.scale2 != 0.0);
    assert!(first.gate.input_scale.is_finite());

    // --- ngram info lifted from the aux tensors -------------------------------
    let ng = plan.ngram.as_ref().expect("real pack has PLE");
    assert_eq!(ng.shards, 128);
    assert_eq!(ng.shard_shape, vec![1250028, 128]);
    assert_eq!(ng.heads_offsets.len(), 16);
    assert_eq!(ng.heads_vocab_sizes.len(), 16);
    assert_eq!(ng.layer_multipliers.len(), 3);
    assert!(ng.embedding_weight_scale > 0.0);

    // --- ngram section size: 128 shards × 1250028 × 128 B ---------------------
    let ngram = plan.sections.iter().find(|s| s.name == "ngram").unwrap();
    assert_eq!(ngram.size, 128 * 1250028 * 128);
    assert_eq!(plan.ngram_order.len(), 128);
}

/// Real pack: slice one (layer 0, expert 0) through convert and dequant three
/// projections against the from-scratch reference. Gated on `PP_PACK_DIR`.
#[test]
#[ignore]
fn slice_real_pack_dequant() {
    let dir = match std::env::var("PP_PACK_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => {
            eprintln!("PP_PACK_DIR unset — skipping real-pack slice dequant");
            return;
        }
    };
    let _guard = REAL_PACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let qc_value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("hf_quant_config.json")).unwrap()).unwrap();
    let qc = parse_quant_config(&qc_value).unwrap();
    let st = SafetensorsDir::open(&dir).unwrap();
    let dense_subset = vec!["model.language_model.embed_tokens.weight".to_string()];
    let plan = build_plan(&st, &qc, Some((0, 0)), Some(&dense_subset)).unwrap();

    let out = std::env::temp_dir().join("phonon-task6-slice-real.phonon");
    convert_plan(&st, &plan, &out).unwrap();
    let pack = Pack::open(&out).unwrap();
    pack.verify().unwrap();

    // Resolved offsets from the pack header (pack-absolute); the section
    // slice starts at the experts section offset.
    let base = pack
        .header()
        .sections
        .iter()
        .find(|s| s.name == "experts")
        .unwrap()
        .offset;
    let e = &pack.header().experts_layout[0];
    assert_eq!((e.layer, e.expert), (0, 0));
    let sec = pack.section("experts").unwrap();

    for (proj, (n, k16)) in [
        ("gate", (512usize, 128usize)),
        ("up", (512, 128)),
        ("down", (2048, 32)),
    ] {
        let p = if proj == "gate" {
            &e.gate
        } else if proj == "up" {
            &e.up
        } else {
            &e.down
        };
        let k = k16 * 16;
        let codes = &sec[p.codes_off - base..p.codes_off - base + p.codes_len];
        let tiled = &sec[p.scales_off - base..p.scales_off - base + p.scales_len];
        assert_eq!(codes.len(), n * (k / 2));
        let padded_cols = k16.div_ceil(4) * 4;
        // E4M3 scales are 1 byte each: tiled length = rows × cols, no factor.
        assert_eq!(tiled.len(), n.div_ceil(128) * 128 * padded_cols);

        let untiled = phonon_codecs::nvfp4::untile_scales(tiled, n, k16);
        let mut got = vec![0.0f32; n * k];
        dequant(
            &Nvfp4View {
                codes,
                scales_tiled: tiled,
                n,
                k16,
                scale2: p.scale2,
            },
            &mut got,
        );
        let expected = ref_dequant(codes, &ref_untile(tiled, n, k16), n, k16, p.scale2);
        for i in 0..n * k {
            assert!(
                (got[i] - expected[i]).abs() <= 1e-6 * expected[i].abs().max(1.0),
                "{proj} element {i}: pack {} vs ref {}",
                got[i],
                expected[i]
            );
        }
        values_are_e2m1_representable(&got, &untiled, n, k16, p.scale2);
    }
    std::fs::remove_file(&out).ok();
}

/// A tensor the map does not know → `PhError::Config` naming it, from both
/// `classify` and `build_plan`.
#[test]
fn unclassified_name_errors() {
    // classify itself fails loudly.
    let err = classify("model.foo.bar").unwrap_err();
    match err {
        phonon_core::PhError::Config(msg) => {
            assert!(
                msg.contains("unclassified tensor model.foo.bar"),
                "error names the tensor: {msg}"
            );
        }
        other => panic!("expected Config error, got {other:?}"),
    }

    // A fixture dir with one stray tensor → build_plan surfaces it.
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path().join("model");
    build_synthetic_model(&model_dir).unwrap();
    write_minimal_dir(
        &model_dir,
        &[("totally.unknown.tensor", "BF16", vec![2, 2], vec![0u8; 8])],
    );
    let st = SafetensorsDir::open(&model_dir).unwrap();
    let qc_value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(model_dir.join("hf_quant_config.json")).unwrap())
            .unwrap();
    let qc = parse_quant_config(&qc_value).unwrap();
    let err = build_plan(&st, &qc, None, None).unwrap_err();
    match err {
        phonon_core::PhError::Config(msg) => {
            assert!(
                msg.contains("totally.unknown.tensor"),
                "error names the tensor: {msg}"
            );
        }
        other => panic!("expected Config error, got {other:?}"),
    }

    // parse_expert_name rejects non-expert names.
    assert!(parse_expert_name("model.language_model.embed_tokens.weight").is_none());
}
