//! Task 9: gated full-pack test. Opens the CLI-converted real 44 GB pack
//! (`PP_PACK_FILE`, converted from the `PP_PACK_DIR` checkpoint) and proves
//! the v0.1.0 exit-gate properties on the real thing:
//!
//! - `verify()` green (dual section hashes → structural resolution →
//!   canonical header re-serialization) + frozen record counts: 62,490
//!   tensor records (61,440 expert + 891 dense + 31 mtp + 128 ngram),
//!   10,240 experts (40 layers × 256), 4 sections, zero visual leakage;
//! - sampled dequant of expert (0, 0) gate and expert (39, 255) down:
//!   pack bytes → `phonon_codecs::dequant` vs an independent reference
//!   computed from the SOURCE safetensors (tolerance 1e-6 · max(1, |ref|)),
//!   plus byte-exact codes passthrough and scales untile fidelity;
//! - `ngram` header object == source PLE aux tensor values;
//! - `experts_layout` offsets for (0, 0) and (39, 255) resolve inside the
//!   experts section.
//!
//! `#[ignore]`d; gated on `PP_PACK_DIR` + `PP_PACK_FILE` (cargo runs test
//! binaries with CWD = crate dir). Own `REAL_PACK_LOCK` — this is a
//! separate test binary from `slice.rs`, so the two locks don't interact;
//! the owner runs the heavy gates serialized anyway (memory budget,
//! AGENTS.md Environment facts).

use std::sync::Mutex;

use phonon_codecs::nvfp4::{Nvfp4View, dequant, untile_scales};
use phonon_convert::SafetensorsDir;
use phonon_mmap::Pack;

mod common;
use common::*;

static REAL_PACK_LOCK: Mutex<()> = Mutex::new(());

/// Exact quartet member name — test twin of the private `expert_tensor_name`
/// in `phonon-convert/src/model.rs` (format pinned there, 2026-12-20).
fn expert_tensor_name(layer: u32, expert: u32, proj: &str, part: &str) -> String {
    format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}_proj.{part}")
}

fn i64_vec(st: &SafetensorsDir, name: &str) -> Vec<i64> {
    let bytes = st.tensor_bytes(name).unwrap();
    assert_eq!(bytes.len() % 8, 0, "{name}: I64 length not a multiple of 8");
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn f32_scalar(st: &SafetensorsDir, name: &str) -> f32 {
    let bytes = st.tensor_bytes(name).unwrap();
    assert_eq!(bytes.len(), 4, "{name}: expected F32 scalar (4 bytes)");
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// One expert projection, end to end against the source: layout offsets
/// resolve inside the experts section; pack codes are byte-identical to the
/// source codes; the pack's tiled scales untile back to the source scales;
/// `dequant` on the pack view matches the independent source reference
/// within tolerance; every output value is E2M1 × E4M3 × scale2
/// representable.
fn check_expert_proj(
    pack: &Pack,
    st: &SafetensorsDir,
    layer: u32,
    expert: u32,
    proj: &str,
    n: usize,
    k16: usize,
) {
    let h = pack.header();
    let sec_rec = h.sections.iter().find(|s| s.name == "experts").unwrap();
    let sec = pack.section("experts").unwrap();
    let e = h
        .experts_layout
        .iter()
        .find(|e| e.layer == layer && e.expert == expert)
        .unwrap_or_else(|| panic!("experts_layout missing {layer}/{expert}"));
    let p = if proj == "gate" {
        &e.gate
    } else if proj == "up" {
        &e.up
    } else {
        &e.down
    };

    // Layout offsets resolve inside the experts section (pack-absolute).
    let span = (sec_rec.offset, sec_rec.offset + sec_rec.size);
    for (kind, off, len) in [
        ("codes", p.codes_off, p.codes_len),
        ("scales", p.scales_off, p.scales_len),
    ] {
        let end = off + len;
        assert!(
            off >= span.0 && end <= span.1,
            "expert {layer}/{expert} {proj} {kind} [{off}, {end}) outside experts section [{}, {})",
            span.0,
            span.1
        );
    }

    let k = k16 * 16;
    let k2 = k / 2;
    let padded_cols = k16.div_ceil(4) * 4;

    // Pack blocks (section-relative indexing into the section slice).
    let base = sec_rec.offset;
    let codes = &sec[p.codes_off - base..p.codes_off - base + p.codes_len];
    let tiled = &sec[p.scales_off - base..p.scales_off - base + p.scales_len];
    assert_eq!(
        codes.len(),
        n * k2,
        "expert {layer}/{expert} {proj} codes length"
    );
    // E4M3 scales are 1 byte each: tiled length = rows × padded cols.
    assert_eq!(
        tiled.len(),
        n.div_ceil(128) * 128 * padded_cols,
        "expert {layer}/{expert} {proj} tiled-scales length"
    );

    // Source blocks (verbatim names).
    let codes_name = expert_tensor_name(layer, expert, proj, "weight");
    let scales_name = expert_tensor_name(layer, expert, proj, "weight_scale");
    let scale2_name = expert_tensor_name(layer, expert, proj, "weight_scale_2");
    let codes_info = st.tensor_info(&codes_name).unwrap();
    let scales_info = st.tensor_info(&scales_name).unwrap();
    assert_eq!(codes_info.shape, vec![n, k2], "{codes_name}: shape");
    assert_eq!(scales_info.shape, vec![n, k16], "{scales_name}: shape");
    let src_codes = st.tensor_bytes(&codes_name).unwrap();
    let src_scales = st.tensor_bytes(&scales_name).unwrap();
    let scale2_src = f32_scalar(st, &scale2_name);
    assert_eq!(src_codes.len(), n * k2, "{codes_name}: length");
    assert_eq!(src_scales.len(), n * k16, "{scales_name}: length");

    // Importer fidelity: codes passthrough, scales re-tile round-trip,
    // scale2 lifted from `weight_scale_2`.
    assert_eq!(
        codes, src_codes,
        "expert {layer}/{expert} {proj}: codes not passthrough"
    );
    assert_eq!(
        untile_scales(tiled, n, k16),
        src_scales,
        "expert {layer}/{expert} {proj}: untiled scales != source"
    );
    assert_eq!(
        p.scale2, scale2_src,
        "expert {layer}/{expert} {proj}: scale2 != source"
    );

    // Dequant: pack view vs the independent source reference.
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
    let expected = ref_dequant(src_codes, src_scales, n, k16, scale2_src);
    for i in 0..n * k {
        assert!(
            (got[i] - expected[i]).abs() <= 1e-6 * expected[i].abs().max(1.0),
            "expert {layer}/{expert} {proj} element {i}: pack {} vs source ref {}",
            got[i],
            expected[i]
        );
    }
    values_are_e2m1_representable(&got, src_scales, n, k16, p.scale2);
}

/// The full real pack, opened and proven. Requires the CLI-converted pack:
/// see the task-9 brief (owner-run heavy job) for the convert commands.
#[test]
#[ignore]
fn full_pack_real() {
    let dir = match std::env::var("PP_PACK_DIR") {
        Ok(d) => std::path::PathBuf::from(d),
        Err(_) => {
            eprintln!("PP_PACK_DIR unset — skipping real-pack full test");
            return;
        }
    };
    let pack_file = match std::env::var("PP_PACK_FILE") {
        Ok(f) => std::path::PathBuf::from(f),
        Err(_) => {
            eprintln!("PP_PACK_FILE unset — skipping real-pack full test");
            return;
        }
    };
    let _guard = REAL_PACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let pack = Pack::open(&pack_file).unwrap();
    // Full verify: dual hashes of every section (~44 GB read), structural
    // resolution of every tensor + expert projection, canonical re-check.
    let report = pack.verify().unwrap();

    // --- frozen counts (inventory verified 2026-12-20, mirrors slice.rs) ---
    let h = pack.header();
    assert_eq!(h.version, 1, "format version");
    assert_eq!(
        h.model,
        phonon_core::ModelInfo {
            arch: "Qwen4MoeForConditionalGeneration".into(),
            name: "nvidia/Qwen4-35B-A3B-NVFP4".into(),
            license: "Apache-2.0".into(),
        },
        "model info"
    );
    assert_eq!(report.sections, 4, "sections: dense/experts/mtp/ngram");
    assert_eq!(report.experts, 10_240, "40 layers × 256 experts");
    assert_eq!(
        report.tensors, 62_490,
        "61,440 expert + 891 dense + 31 mtp + 128 ngram"
    );
    assert_eq!(h.experts_layout.len(), 10_240, "experts_layout length");

    // Per-section record counts via TensorRecord.section; zero visual
    // leakage (333 visual tensors skipped at classify time).
    let mut per_section: std::collections::BTreeMap<&str, usize> =
        std::collections::BTreeMap::new();
    let mut visual = 0usize;
    for (name, rec) in &h.tensors {
        *per_section.entry(rec.section.as_str()).or_default() += 1;
        if name.starts_with("model.visual.") {
            visual += 1;
        }
    }
    assert_eq!(visual, 0, "visual leakage into the pack");
    assert_eq!(
        per_section.get("experts").copied().unwrap_or(0),
        61_440,
        "expert records (scale2/input_scale are header-only): {per_section:?}"
    );
    assert_eq!(
        per_section.get("dense").copied().unwrap_or(0),
        891,
        "dense records: {per_section:?}"
    );
    assert_eq!(
        per_section.get("mtp").copied().unwrap_or(0),
        37,
        "mtp records: {per_section:?}"
    );
    assert_eq!(
        per_section.get("ngram").copied().unwrap_or(0),
        128,
        "ngram records: {per_section:?}"
    );

    // Section tiers: dense=hot, experts=warm, mtp=hot, ngram=cold.
    let tiers: std::collections::BTreeMap<&str, &str> = h
        .sections
        .iter()
        .map(|s| (s.name.as_str(), s.tier.as_str()))
        .collect();
    assert_eq!(tiers.get("dense"), Some(&"hot"));
    assert_eq!(tiers.get("experts"), Some(&"warm"));
    assert_eq!(tiers.get("mtp"), Some(&"hot"));
    assert_eq!(tiers.get("ngram"), Some(&"cold"));

    // --- ngram header object vs source PLE aux tensors ----------------------
    let st = SafetensorsDir::open(&dir).unwrap();
    let ng = h.ngram.as_ref().expect("PLE present: ngram object");
    assert_eq!(ng.shards, 128);
    let shard0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    assert_eq!(
        ng.shard_shape,
        st.tensor_info(shard0).unwrap().shape,
        "shard shape"
    );
    // PLE aux names (frozen = PLE_AUX_NAMES in model.rs):
    assert_eq!(
        ng.heads_offsets,
        i64_vec(
            &st,
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"
        )
    );
    assert_eq!(
        ng.heads_vocab_sizes,
        i64_vec(
            &st,
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"
        )
    );
    assert_eq!(
        ng.layer_multipliers,
        i64_vec(
            &st,
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
        )
    );
    assert_eq!(
        ng.embedding_weight_scale,
        f32_scalar(
            &st,
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
        )
    );

    // --- sampled dequant vs the source reference ----------------------------
    // Expert (0, 0) gate: n=512, k=2048 (k16=128).
    check_expert_proj(&pack, &st, 0, 0, "gate", 512, 128);
    // Expert (39, 255) down: n=2048, k=512 (k16=32) — last layer, last
    // expert, the far end of the experts section.
    check_expert_proj(&pack, &st, 39, 255, "down", 2048, 32);
}
