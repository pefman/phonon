use std::path::Path;

use phonon_engine::registry::{LayerKind, Registry};

fn repo_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("phonon-engine lives at <repo>/phonon-engine")
        .to_path_buf()
}

#[test]
fn registry_structure_and_no_visual_or_mtp_leakage() {
    let reg = Registry::build();
    assert_eq!(reg.layers.len(), 40);
    let gdn_count = reg
        .layers
        .iter()
        .filter(|l| l.kind == LayerKind::Gdn)
        .count();
    let qsa_count = reg
        .layers
        .iter()
        .filter(|l| l.kind == LayerKind::Qsa)
        .count();
    assert_eq!(gdn_count, 30);
    assert_eq!(qsa_count, 10);

    let qsa_indices: Vec<usize> = reg
        .layers
        .iter()
        .filter(|l| l.kind == LayerKind::Qsa)
        .map(|l| l.index)
        .collect();
    assert_eq!(qsa_indices, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);

    let ple_layers: Vec<usize> = reg
        .layers
        .iter()
        .filter(|l| l.ple.is_some())
        .map(|l| l.index)
        .collect();
    assert_eq!(ple_layers, vec![1]);
    assert_eq!(reg.layers[1].ple.as_ref().unwrap().ngram_shards.len(), 128);

    let names = reg.all_named_tensors();
    // 5 top-level + 40 * (8 hc + 9 attn + 5 moe_dense) + 134 ple = 5 + 880 + 134 = 1019
    assert_eq!(names.len(), 1019);
    for n in &names {
        assert!(
            !n.contains("visual"),
            "visual tensor leaked into registry: {n}"
        );
        assert!(
            !n.starts_with("mtp."),
            "mtp tensor leaked into registry: {n}"
        );
    }
}

#[test]
fn registry_qsa_indexer_semantics() {
    let cfg_path = repo_root().join("models/source/nvfp4-official/config.json");
    if !cfg_path.is_file() {
        eprintln!(
            "skipping registry_qsa_indexer_semantics: {} absent",
            cfg_path.display()
        );
        return;
    }
    let raw = std::fs::read_to_string(&cfg_path).expect("read config.json");
    let v: serde_json::Value = serde_json::from_str(&raw).expect("parse config.json");
    let tc = &v["text_config"];
    let reg = Registry::build();
    let idx = &reg.qsa_indexer;

    assert_eq!(
        idx.head_dim as u64,
        tc["indexer_head_dim"].as_u64().unwrap()
    );
    assert_eq!(idx.n_heads as u64, tc["indexer_n_heads"].as_u64().unwrap());
    assert_eq!(
        idx.kv_heads as u64,
        tc["indexer_kv_heads"].as_u64().unwrap()
    );
    assert_eq!(
        idx.compress_ratio as u64,
        tc["indexer_compress_ratio"].as_u64().unwrap()
    );
    assert_eq!(idx.budget as u64, tc["indexer_budget"].as_u64().unwrap());
    assert_eq!(idx.block_topk, idx.budget / idx.compress_ratio);
    assert_eq!(idx.kv_dtype, "fp8");
}

#[test]
fn registry_covers_real_pack() {
    let pack_path = repo_root().join("models/packs/qwen4-35b-a3b-nvfp4.phonon");
    if !pack_path.is_file() {
        eprintln!(
            "skipping registry_covers_real_pack: {} absent",
            pack_path.display()
        );
        return;
    }
    // Opens the header only (mmap is lazy — does not fault the 44 GiB body).
    let pack = phonon_mmap::Pack::open(&pack_path).expect("open real pack header");
    let hdr = pack.header();
    let reg = Registry::build();

    assert_eq!(hdr.experts_layout.len(), 10_240);
    assert_eq!(hdr.ngram.as_ref().expect("ngram info").shards, 128);

    let names = reg.all_named_tensors();
    for name in &names {
        assert!(
            hdr.tensors.contains_key(*name),
            "registry tensor missing from real pack: {name}"
        );
    }

    // Verify zero non-expert, non-mtp tensors were missed!
    let reg_set: std::collections::HashSet<&str> = names.into_iter().collect();
    let mut missed = Vec::new();
    for k in hdr.tensors.keys() {
        if k.starts_with("mtp.") || k.contains(".mlp.experts.") {
            continue;
        }
        if !reg_set.contains(k.as_str()) {
            missed.push(k.as_str());
        }
    }
    assert!(
        missed.is_empty(),
        "real pack non-expert/non-mtp tensors missed by registry: {missed:?}"
    );
}

#[test]
fn registry_hook_tags_match_manifest() {
    let manifest_path =
        repo_root().join("tests/golden/vllm-0.36.0rc1.dev461-qwen4-nvfp4/captures/manifest.jsonl");
    if !manifest_path.is_file() {
        eprintln!("skipping registry_hook_tags_match_manifest: manifest absent");
        return;
    }
    let reg = Registry::build();
    let text = std::fs::read_to_string(&manifest_path).expect("read manifest.jsonl");
    let mut count = 0usize;
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line).expect("parse manifest line");
        let tag = v["tag"].as_str().unwrap();
        let shape = v["shape"].as_array().unwrap();
        let width = shape.last().unwrap().as_u64().unwrap() as usize;
        let expected_w = reg
            .hooks
            .width_for(tag)
            .unwrap_or_else(|| panic!("manifest tag {tag} missing from registry hooks"));
        assert_eq!(width, expected_w, "width mismatch for hook tag {tag}");
        count += 1;
    }
    assert_eq!(count, 196);
}
