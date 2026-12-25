use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use phonon_core::header::{
    ExpertRecord, Header, ModelInfo, NgramInfo, ProjectionRecord, SectionRecord, TensorRecord,
};
use phonon_core::{FORMAT_VERSION, PackWriter, SECTION_ALIGN};
use phonon_engine::loader::{EngineWeights, KvMode, Placement, PlacementOpts};

static REAL_PACK_LOCK: Mutex<()> = Mutex::new(());

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("phonon-engine lives at <repo>/phonon-engine")
        .to_path_buf()
}

#[test]
fn loader_placement_synthetic() {
    let dir = std::env::temp_dir().join(format!("phonon-loader-synth-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let pack_path = dir.join("synth.phonon");

    let dense_bytes = vec![0x3Cu8; 64];
    let expert_codes = vec![0x12u8; 32];
    let expert_scales = vec![0x38u8; 16];
    let mut expert_sec = Vec::new();
    expert_sec.extend_from_slice(&expert_codes);
    expert_sec.extend_from_slice(&expert_scales);
    let mtp_bytes = vec![0xAAu8; 32];
    let ngram_bytes = vec![0x55u8; 64];

    let mut codecs = BTreeMap::new();
    codecs.insert(1, "RAW".to_string());
    codecs.insert(256, "NVFP4_PLANES".to_string());

    let mut tensors = BTreeMap::new();
    tensors.insert(
        "model.language_model.embed_tokens.weight".into(),
        TensorRecord {
            codec: 1,
            dtype: "BF16".into(),
            shape: vec![4, 8],
            section: "dense".into(),
            offset: 0,
            size: dense_bytes.len(),
            alias: None,
        },
    );
    tensors.insert(
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight".into(),
        TensorRecord {
            codec: 256,
            dtype: "U8".into(),
            shape: vec![4, 8],
            section: "experts".into(),
            offset: 0,
            size: expert_codes.len(),
            alias: None,
        },
    );
    tensors.insert(
        "mtp.layers.0.weight".into(),
        TensorRecord {
            codec: 1,
            dtype: "BF16".into(),
            shape: vec![4, 4],
            section: "mtp".into(),
            offset: 0,
            size: mtp_bytes.len(),
            alias: None,
        },
    );
    tensors.insert(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight".into(),
        TensorRecord {
            codec: 1,
            dtype: "F8_E4M3".into(),
            shape: vec![8, 8],
            section: "ngram".into(),
            offset: 0,
            size: ngram_bytes.len(),
            alias: None,
        },
    );

    let z64 = "0".repeat(64);
    let sections = vec![
        SectionRecord {
            name: "dense".into(),
            tier: "hot".into(),
            offset: 0,
            size: dense_bytes.len(),
            blake3: z64.clone(),
            sha256: z64.clone(),
        },
        SectionRecord {
            name: "experts".into(),
            tier: "warm".into(),
            offset: 0,
            size: expert_sec.len(),
            blake3: z64.clone(),
            sha256: z64.clone(),
        },
        SectionRecord {
            name: "mtp".into(),
            tier: "hot".into(),
            offset: 0,
            size: mtp_bytes.len(),
            blake3: z64.clone(),
            sha256: z64.clone(),
        },
        SectionRecord {
            name: "ngram".into(),
            tier: "cold".into(),
            offset: 0,
            size: ngram_bytes.len(),
            blake3: z64.clone(),
            sha256: z64,
        },
    ];

    // Header < 2 MiB -> dense starts at SECTION_ALIGN, experts starts at 2 * SECTION_ALIGN.
    let exp_off = 2 * SECTION_ALIGN;
    let proj = ProjectionRecord {
        codes_off: exp_off,
        codes_len: expert_codes.len(),
        scales_off: exp_off + expert_codes.len(),
        scales_len: expert_scales.len(),
        scale2: 1.0,
        input_scale: 1.0,
    };

    let header = Header {
        version: FORMAT_VERSION,
        pack_id: String::new(),
        model: ModelInfo {
            arch: "qwen4_moe".into(),
            name: "synth".into(),
            license: "MIT".into(),
        },
        codecs,
        tensors,
        sections,
        experts_layout: vec![ExpertRecord {
            layer: 0,
            expert: 0,
            gate: proj.clone(),
            up: proj.clone(),
            down: proj,
        }],
        ngram: Some(NgramInfo {
            shards: 1,
            shard_shape: vec![8, 8],
            heads_offsets: vec![0],
            heads_vocab_sizes: vec![8],
            layer_multipliers: vec![1, 3, 5],
            embedding_weight_scale: 0.5,
        }),
        drafter: None,
        expert_profile: None,
    };

    let mut w = PackWriter::create(&pack_path, header).expect("create synthetic pack");
    w.write_section("dense", &[&dense_bytes]).unwrap();
    w.write_section("experts", &[&expert_sec]).unwrap();
    w.write_section("mtp", &[&mtp_bytes]).unwrap();
    w.write_section("ngram", &[&ngram_bytes]).unwrap();
    w.finish().expect("finish synthetic pack");

    let opts = PlacementOpts {
        kv_mode: KvMode::Nvfp4,
        mlock_host: true,
    };
    let weights = EngineWeights::open(&pack_path, &opts).expect("open synthetic weights");

    assert_eq!(
        weights.placements()["model.language_model.embed_tokens.weight"],
        Placement::Vram
    );
    assert_eq!(
        weights.placements()["mtp.layers.0.weight"],
        Placement::Unmapped
    );
    assert!(matches!(
        weights.placements()["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"],
        Placement::LockedRam {
            offset: 0,
            size: 32
        }
    ));
    assert!(matches!(
        weights.placements()["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"],
        Placement::LockedRam {
            offset: 0,
            size: 64
        }
    ));
    assert_eq!(weights.mlocked_experts_bytes(), expert_sec.len());
    assert_eq!(weights.mlocked_ngram_bytes(), ngram_bytes.len());

    // Accessing unmapped mtp tensor must error.
    assert!(weights.tensor_bytes("mtp.layers.0.weight").is_err());

    // Accessing expert slices via experts_layout returns exact bytes.
    let erec = weights.expert_record(0, 0).expect("expert 0/0");
    let (c, s) = weights.expert_slices(&erec.gate).expect("expert slices");
    assert_eq!(c, &expert_codes[..]);
    assert_eq!(s, &expert_scales[..]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "opens the 44 GiB real pack; run serially with the GPU idle"]
fn loader_real_pack_counts() {
    let _guard = REAL_PACK_LOCK.lock().unwrap();
    let pack_path = repo_root().join("models/packs/qwen4-35b-a3b-nvfp4.phonon");
    if !pack_path.is_file() {
        eprintln!("skipping loader_real_pack_counts: pack absent");
        return;
    }
    let opts = PlacementOpts {
        kv_mode: KvMode::Nvfp4,
        mlock_host: false,
    };
    let w = EngineWeights::open(&pack_path, &opts).expect("open real pack");
    let hdr = w.pack().header();
    assert_eq!(hdr.tensors.len(), 62_496);
    assert_eq!(hdr.sections.len(), 4);
    assert_eq!(hdr.experts_layout.len(), 10_240);

    let unmapped_mtp = w
        .placements()
        .iter()
        .filter(|(k, v)| k.starts_with("mtp.") && **v == Placement::Unmapped)
        .count();
    assert_eq!(unmapped_mtp, 37);
}
