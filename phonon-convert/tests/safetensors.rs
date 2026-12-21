//! safetensors dir + quant-config parsing: synthetic round-trips (CI) and a
//! real-pack smoke test gated behind `PP_PACK_DIR` + `--ignored`.

use std::fs;
use std::path::{Path, PathBuf};

use phonon_convert::quant_config::{QuantAlgo, parse_quant_config};
use phonon_convert::safetensors::{
    Dtype, SafetensorsDir, dtype_bytes, dtype_from_name, dtype_name,
};
use phonon_core::PhError;

const SHARD: &str = "model-00001-of-00001.safetensors";

/// Build a synthetic safetensors dir: one shard with `t1` (U8 [4,2]) and
/// `t2` (BF16 [3,2]) + `__metadata__`, plus an index mapping both to it.
/// Returns the raw data bytes each tensor should decode to.
fn build_synthetic_dir(dir: &Path) -> (Vec<u8>, Vec<u8>) {
    let t1_data: Vec<u8> = (0..8u8).collect(); // 4×2 U8
    let t2_data: Vec<u8> = (0..12u8).map(|i| (i * 7) as u8).collect(); // 3×2 BF16 = 12 B

    let header = serde_json::json!({
        "t1": { "dtype": "U8", "shape": [4, 2], "data_offsets": [0, 8] },
        "t2": { "dtype": "BF16", "shape": [3, 2], "data_offsets": [8, 20] },
        "__metadata__": { "format": "pt" },
    });
    let header_json = serde_json::to_vec(&header).unwrap();

    let mut shard = Vec::new();
    shard.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    shard.extend_from_slice(&header_json);
    shard.extend_from_slice(&t1_data);
    shard.extend_from_slice(&t2_data);
    fs::write(dir.join(SHARD), &shard).unwrap();

    let index = serde_json::json!({
        "metadata": { "format": "pt" },
        "weight_map": { "t1": SHARD, "t2": SHARD },
    });
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();

    (t1_data, t2_data)
}

#[test]
fn synthetic_dir_roundtrip() {
    let tmp = tempfile::TempDir::new().unwrap();
    let (t1_data, t2_data) = build_synthetic_dir(tmp.path());

    let sd = SafetensorsDir::open(tmp.path()).unwrap();
    let names: Vec<&String> = sd.names().collect();
    assert!(names.contains(&&"t1".to_string()), "t1 listed");
    assert!(names.contains(&&"t2".to_string()), "t2 listed");
    assert!(
        !names
            .iter()
            .any(|n| n.contains("__metadata__") || *n == "metadata"),
        "__metadata__/metadata not exposed as tensors"
    );

    let t1 = sd.tensor_info("t1").unwrap();
    assert_eq!(t1.dtype, Dtype::U8);
    assert_eq!(t1.shape, vec![4, 2]);
    assert_eq!(t1.len, 8);
    assert_eq!(sd.tensor_bytes("t1").unwrap(), t1_data.as_slice());

    let t2 = sd.tensor_info("t2").unwrap();
    assert_eq!(t2.dtype, Dtype::BF16);
    assert_eq!(t2.shape, vec![3, 2]);
    assert_eq!(t2.len, 12);
    assert_eq!(sd.tensor_bytes("t2").unwrap(), t2_data.as_slice());

    // Unknown name → Config.
    assert!(matches!(
        sd.tensor_info("nope"),
        Err(PhError::Config(_)) | Err(PhError::UnknownTensor(_))
    ));
}

#[test]
fn synthetic_dir_bad_shape_errors() {
    let tmp = tempfile::TempDir::new().unwrap();
    // Header claims U8 [4,3] = 12 bytes but data_offsets span 8 → Bounds.
    let header = serde_json::json!({
        "t1": { "dtype": "U8", "shape": [4, 3], "data_offsets": [0, 8] },
    });
    let header_json = serde_json::to_vec(&header).unwrap();
    let mut shard = Vec::new();
    shard.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    shard.extend_from_slice(&header_json);
    shard.extend_from_slice(&[0u8; 8]);
    fs::write(tmp.path().join(SHARD), &shard).unwrap();
    let index = serde_json::json!({ "weight_map": { "t1": SHARD } });
    fs::write(
        tmp.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();

    let err = SafetensorsDir::open(tmp.path()).unwrap_err();
    assert!(
        matches!(err, PhError::Bounds { .. }),
        "shape/offset mismatch → Bounds, got {err:?}"
    );
}

#[test]
fn synthetic_quant_config() {
    let v = serde_json::json!({
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.0.mlp.experts": { "quant_algo": "NVFP4", "group_size": 16 },
                "model.layers.1.ple.ple_embedding.ngram_embedding": { "quant_algo": "FP8" }
            },
            "exclude_modules": ["lm_head", "model.language_model.embed_tokens"]
        }
    });
    let qc = parse_quant_config(&v).unwrap();
    assert_eq!(qc.targets.len(), 2);
    assert!(matches!(
        qc.targets.get("model.layers.0.mlp.experts"),
        Some(QuantAlgo::Nvfp4 { group_size: 16 })
    ));
    assert!(matches!(
        qc.targets
            .get("model.layers.1.ple.ple_embedding.ngram_embedding"),
        Some(QuantAlgo::Fp8E4M3)
    ));
    assert_eq!(
        qc.exclude_modules,
        vec![
            "lm_head".to_string(),
            "model.language_model.embed_tokens".to_string()
        ]
    );

    // Top-level quant_algo != MIXED_PRECISION → Config.
    let bad = serde_json::json!({ "quantization": { "quant_algo": "FP8" } });
    assert!(
        matches!(parse_quant_config(&bad), Err(PhError::Config(_))),
        "non-MIXED_PRECISION top level → Config"
    );

    // Unknown per-layer quant_algo → Config.
    let bad2 = serde_json::json!({
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": { "x": { "quant_algo": "GPTQ" } }
        }
    });
    assert!(matches!(parse_quant_config(&bad2), Err(PhError::Config(_))));
}

#[test]
fn dtype_names() {
    assert_eq!(dtype_name(Dtype::U8), "U8");
    assert_eq!(dtype_name(Dtype::BF16), "BF16");
    assert_eq!(dtype_name(Dtype::F8E4M3), "F8_E4M3");
    assert_eq!(dtype_name(Dtype::F32), "F32");
    assert_eq!(dtype_name(Dtype::I64), "I64");
    assert_eq!(dtype_bytes(Dtype::BF16), 2);
    assert_eq!(dtype_bytes(Dtype::F32), 4);
    assert_eq!(dtype_bytes(Dtype::I64), 8);
    assert!(matches!(dtype_from_name("F8_E4M3"), Ok(Dtype::F8E4M3)));
    assert!(matches!(
        dtype_from_name("F8E4M3"), // wrong spelling → Config
        Err(PhError::Config(_))
    ));
}

/// Real-pack smoke: opens `PP_PACK_DIR` (the 44 GB checkpoint) and checks the
/// structure against the counts verified 2026-12-20.
#[test]
#[ignore]
fn real_pack_smoke() {
    let dir = match std::env::var("PP_PACK_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => {
            eprintln!("PP_PACK_DIR unset — skipping real-pack smoke");
            return;
        }
    };
    let sd = SafetensorsDir::open(&dir).unwrap();

    // Index weight_map count == names() count.
    let index: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("model.safetensors.index.json")).unwrap())
            .unwrap();
    let wm = index["weight_map"].as_object().unwrap();
    assert_eq!(sd.names().count(), wm.len(), "names match weight_map");

    // Expert quartets: strict pattern model.language_model.layers.{L}.mlp
    // .experts.{E}.{down,gate,up}_proj.{weight,weight_scale,weight_scale_2,
    // input_scale} — 40 layers × 256 experts × 3 projections × 4 tensors.
    let proj = ["down_proj", "gate_proj", "up_proj"];
    let suf = ["input_scale", "weight", "weight_scale", "weight_scale_2"];
    let experts: Vec<&String> = sd
        .names()
        .filter(|n| {
            let p: Vec<&str> = n.split('.').collect();
            p.len() == 9
                && p[0] == "model"
                && p[1] == "language_model"
                && p[2] == "layers"
                && p[3].parse::<u32>().is_ok()
                && p[4] == "mlp"
                && p[5] == "experts"
                && p[6].parse::<u32>().is_ok()
                && proj.contains(&p[7])
                && suf.contains(&p[8])
        })
        .collect();
    assert_eq!(experts.len(), 122_880, "expert quartets");

    // MTP fused expert keys (no .weight suffix, gate+up fused).
    assert!(
        sd.names()
            .any(|n| n == "mtp.layers.0.mlp.experts.down_proj")
    );
    assert!(
        sd.names()
            .any(|n| n == "mtp.layers.0.mlp.experts.gate_up_proj")
    );

    // PLE: 128 ngram shards.
    let ngram = sd
        .names()
        .filter(|n| {
            n.starts_with("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_")
                && n.ends_with(".weight")
        })
        .count();
    assert_eq!(ngram, 128, "ngram shards");

    // MTP prefix.
    let mtp = sd.names().filter(|n| n.starts_with("mtp.")).count();
    assert_eq!(mtp, 31, "mtp tensors");

    // dtype spot-checks against the real shard headers.
    let w = sd
        .tensor_info("model.language_model.layers.0.mlp.experts.0.down_proj.weight")
        .unwrap();
    assert_eq!(w.dtype, Dtype::U8);
    assert_eq!(w.shape, vec![2048, 256]);
    let ws = sd
        .tensor_info("model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale")
        .unwrap();
    assert_eq!(ws.dtype, Dtype::F8E4M3);
    assert_eq!(ws.shape, vec![2048, 32]);
    let ws2 = sd
        .tensor_info("model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_2")
        .unwrap();
    assert_eq!(ws2.dtype, Dtype::F32);
    assert_eq!(ws2.shape, vec![] as Vec<usize>);
    let emb = sd
        .tensor_info("model.language_model.embed_tokens.weight")
        .unwrap();
    assert_eq!(emb.dtype, Dtype::BF16);
    assert_eq!(emb.shape, vec![248320, 2048]);

    // Quant config: 40 NVFP4 + 1 FP8 targets, 248 exclude modules.
    let qc_json: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("hf_quant_config.json")).unwrap()).unwrap();
    let qc = parse_quant_config(&qc_json).unwrap();
    let nv = qc
        .targets
        .values()
        .filter(|a| matches!(a, QuantAlgo::Nvfp4 { .. }))
        .count();
    let fp = qc
        .targets
        .values()
        .filter(|a| matches!(a, QuantAlgo::Fp8E4M3))
        .count();
    assert_eq!((nv, fp), (40, 1), "40 NVFP4 + 1 FP8 targets");
    assert_eq!(qc.exclude_modules.len(), 248, "exclude modules");
}
