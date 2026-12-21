//! Host-only unit tests for the DFlash 2 section converter (CI-safe, no GPU).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use phonon_codecs::bf16_to_f32;

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}
use phonon_convert::dflash2::{
    DFLASH2_DTYPE_BF16, DFLASH2_DTYPE_F32, DFLASH2_DTYPE_I8, DFlash2TensorRole, DFlash2Tier,
    StandaloneSectionBuffer, classify_dflash2_tensor, convert_dflash2_dir,
    quantize_bf16_per_row_i8,
};

fn write_synthetic_dflash2_dir(dir: &Path) {
    let cfg = r#"{
      "architectures": ["DFlash2DraftModel"],
      "hidden_size": 32,
      "intermediate_size": 64,
      "vocab_size": 128,
      "num_hidden_layers": 1,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "head_dim": 8,
      "rms_norm_eps": 1e-6,
      "rope_theta": 10000000.0,
      "sliding_window": 2048,
      "dflash_config": {
        "block_size": 8,
        "target_layer_ids": [19, 23, 27, 31, 35],
        "mask_token_id": 248077,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 16,
        "selector_top_k": 4,
        "output_multiplier": 1.0
      }
    }"#;
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    let specs: Vec<(&str, Vec<usize>)> = vec![
        ("fc.weight", vec![32, 160]),
        ("hidden_norm.weight", vec![32]),
        ("norm.weight", vec![32]),
        ("candidate_selector.hidden_projection.weight", vec![16, 32]),
        ("candidate_selector.predecessor_codebook", vec![128, 16]),
        ("candidate_selector.successor_codebook", vec![128, 16]),
        ("layers.0.input_layernorm.weight", vec![32]),
        ("layers.0.post_attention_layernorm.weight", vec![32]),
        ("layers.0.attention_conv.base_kernel", vec![2, 2, 32]),
        (
            "layers.0.attention_conv.kernel_projection.weight",
            vec![8, 32],
        ),
        ("layers.0.mlp_conv.base_kernel", vec![2, 2, 32]),
        ("layers.0.mlp_conv.kernel_projection.weight", vec![8, 32]),
        ("layers.0.self_attn.q_proj.weight", vec![32, 32]),
        ("layers.0.self_attn.k_proj.weight", vec![16, 32]),
        ("layers.0.self_attn.v_proj.weight", vec![16, 32]),
        ("layers.0.self_attn.o_proj.weight", vec![32, 32]),
        ("layers.0.self_attn.q_norm.weight", vec![8]),
        ("layers.0.self_attn.k_norm.weight", vec![8]),
        ("layers.0.mlp.gate_proj.weight", vec![64, 32]),
        ("layers.0.mlp.up_proj.weight", vec![64, 32]),
        ("layers.0.mlp.down_proj.weight", vec![32, 64]),
    ];

    let mut header = BTreeMap::new();
    let mut data = Vec::new();
    let mut seed = 1u64;
    for (name, shape) in specs {
        let numel: usize = shape.iter().product();
        let start = data.len();
        for _ in 0..numel {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let f = (((seed >> 33) as i32) as f32) / (i32::MAX as f32) * 0.5;
            data.extend_from_slice(&f32_to_bf16(f).to_le_bytes());
        }
        let end = data.len();
        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header).unwrap();
    let mut f = File::create(dir.join("model.safetensors")).unwrap();
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(&header_bytes).unwrap();
    f.write_all(&data).unwrap();
}

#[test]
fn classify_all_roles() {
    assert_eq!(
        classify_dflash2_tensor("fc.weight").unwrap(),
        DFlash2TensorRole::Int8VramProj
    );
    assert_eq!(
        classify_dflash2_tensor("layers.4.mlp.down_proj.weight").unwrap(),
        DFlash2TensorRole::Int8VramProj
    );
    assert_eq!(
        classify_dflash2_tensor("layers.2.attention_conv.base_kernel").unwrap(),
        DFlash2TensorRole::Bf16Vram
    );
    assert_eq!(
        classify_dflash2_tensor("candidate_selector.predecessor_codebook").unwrap(),
        DFlash2TensorRole::Bf16HostPinned
    );
    assert!(classify_dflash2_tensor("unknown.tensor").is_err());
}

#[test]
fn per_row_int8_quant_accuracy() {
    let rows = 8;
    let cols = 64;
    let mut bf16 = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        let row_scale = (r + 1) as f32 * 0.25;
        for c in 0..cols {
            let v = (((c as f32) / (cols as f32)) * 2.0 - 1.0) * row_scale;
            bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
    }
    let (q, scales, rel_rms) = quantize_bf16_per_row_i8(&bf16, rows, cols).unwrap();
    assert_eq!(q.len(), rows * cols);
    assert_eq!(scales.len(), rows);
    assert!(rel_rms < 0.008, "unexpectedly high int8 rel_rms: {rel_rms}");
    for c in 0..cols {
        let orig = bf16_to_f32(u16::from_le_bytes([bf16[c * 2], bf16[c * 2 + 1]]));
        let deq = (q[c] as i8 as f32) * scales[0];
        assert!((orig - deq).abs() < 0.005, "col {c}: orig={orig} deq={deq}");
    }
}

#[test]
fn synthetic_dflash2_section_roundtrip() {
    let tmp = tempfile::tempdir().unwrap();
    write_synthetic_dflash2_dir(tmp.path());

    let mut buf = StandaloneSectionBuffer::default();
    let stats = convert_dflash2_dir(tmp.path(), &mut buf).unwrap();

    assert_eq!(stats.source_tensors, 21);
    assert_eq!(stats.int8_projs, 8);
    assert_eq!(stats.bf16_vram_tensors, 11);
    assert_eq!(stats.bf16_host_tensors, 2);
    assert_eq!(stats.emitted_tensors, 21 + 8);
    assert!(stats.max_int8_rel_rms < 0.01);

    let manifest = buf.manifest.expect("manifest finalized");
    assert_eq!(buf.payload.len(), manifest.total_payload_bytes);
    assert_eq!(
        manifest.vram_bytes + manifest.host_pinned_bytes,
        manifest.total_payload_bytes
    );

    for entry in manifest.tensors.values() {
        assert_eq!(entry.offset % 64, 0);
        match entry.tier {
            DFlash2Tier::Vram => assert!(entry.offset + entry.size <= manifest.vram_bytes),
            DFlash2Tier::HostPinned => {
                assert!(entry.offset >= manifest.vram_bytes);
                assert!(entry.offset + entry.size <= manifest.total_payload_bytes);
            }
        }
    }
    assert_eq!(manifest.tensors["fc.weight"].dtype, DFLASH2_DTYPE_I8);
    assert_eq!(manifest.tensors["fc.weight.scale"].dtype, DFLASH2_DTYPE_F32);
    assert_eq!(
        manifest.tensors["candidate_selector.predecessor_codebook"].dtype,
        DFLASH2_DTYPE_BF16
    );
    assert_eq!(
        manifest.tensors["candidate_selector.predecessor_codebook"].tier,
        DFlash2Tier::HostPinned
    );
}

#[test]
#[ignore = "requires local models/source/dflash2 checkpoint"]
fn real_checkpoint_dflash2_convert_audit() {
    let dir = Path::new("../models/source/dflash2");
    let mut buf = StandaloneSectionBuffer::default();
    let stats = convert_dflash2_dir(dir, &mut buf).unwrap();
    println!(
        "Real DFlash2 convert: src={} emitted={} int8={} bf16_vram={} bf16_host={} vram={:.2} MiB host={:.2} MiB total={:.2} MiB max_rel_rms={:.5}",
        stats.source_tensors,
        stats.emitted_tensors,
        stats.int8_projs,
        stats.bf16_vram_tensors,
        stats.bf16_host_tensors,
        stats.vram_bytes as f64 / (1024.0 * 1024.0),
        stats.host_pinned_bytes as f64 / (1024.0 * 1024.0),
        stats.total_payload_bytes as f64 / (1024.0 * 1024.0),
        stats.max_int8_rel_rms,
    );
    assert_eq!(stats.source_tensors, 81);
    assert_eq!(stats.int8_projs, 36);
    assert_eq!(stats.bf16_vram_tensors, 43);
    assert_eq!(stats.bf16_host_tensors, 2);
    assert_eq!(stats.emitted_tensors, 81 + 36);
    assert!(
        stats.max_int8_rel_rms < 0.03,
        "max_int8_rel_rms={}",
        stats.max_int8_rel_rms
    );
}
