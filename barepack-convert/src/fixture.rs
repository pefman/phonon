//! Synthetic model fixture: a tiny safetensors directory + index +
//! `config.json` + `hf_quant_config.json` that exercises every classification
//! path with real shapes and deterministic bytes.
//!
//! Used by the slice tests and (task 8) the CLI tests. Content is generated
//! with an LCG from tensor-name seeds, so two runs produce identical bytes.
//!
//! Inventory (mirrors the real pack's names, shrunk):
//! - layer 0: `mlp.experts.{0,1}.{gate,up,down}_proj` quartets — codes U8
//!   `[4, 8]`, scales F8_E4M3 `[4, 1]`, scale2/input_scale F32 scalar.
//! - `embed_tokens` + `lm_head.weight`: BF16 `[8, 4]`.
//! - `mtp.fc_hidden.weight`: BF16 `[4, 4]`.
//! - PLE: one FP8 shard `[2, 2]` + the four aux tensors (I64/F32).
//! - `model.visual.x`: BF16 (Skip).

use std::path::Path;

use barepack_core::Result;

/// Deterministic pseudo-random bytes: LCG (Knuth multiplier), high byte.
pub fn lcg_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push((state >> 56) as u8);
    }
    out
}

/// FNV-1a name → seed (deterministic per tensor name).
pub fn name_seed(name: &str) -> u64 {
    name.as_bytes()
        .iter()
        .fold(0xcbf29ce484222325, |a, b| {
            (a ^ *b as u64).wrapping_mul(0x100000001b3)
        })
}

/// One tensor entry in the fixture shard.
struct Entry {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl Entry {
    fn new(name: &str, dtype: &'static str, shape: Vec<usize>, data: Vec<u8>) -> Self {
        Self {
            name: name.to_string(),
            dtype,
            shape,
            data,
        }
    }
}

/// Build the synthetic model directory at `dir` (created if missing).
pub fn build_synthetic_model(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;

    let mut entries: Vec<Entry> = Vec::new();

    // --- expert quartets: layer 0, experts 0 and 1 ---------------------------
    for expert in [0u32, 1] {
        for proj in ["gate", "up", "down"] {
            let base = format!(
                "model.language_model.layers.0.mlp.experts.{expert}.{proj}_proj"
            );
            // Codes [4, 8] U8: n=4 rows, k=16 → k2=8 bytes/row.
            let codes_name = format!("{base}.weight");
            entries.push(Entry::new(
                &codes_name,
                "U8",
                vec![4, 8],
                lcg_bytes(4 * 8, name_seed(&codes_name)),
            ));
            // Scales [4, 1] E4M3.
            let scales_name = format!("{base}.weight_scale");
            entries.push(Entry::new(
                &scales_name,
                "F8_E4M3",
                vec![4, 1],
                lcg_bytes(4, name_seed(&scales_name)),
            ));
            // scale2 / input_scale: F32 scalars with meaningful values so the
            // dequant test sees non-trivial magnitudes.
            let scale2_name = format!("{base}.weight_scale_2");
            let scale2_val: f32 = 0.25 + expert as f32 * 0.5 + proj.len() as f32 * 0.125;
            entries.push(Entry::new(
                &scale2_name,
                "F32",
                vec![],
                scale2_val.to_le_bytes().to_vec(),
            ));
            let input_name = format!("{base}.input_scale");
            let input_val: f32 = 1.5 + expert as f32 * 0.25;
            entries.push(Entry::new(
                &input_name,
                "F32",
                vec![],
                input_val.to_le_bytes().to_vec(),
            ));
        }
    }

    // --- dense BF16 -----------------------------------------------------------
    for name in [
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
    ] {
        entries.push(Entry::new(
            name,
            "BF16",
            vec![8, 4],
            lcg_bytes(8 * 4 * 2, name_seed(name)),
        ));
    }

    // --- mtp --------------------------------------------------------------------
    let mtp_name = "mtp.fc_hidden.weight";
    entries.push(Entry::new(
        mtp_name,
        "BF16",
        vec![4, 4],
        lcg_bytes(4 * 4 * 2, name_seed(mtp_name)),
    ));

    // --- PLE: one FP8 shard + the four aux tensors ------------------------------
    let shard_name =
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    entries.push(Entry::new(
        shard_name,
        "F8_E4M3",
        vec![2, 2],
        lcg_bytes(2 * 2, name_seed(shard_name)),
    ));
    entries.push(Entry::new(
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
        "I64",
        vec![2],
        i64_payload(&[0, 1]),
    ));
    entries.push(Entry::new(
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
        "I64",
        vec![2],
        i64_payload(&[8, 8]),
    ));
    entries.push(Entry::new(
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
        "I64",
        vec![1],
        i64_payload(&[1]),
    ));
    entries.push(Entry::new(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
        "F32",
        vec![1],
        0.75f32.to_le_bytes().to_vec(),
    ));

    // --- visual (Skip) -------------------------------------------------------------
    entries.push(Entry::new(
        "model.visual.x",
        "BF16",
        vec![2, 2],
        lcg_bytes(2 * 2 * 2, name_seed("model.visual.x")),
    ));

    // --- write the shard + index -----------------------------------------------------
    let shard_file = "model-00001-of-00001.safetensors";
    write_shard(dir, shard_file, &entries)?;

    let weight_map: serde_json::Map<String, serde_json::Value> = entries
        .iter()
        .map(|e| (e.name.clone(), serde_json::Value::String(shard_file.into())))
        .collect();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map }))?,
    )?;

    // --- config.json + hf_quant_config.json --------------------------------------------
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "tie_word_embeddings": false,
            "hidden_size": 2048,
            "num_hidden_layers": 1,
            "num_experts": 2,
        }))?,
    )?;

    let mut quantized_layers = serde_json::Map::new();
    quantized_layers.insert(
        "model.language_model.layers.0.mlp.experts".to_string(),
        serde_json::json!({ "quant_algo": "NVFP4", "group_size": 16 }),
    );
    quantized_layers.insert(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding".to_string(),
        serde_json::json!({ "quant_algo": "FP8" }),
    );
    std::fs::write(
        dir.join("hf_quant_config.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "producer": { "name": "modelopt", "version": "0.0.0" },
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": quantized_layers,
                "exclude_modules": [],
            },
        }))?,
    )?;

    Ok(())
}

fn i64_payload(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Write one safetensors shard: u64 LE header length, header JSON, data.
fn write_shard(dir: &Path, file: &str, entries: &[Entry]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut offset = 0usize;
    for e in entries {
        header.insert(
            e.name.clone(),
            serde_json::json!({
                "dtype": e.dtype,
                "shape": e.shape,
                "data_offsets": [offset, offset + e.data.len()],
            }),
        );
        data.extend_from_slice(&e.data);
        offset += e.data.len();
    }
    let header_json = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut shard = Vec::new();
    shard.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    shard.extend_from_slice(&header_json);
    shard.extend_from_slice(&data);
    std::fs::write(dir.join(file), shard)?;
    Ok(())
}
