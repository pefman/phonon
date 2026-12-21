//! Throwaway scaffolding for task 7 step 3: build the fixture synthetic
//! model, run the task-6 sliced conversion (layer 0, expert 0 + embed_tokens
//! — the exact shape of the real-pack slice test), verify the pack, and
//! print the exact canonical header bytes. Deleted after capture; task 8's
//! `ph inspect --json` is the permanent tool.

use phonon_convert::fixture::build_synthetic_model;
use phonon_convert::model::build_plan;
use phonon_convert::{convert_plan, parse_quant_config, SafetensorsDir};
use phonon_mmap::Pack;

fn main() {
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path().join("model");
    build_synthetic_model(&model_dir).unwrap();

    let qc_value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(model_dir.join("hf_quant_config.json")).unwrap())
            .unwrap();
    let qc = parse_quant_config(&qc_value).unwrap();
    let st = SafetensorsDir::open(&model_dir).unwrap();
    let dense_subset = vec!["model.language_model.embed_tokens.weight".to_string()];
    let plan = build_plan(&st, &qc, Some((0u32, 0u32)), Some(&dense_subset)).unwrap();

    let out = dir.path().join("frozen.phonon");
    convert_plan(&st, &plan, &out).unwrap();

    // The spec freezes from verified bytes only.
    let pack = Pack::open(&out).unwrap();
    pack.verify().unwrap();

    // Exact canonical bytes at the header offset: preheader is 22 bytes,
    // header_len is a little-endian u32 at 14..18, JSON starts at 22.
    let raw = std::fs::read(&out).unwrap();
    assert_eq!(&raw[0..10], b"PHONONPKG1");
    let header_len = u32::from_le_bytes(raw[14..18].try_into().unwrap()) as usize;
    let json = &raw[22..22 + header_len];
    // Cross-check: the reader's header re-serializes to the same bytes.
    assert_eq!(serde_json::to_vec(pack.header()).unwrap(), json);
    println!("{}", String::from_utf8_lossy(json));
}
