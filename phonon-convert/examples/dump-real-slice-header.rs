//! One-off for the frozen-example swap (task 7 → task 9 handoff): walk the
//! REAL pack (`PP_PACK_DIR`), run the exact task-6 slice conversion
//! (layer 0 expert 0 + `embed_tokens` — same shape as the ignored gate
//! test), verify the slice pack end-to-end, and dump its canonical header
//! bytes to stdout and to `/tmp/opencode/phonon-real-slice-header.json` for
//! splicing into `phonon-core/tests/spec.rs` + `docs/spec/phonon-format-v1.md` §3.
//!
//! The gate test deletes its own slice pack (slice.rs), so this walk is
//! separate. ~18 GiB RSS during `build_plan` — run it with the model
//! server stopped, never in parallel with another real-pack walk.

use std::path::PathBuf;

use phonon_convert::model::build_plan;
use phonon_convert::{convert_plan, parse_quant_config, SafetensorsDir};
use phonon_mmap::Pack;

fn main() {
    let dir = match std::env::var("PP_PACK_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => {
            eprintln!("PP_PACK_DIR unset — point it at the NVFP4 checkpoint dir");
            std::process::exit(1);
        }
    };

    let qc_value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("hf_quant_config.json")).unwrap())
            .unwrap();
    let qc = parse_quant_config(&qc_value).unwrap();
    let st = SafetensorsDir::open(&dir).unwrap();
    let dense_subset = vec!["model.language_model.embed_tokens.weight".to_string()];
    let plan = build_plan(&st, &qc, Some((0, 0)), Some(&dense_subset)).unwrap();

    let out = std::env::temp_dir().join("phonon-real-slice-header.phonon");
    convert_plan(&st, &plan, &out).unwrap();

    // Verified bytes only — same discipline as the spec freeze.
    let pack = Pack::open(&out).unwrap();
    pack.verify().unwrap();

    let json = serde_json::to_vec(pack.header()).unwrap();
    let text = String::from_utf8_lossy(&json).into_owned();

    std::fs::create_dir_all("/tmp/opencode").unwrap();
    std::fs::write("/tmp/opencode/phonon-real-slice-header.json", &json).unwrap();
    std::fs::remove_file(&out).ok();

    println!("pack_id: {}", pack.header().pack_id);
    println!("header bytes: {}", json.len());
    println!("written: /tmp/opencode/phonon-real-slice-header.json");
    println!("--- header ---");
    println!("{text}");
}
