//! `phonon` pack subcommands end-to-end against the synthetic fixture.
//!
//! Spawn-driven: every test runs the real binary (`CARGO_BIN_EXE_phonon`) and
//! asserts on exit code + stdout/stderr, so the CLI contract (one line per
//! error, exit 1) is tested, not just the library calls behind it.

use std::process::Command;

use phonon_convert::fixture::build_synthetic_model;

const PH: &str = env!("CARGO_BIN_EXE_phonon");

struct Run {
    ok: bool,
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

fn run(args: &[&str]) -> Run {
    let out = Command::new(PH).args(args).output().expect("spawn ph");
    Run {
        ok: out.status.success(),
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// The dense section's first bytes start at the first section offset:
/// `align_up(22 + padded_header, 2 MiB)` with a 4096-padded header → the
/// first 2 MiB boundary after byte 22. Dense is the first section in the
/// header's `sections` array.
const DENSE_FIRST_BYTE: usize = 2 * 1024 * 1024;

#[test]
fn convert_inspect_verify_synthetic() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    build_synthetic_model(&model).unwrap();
    let out = dir.path().join("synthetic.phonon");

    let c = run(&["convert", model.to_str().unwrap(), out.to_str().unwrap()]);
    assert!(c.ok, "convert failed: {}", c.stderr);
    assert!(out.exists(), "pack file must exist");
    assert!(c.stdout.starts_with("wrote "), "got: {}", c.stdout);

    let i = run(&["inspect", out.to_str().unwrap()]);
    assert!(i.ok, "inspect failed: {}", i.stderr);
    for needle in ["version: 2", "dense", "hot", "experts", "warm", "ngram"] {
        assert!(
            i.stdout.contains(needle),
            "inspect must mention {needle}: {}",
            i.stdout
        );
    }

    let v = run(&["verify", out.to_str().unwrap()]);
    assert!(v.ok, "verify failed: {}", v.stderr);
    assert!(v.stdout.starts_with("OK:"), "got: {}", v.stdout);
}

#[test]
fn verify_detects_corruption() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    build_synthetic_model(&model).unwrap();
    let out = dir.path().join("corrupt.phonon");

    let c = run(&["convert", model.to_str().unwrap(), out.to_str().unwrap()]);
    assert!(c.ok, "convert failed: {}", c.stderr);

    // Flip one byte inside the dense section.
    let mut bytes = std::fs::read(&out).unwrap();
    let pos = DENSE_FIRST_BYTE + 4;
    bytes[pos] ^= 0xFF;
    std::fs::write(&out, &bytes).unwrap();

    let v = run(&["verify", out.to_str().unwrap()]);
    assert!(!v.ok, "verify must fail on corruption");
    assert!(
        v.stderr.contains("dense"),
        "stderr must name the section: {}",
        v.stderr
    );
    assert!(
        v.stderr.contains("blake3") || v.stderr.contains("sha256"),
        "stderr must name the hash: {}",
        v.stderr
    );
}

#[test]
fn convert_slice_flag() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    build_synthetic_model(&model).unwrap();
    let out = dir.path().join("slice.phonon");

    let c = run(&[
        "convert",
        model.to_str().unwrap(),
        out.to_str().unwrap(),
        "--slice",
        "0,1",
        "--dense-subset",
        "model.language_model.embed_tokens.weight",
    ]);
    assert!(c.ok, "convert --slice failed: {}", c.stderr);

    let v = run(&["verify", out.to_str().unwrap()]);
    assert!(v.ok, "verify failed: {}", v.stderr);

    let i = run(&["inspect", out.to_str().unwrap()]);
    assert!(i.ok, "inspect failed: {}", i.stderr);
    assert!(
        i.stdout.contains("experts: 1"),
        "sliced pack must carry exactly 1 expert: {}",
        i.stdout
    );
}

#[test]
fn missing_file_errors() {
    let v = run(&["verify", "/nonexistent/ph-task8.phonon"]);
    assert!(!v.ok, "verify of a missing file must fail");
    assert_eq!(v.code, Some(1), "exit code must be 1, not a panic");
    assert!(!v.stderr.is_empty(), "stderr must carry the error");
}

#[test]
fn other_extension_loads_with_warning() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    build_synthetic_model(&model).unwrap();
    let out = dir.path().join("legacy.pp1");

    let c = run(&[
        "convert",
        model.to_str().unwrap(),
        out.to_str().unwrap(),
        "--slice",
        "0,1",
        "--dense-subset",
        "model.language_model.embed_tokens.weight",
    ]);
    assert!(c.ok, "convert failed: {}", c.stderr);

    let i = run(&["inspect", out.to_str().unwrap()]);
    assert!(i.ok, "inspect on .pp1 must succeed: {}", i.stderr);
    assert_eq!(
        i.stderr
            .matches("does not use the .phonon extension")
            .count(),
        1,
        "one extension warning expected: {}",
        i.stderr
    );

    let v = run(&["verify", out.to_str().unwrap()]);
    assert!(v.ok, "verify on .pp1 must succeed: {}", v.stderr);
    assert_eq!(
        v.stderr
            .matches("does not use the .phonon extension")
            .count(),
        1,
        "one extension warning expected: {}",
        v.stderr
    );
}

#[test]
fn convert_writes_card_and_card_command() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    build_synthetic_model(&model).unwrap();
    let out = dir.path().join("synthetic.phonon");
    let c = run(&["convert", model.to_str().unwrap(), out.to_str().unwrap()]);
    assert!(c.ok, "convert failed: {}", c.stderr);
    let md = dir.path().join("synthetic.phonon.card.md");
    let js = dir.path().join("synthetic.phonon.card.json");
    assert!(
        md.exists() && js.exists(),
        "convert must ship a quality card"
    );
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&js).unwrap()).unwrap();
    assert_eq!(v["format_version"], 2);
    assert_eq!(v["verification"]["section_hashes"], "pass");
    assert_eq!(v["pack_id"].as_str().unwrap().len(), 32);
    assert!(v["tensors"].as_u64().unwrap() > 0);
    std::fs::remove_file(&md).unwrap();
    std::fs::remove_file(&js).unwrap();

    // Header-only card: cheap, says hashes were not recomputed.
    let r = run(&["card", out.to_str().unwrap()]);
    assert!(r.ok, "card failed: {}", r.stderr);
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&js).unwrap()).unwrap();
    assert_eq!(
        v["verification"]["section_hashes"],
        "not recomputed (recorded values listed)"
    );
    let text = std::fs::read_to_string(&md).unwrap();
    assert!(text.contains(v["pack_id"].as_str().unwrap()));
    assert!(text.contains("## Sections"));

    let r = run(&["card", out.to_str().unwrap(), "--verify", "--sample", "2"]);
    assert!(r.ok, "card --verify failed: {}", r.stderr);
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&js).unwrap()).unwrap();
    assert_eq!(v["verification"]["section_hashes"], "pass");

    let bad = run(&["card", out.to_str().unwrap(), "--bogus"]);
    assert_eq!(bad.code, Some(1));
}

#[test]
fn convert_explicit_v1_profile() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    build_synthetic_model(&model).unwrap();
    let out = dir.path().join("v1.phonon");

    let c = run(&[
        "convert",
        model.to_str().unwrap(),
        out.to_str().unwrap(),
        "--profile",
        "v1",
    ]);
    assert!(c.ok, "convert --profile v1 failed: {}", c.stderr);

    let i = run(&["inspect", out.to_str().unwrap()]);
    assert!(i.ok, "inspect failed: {}", i.stderr);
    for needle in [
        "version: 1",
        "dense",
        "hot",
        "experts",
        "warm",
        "mtp",
        "cold",
    ] {
        assert!(
            i.stdout.contains(needle),
            "inspect v1 must mention {needle}: {}",
            i.stdout
        );
    }
    let v = run(&["verify", out.to_str().unwrap()]);
    assert!(v.ok, "verify v1 failed: {}", v.stderr);
}
