//! Task 8: `ph` CLI end-to-end against the synthetic fixture.
//!
//! Spawn-driven: every test runs the real binary (`CARGO_BIN_EXE_ph`) and
//! asserts on exit code + stdout/stderr, so the CLI contract (one line per
//! error, exit 1) is tested, not just the library calls behind it.

use std::process::Command;

use phonon_convert::fixture::build_synthetic_model;

const PH: &str = env!("CARGO_BIN_EXE_ph");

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
    let out = dir.path().join("synthetic.pp1");

    let c = run(&[
        "convert",
        model.to_str().unwrap(),
        out.to_str().unwrap(),
    ]);
    assert!(c.ok, "convert failed: {}", c.stderr);
    assert!(out.exists(), "pack file must exist");
    assert!(c.stdout.starts_with("wrote "), "got: {}", c.stdout);

    let i = run(&["inspect", out.to_str().unwrap()]);
    assert!(i.ok, "inspect failed: {}", i.stderr);
    for needle in ["dense", "hot", "experts", "warm", "mtp", "cold"] {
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
    let out = dir.path().join("corrupt.pp1");

    let c = run(&[
        "convert",
        model.to_str().unwrap(),
        out.to_str().unwrap(),
    ]);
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
    let out = dir.path().join("slice.pp1");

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
    let v = run(&["verify", "/nonexistent/ph-task8.pp1"]);
    assert!(!v.ok, "verify of a missing file must fail");
    assert_eq!(v.code, Some(1), "exit code must be 1, not a panic");
    assert!(!v.stderr.is_empty(), "stderr must carry the error");
}
