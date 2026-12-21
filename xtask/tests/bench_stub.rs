//! Phase-0 gate: the benchmark stub writes one log entry (PLAN.md §7).

use std::{fs, path::PathBuf, process::Command};

fn temp_out_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("phonon-xtask-bench-{tag}-{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn bench_writes_one_log_entry() {
    let out = temp_out_dir("writes");
    let status = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["bench", "--out", out.to_str().unwrap()])
        .status()
        .expect("failed to run the xtask bin");
    assert!(status.success(), "xtask bench exited with {status}");

    let entry = out.join("phase0-stub.md");
    let body =
        fs::read_to_string(&entry).unwrap_or_else(|e| panic!("{} missing: {e}", entry.display()));
    assert!(
        body.contains("phase-0 stub"),
        "entry is missing the phase-0 stub marker"
    );
    assert!(
        body.contains("N/A"),
        "entry is missing the runtime N/A marker"
    );
    assert!(
        body.contains("Hardware snapshot"),
        "entry is missing the §6 hardware snapshot"
    );

    fs::remove_dir_all(&out).ok();
}

#[test]
fn bench_label_selects_the_file_name() {
    let out = temp_out_dir("label");
    let status = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args([
            "bench",
            "--out",
            out.to_str().unwrap(),
            "--label",
            "v0.2.0-abc1234",
        ])
        .status()
        .expect("failed to run the xtask bin");
    assert!(status.success(), "xtask bench exited with {status}");
    assert!(
        out.join("v0.2.0-abc1234.md").is_file(),
        "--label should name the entry file"
    );

    fs::remove_dir_all(&out).ok();
}

#[test]
fn xtask_bench_accepts_full_flag_in_stub_mode() {
    let dir = std::env::temp_dir().join(format!("phonon-xtask-s6-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let status = std::process::Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["bench", "--out"])
        .arg(&dir)
        .args([
            "--label",
            "s6-check",
            "--full",
            "--prev-label",
            "v0.2.0",
            "--prev-decode",
            "3.25",
            "--opt-note",
            "docs/notes/OPT-1-nvfp4-grouped-gemm.md",
        ])
        .status()
        .expect("run xtask bench");
    assert!(status.success());
    assert!(dir.join("s6-check.md").is_file());
}
