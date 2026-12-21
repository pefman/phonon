use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_phonon-server")
}

#[test]
fn server_cli_requires_model() {
    // Missing --model -> exit non-zero + clear error + Usage.
    let out = Command::new(bin())
        .args(["--port", "8080"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--model"), "stderr: {err}");
    assert!(err.contains("Usage:"), "stderr: {err}");

    // Removed --pack flag -> exit non-zero + unknown argument.
    let out = Command::new(bin())
        .args(["--pack", "/nonexistent/model.phonon"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--pack"), "stderr: {err}");

    // Nonexistent --model -> exit non-zero + not found.
    let out = Command::new(bin())
        .args(["--model", "/nonexistent/model.phonon"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("not found"), "stderr: {err}");

    // Removed --max-seq-len flag -> exit non-zero + unknown argument.
    let out = Command::new(bin())
        .args([
            "--model",
            "/nonexistent/model.phonon",
            "--max-seq-len",
            "8192",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--max-seq-len"), "stderr: {err}");

    // --help -> exit 0 and documents --model, --context, --thinking.
    let out = Command::new(bin()).arg("--help").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("--model"));
    assert!(stdout.contains("--context"));
    assert!(stdout.contains("--served-name"));
    assert!(stdout.contains("--kv-cache"));
    assert!(stdout.contains("--thinking"));
    assert!(stdout.contains("PHONON_THINKING"));

    // Invalid --thinking value -> exit non-zero.
    let out = Command::new(bin())
        .args([
            "--model",
            "/nonexistent/model.phonon",
            "--thinking",
            "maybe",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--thinking"), "stderr: {err}");

    // Invalid PHONON_THINKING env -> exit non-zero.
    let out = Command::new(bin())
        .env("PHONON_THINKING", "bogus")
        .args(["--model", "/nonexistent/model.phonon"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("PHONON_THINKING"), "stderr: {err}");

    // Valid --thinking off passes flag parsing (fails only on nonexistent model).
    let out = Command::new(bin())
        .args(["--model", "/nonexistent/model.phonon", "--thinking", "off"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("not found"), "stderr: {err}");

    // Removed --model-id and --kv flags must be rejected.
    for old in ["--model-id", "--kv"] {
        let out = Command::new(bin())
            .args(["--model", "/nonexistent/model.phonon", old, "x"])
            .output()
            .unwrap();
        assert!(!out.status.success());
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains(old), "stderr: {err}");
    }
}

#[test]
fn compat_binary_prints_hint() {
    let out = Command::new(bin()).arg("--version").output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("phonon serve"));
}

#[test]
fn help_lists_max_running_flag() {
    let out = std::process::Command::new(bin())
        .arg("--help")
        .output()
        .unwrap();
    assert!(out.status.success());
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(
        s.contains("--max-running"),
        "missing --max-running in --help: {s}"
    );
    assert!(
        s.contains("PHONON_MAX_RUNNING"),
        "missing PHONON_MAX_RUNNING in --help: {s}"
    );
}

#[test]
fn invalid_max_running_is_rejected() {
    for bad in ["0", "17", "abc"] {
        let out = std::process::Command::new(bin())
            .args(["--max-running", bad, "--model", "/nonexistent.phonon"])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "expected failure for --max-running {bad}"
        );
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains("--max-running"),
            "unexpected stderr for {bad}: {err}"
        );
    }
}

#[test]
fn invalid_max_running_env_is_rejected() {
    let out = std::process::Command::new(bin())
        .env("PHONON_MAX_RUNNING", "0")
        .args(["--help"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("PHONON_MAX_RUNNING"),
        "unexpected stderr: {err}"
    );
}
