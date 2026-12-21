use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_phonon-server")
}

#[test]
fn server_cli_requires_model() {
    // Missing --model -> exit non-zero + clear error + Usage.
    let out = Command::new(bin()).args(["--port", "8080"]).output().unwrap();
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

    // --help -> exit 0.
    let out = Command::new(bin()).arg("--help").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("--model"));
}
