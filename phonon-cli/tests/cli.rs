use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_phonon")
}

#[test]
fn cli_spawn_errors() {
    // Missing --model -> exit 1 + stderr names --model and Usage.
    let out = Command::new(bin()).output().unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--model"), "stderr: {err}");
    assert!(err.contains("Usage:"), "stderr: {err}");

    // Removed --pack flag -> exit 1 + stderr names --pack.
    let out = Command::new(bin())
        .args(["--pack", "/nonexistent/model.phonon", "run", "hi"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--pack"), "stderr: {err}");

    // Unknown flag -> exit 1 + stderr names the flag.
    let out = Command::new(bin()).arg("--nope").output().unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--nope"), "stderr: {err}");

    // Bad --kv-cache -> exit 1.
    let out = Command::new(bin()).args(["--model", "/nonexistent/m.phonon", "--kv-cache", "bogus"]).output().unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("bogus"), "stderr: {err}");

    // Nonexistent model path -> exit 1, clean error message, no panic.
    let out = Command::new(bin())
        .args(["--model", "/nonexistent/model.phonon", "run", "hi"])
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
    assert!(stdout.contains("--kv-cache"));
    assert!(stdout.contains("--context"));
}
