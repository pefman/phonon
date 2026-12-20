use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_phonon")
}

#[test]
fn cli_spawn_errors() {
    // Unknown flag -> exit 1 + stderr names the flag.
    let out = Command::new(bin()).arg("--nope").output().unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--nope"), "stderr: {err}");

    // Bad --kv -> exit 1.
    let out = Command::new(bin()).args(["--kv", "bogus"]).output().unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("bogus"), "stderr: {err}");

    // Missing pack path -> exit 1, clean error message, no panic.
    let out = Command::new(bin())
        .args(["--pack", "/nonexistent/model.pp1", "run", "hi"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("not found"), "stderr: {err}");

    // --help -> exit 0.
    let out = Command::new(bin()).arg("--help").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("--kv"));
}
