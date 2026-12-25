//! Spawn tests for the single `phonon` program: dispatch, subcommands, the v1.0 form.
use std::process::{Command, Output};

fn phonon(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_phonon"))
        .args(args)
        .output()
        .unwrap()
}
fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}
fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

const ENGINE_FLAGS: &[&str] = &[
    "--model",
    "--tokenizer",
    "--max-tokens",
    "--context",
    "--kv-cache",
    "--vram-reserve",
    "--max-vram",
    "--ram-reserve",
    "--max-ram",
    "--vram-experts",
    "--ram-experts",
    "--ngram-location",
    "--ngram-cache",
    "--expert-profile",
    "--save-expert-profile",
    "--calibrate",
];
const SERVE_FLAGS: &[&str] = &[
    "--model",
    "--host",
    "--port",
    "--tokenizer",
    "--served-name",
    "--kv-cache",
    "--context",
    "--thinking",
    "--vram-reserve",
    "--max-vram",
    "--ram-reserve",
    "--max-ram",
    "--vram-experts",
    "--ram-experts",
    "--ngram-location",
    "--ngram-cache",
    "--expert-profile",
    "--calibrate",
];

#[test]
fn top_level_help_version_and_dispatch() {
    let o = phonon(&["--version"]);
    assert!(o.status.success());
    assert_eq!(
        out(&o).trim(),
        format!("phonon {}", env!("CARGO_PKG_VERSION"))
    );

    let o = phonon(&["--help"]);
    assert!(o.status.success());
    for cmd in [
        "serve", "chat", "run", "convert", "inspect", "verify", "card",
    ] {
        assert!(out(&o).contains(cmd), "help lacks {cmd}");
    }

    let o = phonon(&[]);
    assert!(!o.status.success());
    assert!(err(&o).contains("Usage:"));

    let o = phonon(&["bogus"]);
    assert!(!o.status.success());
    assert!(err(&o).contains("unknown command: bogus"));
}

#[test]
fn every_subcommand_has_help() {
    for cmd in [
        "serve", "chat", "run", "convert", "inspect", "verify", "card",
    ] {
        let o = phonon(&[cmd, "--help"]);
        assert!(o.status.success(), "{cmd} --help failed: {}", err(&o));
        assert!(
            out(&o).contains(&format!("phonon {cmd}")) || cmd == "run",
            "{cmd}: {}",
            out(&o)
        );
    }
}

#[test]
fn flag_parity_with_v1_0() {
    let chat = out(&phonon(&["chat", "--help"]));
    for f in ENGINE_FLAGS {
        assert!(chat.contains(f), "chat help lacks {f}");
    }
    let serve = out(&phonon(&["serve", "--help"]));
    for f in SERVE_FLAGS {
        assert!(serve.contains(f), "serve help lacks {f}");
    }
    // Every flag is accepted (the failure is the missing model file, not the flag).
    let o = phonon(&[
        "serve",
        "--model",
        "/nonexistent/m.phonon",
        "--max-vram",
        "12G",
        "--ram-experts",
        "8",
        "--calibrate",
        "--thinking",
        "off",
    ]);
    assert!(!o.status.success());
    assert!(err(&o).contains("not found"), "{}", err(&o));
    let o = phonon(&[
        "run",
        "--model",
        "/nonexistent/m.phonon",
        "--max-vram",
        "12G",
        "--calibrate",
        "hello there",
    ]);
    assert!(err(&o).contains("not found"), "{}", err(&o));
}

#[test]
fn engine_command_errors() {
    for cmd in ["chat", "run", "serve"] {
        let o = phonon(&[cmd]);
        assert!(!o.status.success());
        assert!(err(&o).contains("--model"), "{cmd}: {}", err(&o));
    }
    let o = phonon(&["run", "--model", "/nonexistent/m.phonon"]);
    assert!(err(&o).contains("missing prompt"));
    let o = phonon(&["run", "--model", "/nonexistent/m.phonon", "a", "b"]);
    assert!(err(&o).contains("unexpected extra argument"));
    let o = phonon(&["chat", "--pack", "/nonexistent/m.phonon"]);
    assert!(err(&o).contains("--pack"));
    let o = phonon(&[
        "chat",
        "--model",
        "/nonexistent/m.phonon",
        "--kv-cache",
        "bogus",
    ]);
    assert!(err(&o).contains("bogus"));
    let o = phonon(&[
        "serve",
        "--model",
        "/nonexistent/m.phonon",
        "--max-vram",
        "zz",
    ]);
    assert!(err(&o).contains("--max-vram"));
    // Written after a CLI run only; not a server flag.
    let o = phonon(&[
        "serve",
        "--model",
        "/nonexistent/m.phonon",
        "--save-expert-profile",
        "/tmp/x",
    ]);
    assert!(err(&o).contains("unknown argument"));
}

#[test]
fn serve_flag_overrides_env() {
    // Bad env value fails, but a valid flag does not rescue it (env is read first, like v1.0).
    let o = Command::new(env!("CARGO_BIN_EXE_phonon"))
        .args([
            "serve",
            "--model",
            "/nonexistent/m.phonon",
            "--max-vram",
            "12G",
        ])
        .env("PHONON_MAX_VRAM", "8G")
        .output()
        .unwrap();
    assert!(err(&o).contains("not found"), "{}", err(&o));
}

#[test]
fn v1_0_top_level_form_is_rejected() {
    let o = phonon(&["--model", "/nonexistent/m.phonon", "run", "hi"]);
    assert!(!o.status.success());
    assert!(err(&o).contains("unknown command: --model"));
    let o = phonon(&["--nope"]);
    assert!(!o.status.success());
    assert!(err(&o).contains("unknown command: --nope"));
}

#[test]
fn pack_commands_run_without_gpu() {
    let o = Command::new(env!("CARGO_BIN_EXE_phonon"))
        .args(["inspect", "/nonexistent/m.phonon"])
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(!err(&o).to_lowercase().contains("cuda"), "{}", err(&o));
}

#[test]
fn tokenizer_default_resolution_in_cli_and_serve() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("dummy.phonon");
    std::fs::write(&model, b"not a valid pack").unwrap();
    let model_str = model.to_str().unwrap();

    // Missing tokenizer.json next to --model -> clear error mentioning --tokenizer.
    for args in [
        vec!["serve", "--model", model_str],
        vec!["run", "--model", model_str, "hello"],
    ] {
        let o = phonon(&args);
        assert!(!o.status.success(), "{args:?} unexpectedly succeeded");
        let e = err(&o);
        assert!(
            e.contains("--tokenizer") && e.contains("tokenizer.json"),
            "{args:?} stderr: {e}"
        );
    }

    // Explicit --tokenizer override gets past default next-to-model lookup.
    let override_dir = tempfile::tempdir().unwrap();
    std::fs::write(override_dir.path().join("tokenizer.json"), b"{").unwrap();
    let override_str = override_dir.path().to_str().unwrap();
    let o = phonon(&["serve", "--model", model_str, "--tokenizer", override_str]);
    assert!(!o.status.success());
    let e = err(&o);
    assert!(
        !e.contains("no tokenizer.json found next to the model"),
        "override should bypass default lookup, got: {e}"
    );

    // tokenizer.json next to --model resolves automatically without --tokenizer.
    std::fs::write(dir.path().join("tokenizer.json"), b"{").unwrap();
    let o = phonon(&["serve", "--model", model_str]);
    assert!(!o.status.success());
    let e = err(&o);
    assert!(
        !e.contains("no tokenizer.json found next to the model"),
        "default lookup should find tokenizer.json next to model, got: {e}"
    );
}

#[test]
fn run_value_flags_before_prompt() {
    // Every value-taking flag of `run` must consume its value, so the prompt after it is
    // still found. Parsing succeeds when the failure is the missing model file.
    let valued: &[(&str, &str)] = &[
        ("--tokenizer", "/nonexistent/tok"),
        ("--max-tokens", "8"),
        ("--context", "4096"),
        ("--kv-cache", "bf16"),
        ("--dflash", "off"),
        ("--dflash", "on"),
        ("--dflash-block", "6"),
        ("--vram-reserve", "1G"),
        ("--max-vram", "12G"),
        ("--ram-reserve", "2G"),
        ("--max-ram", "16G"),
        ("--vram-experts", "8"),
        ("--ram-experts", "8"),
        ("--ngram-location", "ram"),
        ("--ngram-cache", "64M"),
        ("--expert-profile", "/nonexistent/p.json"),
        ("--save-expert-profile", "/tmp/phonon-cli-test-profile.json"),
    ];
    for (flag, val) in valued {
        let o = phonon(&[
            "run",
            "--model",
            "/nonexistent/m.phonon",
            flag,
            val,
            "hello",
        ]);
        let e = err(&o);
        assert!(e.contains("model file not found"), "run {flag} {val}: {e}");
    }
    // Boolean flag right before the prompt.
    let o = phonon(&[
        "run",
        "--model",
        "/nonexistent/m.phonon",
        "--calibrate",
        "hello",
    ]);
    assert!(err(&o).contains("model file not found"), "{}", err(&o));
    // All flags together, as in the reported case.
    let o = phonon(&[
        "run",
        "--model",
        "/nonexistent/m.phonon",
        "--tokenizer",
        "/nonexistent/tok",
        "--dflash",
        "off",
        "hello",
    ]);
    assert!(err(&o).contains("model file not found"), "{}", err(&o));
    // Invalid values are still rejected by the parser.
    let o = phonon(&[
        "run",
        "--model",
        "/nonexistent/m.phonon",
        "--dflash",
        "maybe",
        "hello",
    ]);
    assert!(err(&o).contains("invalid --dflash"), "{}", err(&o));
    let o = phonon(&[
        "run",
        "--model",
        "/nonexistent/m.phonon",
        "--dflash-block",
        "3",
        "hello",
    ]);
    assert!(err(&o).contains("invalid --dflash-block"), "{}", err(&o));
    // Serve-only or unknown value flags report `unknown flag`, like `chat` does.
    for (flag, val) in [
        ("--prefix-cache", "off"),
        ("--thinking", "off"),
        ("--bogus", "x"),
    ] {
        let o = phonon(&[
            "run",
            "--model",
            "/nonexistent/m.phonon",
            flag,
            val,
            "hello",
        ]);
        assert!(
            err(&o).contains(&format!("unknown flag: {flag}")),
            "{flag}: {}",
            err(&o)
        );
    }
    // Two positional arguments are still an error.
    let o = phonon(&[
        "run",
        "--model",
        "/nonexistent/m.phonon",
        "--dflash",
        "off",
        "a",
        "b",
    ]);
    assert!(err(&o).contains("unexpected extra argument"), "{}", err(&o));
}
