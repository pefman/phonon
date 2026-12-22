//! `phonon serve`: OpenAI-compatible HTTP server for Phonon (also the `phonon-server` compat binary).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::tier_flags::{TIER_FLAGS_HELP, parse_tier_flag};
use crate::{AppState, build_router};
use phonon_engine::engine::{Engine, EngineOpts};
use phonon_engine::loader::KvMode;
use phonon_engine::tiering::TierOpts;
use phonon_engine::tokenizer::Tok;

fn usage(prog: &str) -> String {
    format!(
        "{prog} — OpenAI-compatible HTTP server for Phonon

Usage:
  {prog} --model <PATH> [OPTIONS]

Options:
  --model <PATH>                 Path to .phonon model file [required]
  --host <ADDR>                  Bind host (default: 127.0.0.1)
  --port <PORT>                  Bind port (default: 8080)
  --tokenizer <DIR>              Tokenizer directory (default: the directory holding --model)
  --served-name <NAME>           Model name reported by /v1/models (default: qwen4-35b-a3b-nvfp4)
  --kv-cache <nvfp4|bf16>        KV cache mode (default: nvfp4)
  --context <TOKENS>             Context / KV cache length in tokens (default: 8192; 131072 for 128K)
  --thinking <on|off>            Default thinking mode when request does not specify (env PHONON_THINKING; default: on)
  --progress <on|off>            Live per-request progress line on stderr (env PHONON_PROGRESS; default: on when stderr is a terminal)
  --dflash <on|off>              DFlash 2 block speculative decoding (default: on when pack has drafter)
  --dflash-block <4..8>          DFlash 2 block size in tokens (default: 8)
  --mtp <on|off>                 MTP speculative decoding (default: off)
  --mtp-draft <1|2|3>            MTP draft tokens per step (default: 1)
  --max-running <N>              Max concurrent requests for continuous batching (env PHONON_MAX_RUNNING; 1..=16, default: 1)

Memory tiering:
{TIER_FLAGS_HELP}

  -V, --version                  Show version
  -h, --help                     Show this help"
    )
}

fn parse_thinking_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "on" => Some(true),
        "off" => Some(false),
        _ => None,
    }
}

/// Entry point for `phonon serve` and the `phonon-server` compat binary.
/// `prog` is the name shown in help and version output.
pub fn cli_main(args: Vec<String>, prog: &str) -> ExitCode {
    match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt.block_on(serve_main(args, prog)),
        Err(e) => {
            eprintln!("phonon-server: failed to start async runtime: {e}");
            ExitCode::FAILURE
        }
    }
}

async fn serve_main(args: Vec<String>, prog: &str) -> ExitCode {
    let usage = usage(prog);
    let mut tier = match TierOpts::from_env() {
        Ok(t) => t,
        Err(e) => {
            eprintln!("phonon-server: tier opts error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut model: Option<PathBuf> = None;
    let mut tokenizer: Option<PathBuf> = None;
    let mut model_id = "qwen4-35b-a3b-nvfp4".to_string();
    let mut kv_mode = KvMode::Nvfp4;
    let mut context = 8192usize;
    let mut progress_mode: Option<bool> = match std::env::var("PHONON_PROGRESS") {
        Ok(val) => match crate::progress::parse_mode(&val) {
            Some(b) => Some(b),
            None => {
                eprintln!(
                    "phonon-server: invalid PHONON_PROGRESS value: {val:?} (expected on|off)"
                );
                return ExitCode::FAILURE;
            }
        },
        Err(_) => None,
    };
    let mut mtp = false;
    let mut mtp_draft = 1usize;
    let mut dflash: Option<bool> = None;
    let mut dflash_block = 8usize;
    let mut max_running: usize = match std::env::var("PHONON_MAX_RUNNING") {
        Ok(v) if !v.trim().is_empty() => match v.trim().parse::<usize>() {
            Ok(n) if (1..=16).contains(&n) => n,
            _ => {
                eprintln!(
                    "phonon-server: invalid PHONON_MAX_RUNNING={v:?} (expected integer 1..=16)"
                );
                return ExitCode::FAILURE;
            }
        },
        _ => 1,
    };
    let mut default_thinking = match std::env::var("PHONON_THINKING") {
        Ok(val) if !val.trim().is_empty() => match parse_thinking_flag(&val) {
            Some(b) => b,
            None => {
                eprintln!(
                    "phonon-server: invalid PHONON_THINKING value: {val:?} (expected on|off)"
                );
                return ExitCode::FAILURE;
            }
        },
        _ => true,
    };

    let mut i = 0;
    while i < args.len() {
        // --save-expert-profile is written after a CLI run; the server does not support it.
        if args[i] != "--save-expert-profile" {
            match parse_tier_flag(&args, &mut i, &mut tier) {
                Ok(true) => continue,
                Ok(false) => {}
                Err(e) => {
                    eprintln!("phonon-server: {e}\n\n{usage}");
                    return ExitCode::FAILURE;
                }
            }
        }
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("{usage}");
                return ExitCode::SUCCESS;
            }
            "-V" | "--version" => {
                println!(
                    "{} {}",
                    prog.split_whitespace().next().unwrap_or(prog),
                    env!("CARGO_PKG_VERSION")
                );
                return ExitCode::SUCCESS;
            }
            "--host" => {
                match args.get(i + 1) {
                    Some(v) => host = v.clone(),
                    None => {
                        eprintln!("phonon-server: --host requires a value\n\n{usage}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--port" => {
                match args.get(i + 1).and_then(|s| s.parse().ok()) {
                    Some(p) => port = p,
                    None => {
                        eprintln!("phonon-server: --port requires a valid integer\n\n{usage}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--model" => {
                match args.get(i + 1) {
                    Some(v) => model = Some(PathBuf::from(v)),
                    None => {
                        eprintln!("phonon-server: --model requires a path\n\n{usage}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--tokenizer" => {
                match args.get(i + 1) {
                    Some(v) => tokenizer = Some(PathBuf::from(v)),
                    None => {
                        eprintln!("phonon-server: --tokenizer requires a directory\n\n{usage}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--served-name" => {
                match args.get(i + 1) {
                    Some(v) => model_id = v.clone(),
                    None => {
                        eprintln!("phonon-server: --served-name requires a value\n\n{usage}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--kv-cache" => {
                kv_mode = match args.get(i + 1).map(|s| s.as_str()) {
                    Some("bf16") => KvMode::Bf16,
                    Some("nvfp4") => KvMode::Nvfp4,
                    other => {
                        eprintln!(
                            "phonon-server: invalid --kv-cache value: {other:?} (expected nvfp4|bf16)\n\n{usage}"
                        );
                        return ExitCode::FAILURE;
                    }
                };
                i += 2;
            }
            "--context" => {
                match args
                    .get(i + 1)
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n > 0)
                {
                    Some(n) => context = n,
                    None => {
                        eprintln!(
                            "phonon-server: --context requires a positive integer\n\n{usage}"
                        );
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--progress" => {
                match args.get(i + 1).and_then(|s| crate::progress::parse_mode(s)) {
                    Some(b) => progress_mode = Some(b),
                    None => {
                        let other = args.get(i + 1);
                        eprintln!(
                            "phonon-server: invalid --progress value: {other:?} (expected on|off)\n\n{usage}"
                        );
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--dflash" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("phonon-server: --dflash requires on|off");
                    return ExitCode::from(2);
                };
                dflash = match val.as_str() {
                    "on" => Some(true),
                    "off" => Some(false),
                    _ => {
                        eprintln!("phonon-server: invalid --dflash '{val}' (expected on|off)");
                        return ExitCode::from(2);
                    }
                };
                i += 2;
            }
            "--dflash-block" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("phonon-server: --dflash-block requires 4..=8");
                    return ExitCode::from(2);
                };
                match val.parse::<usize>() {
                    Ok(n) if (4..=8).contains(&n) => dflash_block = n,
                    _ => {
                        eprintln!("phonon-server: invalid --dflash-block '{val}' (expected 4..=8)");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--mtp" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("phonon-server: --mtp requires on|off");
                    return ExitCode::FAILURE;
                };
                mtp = match val.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => {
                        eprintln!("phonon-server: invalid --mtp '{val}' (expected on|off)");
                        return ExitCode::FAILURE;
                    }
                };
                i += 2;
            }
            "--mtp-draft" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("phonon-server: --mtp-draft requires 1..=3");
                    return ExitCode::FAILURE;
                };
                match val.parse::<usize>() {
                    Ok(n) if (1..=3).contains(&n) => mtp_draft = n,
                    _ => {
                        eprintln!("phonon-server: invalid --mtp-draft '{val}' (expected 1..=3)");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--max-running" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("phonon-server: --max-running requires an integer 1..=16\n\n{usage}");
                    return ExitCode::FAILURE;
                };
                match val.parse::<usize>() {
                    Ok(n) if (1..=16).contains(&n) => max_running = n,
                    _ => {
                        eprintln!(
                            "phonon-server: invalid --max-running '{val}' (expected integer 1..=16)\n\n{usage}"
                        );
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--thinking" => {
                match args.get(i + 1).and_then(|s| parse_thinking_flag(s)) {
                    Some(b) => default_thinking = b,
                    None => {
                        let other = args.get(i + 1);
                        eprintln!(
                            "phonon-server: invalid --thinking value: {other:?} (expected on|off)\n\n{usage}"
                        );
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            other => {
                eprintln!("phonon-server: unknown argument: {other}\n\n{usage}");
                return ExitCode::FAILURE;
            }
        }
    }

    let model = match model {
        Some(m) => m,
        None => {
            eprintln!("phonon-server: missing required flag: --model <PATH>\n\n{usage}");
            return ExitCode::FAILURE;
        }
    };

    if !model.is_file() {
        eprintln!("phonon-server: model file not found: {}", model.display());
        return ExitCode::FAILURE;
    }

    let tokenizer =
        match phonon_engine::tokenizer::resolve_tokenizer_dir(tokenizer.as_deref(), &model) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("phonon-server: {e}");
                return ExitCode::FAILURE;
            }
        };
    let tok = match Tok::load(&tokenizer) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("phonon-server: failed to load tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };

    eprintln!(
        "phonon-server: loading {} (kv={:?}, context={}, thinking={}, max_running={})...",
        model.display(),
        kv_mode,
        context,
        if default_thinking { "on" } else { "off" },
        max_running
    );
    let engine = match Engine::load(
        &model,
        Some(&tokenizer),
        EngineOpts {
            kv_mode,
            max_seq_len: context,
            tier,
            mtp,
            mtp_draft,
            max_running,
            dflash,
            dflash_block,
            ..Default::default()
        },
    ) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("phonon-server: failed to load engine: {e}");
            return ExitCode::FAILURE;
        }
    };

    let progress =
        crate::progress::Progress::new(progress_mode.unwrap_or_else(crate::progress::auto_enabled));
    let addr: SocketAddr = format!("{host}:{port}").parse().expect("valid host:port");
    let state = AppState::with_options(engine, tok, model_id, default_thinking, progress);
    let app = build_router(state);

    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("phonon-server: bind {addr} failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!("phonon-server: listening on http://{addr}");
    if let Err(e) = axum::serve(listener, app).await {
        eprintln!("phonon-server: serve error: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
