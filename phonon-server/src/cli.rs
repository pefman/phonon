//! `phonon serve`: OpenAI-compatible HTTP server for Phonon (also the `phonon-server` compat binary).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::access::{AccessConfig, read_key_file, split_list};
use crate::tier_flags::{TIER_FLAGS_HELP, parse_tier_flag};
use crate::{AppState, build_router_with_access};
use phonon_engine::engine::{Engine, EngineOpts, PrefixCacheMode};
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
  --dflash <on|off>              DFlash 2 block speculative decoding (default: on; needs a pack with a drafter section)
  --dflash-block <4..8>          DFlash 2 block size in tokens (default: 4)
  --prefix-cache <fast|exact|off> Reuse cached prompt prefixes across requests (default: fast; exact is bit-identical to cold)
  --max-running <N>              Max concurrent requests for continuous batching (env PHONON_MAX_RUNNING; 1..=16, default: 1)

Access control:
  --api-key <KEY[,KEY...]>       Require an API key (Authorization: Bearer <key> or x-api-key: <key>)
                                 on every endpoint except GET /health (env PHONON_API_KEY; default: off)
  --api-key-file <PATH>          Read API keys from a file (one per line)
  --cors-origins <LIST>          Comma-separated browser origins allowed via CORS, or * (default: off)

Memory tiering:
{TIER_FLAGS_HELP}

  -V, --version                  Show version
  -h, --help                     Show this help"
    )
}

fn is_loopback_host(host: &str) -> bool {
    let h = host.trim().trim_start_matches('[').trim_end_matches(']');
    h.eq_ignore_ascii_case("localhost")
        || h.parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false)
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
    let mut dflash: Option<bool> = None;
    let mut prefix_cache = PrefixCacheMode::from_env();
    let mut dflash_block = 4usize;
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

    let mut api_keys: Vec<String> = std::env::var("PHONON_API_KEY")
        .map(|v| split_list(&v))
        .unwrap_or_default();
    let mut cors_origins: Vec<String> = std::env::var("PHONON_CORS_ORIGINS")
        .map(|v| split_list(&v))
        .unwrap_or_default();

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
            "--prefix-cache" => {
                match args.get(i + 1).and_then(|s| PrefixCacheMode::parse(s)) {
                    Some(m) => prefix_cache = m,
                    None => {
                        let other = args.get(i + 1).map(String::as_str);
                        eprintln!(
                            "phonon-server: invalid --prefix-cache value: {other:?} (expected fast|exact|off)

{usage}"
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
            "--api-key" => {
                match args.get(i + 1) {
                    Some(v) => api_keys = split_list(v),
                    None => {
                        eprintln!(
                            "phonon-server: --api-key requires a value

{usage}"
                        );
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--api-key-file" => {
                match args
                    .get(i + 1)
                    .map(|v| read_key_file(std::path::Path::new(v)))
                {
                    Some(Ok(keys)) if !keys.is_empty() => api_keys = keys,
                    Some(Ok(_)) => {
                        eprintln!("phonon-server: --api-key-file contains no keys");
                        return ExitCode::FAILURE;
                    }
                    Some(Err(e)) => {
                        eprintln!("phonon-server: {e}");
                        return ExitCode::FAILURE;
                    }
                    None => {
                        eprintln!(
                            "phonon-server: --api-key-file requires a path

{usage}"
                        );
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--cors-origins" => {
                match args.get(i + 1) {
                    Some(v) => cors_origins = split_list(v),
                    None => {
                        eprintln!(
                            "phonon-server: --cors-origins requires a value

{usage}"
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
    // Check the tokenizer file exists up front, but leave the parse to the engine,
    // which loads it on a background thread; the server picks it up afterwards.
    if !tokenizer.join("tokenizer.json").is_file()
        && !tokenizer.join("tokenizer-compat/tokenizer.json").is_file()
    {
        eprintln!(
            "phonon-server: failed to load tokenizer: tokenizer.json not found under {}",
            tokenizer.display()
        );
        return ExitCode::FAILURE;
    }

    eprintln!(
        "phonon-server: loading {} (kv={:?}, context={}, thinking={}, max_running={})...",
        model.display(),
        kv_mode,
        context,
        if default_thinking { "on" } else { "off" },
        max_running
    );
    let mut engine = match Engine::load(
        &model,
        Some(&tokenizer),
        EngineOpts {
            kv_mode,
            max_seq_len: context,
            tier,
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

    engine.set_prefix_cache_mode(prefix_cache);
    if let Err(e) = engine.warmup_startup() {
        eprintln!("phonon-server: startup warm-up skipped: {e}");
    }

    let progress =
        crate::progress::Progress::new(progress_mode.unwrap_or_else(crate::progress::auto_enabled));
    let addr: SocketAddr = format!("{host}:{port}").parse().expect("valid host:port");
    let tok = match Tok::load(&tokenizer) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("phonon-server: failed to load tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let state = AppState::with_options(engine, tok, model_id, default_thinking, progress);
    let access = AccessConfig {
        api_keys,
        cors_origins,
    };
    if !access.auth_enabled() && !is_loopback_host(&host) {
        eprintln!(
            "phonon-server: warning: listening on {host} without an API key; anyone who can reach this port can use the server. Set --api-key or PHONON_API_KEY."
        );
    }
    if access.auth_enabled() {
        eprintln!(
            "phonon-server: API key required ({} key(s)); GET /health stays open",
            access.api_keys.len()
        );
    }
    let app = build_router_with_access(state, access);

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
