//! phonon-server: OpenAI-compatible HTTP server for Phonon.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

use phonon_engine::engine::{Engine, EngineOpts};
use phonon_engine::loader::KvMode;
use phonon_engine::tiering::TierOpts;
use phonon_engine::tokenizer::Tok;
use phonon_server::{build_router, AppState};


const USAGE: &str = "phonon-server — OpenAI-compatible HTTP server for Phonon\n\n\
Usage:\n\
  phonon-server --model <PATH> [OPTIONS]\n\n\
Options:\n\
  --model PATH          Path to .phonon model file [required]\n\
  --host ADDR           Bind host (default: 127.0.0.1)\n\
  --port PORT           Bind port (default: 8080)\n\
  --tokenizer DIR       Tokenizer directory (default: the directory holding --model)\n\
  --served-name NAME    Model name reported by /v1/models (default: qwen4-35b-a3b-nvfp4)\n\
  --kv-cache nvfp4|bf16 KV cache mode (default: nvfp4)\n\
  --context TOKENS      Context / KV cache length in tokens (default: 8192; 131072 for 128K)\n\
  --thinking on|off     Default thinking mode when request does not specify (env: PHONON_THINKING; default: on)\n\
  -V, --version         Show version\n\
  -h, --help            Show this help";

fn parse_thinking_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "on" => Some(true),
        "off" => Some(false),
        _ => None,
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut model: Option<PathBuf> = None;
    let mut tokenizer: Option<PathBuf> = None;
    let mut model_id = "qwen4-35b-a3b-nvfp4".to_string();
    let mut kv_mode = KvMode::Nvfp4;
    let mut context = 8192usize;
    let mut default_thinking = match std::env::var("PHONON_THINKING") {
        Ok(val) if !val.trim().is_empty() => match parse_thinking_flag(&val) {
            Some(b) => b,
            None => {
                eprintln!("phonon-server: invalid PHONON_THINKING value: {val:?} (expected on|off)");
                return ExitCode::FAILURE;
            }
        },
        _ => true,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            "-V" | "--version" => {
                println!("phonon-server {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            "--host" => {
                match args.get(i + 1) {
                    Some(v) => host = v.clone(),
                    None => {
                        eprintln!("phonon-server: --host requires a value\n\n{USAGE}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--port" => {
                match args.get(i + 1).and_then(|s| s.parse().ok()) {
                    Some(p) => port = p,
                    None => {
                        eprintln!("phonon-server: --port requires a valid integer\n\n{USAGE}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--model" => {
                match args.get(i + 1) {
                    Some(v) => model = Some(PathBuf::from(v)),
                    None => {
                        eprintln!("phonon-server: --model requires a path\n\n{USAGE}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--tokenizer" => {
                match args.get(i + 1) {
                    Some(v) => tokenizer = Some(PathBuf::from(v)),
                    None => {
                        eprintln!("phonon-server: --tokenizer requires a directory\n\n{USAGE}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--served-name" => {
                match args.get(i + 1) {
                    Some(v) => model_id = v.clone(),
                    None => {
                        eprintln!("phonon-server: --served-name requires a value\n\n{USAGE}");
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
                        eprintln!("phonon-server: invalid --kv-cache value: {other:?} (expected nvfp4|bf16)\n\n{USAGE}");
                        return ExitCode::FAILURE;
                    }
                };
                i += 2;
            }
            "--context" => {
                match args.get(i + 1).and_then(|s| s.parse::<usize>().ok()).filter(|&n| n > 0) {
                    Some(n) => context = n,
                    None => {
                        eprintln!("phonon-server: --context requires a positive integer\n\n{USAGE}");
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
                        eprintln!("phonon-server: invalid --thinking value: {other:?} (expected on|off)\n\n{USAGE}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            other => {
                eprintln!("phonon-server: unknown argument: {other}\n\n{USAGE}");
                return ExitCode::FAILURE;
            }
        }
    }

    let model = match model {
        Some(m) => m,
        None => {
            eprintln!("phonon-server: missing required flag: --model <PATH>\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };

    if !model.is_file() {
        eprintln!("phonon-server: model file not found: {}", model.display());
        return ExitCode::FAILURE;
    }

    let tier = match TierOpts::from_env() {
        Ok(t) => t,
        Err(e) => {
            eprintln!("phonon-server: tier opts error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let tokenizer = match phonon_engine::tokenizer::resolve_tokenizer_dir(tokenizer.as_deref(), &model) {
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
        "phonon-server: loading {} (kv={:?}, context={}, thinking={})...",
        model.display(),
        kv_mode,
        context,
        if default_thinking { "on" } else { "off" }
    );
    let engine = match Engine::load(
        &model,
        Some(&tokenizer),
        EngineOpts {
            kv_mode,
            max_seq_len: context,
            tier,
            ..Default::default()
        },
    ) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("phonon-server: failed to load engine: {e}");
            return ExitCode::FAILURE;
        }
    };

    let addr: SocketAddr = format!("{host}:{port}").parse().expect("valid host:port");
    let state = AppState::with_thinking(engine, tok, model_id, default_thinking);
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
