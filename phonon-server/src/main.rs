//! phonon-server: OpenAI-compatible HTTP server for Phonon.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

use phonon_engine::engine::{Engine, EngineOpts};
use phonon_engine::loader::KvMode;
use phonon_engine::tiering::TierOpts;
use phonon_engine::tokenizer::Tok;
use phonon_server::{build_router, AppState};

const DEFAULT_PACK: &str = "models/packs/qwen4-35b-a3b-nvfp4-v0.1.0.pp1";
const DEFAULT_TOKENIZER: &str = "models/source/nvfp4-official/tokenizer-compat";

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut pack = PathBuf::from(DEFAULT_PACK);
    let mut tokenizer = PathBuf::from(DEFAULT_TOKENIZER);
    let mut model_id = "qwen4-35b-a3b-nvfp4".to_string();
    let mut kv_mode = KvMode::Nvfp4;
    let mut max_seq_len = 8192usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "phonon-server — OpenAI-compatible HTTP server for Phonon\n\n\
                     Options:\n\
                       --host ADDR          Bind host (default: 127.0.0.1)\n\
                       --port PORT          Bind port (default: 8080)\n\
                       --pack PATH          Path to .pp1 pack\n\
                       --tokenizer DIR      Path to tokenizer directory\n\
                       --model-id NAME      Model ID reported by /v1/models (default: qwen4-35b-a3b-nvfp4)\n\
                       --kv nvfp4|bf16      KV cache mode (default: nvfp4)\n\
                       --max-seq-len N      Max sequence / KV length (default: 8192; 131072 for 128K)"
                );
                return ExitCode::SUCCESS;
            }
            "--host" => { host = args.get(i + 1).cloned().unwrap_or(host); i += 2; }
            "--port" => {
                port = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(port);
                i += 2;
            }
            "--pack" => { pack = PathBuf::from(args.get(i + 1).expect("--pack needs value")); i += 2; }
            "--tokenizer" => { tokenizer = PathBuf::from(args.get(i + 1).expect("--tokenizer needs value")); i += 2; }
            "--model-id" => { model_id = args.get(i + 1).cloned().unwrap_or(model_id); i += 2; }
            "--kv" => {
                kv_mode = match args.get(i + 1).map(|s| s.as_str()) {
                    Some("bf16") => KvMode::Bf16,
                    _ => KvMode::Nvfp4,
                };
                i += 2;
            }
            "--max-seq-len" => {
                max_seq_len = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(max_seq_len);
                i += 2;
            }
            other => {
                eprintln!("phonon-server: unknown argument: {other}");
                return ExitCode::FAILURE;
            }
        }
    }

    let tier = match TierOpts::from_env() {
        Ok(t) => t,
        Err(e) => {
            eprintln!("phonon-server: tier opts error: {e}");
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

    eprintln!("phonon-server: loading {} (kv={:?}, max_seq_len={})...", pack.display(), kv_mode, max_seq_len);
    let engine = match Engine::load(
        &pack,
        Some(&tokenizer),
        EngineOpts {
            kv_mode,
            max_seq_len,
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
    let state = AppState::new(engine, tok, model_id);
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
