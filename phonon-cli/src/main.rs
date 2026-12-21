//! `phonon` CLI — one-shot greedy run and line REPL (v0.2.0).

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use phonon_engine::engine::{Engine, EngineOpts, GenerateOpts};
use phonon_engine::hooks::HookBus;
use phonon_engine::loader::KvMode;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mode {
    Help,
    Version,
    Run(String),
    Repl,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliArgs {
    pub mode: Mode,
    pub pack: PathBuf,
    pub tokenizer: PathBuf,
    pub max_tokens: usize,
    pub kv_mode: KvMode,
}

const DEFAULT_PACK: &str = "models/packs/qwen4-35b-a3b-nvfp4-v0.1.0.pp1";
const DEFAULT_TOKENIZER: &str = "models/source/nvfp4-official/tokenizer-compat";

pub fn parse_args(args: &[String]) -> Result<CliArgs, String> {
    let mut pack = PathBuf::from(DEFAULT_PACK);
    let mut tokenizer = PathBuf::from(DEFAULT_TOKENIZER);
    let mut max_tokens = 64usize;
    let mut kv_mode = KvMode::Nvfp4;
    let mut mode: Option<Mode> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                return Ok(CliArgs {
                    mode: Mode::Help,
                    pack,
                    tokenizer,
                    max_tokens,
                    kv_mode,
                });
            }
            "-V" | "--version" => {
                return Ok(CliArgs {
                    mode: Mode::Version,
                    pack,
                    tokenizer,
                    max_tokens,
                    kv_mode,
                });
            }
            "--pack" => {
                let val = args.get(i + 1).ok_or("--pack requires a path")?;
                pack = PathBuf::from(val);
                i += 2;
            }
            "--tokenizer" => {
                let val = args.get(i + 1).ok_or("--tokenizer requires a directory")?;
                tokenizer = PathBuf::from(val);
                i += 2;
            }
            "--max-tokens" => {
                let val = args.get(i + 1).ok_or("--max-tokens requires an integer")?;
                max_tokens = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-tokens value: {val}"))?;
                if max_tokens == 0 {
                    return Err("--max-tokens must be >= 1".into());
                }
                i += 2;
            }
            "--kv" => {
                let val = args.get(i + 1).ok_or("--kv requires nvfp4 or bf16")?;
                kv_mode = match val.as_str() {
                    "nvfp4" => KvMode::Nvfp4,
                    "bf16" => KvMode::Bf16,
                    other => return Err(format!("invalid --kv mode: {other} (expected nvfp4|bf16)")),
                };
                i += 2;
            }
            "run" => {
                if mode.is_some() {
                    return Err("unexpected duplicate subcommand 'run'".into());
                }
                let prompt = args
                    .get(i + 1)
                    .ok_or("run requires a prompt string: phonon run <prompt>")?;
                mode = Some(Mode::Run(prompt.clone()));
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown flag: {other}"));
            }
            other => {
                return Err(format!("unexpected positional argument: {other}"));
            }
        }
    }

    Ok(CliArgs {
        mode: mode.unwrap_or(Mode::Repl),
        pack,
        tokenizer,
        max_tokens,
        kv_mode,
    })
}

fn print_help() {
    println!(
        "phonon {} — Qwen4-35B-A3B-NVFP4 inference CLI (v0.2.0, greedy raw prompts)

Usage:
  phonon [FLAGS]                    Start line-based raw-prompt REPL
  phonon [FLAGS] run <prompt>     Run one-shot greedy generation

Flags:
  --pack <PATH>        PP1 pack file (default: {DEFAULT_PACK})
  --tokenizer <DIR>    Tokenizer dir (default: {DEFAULT_TOKENIZER})
  --max-tokens <N>     Maximum generated tokens per turn (default: 64)
  --kv <nvfp4|bf16>    QSA KV-cache representation (default: nvfp4)
  -h, --help           Show this help
  -V, --version        Show version

Notes:
  Greedy decoding only (temperature 0, argmax), no chat template.
  In REPL mode, previous turns are joined as plain text with newlines.",
        env!("CARGO_PKG_VERSION")
    );
}

fn run_cli(cli: CliArgs) -> Result<(), String> {
    match cli.mode {
        Mode::Help => {
            print_help();
            return Ok(());
        }
        Mode::Version => {
            println!("phonon {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Mode::Run(_) | Mode::Repl => {}
    }

    if !cli.pack.is_file() {
        return Err(format!("pack file not found: {}", cli.pack.display()));
    }
    if !cli.tokenizer.is_dir() {
        return Err(format!(
            "tokenizer directory not found: {}",
            cli.tokenizer.display()
        ));
    }

    let opts = EngineOpts {
        kv_mode: cli.kv_mode,
        max_seq_len: 8192,
        mlock_host: false,
        upload_dense_to_vram: true,
    };
    let mut engine = Engine::load(&cli.pack, Some(&cli.tokenizer), opts)
        .map_err(|e| format!("failed to load engine: {e}"))?;
    let mut hooks = HookBus::disabled();

    match cli.mode {
        Mode::Run(prompt) => {
            let ids = engine
                .tokenizer()
                .unwrap()
                .encode_ids(&prompt)
                .map_err(|e| e.to_string())?;
            let out = engine
                .generate(
                    &ids,
                    GenerateOpts {
                        max_tokens: cli.max_tokens,
                        stop_on_eos: true,
                        record_routed_experts: false,
                        sampling: None,
                    },
                    &mut hooks,
                )
                .map_err(|e| e.to_string())?;
            let text = engine
                .tokenizer()
                .unwrap()
                .decode_ids(&out.token_ids)
                .map_err(|e| e.to_string())?;
            println!("{text}");
        }
        Mode::Repl => {
            let stdin = io::stdin();
            let mut stdout = io::stdout();
            let mut history = String::new();
            loop {
                print!("> ");
                let _ = stdout.flush();
                let mut line = String::new();
                let n = stdin
                    .lock()
                    .read_line(&mut line)
                    .map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
                if trimmed.is_empty() {
                    continue;
                }
                if !history.is_empty() {
                    history.push('\n');
                }
                history.push_str(trimmed);

                let ids = engine
                    .tokenizer()
                    .unwrap()
                    .encode_ids(&history)
                    .map_err(|e| e.to_string())?;
                let out = engine
                    .generate(
                        &ids,
                        GenerateOpts {
                            max_tokens: cli.max_tokens,
                            stop_on_eos: true,
                            record_routed_experts: false,
                        sampling: None,
                        },
                        &mut hooks,
                    )
                    .map_err(|e| e.to_string())?;
                let text = engine
                    .tokenizer()
                    .unwrap()
                    .decode_ids(&out.token_ids)
                    .map_err(|e| e.to_string())?;
                println!("{text}");
                history.push_str(&text);
            }
        }
        Mode::Help | Mode::Version => unreachable!(),
    }

    Ok(())
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let cli = match parse_args(&raw) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("phonon: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = run_cli(cli) {
        eprintln!("phonon: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn cli_args_unit() {
        let a = parse_args(&s(&[])).unwrap();
        assert_eq!(a.mode, Mode::Repl);
        assert_eq!(a.max_tokens, 64);
        assert_eq!(a.kv_mode, KvMode::Nvfp4);

        let b = parse_args(&s(&[
            "--pack",
            "/tmp/a.pp1",
            "--tokenizer",
            "/tmp/tok",
            "--max-tokens",
            "16",
            "--kv",
            "bf16",
            "run",
            "hello world",
        ]))
        .unwrap();
        assert_eq!(b.mode, Mode::Run("hello world".into()));
        assert_eq!(b.pack, PathBuf::from("/tmp/a.pp1"));
        assert_eq!(b.tokenizer, PathBuf::from("/tmp/tok"));
        assert_eq!(b.max_tokens, 16);
        assert_eq!(b.kv_mode, KvMode::Bf16);

        assert!(parse_args(&s(&["--bogus"])).is_err());
        assert!(parse_args(&s(&["--kv", "int4"])).is_err());
        assert!(parse_args(&s(&["--max-tokens", "0"])).is_err());
        assert!(parse_args(&s(&["run"])).is_err());
    }
}
