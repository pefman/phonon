//! phonon CLI — one-shot greedy run and line REPL (v0.4.0, 3-tier memory policy).

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use phonon_engine::engine::{Engine, EngineOpts, GenerateOpts};
use phonon_engine::hooks::HookBus;
use phonon_engine::loader::KvMode;
use phonon_engine::tiering::{parse_size_mib, NgramModeOpt, TierOpts};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mode {
    Help,
    Version,
    Run(String),
    Repl,
}

#[derive(Debug, Clone)]
pub struct CliArgs {
    pub mode: Mode,
    pub model: PathBuf,
    pub tokenizer: Option<PathBuf>,
    pub max_tokens: usize,
    pub max_seq_len: usize,
    pub kv_mode: KvMode,
    pub tier: TierOpts,
}

const USAGE_SHORT: &str = "Usage:\n  phonon --model <PATH> [FLAGS]                    Start line-based raw-prompt REPL\n  phonon --model <PATH> [FLAGS] run <prompt>       Run one-shot greedy generation";

pub fn parse_args(args: &[String]) -> Result<CliArgs, String> {
    let tier = TierOpts::from_env().map_err(|e| e.to_string())?;
    parse_args_with_base_tier(args, tier)
}

pub fn parse_args_with_base_tier(args: &[String], mut tier: TierOpts) -> Result<CliArgs, String> {
    let mut model: Option<PathBuf> = None;
    let mut tokenizer: Option<PathBuf> = None;
    let mut max_tokens = 64usize;
    let mut max_seq_len = 8192usize;
    let mut kv_mode = KvMode::Nvfp4;
    let mut mode: Option<Mode> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                return Ok(CliArgs {
                    mode: Mode::Help,
                    model: model.unwrap_or_default(),
                    tokenizer,
                    max_tokens,
                    max_seq_len,
                    kv_mode,
                    tier,
                });
            }
            "-V" | "--version" => {
                return Ok(CliArgs {
                    mode: Mode::Version,
                    model: model.unwrap_or_default(),
                    tokenizer,
                    max_tokens,
                    max_seq_len,
                    kv_mode,
                    tier,
                });
            }
            "--model" => {
                let val = args.get(i + 1).ok_or("--model requires a path")?;
                model = Some(PathBuf::from(val));
                i += 2;
            }
            "--tokenizer" => {
                let val = args.get(i + 1).ok_or("--tokenizer requires a directory")?;
                tokenizer = Some(PathBuf::from(val));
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
            "--context" => {
                let val = args.get(i + 1).ok_or("--context requires a token count")?;
                max_seq_len = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --context value: {val}"))?;
                if max_seq_len == 0 {
                    return Err("--context must be >= 1".into());
                }
                i += 2;
            }
            "--kv-cache" => {
                let val = args.get(i + 1).ok_or("--kv-cache requires nvfp4 or bf16")?;
                kv_mode = match val.as_str() {
                    "nvfp4" => KvMode::Nvfp4,
                    "bf16" => KvMode::Bf16,
                    other => return Err(format!("invalid --kv-cache mode: {other} (expected nvfp4|bf16)")),
                };
                i += 2;
            }
            "--vram-reserve" => {
                let val = args.get(i + 1).ok_or("--vram-reserve requires a size (e.g. 1G, 512M)")?;
                tier.vram_reserve_mib = parse_size_mib(val)
                    .map_err(|e| format!("invalid --vram-reserve '{val}': {e}"))?;
                i += 2;
            }
            "--max-vram" => {
                let val = args.get(i + 1).ok_or("--max-vram requires a size (e.g. 12G)")?;
                tier.max_vram_mib = Some(
                    parse_size_mib(val)
                        .map_err(|e| format!("invalid --max-vram '{val}': {e}"))?,
                );
                i += 2;
            }
            "--ram-reserve" => {
                let val = args.get(i + 1).ok_or("--ram-reserve requires a size (e.g. 2G)")?;
                tier.ram_reserve_mib = Some(
                    parse_size_mib(val)
                        .map_err(|e| format!("invalid --ram-reserve '{val}': {e}"))?,
                );
                i += 2;
            }
            "--max-ram" => {
                let val = args.get(i + 1).ok_or("--max-ram requires a size (e.g. 16G)")?;
                tier.max_ram_mib = Some(
                    parse_size_mib(val)
                        .map_err(|e| format!("invalid --max-ram '{val}': {e}"))?,
                );
                i += 2;
            }
            "--vram-experts" => {
                let val = args.get(i + 1).ok_or("--vram-experts requires an integer")?;
                tier.vram_experts = Some(
                    val.parse::<usize>()
                        .map_err(|_| format!("invalid --vram-experts: {val}"))?,
                );
                i += 2;
            }
            "--ram-experts" => {
                let val = args.get(i + 1).ok_or("--ram-experts requires an integer")?;
                tier.ram_experts = Some(
                    val.parse::<usize>()
                        .map_err(|_| format!("invalid --ram-experts: {val}"))?,
                );
                i += 2;
            }
            "--ngram-location" => {
                let val = args.get(i + 1).ok_or("--ngram-location requires auto|ram|ssd")?;
                tier.ngram_mode = NgramModeOpt::parse(val).map_err(|e| e.to_string())?;
                i += 2;
            }
            "--ngram-cache" => {
                let val = args.get(i + 1).ok_or("--ngram-cache requires a size (e.g. 64M)")?;
                tier.ngram_cache_mib = parse_size_mib(val)
                    .map_err(|e| format!("invalid --ngram-cache '{val}': {e}"))?;
                i += 2;
            }
            "--expert-profile" => {
                let val = args.get(i + 1).ok_or("--expert-profile requires a path")?;
                tier.expert_profile = Some(PathBuf::from(val));
                i += 2;
            }
            "--save-expert-profile" => {
                let val = args.get(i + 1).ok_or("--save-expert-profile requires a path")?;
                tier.dump_expert_profile = Some(PathBuf::from(val));
                i += 2;
            }
            "--calibrate" => {
                tier.calibrate = true;
                i += 1;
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

    let model = model.ok_or_else(|| {
        format!("missing required flag: --model <PATH>\n\n{USAGE_SHORT}\n\nRun `phonon --help` for all options.")
    })?;

    Ok(CliArgs {
        mode: mode.unwrap_or(Mode::Repl),
        model,
        tokenizer,
        max_tokens,
        max_seq_len,
        kv_mode,
        tier,
    })
}

fn print_help() {
    println!(
        "phonon {} — Qwen4-35B-A3B-NVFP4 inference CLI

{USAGE_SHORT}

Flags:
  --model <PATH>                 Phonon model file (.phonon) [required]
  --tokenizer <DIR>              Tokenizer dir (default: the directory holding --model)
  --max-tokens <N>               Maximum generated tokens per turn (default: 64)
  --context <TOKENS>             Context / KV cache length in tokens (default: 8192; 131072 for 128K)
  --kv-cache <nvfp4|bf16>        QSA KV-cache representation (default: nvfp4)
  --vram-reserve <SIZE>          Free VRAM headroom kept untouched, e.g. 1G, 512M (default: 1G; env PHONON_VRAM_RESERVE)
  --max-vram <SIZE>              Cap total VRAM budget, e.g. 12G (env PHONON_MAX_VRAM)
  --ram-reserve <SIZE>           Host RAM headroom kept for OS, e.g. 2G (env PHONON_RAM_RESERVE)
  --max-ram <SIZE>               Cap total host RAM budget, e.g. 16G (env PHONON_MAX_RAM)
  --vram-experts <N>             Explicit expert count in VRAM (env PHONON_VRAM_EXPERTS)
  --ram-experts <N>              Explicit expert count in pinned RAM (env PHONON_RAM_EXPERTS)
  --ngram-location <auto|ram|ssd> N-gram table placement (default: auto; env PHONON_NGRAM_LOCATION)
  --ngram-cache <SIZE>           LRU row cache size in SSD mode, e.g. 64M (default: 64M; env PHONON_NGRAM_CACHE)
  --expert-profile <PATH>        Static JSON expert frequency profile (env PHONON_EXPERT_PROFILE)
  --save-expert-profile <PATH>   Write observed routing counts to JSON after run
  --calibrate                    Run short startup prefill pass (~1-2 s) to rank hot experts (env PHONON_CALIBRATE)
  -h, --help                     Show this help
  -V, --version                  Show version",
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

    if !cli.model.is_file() {
        return Err(format!("model file not found: {}", cli.model.display()));
    }
    let tokenizer_dir = phonon_engine::tokenizer::resolve_tokenizer_dir(cli.tokenizer.as_deref(), &cli.model)?;
    if !tokenizer_dir.is_dir() {
        return Err(format!(
            "tokenizer directory not found: {}",
            tokenizer_dir.display()
        ));
    }

    let dump_path = cli.tier.dump_expert_profile.clone();
    let opts = EngineOpts {
        kv_mode: cli.kv_mode,
        max_seq_len: cli.max_seq_len,
        mlock_host: false,
        upload_dense_to_vram: true,
        tier: cli.tier,
    };
    let mut engine = Engine::load(&cli.model, Some(&tokenizer_dir), opts)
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

    if let Some(ref p) = dump_path {
        engine
            .dump_expert_profile(p)
            .map_err(|e| format!("failed to dump expert profile: {e}"))?;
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
        // Missing --model must error (except --help / --version).
        assert!(parse_args_with_base_tier(&s(&[]), TierOpts::default()).is_err());
        assert!(parse_args_with_base_tier(&s(&["--pack", "/tmp/a.phonon"]), TierOpts::default()).is_err());
        assert_eq!(
            parse_args_with_base_tier(&s(&["--help"]), TierOpts::default()).unwrap().mode,
            Mode::Help
        );
        assert_eq!(
            parse_args_with_base_tier(&s(&["--version"]), TierOpts::default()).unwrap().mode,
            Mode::Version
        );

        let a = parse_args_with_base_tier(&s(&["--model", "/tmp/m.phonon"]), TierOpts::default()).unwrap();
        assert_eq!(a.mode, Mode::Repl);
        assert_eq!(a.model, PathBuf::from("/tmp/m.phonon"));
        assert_eq!(a.tokenizer, None);
        assert_eq!(a.max_tokens, 64);
        assert_eq!(a.kv_mode, KvMode::Nvfp4);
        assert_eq!(a.tier.vram_reserve_mib, 1024);
        assert!(!a.tier.calibrate);

        let b = parse_args_with_base_tier(
            &s(&[
                "--model", "/tmp/a.phonon",
                "--tokenizer", "/tmp/tok",
                "--max-tokens", "16",
                "--context", "131072",
                "--kv-cache", "bf16",
                "--vram-reserve", "1.5G",
                "--max-vram", "12G",
                "--ram-reserve", "3G",
                "--max-ram", "16G",
                "--vram-experts", "2048",
                "--ram-experts", "4096",
                "--ngram-location", "ssd",
                "--ngram-cache", "128M",
                "--expert-profile", "/tmp/prof.json",
                "--save-expert-profile", "/tmp/out.json",
                "--calibrate",
                "run", "hello world",
            ]),
            TierOpts::default(),
        )
        .unwrap();
        assert_eq!(b.mode, Mode::Run("hello world".into()));
        assert_eq!(b.model, PathBuf::from("/tmp/a.phonon"));
        assert_eq!(b.tokenizer, Some(PathBuf::from("/tmp/tok")));
        assert_eq!(b.max_tokens, 16);
        assert_eq!(b.max_seq_len, 131072);
        assert_eq!(b.kv_mode, KvMode::Bf16);
        assert_eq!(b.tier.vram_reserve_mib, 1536);
        assert_eq!(b.tier.max_vram_mib, Some(12288));
        assert_eq!(b.tier.ram_reserve_mib, Some(3072));
        assert_eq!(b.tier.max_ram_mib, Some(16384));
        assert_eq!(b.tier.vram_experts, Some(2048));
        assert_eq!(b.tier.ram_experts, Some(4096));
        assert_eq!(b.tier.ngram_mode, NgramModeOpt::Ssd);
        assert_eq!(b.tier.ngram_cache_mib, 128);
        assert_eq!(b.tier.expert_profile, Some(PathBuf::from("/tmp/prof.json")));
        assert_eq!(b.tier.dump_expert_profile, Some(PathBuf::from("/tmp/out.json")));
        assert!(b.tier.calibrate);

        assert!(parse_args_with_base_tier(&s(&["--bogus"]), TierOpts::default()).is_err());
        assert!(parse_args_with_base_tier(&s(&["--model", "/tmp/a.phonon", "--kv-cache", "int4"]), TierOpts::default()).is_err());
        assert!(parse_args_with_base_tier(&s(&["--model", "/tmp/a.phonon", "--ngram-location", "tape"]), TierOpts::default()).is_err());
        // Old flag names must be rejected (no aliases).
        assert!(parse_args_with_base_tier(&s(&["--model", "/tmp/a.phonon", "--kv", "nvfp4"]), TierOpts::default()).is_err());
        assert!(parse_args_with_base_tier(&s(&["--model", "/tmp/a.phonon", "--max-vram-mib", "12288"]), TierOpts::default()).is_err());
        assert!(parse_args_with_base_tier(&s(&["--model", "/tmp/a.phonon", "--ngram", "ssd"]), TierOpts::default()).is_err());
        assert!(parse_args_with_base_tier(&s(&["--model", "/tmp/a.phonon", "--dump-expert-profile", "/tmp/x"]), TierOpts::default()).is_err());
        assert!(parse_args_with_base_tier(&s(&["--max-tokens", "0"]), TierOpts::default()).is_err());
        assert!(parse_args_with_base_tier(&s(&["--model", "/tmp/a.phonon", "--context", "0"]), TierOpts::default()).is_err());
        assert!(parse_args_with_base_tier(&s(&["--model", "/tmp/a.phonon", "--max-seq-len", "8192"]), TierOpts::default()).is_err());
        assert!(parse_args_with_base_tier(&s(&["run"]), TierOpts::default()).is_err());
    }
}
