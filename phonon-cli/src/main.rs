//! `phonon`: the single Phonon program. Subcommands serve, chat, run, convert, inspect,
//! verify and card. The v1.0 top-level form (`phonon --model X [run <prompt>]`) still works
//! with a deprecation hint until v2.0.0.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use phonon_engine::engine::{Engine, EngineOpts, GenerateOpts};
use phonon_engine::hooks::HookBus;
use phonon_engine::loader::KvMode;
use phonon_engine::tiering::TierOpts;
use phonon_server::tier_flags::{TIER_FLAGS_HELP, parse_tier_flag};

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
    pub mtp: bool,
    pub mtp_draft: usize,
    pub dflash: Option<bool>,
    pub dflash_block: usize,
}

const USAGE_SHORT: &str = "Usage:
  phonon chat --model <PATH> [FLAGS]               Start line-based raw-prompt REPL
  phonon run --model <PATH> [FLAGS] <prompt>       Run one-shot greedy generation";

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
    let mut mtp = false;
    let mut mtp_draft = 1usize;
    let mut dflash: Option<bool> = None;
    let mut dflash_block = 8usize;
    let mut mode: Option<Mode> = None;

    let mut i = 0usize;
    while i < args.len() {
        if parse_tier_flag(args, &mut i, &mut tier)? {
            continue;
        }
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
                    mtp,
                    mtp_draft,
                    dflash,
                    dflash_block,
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
                    mtp,
                    mtp_draft,
                    dflash,
                    dflash_block,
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
            "--mtp" => {
                let v = args.get(i + 1).ok_or("--mtp requires on or off")?;
                mtp = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("invalid --mtp '{v}' (expected on|off)")),
                };
                i += 2;
            }
            "--dflash" => {
                let val = args.get(i + 1).ok_or("--dflash requires on or off")?;
                dflash = match val.as_str() {
                    "on" => Some(true),
                    "off" => Some(false),
                    other => return Err(format!("invalid --dflash '{other}' (expected on or off)")),
                };
                i += 2;
            }
            "--dflash-block" => {
                let v = args.get(i + 1).ok_or("--dflash-block requires 4..=8")?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --dflash-block '{v}' (expected 4..=8)"))?;
                if !(4..=8).contains(&n) {
                    return Err(format!("invalid --dflash-block '{v}' (expected 4..=8)"));
                }
                dflash_block = n;
                i += 2;
            }
            "--mtp-draft" => {
                let v = args.get(i + 1).ok_or("--mtp-draft requires 1..=3")?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --mtp-draft '{v}' (expected 1..=3)"))?;
                if !(1..=3).contains(&n) {
                    return Err(format!("invalid --mtp-draft '{v}' (expected 1..=3)"));
                }
                mtp_draft = n;
                i += 2;
            }
            "--kv-cache" => {
                let val = args.get(i + 1).ok_or("--kv-cache requires nvfp4 or bf16")?;
                kv_mode = match val.as_str() {
                    "nvfp4" => KvMode::Nvfp4,
                    "bf16" => KvMode::Bf16,
                    other => {
                        return Err(format!(
                            "invalid --kv-cache mode: {other} (expected nvfp4|bf16)"
                        ));
                    }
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

    let model = model.ok_or_else(|| {
        format!("missing required flag: --model <PATH>\n\n{USAGE_SHORT}\n\nRun `phonon chat --help` for all options.")
    })?;

    Ok(CliArgs {
        mode: mode.unwrap_or(Mode::Repl),
        model,
        tokenizer,
        max_tokens,
        max_seq_len,
        kv_mode,
        tier,
        mtp,
        mtp_draft,
        dflash,
        dflash_block,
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
  --dflash <on|off>              DFlash 2 block speculative decoding (default: on when pack has drafter)
  --dflash-block <4..8>          DFlash 2 block size in tokens (default: 8)
  --mtp <on|off>                 MTP speculative decoding (default: off)
  --mtp-draft <1|2|3>            MTP draft tokens per step (default: 1)
{TIER_FLAGS_HELP}
  --save-expert-profile <PATH>   Write observed routing counts to JSON after run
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
    let tokenizer_dir =
        phonon_engine::tokenizer::resolve_tokenizer_dir(cli.tokenizer.as_deref(), &cli.model)?;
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
        mtp: cli.mtp,
        mtp_draft: cli.mtp_draft,
        max_running: 1,
            dflash: cli.dflash,
        dflash_block: cli.dflash_block,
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

fn top_help() -> String {
    format!(
        "phonon {} — Qwen4-35B-A3B-NVFP4 inference engine

Usage:
  phonon <command> [FLAGS]

Commands:
  serve     OpenAI-compatible HTTP server        phonon serve --model <PATH> [FLAGS]
  chat      Line-based raw-prompt REPL           phonon chat --model <PATH> [FLAGS]
  run       One-shot greedy generation           phonon run --model <PATH> [FLAGS] <prompt>
  convert   Build a .phonon pack from safetensors
  inspect   Show a pack's header and tensors
  verify    Check a pack's hashes and sample experts
  card      Write a pack's quality card

Run `phonon <command> --help` for its flags.
  -h, --help       Show this help
  -V, --version    Show version",
        env!("CARGO_PKG_VERSION")
    )
}

/// Flags of `chat`/`run` that take a value (used to find the `run` prompt).
const VALUE_FLAGS: &[&str] = &[
    "--model",
    "--tokenizer",
    "--max-tokens",
    "--context",
    "--kv-cache",
    "--mtp",
    "--mtp-draft",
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
];

/// `phonon run [FLAGS] <prompt>` -> v1.0 argument form `[FLAGS] run <prompt>`.
pub fn run_args(rest: &[String]) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut prompt: Option<String> = None;
    let mut i = 0;
    while i < rest.len() {
        let a = &rest[i];
        if VALUE_FLAGS.contains(&a.as_str()) {
            out.extend(rest[i..rest.len().min(i + 2)].iter().cloned());
            i += 2;
        } else if a.starts_with('-') && a.len() > 1 {
            out.push(a.clone());
            i += 1;
        } else {
            if prompt.is_some() {
                return Err(format!("unexpected extra argument: {a} (quote the prompt)"));
            }
            prompt = Some(a.clone());
            i += 1;
        }
    }
    if out
        .iter()
        .any(|a| matches!(a.as_str(), "-h" | "--help" | "-V" | "--version"))
    {
        return Ok(out);
    }
    let p = prompt.ok_or("missing prompt: phonon run --model <PATH> [FLAGS] <prompt>")?;
    out.push("run".into());
    out.push(p);
    Ok(out)
}

/// `phonon chat [FLAGS]` takes no positional arguments.
pub fn chat_args(rest: &[String]) -> Result<Vec<String>, String> {
    if rest.iter().any(|a| a == "run") {
        return Err(
            "`phonon chat` takes no prompt; use `phonon run --model <PATH> <prompt>`".into(),
        );
    }
    Ok(rest.to_vec())
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let Some(first) = raw.first().cloned() else {
        eprintln!("{}", top_help());
        return ExitCode::FAILURE;
    };
    let rest = raw[1..].to_vec();
    let engine_args = match first.as_str() {
        "-h" | "--help" => {
            println!("{}", top_help());
            return ExitCode::SUCCESS;
        }
        "-V" | "--version" => {
            println!("phonon {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        "serve" => return phonon_server::cli::cli_main(rest, "phonon serve"),
        "convert" | "inspect" | "verify" | "card" => return phonon_tool::main_with(&raw),
        "chat" => chat_args(&rest),
        "run" => run_args(&rest),
        f if f.starts_with('-') => {
            eprintln!(
                "hint: `phonon --model <PATH> [run <prompt>]` is now `phonon chat` / `phonon run`; the old form will be removed in v2.0.0"
            );
            Ok(raw)
        }
        other => {
            eprintln!("phonon: unknown command: {other}\n\n{}", top_help());
            return ExitCode::FAILURE;
        }
    };
    let engine_args = match engine_args {
        Ok(a) => a,
        Err(e) => {
            eprintln!("phonon: {e}\n\n{USAGE_SHORT}");
            return ExitCode::FAILURE;
        }
    };
    engine_main(engine_args)
}

fn engine_main(raw: Vec<String>) -> ExitCode {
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
    use phonon_engine::tiering::NgramModeOpt;

    fn s(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn cli_args_unit() {
        // Missing --model must error (except --help / --version).
        assert!(parse_args_with_base_tier(&s(&[]), TierOpts::default()).is_err());
        assert!(
            parse_args_with_base_tier(&s(&["--pack", "/tmp/a.phonon"]), TierOpts::default())
                .is_err()
        );
        assert_eq!(
            parse_args_with_base_tier(&s(&["--help"]), TierOpts::default())
                .unwrap()
                .mode,
            Mode::Help
        );
        assert_eq!(
            parse_args_with_base_tier(&s(&["--version"]), TierOpts::default())
                .unwrap()
                .mode,
            Mode::Version
        );

        let a = parse_args_with_base_tier(&s(&["--model", "/tmp/m.phonon"]), TierOpts::default())
            .unwrap();
        assert_eq!(a.mode, Mode::Repl);
        assert_eq!(a.model, PathBuf::from("/tmp/m.phonon"));
        assert_eq!(a.tokenizer, None);
        assert_eq!(a.max_tokens, 64);
        assert_eq!(a.kv_mode, KvMode::Nvfp4);
        assert_eq!(a.tier.vram_reserve_mib, 1024);
        assert!(!a.tier.calibrate);

        let b = parse_args_with_base_tier(
            &s(&[
                "--model",
                "/tmp/a.phonon",
                "--tokenizer",
                "/tmp/tok",
                "--max-tokens",
                "16",
                "--context",
                "131072",
                "--kv-cache",
                "bf16",
                "--vram-reserve",
                "1.5G",
                "--max-vram",
                "12G",
                "--ram-reserve",
                "3G",
                "--max-ram",
                "16G",
                "--vram-experts",
                "2048",
                "--ram-experts",
                "4096",
                "--ngram-location",
                "ssd",
                "--ngram-cache",
                "128M",
                "--expert-profile",
                "/tmp/prof.json",
                "--save-expert-profile",
                "/tmp/out.json",
                "--calibrate",
                "run",
                "hello world",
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
        assert_eq!(
            b.tier.dump_expert_profile,
            Some(PathBuf::from("/tmp/out.json"))
        );
        assert!(b.tier.calibrate);

        assert!(parse_args_with_base_tier(&s(&["--bogus"]), TierOpts::default()).is_err());
        assert!(
            parse_args_with_base_tier(
                &s(&["--model", "/tmp/a.phonon", "--kv-cache", "int4"]),
                TierOpts::default()
            )
            .is_err()
        );
        assert!(
            parse_args_with_base_tier(
                &s(&["--model", "/tmp/a.phonon", "--ngram-location", "tape"]),
                TierOpts::default()
            )
            .is_err()
        );
        // Old flag names must be rejected (no aliases).
        assert!(
            parse_args_with_base_tier(
                &s(&["--model", "/tmp/a.phonon", "--kv", "nvfp4"]),
                TierOpts::default()
            )
            .is_err()
        );
        assert!(
            parse_args_with_base_tier(
                &s(&["--model", "/tmp/a.phonon", "--max-vram-mib", "12288"]),
                TierOpts::default()
            )
            .is_err()
        );
        assert!(
            parse_args_with_base_tier(
                &s(&["--model", "/tmp/a.phonon", "--ngram", "ssd"]),
                TierOpts::default()
            )
            .is_err()
        );
        assert!(
            parse_args_with_base_tier(
                &s(&[
                    "--model",
                    "/tmp/a.phonon",
                    "--dump-expert-profile",
                    "/tmp/x"
                ]),
                TierOpts::default()
            )
            .is_err()
        );
        assert!(
            parse_args_with_base_tier(&s(&["--max-tokens", "0"]), TierOpts::default()).is_err()
        );
        assert!(
            parse_args_with_base_tier(
                &s(&["--model", "/tmp/a.phonon", "--context", "0"]),
                TierOpts::default()
            )
            .is_err()
        );
        assert!(
            parse_args_with_base_tier(
                &s(&["--model", "/tmp/a.phonon", "--max-seq-len", "8192"]),
                TierOpts::default()
            )
            .is_err()
        );
        assert!(parse_args_with_base_tier(&s(&["run"]), TierOpts::default()).is_err());
        // MTP flags
        let a = parse_args_with_base_tier(
            &s(&[
                "--model",
                "/tmp/a.phonon",
                "--mtp",
                "on",
                "--mtp-draft",
                "2",
                "run",
                "hi",
            ]),
            TierOpts::default(),
        )
        .unwrap();
        assert!(a.mtp);
        assert_eq!(a.mtp_draft, 2);
        let b = parse_args_with_base_tier(
            &s(&["--model", "/tmp/a.phonon", "--mtp", "off", "run", "hi"]),
            TierOpts::default(),
        )
        .unwrap();
        assert!(!b.mtp);
        assert_eq!(b.mtp_draft, 1);
        assert!(
            parse_args_with_base_tier(
                &s(&["--model", "/tmp/a.phonon", "--mtp", "maybe"]),
                TierOpts::default()
            )
            .is_err()
        );
        assert!(
            parse_args_with_base_tier(
                &s(&["--model", "/tmp/a.phonon", "--mtp-draft", "0"]),
                TierOpts::default()
            )
            .is_err()
        );
        assert!(
            parse_args_with_base_tier(
                &s(&["--model", "/tmp/a.phonon", "--mtp-draft", "4"]),
                TierOpts::default()
            )
            .is_err()
        );
    }
}
