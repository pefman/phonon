//! xtask — build orchestration, golden-harness + benchmark runners (PLAN.md §8).
//!
//! Usage:
//!   cargo xtask bench [--out DIR] [--label LABEL] [--engine] [--trace DIR] [--model PATH] [--tokenizer DIR] [--kv-cache nvfp4|bf16] [--warmups N] [--runs N]
//!   cargo xtask golden [--trace DIR] [--model PATH] [--tokenizer DIR] [--kv-cache nvfp4|bf16]

mod bench;
mod eval;
mod golden;
mod quality;

use std::{
    path::{Path, PathBuf},
    process::ExitCode,
};

use phonon_engine::loader::KvMode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("bench") => bench_cmd(&args[1..]),
        Some("golden") => golden_cmd(&args[1..]),
        Some("eval") => match eval::run_eval(&repo_root(), &args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("xtask eval: {e}");
                ExitCode::FAILURE
            }
        },
        Some("golden-g24") => match eval::run_golden_g24(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("xtask golden-g24: {e}");
                ExitCode::FAILURE
            }
        },
        Some("quality") => match quality::run(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("xtask quality: {e}");
                ExitCode::FAILURE
            }
        },
        Some(other) => {
            eprintln!("xtask: unknown command `{other}`");
            usage();
            ExitCode::FAILURE
        }
        None => {
            usage();
            ExitCode::SUCCESS
        }
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives in <repo root>/xtask")
        .to_path_buf()
}

fn parse_kv_mode(v: &str) -> Result<KvMode, String> {
    match v {
        "nvfp4" => Ok(KvMode::Nvfp4),
        "bf16" => Ok(KvMode::Bf16),
        other => Err(format!(
            "invalid --kv-cache '{other}' (expected nvfp4|bf16)"
        )),
    }
}

fn bench_cmd(args: &[String]) -> ExitCode {
    let root = repo_root();
    let mut out: Option<PathBuf> = None;
    let mut label = "phase0-stub".to_string();
    let mut engine_mode = false;
    let mut trace_dir = golden::default_trace_dir(&root);
    let mut pack_path = root.join("models/packs/qwen4-35b-a3b-nvfp4.phonon");
    let mut tok_dir: Option<PathBuf> = None;
    let mut kv_mode = KvMode::Nvfp4;
    let mut warmups = 3usize;
    let mut runs = 5usize;
    let mut full_opts = bench::FullBenchOpts::default();

    let mut i = 0;
    while i < args.len() {
        match (args[i].as_str(), args.get(i + 1)) {
            ("--engine", _) => {
                engine_mode = true;
                i += 1;
            }
            ("--full", _) => {
                full_opts.full_s6 = true;
                i += 1;
            }
            ("--prev-label", Some(v)) => {
                full_opts.prev_label = Some(v.clone());
                i += 2;
            }
            ("--prev-prefill", Some(v)) => {
                full_opts.prev_prefill_tok_s = v.parse().ok();
                i += 2;
            }
            ("--prev-decode", Some(v)) => {
                full_opts.prev_decode_tok_s = v.parse().ok();
                i += 2;
            }
            ("--prev-ttft", Some(v)) => {
                full_opts.prev_ttft_ms = v.parse().ok();
                i += 2;
            }
            ("--opt-note", Some(v)) => {
                full_opts.opt_note = Some(v.clone());
                i += 2;
            }
            ("--out", Some(value)) => {
                out = Some(PathBuf::from(value));
                i += 2;
            }
            ("--label", Some(value)) => {
                label = value.clone();
                i += 2;
            }
            ("--trace", Some(v)) => {
                trace_dir = PathBuf::from(v);
                i += 2;
            }
            ("--model", Some(v)) => {
                pack_path = PathBuf::from(v);
                i += 2;
            }
            ("--tokenizer", Some(v)) => {
                tok_dir = Some(PathBuf::from(v));
                i += 2;
            }
            ("--kv-cache", Some(v)) => match parse_kv_mode(v) {
                Ok(m) => {
                    kv_mode = m;
                    i += 2;
                }
                Err(e) => {
                    eprintln!("xtask bench: {e}");
                    return ExitCode::FAILURE;
                }
            },
            ("--warmups", Some(v)) => match v.parse::<usize>() {
                Ok(n) => {
                    warmups = n;
                    i += 2;
                }
                Err(e) => {
                    eprintln!("xtask bench: bad --warmups '{v}': {e}");
                    return ExitCode::FAILURE;
                }
            },
            ("--runs", Some(v)) => match v.parse::<usize>() {
                Ok(n) if n > 0 => {
                    runs = n;
                    i += 2;
                }
                _ => {
                    eprintln!("xtask bench: bad --runs '{v}'");
                    return ExitCode::FAILURE;
                }
            },
            (other, _) => {
                eprintln!("xtask bench: unexpected argument `{other}`");
                usage();
                return ExitCode::FAILURE;
            }
        }
    }

    let out = out.unwrap_or_else(|| root.join("docs/benchmarks"));
    let res = if engine_mode {
        let tok_dir = match resolve_xtask_tokenizer(tok_dir.as_deref(), &pack_path, &root) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("xtask bench: {e}");
                return ExitCode::FAILURE;
            }
        };
        bench::write_engine_entry(
            &root, &out, &label, &trace_dir, &pack_path, &tok_dir, kv_mode, warmups, runs,
            &full_opts,
        )
    } else {
        bench::write_entry(&out, &label).map_err(|e| e.to_string())
    };
    match res {
        Ok(path) => {
            println!("wrote {}", path.display());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("xtask bench: {e}");
            ExitCode::FAILURE
        }
    }
}

fn golden_cmd(args: &[String]) -> ExitCode {
    let root = repo_root();
    let mut trace_dir = golden::default_trace_dir(&root);
    let mut pack_path = root.join("models/packs/qwen4-35b-a3b-nvfp4.phonon");
    let mut tok_dir: Option<PathBuf> = None;
    let mut kv_mode = KvMode::Nvfp4;

    let mut i = 0;
    while i < args.len() {
        match (args[i].as_str(), args.get(i + 1)) {
            ("--trace", Some(v)) => {
                trace_dir = PathBuf::from(v);
                i += 2;
            }
            ("--model", Some(v)) => {
                pack_path = PathBuf::from(v);
                i += 2;
            }
            ("--tokenizer", Some(v)) => {
                tok_dir = Some(PathBuf::from(v));
                i += 2;
            }
            ("--kv-cache", Some(v)) => match parse_kv_mode(v) {
                Ok(m) => {
                    kv_mode = m;
                    i += 2;
                }
                Err(e) => {
                    eprintln!("xtask golden: {e}");
                    return ExitCode::FAILURE;
                }
            },
            (other, _) => {
                eprintln!("xtask golden: unexpected argument `{other}`");
                usage();
                return ExitCode::FAILURE;
            }
        }
    }

    let tok_dir = match resolve_xtask_tokenizer(tok_dir.as_deref(), &pack_path, &root) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("xtask golden: {e}");
            return ExitCode::FAILURE;
        }
    };
    match golden::run_golden(&root, &trace_dir, &pack_path, &tok_dir, kv_mode) {
        Ok(report) => {
            report.print_summary();
            if report.hard_pass() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(e) => {
            eprintln!("xtask golden: {e}");
            ExitCode::FAILURE
        }
    }
}

fn resolve_xtask_tokenizer(
    explicit: Option<&std::path::Path>,
    model: &std::path::Path,
    root: &std::path::Path,
) -> Result<PathBuf, String> {
    match phonon_engine::tokenizer::resolve_tokenizer_dir(explicit, model) {
        Ok(dir) => Ok(dir),
        Err(e) if explicit.is_none() => {
            let dev_default = root.join("models/source/nvfp4-official/tokenizer-compat");
            if dev_default.join("tokenizer.json").is_file() {
                Ok(dev_default)
            } else {
                Err(e)
            }
        }
        Err(e) => Err(e),
    }
}

fn usage() {
    eprintln!(
        "xtask — build orchestration, golden-harness + benchmark runners (PLAN.md §8)

Commands:
  bench [--out DIR] [--label LABEL] [--engine] [--trace DIR] [--model PATH] [--tokenizer DIR] [--kv-cache nvfp4|bf16] [--warmups N] [--runs N]
      Write one benchmark log entry into DIR (default: <repo root>/docs/benchmarks).
  golden [--trace DIR] [--model PATH] [--tokenizer DIR] [--kv-cache nvfp4|bf16]
      Grade the phonon engine against the frozen golden trace (docs/TESTING.md).
  quality [--v1 PATH] [--v2 PATH] [--tokenizer DIR] [--suite PATH] [--tasks PATH] [--rebuild-ref] [--skip-tasks] [--tasks-only]
      Run Gate Q1 (teacher-forced KLD/Top-1/PPL) and Gate Q2 (greedy task accuracy) on a v2 pack vs v1."
    );
}
