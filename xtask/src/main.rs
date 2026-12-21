//! xtask — build orchestration, golden-harness + benchmark runners (PLAN.md §8).
//!
//! Usage:
//!   cargo xtask bench [--out DIR] [--label LABEL]
//!   cargo xtask golden [--trace DIR] [--engine-pack PATH] [--tokenizer DIR] [--kv nvfp4|bf16]

mod bench;
mod golden;

use std::{
    path::{Path, PathBuf},
    process::ExitCode,
};

use phonon_engine::loader::KvMode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("bench") => bench(&args[1..]),
        Some("golden") => golden_cmd(&args[1..]),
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

fn bench(args: &[String]) -> ExitCode {
    let mut out: Option<PathBuf> = None;
    let mut label = "phase0-stub".to_string();

    let mut i = 0;
    while i < args.len() {
        match (args[i].as_str(), args.get(i + 1)) {
            ("--out", Some(value)) => {
                out = Some(PathBuf::from(value));
                i += 2;
            }
            ("--label", Some(value)) => {
                label = value.clone();
                i += 2;
            }
            (other, _) => {
                eprintln!("xtask bench: unexpected argument `{other}`");
                usage();
                return ExitCode::FAILURE;
            }
        }
    }

    let out = out.unwrap_or_else(|| repo_root().join("docs/benchmarks"));
    match bench::write_entry(&out, &label) {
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
    let mut pack_path = root.join("models/packs/qwen4-35b-a3b-nvfp4-v0.1.0.pp1");
    let mut tok_dir = root.join("models/source/nvfp4-official/tokenizer-compat");
    let mut kv_mode = KvMode::Nvfp4;

    let mut i = 0;
    while i < args.len() {
        match (args[i].as_str(), args.get(i + 1)) {
            ("--trace", Some(v)) => {
                trace_dir = PathBuf::from(v);
                i += 2;
            }
            ("--engine-pack", Some(v)) => {
                pack_path = PathBuf::from(v);
                i += 2;
            }
            ("--tokenizer", Some(v)) => {
                tok_dir = PathBuf::from(v);
                i += 2;
            }
            ("--kv", Some(v)) => {
                kv_mode = match v.as_str() {
                    "nvfp4" => KvMode::Nvfp4,
                    "bf16" => KvMode::Bf16,
                    other => {
                        eprintln!("xtask golden: invalid --kv '{other}' (expected nvfp4|bf16)");
                        return ExitCode::FAILURE;
                    }
                };
                i += 2;
            }
            (other, _) => {
                eprintln!("xtask golden: unexpected argument `{other}`");
                usage();
                return ExitCode::FAILURE;
            }
        }
    }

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

fn usage() {
    eprintln!(
        "xtask — build orchestration, golden-harness + benchmark runners (PLAN.md §8)

Commands:
  bench [--out DIR] [--label LABEL]
      Write one benchmark log entry into DIR (default: <repo root>/docs/benchmarks).
  golden [--trace DIR] [--engine-pack PATH] [--tokenizer DIR] [--kv nvfp4|bf16]
      Grade the phonon engine against the frozen golden trace (tiers T1/T2/T3/T3b/T4)."
    );
}
