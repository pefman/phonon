//! xtask — build orchestration, golden-harness + benchmark runners (PLAN.md §8).
//!
//! Usage:
//!   cargo xtask bench [--out DIR] [--label LABEL]

mod bench;

use std::{
    path::{Path, PathBuf},
    process::ExitCode,
};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("bench") => bench(&args[1..]),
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

    let out = out.unwrap_or_else(default_out_dir);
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

fn default_out_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives in <repo root>/xtask")
        .join("docs/benchmarks")
}

fn usage() {
    eprintln!(
        "\
xtask — build orchestration, golden-harness + benchmark runners (PLAN.md §8)

Commands:
  bench [--out DIR] [--label LABEL]
      Write one benchmark log entry into DIR (default: <repo root>/docs/benchmarks).
      LABEL names the entry file (default: phase0-stub; versioned runs use
      vX.Y.Z-<commit>, PLAN.md §6)."
    );
}
