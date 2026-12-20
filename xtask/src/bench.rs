//! Benchmark stub — one log entry with the §6 hardware-snapshot header.
//!
//! Phase-0 gate artifact (PLAN.md §7): the runner exists and writes a log
//! entry; runtime metrics stay N/A until v0.2.0 (PLAN.md §6–§7). Versioned
//! runs name their file `vX.Y.Z-<commit>.md` and fill the metric table.

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

/// Write one benchmark log entry `<out_dir>/<label>.md` and return its path.
pub fn write_entry(out_dir: &Path, label: &str) -> std::io::Result<PathBuf> {
    fs::create_dir_all(out_dir)?;
    let path = out_dir.join(format!("{label}.md"));
    fs::write(&path, render(label, &snapshot()))?;
    Ok(path)
}

fn render(label: &str, snap: &[(&str, String)]) -> String {
    const METRICS: [&str; 8] = [
        "prefill tok/s",
        "decode tok/s (batch 1)",
        "time-to-first-token",
        "load→first-token",
        "expert residency %",
        "swap rate",
        "VRAM high-water",
        "RAM high-water",
    ];

    let mut md = String::new();
    md.push_str(&format!("# Benchmark log — {label}\n\n"));
    md.push_str(
        "> phase-0 stub entry (PLAN.md §7 gate): the benchmark runner writes one log entry;\n\
         > runtime metrics are N/A until v0.2.0 (PLAN.md §6–§7).\n\n",
    );
    md.push_str("## Hardware snapshot (PLAN.md §6)\n\n");
    md.push_str("| Field | Value |\n|---|---|\n");
    for (field, value) in snap {
        md.push_str(&format!("| {field} | {value} |\n"));
    }
    md.push_str(&format!("\n## Entry — {label}\n\n"));
    md.push_str("| Metric | Value |\n|---|---|\n");
    for metric in METRICS {
        md.push_str(&format!("| {metric} | N/A |\n"));
    }
    md.push_str(
        "\nFirst real baseline lands with v0.2.0. History is append-only:\n\
         `docs/benchmarks/vX.Y.Z-<commit>.md` (PLAN.md §5–§6).\n",
    );
    md
}

fn snapshot() -> Vec<(&'static str, String)> {
    let (gpu, driver) = gpu_and_driver();
    vec![
        ("GPU", gpu),
        ("Driver", driver),
        ("CPU", cpu_model()),
        ("Threads", thread_count()),
        ("RAM", ram_total()),
        ("Kernel", kernel_release()),
        ("CUDA toolkit", cuda_version()),
        ("Recorded", utc_date()),
    ]
}

/// Run a command, returning its stdout only on success.
fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()
}

fn gpu_and_driver() -> (String, String) {
    let Some(text) = run(
        "nvidia-smi",
        &["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
    ) else {
        return (
            "unknown (nvidia-smi unavailable)".to_string(),
            "unknown".to_string(),
        );
    };
    let mut gpus = Vec::new();
    let mut driver = String::from("unknown");
    for (i, line) in text.lines().enumerate() {
        let mut fields = line.split(',').map(str::trim);
        let name = fields.next().unwrap_or("?");
        let vram = fields.next().unwrap_or("?");
        if i == 0 {
            if let Some(d) = fields.next() {
                driver = d.to_string();
            }
        }
        gpus.push(format!("{name} ({vram})"));
    }
    (gpus.join(", "), driver)
}

fn cpu_model() -> String {
    fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|info| {
            info.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split_once(':'))
                .map(|(_, v)| v.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".to_string())
}

fn thread_count() -> String {
    fs::read_to_string("/proc/cpuinfo")
        .ok()
        .map(|info| info.lines().filter(|l| l.starts_with("processor")).count())
        .map(|n| n.to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn ram_total() -> String {
    fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|meminfo| {
            meminfo
                .lines()
                .find(|l| l.starts_with("MemTotal"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|kb| kb.parse::<u64>().ok())
        })
        .map(|kb| format!("{:.1} GiB", kb as f64 / 1024.0 / 1024.0))
        .unwrap_or_else(|| "unknown".to_string())
}

fn kernel_release() -> String {
    fs::read_to_string("/proc/sys/kernel/osrelease")
        .ok()
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn cuda_version() -> String {
    let found = run("nvcc", &["--version"]).and_then(|out| {
        out.lines().find_map(|l| {
            let rest = l.split_once("release ")?.1;
            let version: String = rest
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect();
            (!version.is_empty()).then_some(version)
        })
    });
    found.unwrap_or_else(|| "unknown (nvcc unavailable)".to_string())
}

fn utc_date() -> String {
    run("date", &["-u", "+%Y-%m-%d"])
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}
