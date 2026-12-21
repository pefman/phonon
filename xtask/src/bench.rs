//! Benchmark runner — phase-0 stub and real `--engine` mode (PLAN.md §6, docs/TESTING.md §5).
//!
//! Without `--engine`, writes the phase-0 stub entry (runtime metrics N/A).
//! With `--engine`, loads the PP1 pack onto the RTX 5080, runs 3 warmups + 5 timed
//! passes over the 3 frozen golden prompts (median of 5), records all 8 §6 metrics,
//! labels the entry `baseline` (for v0.2.0), and appends the observed golden gate
//! margins (margin-recording rule, docs/TESTING.md §5).

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

use phonon_engine::{
    engine::{Engine, EngineOpts, GenerateOpts},
    hooks::HookBus,
    loader::KvMode,
};

use crate::golden::{self, GoldenReport};

/// Measured engine metrics for one benchmark entry.
#[derive(Debug, Clone)]
pub struct EngineBenchMetrics {
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub ttft_ms: f64,
    pub load_to_first_token_ms: f64,
    pub expert_residency: String,
    pub swap_rate: String,
    pub vram_hwm_mib: u64,
    pub ram_hwm_gib: f64,
    pub warmups: usize,
    pub runs: usize,
    pub kv_mode: String,
    pub per_run_prefill: Vec<f64>,
    pub per_run_decode: Vec<f64>,
    pub per_prompt_prefill_ms: Vec<(usize, usize, f64)>,
    pub per_prompt_decode_tok_s: Vec<(usize, usize, f64)>,
}

/// Write one phase-0 stub benchmark log entry `<out_dir>/<label>.md`.
pub fn write_entry(out_dir: &Path, label: &str) -> std::io::Result<PathBuf> {
    fs::create_dir_all(out_dir)?;
    let path = out_dir.join(format!("{label}.md"));
    fs::write(&path, render_stub(label, &snapshot()))?;
    Ok(path)
}

/// Run the full `--engine` benchmark protocol (3 warmups + median of 5 on the 3 golden prompts)
/// plus the golden margin pass, and write `<out_dir>/<label>.md`.
#[allow(clippy::too_many_arguments)]
pub fn write_engine_entry(
    repo_root: &Path,
    out_dir: &Path,
    label: &str,
    trace_dir: &Path,
    pack_path: &Path,
    tok_dir: &Path,
    kv_mode: KvMode,
    warmups: usize,
    runs: usize,
) -> Result<PathBuf, String> {
    let trace_path = trace_dir.join("trace.json");
    let trace_raw = fs::read_to_string(&trace_path)
        .map_err(|e| format!("read {}: {e}", trace_path.display()))?;
    let trace: serde_json::Value =
        serde_json::from_str(&trace_raw).map_err(|e| format!("parse trace.json: {e}"))?;
    let results = trace["results"]
        .as_array()
        .ok_or("trace.json missing results array")?;

    let prompts: Vec<(Vec<u32>, usize)> = results
        .iter()
        .map(|r| {
            let pids: Vec<u32> = r["prompt_token_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let max_tok = r["token_ids"].as_array().unwrap().len();
            (pids, max_tok)
        })
        .collect();

    let mut vram_hwm_mib = query_vram_used_mib().unwrap_or(0);

    let load_t0 = Instant::now();
    let opts = EngineOpts {
        kv_mode,
        max_seq_len: 8192,
        mlock_host: false,
        upload_dense_to_vram: true,
    };
    let mut engine = Engine::load(pack_path, Some(tok_dir), opts).map_err(|e| e.to_string())?;
    let load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;
    vram_hwm_mib = vram_hwm_mib.max(query_vram_used_mib().unwrap_or(0));

    let mut first_prefill_ms = None;

    // Warmup passes (not timed for medians, but first prefill measures load->first-token).
    for w in 0..warmups {
        eprintln!("bench: warmup {}/{warmups}...", w + 1);
        for (pi, (pids, max_tok)) in prompts.iter().enumerate() {
            let mut hooks = HookBus::disabled();
            let out = engine
                .generate(
                    pids,
                    GenerateOpts {
                        max_tokens: *max_tok,
                        stop_on_eos: false,
                        record_routed_experts: false,
                    },
                    &mut hooks,
                )
                .map_err(|e| format!("warmup {w} prompt {pi}: {e}"))?;
            if first_prefill_ms.is_none() {
                first_prefill_ms = Some(out.prefill_ms);
            }
            vram_hwm_mib = vram_hwm_mib.max(query_vram_used_mib().unwrap_or(0));
        }
    }

    // Timed passes.
    let mut per_run_prefill = Vec::with_capacity(runs);
    let mut per_run_decode = Vec::with_capacity(runs);
    let mut per_run_ttft = Vec::with_capacity(runs);
    let mut prompt_prefill_samples: Vec<Vec<f64>> = vec![Vec::with_capacity(runs); prompts.len()];
    let mut prompt_decode_samples: Vec<Vec<f64>> = vec![Vec::with_capacity(runs); prompts.len()];

    for r in 0..runs {
        eprintln!("bench: timed run {}/{runs}...", r + 1);
        let mut tot_ptoks = 0usize;
        let mut tot_pms = 0.0f64;
        let mut tot_dsteps = 0usize;
        let mut tot_dms = 0.0f64;

        for (pi, (pids, max_tok)) in prompts.iter().enumerate() {
            let mut hooks = HookBus::disabled();
            let out = engine
                .generate(
                    pids,
                    GenerateOpts {
                        max_tokens: *max_tok,
                        stop_on_eos: false,
                        record_routed_experts: false,
                    },
                    &mut hooks,
                )
                .map_err(|e| format!("run {r} prompt {pi}: {e}"))?;
            if first_prefill_ms.is_none() {
                first_prefill_ms = Some(out.prefill_ms);
            }
            let dsteps = out.token_ids.len().saturating_sub(1);
            tot_ptoks += pids.len();
            tot_pms += out.prefill_ms;
            tot_dsteps += dsteps;
            tot_dms += out.decode_ms;

            prompt_prefill_samples[pi].push(out.prefill_ms);
            let p_dec_tps = if out.decode_ms > 0.0 {
                (dsteps as f64) / (out.decode_ms / 1000.0)
            } else {
                0.0
            };
            prompt_decode_samples[pi].push(p_dec_tps);
            vram_hwm_mib = vram_hwm_mib.max(query_vram_used_mib().unwrap_or(0));
        }

        let run_prefill_tps = (tot_ptoks as f64) / (tot_pms / 1000.0);
        let run_decode_tps = (tot_dsteps as f64) / (tot_dms / 1000.0);
        let run_ttft_ms = tot_pms / (prompts.len() as f64);
        eprintln!(
            "bench: run {} -> prefill={run_prefill_tps:.2} tok/s | decode={run_decode_tps:.2} tok/s | mean_ttft={run_ttft_ms:.1} ms",
            r + 1
        );
        per_run_prefill.push(run_prefill_tps);
        per_run_decode.push(run_decode_tps);
        per_run_ttft.push(run_ttft_ms);
    }

    let ram_hwm_gib = query_ram_used_gib().unwrap_or(0.0);
    // Drop the benchmark engine before running golden so VRAM/RAM aren't doubled.
    drop(engine);

    eprintln!("bench: collecting observed golden gate margins...");
    let golden_report = golden::run_golden(repo_root, trace_dir, pack_path, tok_dir, kv_mode)?;
    if !golden_report.hard_pass() {
        return Err("golden hard gates failed during benchmark margin capture".into());
    }

    let pack_bytes = fs::metadata(pack_path).map(|m| m.len()).unwrap_or(0);
    let pack_gib = (pack_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    let expert_gib = 18.1f64; // warm expert section in canonical v0.1.0 PP1 pack
    let expert_pct = if pack_gib > 0.0 {
        (expert_gib / pack_gib) * 100.0
    } else {
        0.0
    };

    let per_prompt_prefill_ms: Vec<(usize, usize, f64)> = prompts
        .iter()
        .enumerate()
        .map(|(pi, (pids, _))| (pi, pids.len(), median(&prompt_prefill_samples[pi])))
        .collect();
    let per_prompt_decode_tok_s: Vec<(usize, usize, f64)> = prompts
        .iter()
        .enumerate()
        .map(|(pi, (_, max_tok))| (pi, *max_tok, median(&prompt_decode_samples[pi])))
        .collect();

    let metrics = EngineBenchMetrics {
        prefill_tok_s: median(&per_run_prefill),
        decode_tok_s: median(&per_run_decode),
        ttft_ms: median(&per_run_ttft),
        load_to_first_token_ms: load_ms + first_prefill_ms.unwrap_or(0.0),
        expert_residency: format!(
            "0.0% VRAM / 100.0% host RAM (static; {expert_gib:.1} GiB experts / {pack_gib:.1} GiB pack = {expert_pct:.1}%)"
        ),
        swap_rate: "0.0 swaps/s (static v0.2.0 placement)".to_string(),
        vram_hwm_mib,
        ram_hwm_gib,
        warmups,
        runs,
        kv_mode: match kv_mode {
            KvMode::Nvfp4 => "nvfp4".to_string(),
            KvMode::Bf16 => "bf16".to_string(),
        },
        per_run_prefill,
        per_run_decode,
        per_prompt_prefill_ms,
        per_prompt_decode_tok_s,
    };

    fs::create_dir_all(out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let path = out_dir.join(format!("{label}.md"));
    let body = render_engine(label, &snapshot(), &metrics, Some(&golden_report));
    fs::write(&path, body).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(path)
}

pub fn median(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let mid = v.len() / 2;
    if v.len().is_multiple_of(2) {
        0.5 * (v[mid - 1] + v[mid])
    } else {
        v[mid]
    }
}

fn render_stub(label: &str, snap: &[(&str, String)]) -> String {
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

pub fn render_engine(
    label: &str,
    snap: &[(&str, String)],
    m: &EngineBenchMetrics,
    golden: Option<&GoldenReport>,
) -> String {
    let mut md = String::new();
    md.push_str(&format!("# Benchmark log — {label} (baseline)\n\n"));
    md.push_str(&format!(
        "> **baseline** runtime entry (PLAN.md §6, `docs/TESTING.md §5`): fixed prompt set = the 3 frozen golden prompts (64 greedy tokens each), {} warmups + median of {} timed runs, W4A4 NVFP4 experts, `--kv {}`.\n\n",
        m.warmups, m.runs, m.kv_mode
    ));
    md.push_str("## Hardware snapshot (PLAN.md §6)\n\n");
    md.push_str("| Field | Value |\n|---|---|\n");
    for (field, value) in snap {
        md.push_str(&format!("| {field} | {value} |\n"));
    }
    md.push_str(&format!("\n## Entry — {label} (baseline)\n\n"));
    md.push_str("| Metric | Value | Delta vs previous |\n|---|---|---|\n");
    md.push_str(&format!(
        "| prefill tok/s | {:.2} tok/s | baseline |\n",
        m.prefill_tok_s
    ));
    md.push_str(&format!(
        "| decode tok/s (batch 1) | {:.2} tok/s | baseline |\n",
        m.decode_tok_s
    ));
    md.push_str(&format!(
        "| time-to-first-token | {:.1} ms (mean across 3 prompts) | baseline |\n",
        m.ttft_ms
    ));
    md.push_str(&format!(
        "| load→first-token | {:.1} ms ({:.2} s) | baseline |\n",
        m.load_to_first_token_ms,
        m.load_to_first_token_ms / 1000.0
    ));
    md.push_str(&format!(
        "| expert residency % | {} | baseline |\n",
        m.expert_residency
    ));
    md.push_str(&format!("| swap rate | {} | baseline |\n", m.swap_rate));
    md.push_str(&format!(
        "| VRAM high-water | {} MiB ({:.2} GiB) | baseline |\n",
        m.vram_hwm_mib,
        m.vram_hwm_mib as f64 / 1024.0
    ));
    md.push_str(&format!(
        "| RAM high-water | {:.2} GiB (host used) | baseline |\n",
        m.ram_hwm_gib
    ));

    md.push_str("\n## Per-run and per-prompt breakdown\n\n");
    md.push_str(&format!(
        "- Prefill tok/s across {} runs: {:?}\n",
        m.runs,
        m.per_run_prefill
            .iter()
            .map(|v| format!("{v:.2}"))
            .collect::<Vec<_>>()
    ));
    md.push_str(&format!(
        "- Decode tok/s across {} runs: {:?}\n\n",
        m.runs,
        m.per_run_decode
            .iter()
            .map(|v| format!("{v:.2}"))
            .collect::<Vec<_>>()
    ));
    md.push_str("| Prompt | Prompt tokens | Median TTFT (ms) | Gen tokens | Median decode (tok/s) |\n|---|---|---|---|---|\n");
    for ((pi, ptoks, pms), (_, gtoks, dtps)) in m
        .per_prompt_prefill_ms
        .iter()
        .zip(m.per_prompt_decode_tok_s.iter())
    {
        md.push_str(&format!(
            "| prompt {pi} | {ptoks} | {pms:.1} | {gtoks} | {dtps:.2} |\n"
        ));
    }

    if let Some(g) = golden {
        let pf = |ok: bool| if ok { "PASS" } else { "FAIL" };
        md.push_str("\n## Observed golden gate margins (`docs/TESTING.md §3`)\n\n");
        md.push_str("| Gate | Tier | Observed | Limit | Status |\n|---|---|---|---|---|\n");
        md.push_str(&format!(
            "| G1a | HARD | embed={:.5}, ple_kv_proj={:.5} | embed==0, <=0.005 | {} |\n",
            g.g1a_embed_rel,
            g.g1a_ple_kv_rel,
            pf(g.g1a_ok)
        ));
        md.push_str(&format!(
            "| G1b | HARD | rel_l2={:.5}, max_ulp={} BF16 | <=0.005, <=2 ULP | {} |\n",
            g.g1b_router_rel,
            g.g1b_router_max_ulp,
            pf(g.g1b_ok)
        ));
        md.push_str(&format!(
            "| G1c | HARD | l000_out={:.5} | <=0.010 | {} |\n",
            g.g1c_l0_gdn_rel,
            pf(g.g1c_ok)
        ));
        md.push_str(&format!(
            "| G1d | HARD | ple_ple={:.5} | <=0.020 | {} |\n",
            g.g1d_l0_moe_ple_rel,
            pf(g.g1d_ok)
        ));
        md.push_str(&format!(
            "| G1e | HARD | l003_out={:.5} | <=0.030 | {} |\n",
            g.g1e_l2_l3_qsa_rel,
            pf(g.g1e_ok)
        ));
        let p_str: Vec<String> = g
            .g2_prompts
            .iter()
            .map(|p| format!("p{}:{}/{}", p.prompt_idx, p.exact_prefix, p.total_steps))
            .collect();
        md.push_str(&format!(
            "| G2 | HARD | {} (mutual top-5) | prefix>=10 + mutual top-5 | {} |\n",
            p_str.join(", "),
            pf(g.g2_ok)
        ));
        md.push_str(&format!(
            "| G3 | HARD | mean={:.5}, max={:.5} nats ({} steps) | mean<=0.15, max<=0.75 | {} |\n",
            g.g3_mean_delta,
            g.g3_max_delta,
            g.g3_shared_steps,
            pf(g.g3_ok)
        ));
        md.push_str(&format!(
            "| G4 | HARD | L00={:.5}, L01={:.5} | <=0.10 | {} |\n",
            g.g4_router_l000_max,
            g.g4_router_l001_max,
            pf(g.g4_ok)
        ));
        let l39 = g.diag_rel_errors.get("l039_out").copied().unwrap_or(0.0);
        md.push_str(&format!(
            "| G5 | DIAG | exact={}/{}, T3={}/{}, router_L00..39={:.5}, l039_out={:.5} | diagnostic | INFO |\n",
            g.diag_exact_tokens,
            g.diag_total_tokens,
            g.diag_t3_matched_pairs,
            g.diag_t3_total_pairs,
            g.diag_full_router_max_delta,
            l39,
        ));
    }

    md.push_str("\nHistory is append-only: `docs/benchmarks/vX.Y.Z-<commit>.md` (PLAN.md §5–§6).\n");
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

fn query_vram_used_mib() -> Option<u64> {
    let text = run(
        "nvidia-smi",
        &["--query-gpu=memory.used", "--format=csv,noheader,nounits"],
    )?;
    text.lines().next()?.trim().parse::<u64>().ok()
}

fn query_ram_used_gib() -> Option<f64> {
    let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kb = None;
    let mut avail_kb = None;
    for l in meminfo.lines() {
        if l.starts_with("MemTotal:") {
            total_kb = l.split_whitespace().nth(1)?.parse::<u64>().ok();
        } else if l.starts_with("MemAvailable:") {
            avail_kb = l.split_whitespace().nth(1)?.parse::<u64>().ok();
        }
    }
    let used_kb = total_kb?.saturating_sub(avail_kb?);
    Some(used_kb as f64 / 1024.0 / 1024.0)
}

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
        &[
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_entry_renders() {
        let snap = vec![
            ("GPU", "NVIDIA GeForce RTX 5080 (16303 MiB)".to_string()),
            ("Driver", "620.85.02".to_string()),
            ("CPU", "Intel i7-14700K".to_string()),
            ("Threads", "28".to_string()),
            ("RAM", "62.5 GiB".to_string()),
            ("Kernel", "6.x-linux".to_string()),
            ("CUDA toolkit", "13.5".to_string()),
            ("Recorded", "2026-12-21".to_string()),
        ];
        let m = EngineBenchMetrics {
            prefill_tok_s: 3.60,
            decode_tok_s: 3.25,
            ttft_ms: 2500.0,
            load_to_first_token_ms: 7200.0,
            expert_residency: "0.0% VRAM / 100.0% host RAM (static)".to_string(),
            swap_rate: "0.0 swaps/s".to_string(),
            vram_hwm_mib: 9200,
            ram_hwm_gib: 32.5,
            warmups: 3,
            runs: 5,
            kv_mode: "nvfp4".to_string(),
            per_run_prefill: vec![3.5, 3.6, 3.6, 3.7, 3.6],
            per_run_decode: vec![3.2, 3.25, 3.25, 3.3, 3.2],
            per_prompt_prefill_ms: vec![(0, 11, 3100.0), (1, 5, 1400.0), (2, 11, 3000.0)],
            per_prompt_decode_tok_s: vec![(0, 64, 3.20), (1, 64, 3.25), (2, 64, 3.30)],
        };
        let md = render_engine("v0.2.0-deadbee", &snap, &m, None);
        assert!(md.contains("Hardware snapshot (PLAN.md §6)"));
        assert!(md.contains("baseline"));
        for row in [
            "prefill tok/s",
            "decode tok/s (batch 1)",
            "time-to-first-token",
            "load→first-token",
            "expert residency %",
            "swap rate",
            "VRAM high-water",
            "RAM high-water",
        ] {
            assert!(md.contains(row), "missing metric row: {row}");
        }
    }
}
