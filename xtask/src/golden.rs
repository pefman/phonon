//! Golden-output grading harness (`cargo xtask golden`, `docs/TESTING.md`).
//!
//! Active v0.2.0 gates (owner-approved 2026-12-21; see `docs/TESTING.md §3`):
//! - G1a [HARD]: Isolated `embed == 0` and `ple_kv_proj <= 0.005` rel L2 (prompt 0, call 0).
//! - G1b [HARD]: Isolated `L0 hc_mix + router_l000` from golden `c000_l000_out`:
//!   `rel_l2 <= 0.005` and `max <= 2 ULP` (BF16).
//! - G1c [HARD]: `L0 GDN` (`l000_out` max rel L2, prompt 0 calls 0..3) `<= 0.010`.
//! - G1d [HARD]: Isolated `L0 W4A4 MoE + L1 PLE` (`ple_ple` rel L2 from golden `c000_l000_out`
//!   + `c000_router_l000`) `<= 0.020`.
//! - G1e [HARD]: Isolated `L2-MLP + L3-QSA` (`l003_out` rel L2 from golden `c000_l002_out`
//!   + `c000_router_l002`) `<= 0.030`.
//! - G2  [HARD]: Free-running vLLM `check_logprobs_close` (mutual top-5 containment at first
//!   mismatch + exact prefix >= 10 tokens on all 3 prompts).
//! - G3  [HARD]: Shared-context rank-1 logprob `|delta|` over all pre-divergence steps:
//!   `mean <= 0.15` nats, `max <= 0.75` nats.
//! - G4  [HARD]: Early-layer router logits `router_l000` & `router_l001` max `|delta| <= 0.10`
//!   (calls 0..3).
//! - G5  [DIAG]: Full-depth drift (`l039_out`, full L00..L39 router max `|delta|`, T3 preview,
//!   exact tokens/192, top-5 ranks 2..5).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use phonon_engine::engine::{Engine, EngineOpts, GenerateOpts};
use phonon_engine::hooks::HookBus;
use phonon_engine::loader::KvMode;

// Active hard gate limits (docs/TESTING.md §3, approved 2026-12-21).
pub const LIMIT_G1A_PLE_KV: f32 = 0.005;
pub const LIMIT_G1B_REL_L2: f32 = 0.005;
pub const LIMIT_G1B_MAX_ULP: u32 = 2;
pub const LIMIT_G1C_L0_GDN: f32 = 0.010;
pub const LIMIT_G1D_L0_MOE_PLE: f32 = 0.020;
pub const LIMIT_G1E_L2_L3_QSA: f32 = 0.030;
pub const LIMIT_G2_MIN_PREFIX: usize = 10;
pub const LIMIT_G3_MEAN_NATS: f32 = 0.15;
pub const LIMIT_G3_MAX_NATS: f32 = 0.75;
pub const LIMIT_G4_EARLY_ROUTER: f32 = 0.10;

/// One visible (token, layer) entry parsed from `routed_experts_repr`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutedPreviewEntry {
    pub token_idx: usize,
    pub layer_idx: usize,
    /// The 6 visible expert IDs (slots 0, 1, 2, 5, 6, 7 of 8).
    pub visible_ids: [u32; 6],
}

/// Parsed preview of `routed_experts_repr`.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ParsedRoutedPreview {
    pub total_tokens: usize,
    pub num_layers: usize,
    pub top_k: usize,
    pub entries: Vec<RoutedPreviewEntry>,
}

/// Parse numpy's truncated `repr(rexp)` string of shape `(L, 40, 8)`.
pub fn parse_routed_experts_repr(repr: &str) -> Result<ParsedRoutedPreview, String> {
    let shape_pos = repr
        .find("shape=(")
        .ok_or_else(|| "routed_experts_repr missing 'shape=('".to_string())?;
    let after = &repr[shape_pos + "shape=(".len()..];
    let close = after
        .find(')')
        .ok_or_else(|| "routed_experts_repr missing ')' after shape".to_string())?;
    let dims: Vec<usize> = after[..close]
        .split(',')
        .map(|s| s.trim().parse::<usize>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("bad shape dims in routed_experts_repr: {e}"))?;
    if dims.len() != 3 {
        return Err(format!("expected 3D shape, got {dims:?}"));
    }
    let (total_tokens, num_layers, top_k) = (dims[0], dims[1], dims[2]);
    if total_tokens < 6 || num_layers < 6 || top_k != 8 {
        return Err(format!(
            "unexpected shape ({total_tokens}, {num_layers}, {top_k})"
        ));
    }

    let mut rows: Vec<[u32; 6]> = Vec::new();
    for line in repr.lines() {
        let trimmed = line.trim();
        if !trimmed.contains("...") || !trimmed.contains('[') || !trimmed.contains(']') {
            continue;
        }
        let Some(open) = trimmed.rfind('[') else {
            continue;
        };
        let Some(close_b) = trimmed[open..].find(']') else {
            return Err(format!("malformed row (missing ']'): {trimmed}"));
        };
        let inner = &trimmed[open + 1..open + close_b];
        let mut nums = Vec::new();
        for tok in inner.split(',') {
            let t = tok.trim();
            if t == "..." || t.is_empty() {
                continue;
            }
            let val = t
                .parse::<u32>()
                .map_err(|e| format!("bad expert id '{t}' in row '{trimmed}': {e}"))?;
            nums.push(val);
        }
        if nums.len() != 6 {
            return Err(format!(
                "expected 6 visible expert IDs, got {} in '{trimmed}'",
                nums.len()
            ));
        }
        rows.push([nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]]);
    }

    if rows.len() != 36 {
        return Err(format!(
            "expected 36 visible (token, layer) rows, got {}",
            rows.len()
        ));
    }

    let token_indices = [
        0,
        1,
        2,
        total_tokens - 3,
        total_tokens - 2,
        total_tokens - 1,
    ];
    let layer_indices = [0, 1, 2, num_layers - 3, num_layers - 2, num_layers - 1];

    let mut entries = Vec::with_capacity(36);
    let mut idx = 0;
    for &t in &token_indices {
        for &l in &layer_indices {
            entries.push(RoutedPreviewEntry {
                token_idx: t,
                layer_idx: l,
                visible_ids: rows[idx],
            });
            idx += 1;
        }
    }

    Ok(ParsedRoutedPreview {
        total_tokens,
        num_layers,
        top_k,
        entries,
    })
}

/// Relative L2 error `||got - want||_2 / ||want||_2`.
pub fn rel_l2(got: &[f32], want: &[f32]) -> f32 {
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        let d = (g - w) as f64;
        diff_sq += d * d;
        ref_sq += (w as f64) * (w as f64);
    }
    if ref_sq > 0.0 {
        (diff_sq.sqrt() / ref_sq.sqrt()) as f32
    } else {
        diff_sq.sqrt() as f32
    }
}

/// Round-to-nearest-even f32 -> BF16 bit pattern.
fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        // NaN
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Distance in BF16 ULPs between two f32 values (after round-to-nearest-even to BF16).
pub fn bf16_ulp_distance(a: f32, b: f32) -> u32 {
    let ba = f32_to_bf16_bits(a);
    let bb = f32_to_bf16_bits(b);
    // Treat +0.0 and -0.0 as identical (0 ULP).
    if (ba & 0x7fff) == 0 && (bb & 0x7fff) == 0 {
        return 0;
    }
    let ord = |u: u16| -> u16 { if (u & 0x8000) != 0 { !u } else { u ^ 0x8000 } };
    ord(ba).abs_diff(ord(bb)) as u32
}

/// Result of vLLM-style `check_logprobs_close` + shared-context logprob tracking on one prompt.
#[derive(Debug, Clone)]
pub struct LogprobsCloseResult {
    pub prompt_idx: usize,
    pub total_steps: usize,
    pub exact_prefix: usize,
    pub first_mismatch_step: Option<usize>,
    pub mutual_top5_ok: bool,
    pub pass: bool,
    pub shared_sum_abs_delta: f64,
    pub shared_max_abs_delta: f32,
    pub shared_steps: usize,
}

/// vLLM-style `check_logprobs_close` (see `vllm/tests/models/utils.py`):
/// walks greedy tokens until the first mismatch; at the first mismatch, asserts
/// mutual top-5 containment (`got_id in want_top5 && want_id in got_top5`) and
/// breaks immediately because subsequent tokens are on a different context.
/// Also requires `exact_prefix >= min_prefix`.
/// Accumulates rank-1 `|delta logprob|` over all shared-context (pre-divergence) steps.
pub fn check_logprobs_close(
    prompt_idx: usize,
    got_ids: &[u32],
    got_top5: &[Vec<(u32, f32)>],
    want_ids: &[u32],
    want_top5: &[Vec<(u32, f32)>],
    min_prefix: usize,
) -> LogprobsCloseResult {
    let n = got_ids.len().min(want_ids.len());
    let mut exact_prefix = 0usize;
    let mut first_mismatch_step = None;
    let mut mutual_top5_ok = true;
    let mut shared_sum_abs_delta = 0.0f64;
    let mut shared_max_abs_delta = 0.0f32;
    let mut shared_steps = 0usize;

    for s in 0..n {
        if got_ids[s] == want_ids[s] {
            exact_prefix += 1;
            let got_lp = got_top5[s][0].1;
            let want_lp = want_top5[s][0].1;
            let d = (got_lp - want_lp).abs();
            shared_sum_abs_delta += d as f64;
            if d > shared_max_abs_delta {
                shared_max_abs_delta = d;
            }
            shared_steps += 1;
        } else {
            first_mismatch_step = Some(s);
            let got_in_want = want_top5[s].iter().any(|&(id, _)| id == got_ids[s]);
            let want_in_got = got_top5[s].iter().any(|&(id, _)| id == want_ids[s]);
            mutual_top5_ok = got_in_want && want_in_got;
            break;
        }
    }

    let pass = mutual_top5_ok && exact_prefix >= min_prefix;
    LogprobsCloseResult {
        prompt_idx,
        total_steps: n,
        exact_prefix,
        first_mismatch_step,
        mutual_top5_ok,
        pass,
        shared_sum_abs_delta,
        shared_max_abs_delta,
        shared_steps,
    }
}

/// Ensure raw little-endian f32 sidecars exist under `sidecar_dir` for every
/// `.pt` file listed in `manifest.jsonl`.
pub fn ensure_sidecars(
    repo_root: &Path,
    captures_dir: &Path,
    sidecar_dir: &Path,
) -> Result<(), String> {
    let manifest_path = captures_dir.join("manifest.jsonl");
    let manifest = std::fs::read_to_string(&manifest_path)
        .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
    let mut missing = false;
    for line in manifest.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value =
            serde_json::from_str(line).map_err(|e| format!("parse manifest line: {e}"))?;
        let file = v["file"].as_str().ok_or("manifest entry missing 'file'")?;
        let stem = Path::new(file)
            .file_stem()
            .ok_or("bad file stem")?
            .to_string_lossy();
        let f32_path = sidecar_dir.join(format!("{stem}.f32"));
        if !f32_path.is_file() {
            missing = true;
            break;
        }
    }
    if !missing {
        return Ok(());
    }

    std::fs::create_dir_all(sidecar_dir)
        .map_err(|e| format!("create {}: {e}", sidecar_dir.display()))?;
    let script = repo_root.join("python/decode_golden_captures.py");
    let py = ["python3", "python"]
        .into_iter()
        .find(|p| {
            Command::new(p)
                .args(["-c", "import torch"])
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false)
        })
        .unwrap_or("python3");
    let out = Command::new(py)
        .arg(&script)
        .arg(captures_dir)
        .arg(sidecar_dir)
        .output()
        .map_err(|e| format!("spawn {py} {}: {e}", script.display()))?;
    if !out.status.success() {
        return Err(format!(
            "decode_golden_captures.py failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

fn read_f32_sidecar(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read sidecar {}: {e}", path.display()))?;
    if !bytes.len().is_multiple_of(4) {
        return Err(format!(
            "sidecar {} length {} not multiple of 4",
            path.display(),
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for ch in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct PromptTiming {
    pub prompt_idx: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

impl PromptTiming {
    pub fn prefill_tok_s(&self) -> f64 {
        if self.prefill_ms > 0.0 {
            (self.prompt_tokens as f64) / (self.prefill_ms / 1000.0)
        } else {
            0.0
        }
    }

    pub fn decode_tok_s(&self) -> f64 {
        let dec_steps = self.generated_tokens.saturating_sub(1);
        if self.decode_ms > 0.0 && dec_steps > 0 {
            (dec_steps as f64) / (self.decode_ms / 1000.0)
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone)]
pub struct GoldenReport {
    // Hard gates (docs/TESTING.md §3)
    pub g1a_embed_rel: f32,
    pub g1a_ple_kv_rel: f32,
    pub g1a_ok: bool,

    pub g1b_router_rel: f32,
    pub g1b_router_max_ulp: u32,
    pub g1b_ok: bool,

    pub g1c_l0_gdn_rel: f32,
    pub g1c_ok: bool,

    pub g1d_l0_moe_ple_rel: f32,
    pub g1d_ok: bool,

    pub g1e_l2_l3_qsa_rel: f32,
    pub g1e_ok: bool,

    pub g2_prompts: Vec<LogprobsCloseResult>,
    pub g2_ok: bool,

    pub g3_mean_delta: f32,
    pub g3_max_delta: f32,
    pub g3_shared_steps: usize,
    pub g3_ok: bool,

    pub g4_router_l000_max: f32,
    pub g4_router_l001_max: f32,
    pub g4_ok: bool,

    // G5 diagnostics
    pub diag_exact_tokens: usize,
    pub diag_total_tokens: usize,
    pub diag_t3_matched_pairs: usize,
    pub diag_t3_total_pairs: usize,
    pub diag_full_router_max_delta: f32,
    pub diag_router_checked_dumps: usize,
    pub diag_rel_errors: BTreeMap<String, f32>,
    pub diag_rank2_5_exact_steps: usize,
    pub diag_total_steps: usize,

    pub prompt_timings: Vec<PromptTiming>,
}

impl GoldenReport {
    pub fn hard_pass(&self) -> bool {
        self.g1a_ok
            && self.g1b_ok
            && self.g1c_ok
            && self.g1d_ok
            && self.g1e_ok
            && self.g2_ok
            && self.g3_ok
            && self.g4_ok
    }

    pub fn print_summary(&self) {
        let pf = |ok: bool| if ok { "PASS" } else { "FAIL" };
        println!("=== PHONON GOLDEN HARNESS REPORT (docs/TESTING.md) ===");
        println!(
            "G1a [HARD] isolated embed={:.5} (limit 0) | ple_kv_proj={:.5} (limit {:.3}) -> {}",
            self.g1a_embed_rel,
            self.g1a_ple_kv_rel,
            LIMIT_G1A_PLE_KV,
            pf(self.g1a_ok)
        );
        println!(
            "G1b [HARD] isolated L0 hc_mix+router: rel_l2={:.5} (limit {:.3}) | max_ulp={} BF16 (limit {}) -> {}",
            self.g1b_router_rel,
            LIMIT_G1B_REL_L2,
            self.g1b_router_max_ulp,
            LIMIT_G1B_MAX_ULP,
            pf(self.g1b_ok)
        );
        println!(
            "G1c [HARD] L0 GDN l000_out max rel_l2={:.5} (limit {:.3}) -> {}",
            self.g1c_l0_gdn_rel,
            LIMIT_G1C_L0_GDN,
            pf(self.g1c_ok)
        );
        println!(
            "G1d [HARD] isolated L0 W4A4 MoE + L1 PLE ple_ple rel_l2={:.5} (limit {:.3}) -> {}",
            self.g1d_l0_moe_ple_rel,
            LIMIT_G1D_L0_MOE_PLE,
            pf(self.g1d_ok)
        );
        println!(
            "G1e [HARD] isolated L2-MLP + L3-QSA l003_out rel_l2={:.5} (limit {:.3}) -> {}",
            self.g1e_l2_l3_qsa_rel,
            LIMIT_G1E_L2_L3_QSA,
            pf(self.g1e_ok)
        );
        let prefixes: Vec<String> = self
            .g2_prompts
            .iter()
            .map(|p| {
                format!(
                    "p{}:{}/{}({})",
                    p.prompt_idx,
                    p.exact_prefix,
                    p.total_steps,
                    if p.pass { "ok" } else { "FAIL" }
                )
            })
            .collect();
        println!(
            "G2  [HARD] vLLM check_logprobs_close (prefix>={}): {} -> {}",
            LIMIT_G2_MIN_PREFIX,
            prefixes.join(", "),
            pf(self.g2_ok)
        );
        println!(
            "G3  [HARD] shared-context rank-1 logprob |delta| ({} steps): mean={:.5} (limit {:.2}) | max={:.5} (limit {:.2}) -> {}",
            self.g3_shared_steps,
            self.g3_mean_delta,
            LIMIT_G3_MEAN_NATS,
            self.g3_max_delta,
            LIMIT_G3_MAX_NATS,
            pf(self.g3_ok)
        );
        println!(
            "G4  [HARD] early router logits max |delta| (calls 0..3): L00={:.5} | L01={:.5} (limit {:.2}) -> {}",
            self.g4_router_l000_max,
            self.g4_router_l001_max,
            LIMIT_G4_EARLY_ROUTER,
            pf(self.g4_ok)
        );
        println!(
            "G5  [DIAG] exact tokens: {}/{} | T3 preview: {}/{} | L00..L39 router max |delta|: {:.5} ({} dumps) | ranks 2-5 exact: {}/{}",
            self.diag_exact_tokens,
            self.diag_total_tokens,
            self.diag_t3_matched_pairs,
            self.diag_t3_total_pairs,
            self.diag_full_router_max_delta,
            self.diag_router_checked_dumps,
            self.diag_rank2_5_exact_steps,
            self.diag_total_steps,
        );
        for (k, rel) in &self.diag_rel_errors {
            println!("G5  [DIAG] dump {k:20}: max rel L2 = {rel:.5}");
        }
        for pt in &self.prompt_timings {
            println!(
                "TIME [INFO] prompt {}: prefill {} tok in {:.1} ms ({:.2} tok/s) | decode {} steps ({} gen tok) in {:.1} ms ({:.2} tok/s)",
                pt.prompt_idx,
                pt.prompt_tokens,
                pt.prefill_ms,
                pt.prefill_tok_s(),
                pt.generated_tokens.saturating_sub(1),
                pt.generated_tokens,
                pt.decode_ms,
                pt.decode_tok_s(),
            );
        }
        println!("OVERALL HARD GATE: {}", pf(self.hard_pass()));
    }
}

/// Run the full golden harness against the frozen trace and engine pack.
pub fn run_golden(
    repo_root: &Path,
    trace_dir: &Path,
    pack_path: &Path,
    tok_dir: &Path,
    kv_mode: KvMode,
) -> Result<GoldenReport, String> {
    run_golden_with_mtp(repo_root, trace_dir, pack_path, tok_dir, kv_mode, false, 1)
}

pub fn run_golden_with_mtp(
    repo_root: &Path,
    trace_dir: &Path,
    pack_path: &Path,
    tok_dir: &Path,
    kv_mode: KvMode,
    mtp: bool,
    mtp_draft: usize,
) -> Result<GoldenReport, String> {
    let trace_path = trace_dir.join("trace.json");
    let captures_dir = trace_dir.join("captures");
    let manifest_path = captures_dir.join("manifest.jsonl");
    let sidecar_dir = repo_root.join("target/golden-f32");

    ensure_sidecars(repo_root, &captures_dir, &sidecar_dir)?;

    let trace_raw = std::fs::read_to_string(&trace_path)
        .map_err(|e| format!("read {}: {e}", trace_path.display()))?;
    let trace: serde_json::Value =
        serde_json::from_str(&trace_raw).map_err(|e| format!("parse trace.json: {e}"))?;
    let results = trace["results"]
        .as_array()
        .ok_or("trace.json missing results array")?;

    let opts = EngineOpts {
        kv_mode,
        max_seq_len: 8192,
        mlock_host: false,
        upload_dense_to_vram: true,
        mtp,
        mtp_draft,
        ..EngineOpts::default()
    };
    let mut engine = Engine::load(pack_path, Some(tok_dir), opts).map_err(|e| e.to_string())?;

    let mut g2_prompts: Vec<LogprobsCloseResult> = Vec::new();
    let mut diag_exact_tokens = 0usize;
    let mut diag_total_tokens = 0usize;
    let mut diag_t3_matched_pairs = 0usize;
    let mut diag_t3_total_pairs = 0usize;
    let mut diag_rank2_5_exact_steps = 0usize;
    let mut diag_total_steps = 0usize;
    let mut prompt_timings: Vec<PromptTiming> = Vec::new();
    let mut prompt0_ids: Vec<u32> = Vec::new();

    let mut p0_hooks = HookBus::recording(4);

    for (pi, res) in results.iter().enumerate() {
        let prompt_ids: Vec<u32> = res["prompt_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        if pi == 0 {
            prompt0_ids = prompt_ids.clone();
        }
        let want_ids: Vec<u32> = res["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let steps = res["steps"].as_array().unwrap();
        let want_top5: Vec<Vec<(u32, f32)>> = steps
            .iter()
            .map(|step_arr| {
                step_arr
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|e| {
                        (
                            e["token_id"].as_u64().unwrap() as u32,
                            e["logprob"].as_f64().unwrap() as f32,
                        )
                    })
                    .collect()
            })
            .collect();

        let mut disabled = HookBus::disabled();
        let hooks = if pi == 0 {
            &mut p0_hooks
        } else {
            &mut disabled
        };

        let out = engine
            .generate(
                &prompt_ids,
                GenerateOpts {
                    max_tokens: want_ids.len(),
                    stop_on_eos: false,
                    record_routed_experts: true,
                    sampling: None,
                },
                hooks,
            )
            .map_err(|e| format!("prompt {pi} generate failed: {e}"))?;

        // G2 + G3: vLLM check_logprobs_close + shared-context rank-1 logprobs
        let g2_res = check_logprobs_close(
            pi,
            &out.token_ids,
            &out.top5,
            &want_ids,
            &want_top5,
            LIMIT_G2_MIN_PREFIX,
        );
        if let Some(s) = g2_res.first_mismatch_step {
            eprintln!(
                "G2 prompt {pi} first mismatch at step {s}: got {} vs want {} | mutual_top5={} | prefix={}/{}",
                out.token_ids[s],
                want_ids[s],
                g2_res.mutual_top5_ok,
                g2_res.exact_prefix,
                g2_res.total_steps
            );
        }
        g2_prompts.push(g2_res);

        // G5 diagnostics: exact tokens, ranks 2-5, T3 preview
        for (&got_id, &want_id) in out.token_ids.iter().zip(want_ids.iter()) {
            diag_total_tokens += 1;
            if got_id == want_id {
                diag_exact_tokens += 1;
            }
        }
        for s in 0..want_top5.len() {
            diag_total_steps += 1;
            let want_r25: HashSet<u32> = want_top5[s]
                .iter()
                .skip(1)
                .take(4)
                .map(|(id, _)| *id)
                .collect();
            let got_r25: HashSet<u32> = out.top5[s]
                .iter()
                .skip(1)
                .take(4)
                .map(|(id, _)| *id)
                .collect();
            if want_r25 == got_r25 {
                diag_rank2_5_exact_steps += 1;
            }
        }

        let repr = res["routed_experts_repr"].as_str().unwrap();
        let preview = parse_routed_experts_repr(repr)?;
        if !out.routed_experts.is_empty() {
            for entry in &preview.entries {
                diag_t3_total_pairs += 1;
                let got_set: HashSet<u32> = out.routed_experts[entry.token_idx][entry.layer_idx]
                    .iter()
                    .copied()
                    .collect();
                if entry.visible_ids.iter().all(|id| got_set.contains(id)) {
                    diag_t3_matched_pairs += 1;
                }
            }
        }
        if let Some(ms) = &out.mtp_stats {
            let rates: Vec<String> = (0..3)
                .filter(|&j| ms.drafted_per_pos[j] > 0)
                .map(|j| {
                    let p = ms.drafted_per_pos[j];
                    let a = ms.accepted_per_pos[j];
                    format!("pos{j}:{a}/{p}({:.1}%)", 100.0 * a as f64 / p as f64)
                })
                .collect();
            eprintln!(
                "MTP prompt {pi}: steps={} mean_acc={:.2} draft={:.1}ms verify={:.1}ms [{}]",
                ms.verify_steps,
                ms.mean_tokens_per_step() - 1.0,
                ms.draft_ms,
                ms.verify_ms,
                rates.join(" ")
            );
        }

        prompt_timings.push(PromptTiming {
            prompt_idx: pi,
            prompt_tokens: prompt_ids.len(),
            generated_tokens: out.token_ids.len(),
            prefill_ms: out.prefill_ms,
            decode_ms: out.decode_ms,
        });
    }

    // Parse manifest.jsonl -> compare prompt-0 hook dumps + collect sidecars for isolated probes.
    let manifest_text = std::fs::read_to_string(&manifest_path)
        .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
    let mut sidecar_map: HashMap<(String, usize), PathBuf> = HashMap::new();
    let mut diag_full_router_max_delta = 0.0f32;
    let mut diag_router_checked_dumps = 0usize;
    let mut g4_router_l000_max = 0.0f32;
    let mut g4_router_l001_max = 0.0f32;
    let mut g1a_embed_rel = 0.0f32;
    let mut g1a_ple_kv_rel = 0.0f32;
    let mut diag_rel_errors: BTreeMap<String, f32> = BTreeMap::new();

    for line in manifest_text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let m: serde_json::Value =
            serde_json::from_str(line).map_err(|e| format!("parse manifest line: {e}"))?;
        let file = m["file"].as_str().unwrap();
        let tag = m["tag"].as_str().unwrap();
        let call = m["call"].as_u64().unwrap() as usize;
        let want_shape: Vec<usize> = m["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();

        let stem = Path::new(file).file_stem().unwrap().to_string_lossy();
        let sidecar = sidecar_dir.join(format!("{stem}.f32"));
        sidecar_map.insert((tag.to_string(), call), sidecar.clone());
        let want_data = read_f32_sidecar(&sidecar)?;

        let dump = p0_hooks
            .get(tag, call)
            .ok_or_else(|| format!("missing engine hook dump for tag={tag} call={call}"))?;
        if dump.shape != want_shape {
            return Err(format!(
                "hook shape mismatch for {tag} call {call}: got {:?}, want {:?}",
                dump.shape, want_shape
            ));
        }

        if tag.starts_with("router_l") {
            let mut max_d = 0.0f32;
            for (&g, &w) in dump.data.iter().zip(want_data.iter()) {
                let d = (g - w).abs();
                if d > max_d {
                    max_d = d;
                }
            }
            if max_d > diag_full_router_max_delta {
                diag_full_router_max_delta = max_d;
            }
            if tag == "router_l000" && max_d > g4_router_l000_max {
                g4_router_l000_max = max_d;
            }
            if tag == "router_l001" && max_d > g4_router_l001_max {
                g4_router_l001_max = max_d;
            }
            diag_router_checked_dumps += 1;
        } else {
            let rel = rel_l2(&dump.data, &want_data);
            if tag == "embed" && call == 0 {
                g1a_embed_rel = rel;
            }
            if tag == "ple_kv_proj" && call == 0 {
                g1a_ple_kv_rel = rel;
            }
            let entry = diag_rel_errors.entry(tag.to_string()).or_insert(0.0);
            if rel > *entry {
                *entry = rel;
            }
        }
    }

    // Isolated single-layer probes (G1b, G1d, G1e) fed with golden c000 inputs.
    let load_c0 = |tag: &str| -> Result<Vec<f32>, String> {
        let path = sidecar_map
            .get(&(tag.to_string(), 0))
            .ok_or_else(|| format!("manifest missing ({tag}, 0)"))?;
        read_f32_sidecar(path)
    };
    let golden_l000_out = load_c0("l000_out")?;
    let golden_router_l000 = load_c0("router_l000")?;
    let golden_ple_ple = load_c0("ple_ple")?;
    let golden_l002_out = load_c0("l002_out")?;
    let golden_router_l002 = load_c0("router_l002")?;
    let golden_l003_out = load_c0("l003_out")?;

    let probes = engine
        .probe_isolated_layers(
            &prompt0_ids,
            &golden_l000_out,
            &golden_router_l000,
            &golden_l002_out,
            &golden_router_l002,
        )
        .map_err(|e| format!("probe_isolated_layers failed: {e}"))?;

    let g1b_router_rel = rel_l2(&probes.router_l000, &golden_router_l000);
    let g1b_router_max_ulp = probes
        .router_l000
        .iter()
        .zip(golden_router_l000.iter())
        .map(|(&g, &w)| bf16_ulp_distance(g, w))
        .max()
        .unwrap_or(0);
    let g1c_l0_gdn_rel = *diag_rel_errors.get("l000_out").unwrap_or(&f32::INFINITY);
    let g1d_l0_moe_ple_rel = rel_l2(&probes.ple_ple, &golden_ple_ple);
    let g1e_l2_l3_qsa_rel = rel_l2(&probes.l003_out, &golden_l003_out);

    let g2_ok = g2_prompts.iter().all(|p| p.pass);
    let g3_shared_steps: usize = g2_prompts.iter().map(|p| p.shared_steps).sum();
    let g3_sum: f64 = g2_prompts.iter().map(|p| p.shared_sum_abs_delta).sum();
    let g3_mean_delta = if g3_shared_steps > 0 {
        (g3_sum / g3_shared_steps as f64) as f32
    } else {
        f32::INFINITY
    };
    let g3_max_delta = g2_prompts
        .iter()
        .map(|p| p.shared_max_abs_delta)
        .fold(0.0f32, f32::max);

    Ok(GoldenReport {
        g1a_embed_rel,
        g1a_ple_kv_rel,
        g1a_ok: g1a_embed_rel == 0.0 && g1a_ple_kv_rel <= LIMIT_G1A_PLE_KV,
        g1b_router_rel,
        g1b_router_max_ulp,
        g1b_ok: g1b_router_rel <= LIMIT_G1B_REL_L2 && g1b_router_max_ulp <= LIMIT_G1B_MAX_ULP,
        g1c_l0_gdn_rel,
        g1c_ok: g1c_l0_gdn_rel <= LIMIT_G1C_L0_GDN,
        g1d_l0_moe_ple_rel,
        g1d_ok: g1d_l0_moe_ple_rel <= LIMIT_G1D_L0_MOE_PLE,
        g1e_l2_l3_qsa_rel,
        g1e_ok: g1e_l2_l3_qsa_rel <= LIMIT_G1E_L2_L3_QSA,
        g2_prompts,
        g2_ok,
        g3_mean_delta,
        g3_max_delta,
        g3_shared_steps,
        g3_ok: g3_mean_delta <= LIMIT_G3_MEAN_NATS && g3_max_delta <= LIMIT_G3_MAX_NATS,
        g4_router_l000_max,
        g4_router_l001_max,
        g4_ok: g4_router_l000_max <= LIMIT_G4_EARLY_ROUTER
            && g4_router_l001_max <= LIMIT_G4_EARLY_ROUTER,
        diag_exact_tokens,
        diag_total_tokens,
        diag_t3_matched_pairs,
        diag_t3_total_pairs,
        diag_full_router_max_delta,
        diag_router_checked_dumps,
        diag_rel_errors,
        diag_rank2_5_exact_steps,
        diag_total_steps,
        prompt_timings,
    })
}

pub fn default_trace_dir(repo_root: &Path) -> PathBuf {
    repo_root.join("tests/golden/vllm-0.36.0rc1.dev461-qwen4-nvfp4")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .to_path_buf()
    }

    #[test]
    fn golden_repr_parser() {
        let trace_path = default_trace_dir(&repo_root()).join("trace.json");
        let raw = std::fs::read_to_string(&trace_path).expect("read committed trace.json");
        let trace: serde_json::Value = serde_json::from_str(&raw).expect("parse trace.json");
        let results = trace["results"].as_array().expect("results array");
        assert_eq!(results.len(), 3);
        let expected_lens = [74usize, 68, 74];
        for (i, res) in results.iter().enumerate() {
            let repr = res["routed_experts_repr"].as_str().expect("repr str");
            let parsed = parse_routed_experts_repr(repr).expect("parse repr");
            assert_eq!(parsed.total_tokens, expected_lens[i]);
            assert_eq!(parsed.num_layers, 40);
            assert_eq!(parsed.top_k, 8);
            assert_eq!(parsed.entries.len(), 36);
            assert_eq!(parsed.entries[0].token_idx, 0);
            assert_eq!(parsed.entries[0].layer_idx, 0);
            assert_eq!(parsed.entries[35].token_idx, expected_lens[i] - 1);
            assert_eq!(parsed.entries[35].layer_idx, 39);
        }
    }

    #[test]
    fn golden_manifest_loads() {
        let manifest_path = default_trace_dir(&repo_root()).join("captures/manifest.jsonl");
        let text = std::fs::read_to_string(&manifest_path).expect("read manifest.jsonl");
        let mut embed = 0usize;
        let mut router = 0usize;
        let mut layer = 0usize;
        let mut ple = 0usize;
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let m: serde_json::Value = serde_json::from_str(line).expect("manifest line");
            let tag = m["tag"].as_str().unwrap();
            let w = m["shape"]
                .as_array()
                .unwrap()
                .last()
                .unwrap()
                .as_u64()
                .unwrap();
            if tag == "embed" {
                assert_eq!(w, 2048);
                embed += 1;
            } else if tag.starts_with("router_l") {
                assert_eq!(w, 256);
                router += 1;
            } else if tag.starts_with("l") && tag.ends_with("_out") {
                assert_eq!(w, 8192);
                layer += 1;
            } else if tag == "ple_ple" {
                assert_eq!(w, 8192);
                ple += 1;
            } else if tag == "ple_ple_embedding" {
                assert_eq!(w, 2048);
                ple += 1;
            } else if tag == "ple_kv_proj" {
                assert_eq!(w, 10240);
                ple += 1;
            } else {
                panic!("unexpected manifest tag: {tag}");
            }
        }
        assert_eq!((embed, router, layer, ple), (4, 160, 20, 12));
    }

    #[test]
    fn bf16_ulp_distance_cases() {
        assert_eq!(bf16_ulp_distance(1.0, 1.0), 0);
        assert_eq!(bf16_ulp_distance(0.0, -0.0), 0);
        // 1.0 in BF16 is 0x3f80; next representable is 0x3f81 = 1.0 + 2^-7 = 1.0078125
        assert_eq!(bf16_ulp_distance(1.0, 1.0078125), 1);
        assert_eq!(bf16_ulp_distance(1.0, 1.015625), 2);
        assert_eq!(bf16_ulp_distance(-1.0, -1.0078125), 1);
    }

    #[test]
    fn check_logprobs_close_cases() {
        let mk_top5 = |a: u32, la: f32, b: u32, lb: f32| {
            vec![(a, la), (b, lb), (100, -3.0), (101, -4.0), (102, -5.0)]
        };

        // 1) Exact match passes
        let ids = vec![1, 2, 3, 4, 5];
        let t5_a: Vec<_> = ids.iter().map(|&id| mk_top5(id, -0.5, 99, -1.5)).collect();
        let t5_b: Vec<_> = ids.iter().map(|&id| mk_top5(id, -0.55, 99, -1.5)).collect();
        let r = check_logprobs_close(0, &ids, &t5_a, &ids, &t5_b, 3);
        assert!(r.pass);
        assert_eq!(r.exact_prefix, 5);
        assert_eq!(r.first_mismatch_step, None);
        assert_eq!(r.shared_steps, 5);
        assert!((r.shared_max_abs_delta - 0.05).abs() < 1e-5);

        // 2) Mutual top-5 swap after prefix >= min_prefix passes and stops comparing
        let got = vec![1, 2, 3, 20, 999];
        let want = vec![1, 2, 3, 10, 888];
        let mut got_t5: Vec<_> = got.iter().map(|&id| mk_top5(id, -0.5, 99, -1.5)).collect();
        let mut want_t5: Vec<_> = want.iter().map(|&id| mk_top5(id, -0.5, 99, -1.5)).collect();
        got_t5[3] = mk_top5(20, -0.6, 10, -0.8);
        want_t5[3] = mk_top5(10, -0.6, 20, -0.8);
        // Step 4 has huge delta, but must be ignored post-divergence
        got_t5[4] = mk_top5(999, -0.1, 77, -2.0);
        want_t5[4] = mk_top5(888, -9.9, 77, -2.0);
        let r = check_logprobs_close(1, &got, &got_t5, &want, &want_t5, 3);
        assert!(r.pass);
        assert_eq!(r.exact_prefix, 3);
        assert_eq!(r.first_mismatch_step, Some(3));
        assert!(r.mutual_top5_ok);
        assert_eq!(r.shared_steps, 3);
        assert!(r.shared_max_abs_delta < 1e-5);

        // 3) Short prefix fails even if mutual top-5 holds
        let r_short = check_logprobs_close(1, &got, &got_t5, &want, &want_t5, 4);
        assert!(!r_short.pass);

        // 4) Non-top-5 mismatch fails
        got_t5[3] = mk_top5(20, -0.6, 555, -0.8); // want=10 missing from got_top5
        let r_bad = check_logprobs_close(1, &got, &got_t5, &want, &want_t5, 3);
        assert!(!r_bad.pass);
        assert!(!r_bad.mutual_top5_ok);
    }

    #[test]
    #[ignore = "runs full 3x64 golden suite on RTX 5080; run serially outside app.slice with no other GPU server running"]
    fn golden_harness_selftest() {
        let root = repo_root();
        let pack = root.join("models/packs/qwen4-35b-a3b-nvfp4.phonon");
        let tok = root.join("models/source/nvfp4-official/tokenizer-compat");
        if !pack.is_file() {
            return;
        }
        let rep = run_golden(&root, &default_trace_dir(&root), &pack, &tok, KvMode::Nvfp4)
            .expect("run_golden");
        rep.print_summary();
        assert!(rep.hard_pass(), "golden hard tiers failed");
    }
}
