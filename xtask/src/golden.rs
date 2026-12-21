//! Golden-output grading harness (`cargo xtask golden`, design doc §6).
//!
//! Tiers:
//! - T1 (hard): exact greedy token IDs + exact detokenized text (all 3 prompts x 64 steps).
//! - T2 (hard): rank-1 logprob |delta| <= 0.25 nats (all 3 prompts x 64 steps).
//! - T3 (hard, rescoped): routed top-8 set containment for all 36 visible (token, layer)
//!   pairs x 6 visible slots per prompt from `routed_experts_repr`.
//! - T3b (hard): raw router gate logits max |delta| <= 0.25 on prompt 0 x calls 0..3 (160 dumps).
//! - T4 (diagnostic): embed / layer (0,1,2,3,39) / PLE relative L2 error + top-5 ranks 2..5 set match.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use phonon_engine::engine::{Engine, EngineOpts, GenerateOpts};
use phonon_engine::hooks::HookBus;
use phonon_engine::loader::KvMode;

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
    // Extract shape=(L, 40, 8)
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
        return Err(format!("unexpected shape ({total_tokens}, {num_layers}, {top_k})"));
    }

    // Collect every visible inner row matching `[a, b, c, ..., d, e, f]`.
    let mut rows: Vec<[u32; 6]> = Vec::new();
    for line in repr.lines() {
        let trimmed = line.trim();
        if !trimmed.contains("...") || !trimmed.contains('[') || !trimmed.contains(']') {
            continue;
        }
        // Find the innermost [...] containing numbers and "..."
        let Some(open) = trimmed.rfind('[') else { continue };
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
                .map_err(|e| format!("malformed expert id '{t}' in row '{trimmed}': {e}"))?;
            nums.push(val);
        }
        if nums.len() != 6 {
            return Err(format!(
                "expected 6 visible expert IDs in row '{trimmed}', got {}",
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

    let token_indices = [0, 1, 2, total_tokens - 3, total_tokens - 2, total_tokens - 1];
    let layer_indices = [0, 1, 2, num_layers - 3, num_layers - 2, num_layers - 1];
    let mut entries = Vec::with_capacity(36);
    for (ti, &tok) in token_indices.iter().enumerate() {
        for (li, &lay) in layer_indices.iter().enumerate() {
            entries.push(RoutedPreviewEntry {
                token_idx: tok,
                layer_idx: lay,
                visible_ids: rows[ti * 6 + li],
            });
        }
    }

    Ok(ParsedRoutedPreview {
        total_tokens,
        num_layers,
        top_k,
        entries,
    })
}

/// Convert committed `captures/*.pt` f32 tensors into raw little-endian `.f32` sidecars
/// under `sidecar_dir` using `golden/.venv/bin/python`. Skips files that are already fresh.
pub fn ensure_sidecars(
    repo_root: &Path,
    captures_dir: &Path,
    sidecar_dir: &Path,
) -> Result<(), String> {
    std::fs::create_dir_all(sidecar_dir)
        .map_err(|e| format!("create {}: {e}", sidecar_dir.display()))?;

    let mut need_convert = false;
    let entries = std::fs::read_dir(captures_dir)
        .map_err(|e| format!("read {}: {e}", captures_dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) != Some("pt") {
            continue;
        }
        let stem = p.file_stem().unwrap().to_string_lossy();
        let out = sidecar_dir.join(format!("{stem}.f32"));
        if !out.is_file() {
            need_convert = true;
            break;
        }
        let src_m = std::fs::metadata(&p).and_then(|m| m.modified()).ok();
        let dst_m = std::fs::metadata(&out).and_then(|m| m.modified()).ok();
        if src_m > dst_m {
            need_convert = true;
            break;
        }
    }

    if !need_convert {
        return Ok(());
    }

    let py = repo_root.join("golden/.venv/bin/python");
    if !py.is_file() {
        return Err(format!(
            "golden python venv not found at {} — set up golden/.venv (see golden/run.sh) to convert .pt dumps",
            py.display()
        ));
    }

    let script = r#"
import pathlib, sys, torch
src_dir = pathlib.Path(sys.argv[1])
dst_dir = pathlib.Path(sys.argv[2])
dst_dir.mkdir(parents=True, exist_ok=True)
count = 0
for p in sorted(src_dir.glob("*.pt")):
    out = dst_dir / (p.stem + ".f32")
    if out.is_file() and out.stat().st_mtime >= p.stat().st_mtime:
        continue
    t = torch.load(p, map_location="cpu", weights_only=True)
    data = t.detach().cpu().float().contiguous().numpy().astype("<f4").tobytes()
    out.write_bytes(data)
    count += 1
print(f"converted {count} .pt sidecars")
"#;

    let status = Command::new(&py)
        .args(["-c", script])
        .arg(captures_dir)
        .arg(sidecar_dir)
        .status()
        .map_err(|e| format!("failed to run {}: {e}", py.display()))?;
    if !status.success() {
        return Err("torch .pt sidecar conversion failed".into());
    }
    Ok(())
}

fn read_f32_sidecar(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() % 4 != 0 {
        return Err(format!("sidecar {} byte length not divisible by 4", path.display()));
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

    /// Decode tok/s over the (generated_tokens - 1) single-token decode forward passes
    /// timed inside decode_ms.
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
    pub t1_tokens_ok: bool,
    pub t1_text_ok: bool,
    pub t1_matched_tokens: usize,
    pub t1_total_tokens: usize,
    pub t2_ok: bool,
    pub t2_max_delta: f32,
    pub t3_ok: bool,
    pub t3_matched_pairs: usize,
    pub t3_total_pairs: usize,
    pub t3b_ok: bool,
    pub t3b_max_delta: f32,
    pub t3b_checked_dumps: usize,
    pub t4_rel_errors: BTreeMap<String, f32>,
    pub t4_rank2_5_exact_steps: usize,
    pub t4_total_steps: usize,
    pub prompt_timings: Vec<PromptTiming>,
}

impl GoldenReport {
    pub fn hard_pass(&self) -> bool {
        self.t1_tokens_ok && self.t1_text_ok && self.t2_ok && self.t3_ok && self.t3b_ok
    }

    pub fn print_summary(&self) {
        println!("=== PHONON GOLDEN HARNESS REPORT ===");
        println!(
            "T1  [HARD] tokens: {}/{} ({}) | text: {}",
            self.t1_matched_tokens,
            self.t1_total_tokens,
            if self.t1_tokens_ok { "PASS" } else { "FAIL" },
            if self.t1_text_ok { "PASS" } else { "FAIL" }
        );
        println!(
            "T2  [HARD] rank-1 logprob max |delta|: {:.5} nats (limit 0.25) -> {}",
            self.t2_max_delta,
            if self.t2_ok { "PASS" } else { "FAIL" }
        );
        println!(
            "T3  [HARD] routed-expert preview: {}/{} pairs -> {}",
            self.t3_matched_pairs,
            self.t3_total_pairs,
            if self.t3_ok { "PASS" } else { "FAIL" }
        );
        println!(
            "T3b [HARD] router gate logits max |delta|: {:.5} (limit 0.25, {} dumps) -> {}",
            self.t3b_max_delta,
            self.t3b_checked_dumps,
            if self.t3b_ok { "PASS" } else { "FAIL" }
        );
        println!(
            "T4  [DIAG] top-5 ranks 2-5 set match: {}/{} steps",
            self.t4_rank2_5_exact_steps, self.t4_total_steps
        );
        for (k, rel) in &self.t4_rel_errors {
            println!("T4  [DIAG] dump {k:20}: max rel L2 = {rel:.5}");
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
        println!(
            "OVERALL HARD GATE: {}",
            if self.hard_pass() { "PASS" } else { "FAIL" }
        );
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
    };
    let mut engine = Engine::load(pack_path, Some(tok_dir), opts).map_err(|e| e.to_string())?;

    let mut t1_tokens_ok = true;
    let mut t1_text_ok = true;
    let mut t1_matched_tokens = 0usize;
    let mut t1_total_tokens = 0usize;
    let mut t2_max_delta = 0.0f32;
    let mut t3_matched_pairs = 0usize;
    let mut t3_total_pairs = 0usize;
    let mut t4_rank2_5_exact_steps = 0usize;
    let mut t4_total_steps = 0usize;
    let mut prompt_timings: Vec<PromptTiming> = Vec::new();

    let mut p0_hooks = HookBus::recording(4);

    for (pi, res) in results.iter().enumerate() {
        let prompt_ids: Vec<u32> = res["prompt_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let want_ids: Vec<u32> = res["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let want_text = res["text"].as_str().unwrap();
        let steps = res["steps"].as_array().unwrap();

        let mut disabled = HookBus::disabled();
        let hooks = if pi == 0 { &mut p0_hooks } else { &mut disabled };

        let out = engine
            .generate(
                &prompt_ids,
                GenerateOpts {
                    max_tokens: want_ids.len(),
                    stop_on_eos: false,
                    record_routed_experts: true,
                },
                hooks,
            )
            .map_err(|e| format!("prompt {pi} generate failed: {e}"))?;

        // T1: tokens + detok text
        let mut p_t1_ok = 0usize;
        let mut p_t1_mismatches = 0usize;
        let mut p_t2_max = 0.0f32;
        let mut p_t3_ok = 0usize;
        let mut p_t3_tot = 0usize;
        for (s, (&got_id, &want_id)) in out.token_ids.iter().zip(want_ids.iter()).enumerate() {
            t1_total_tokens += 1;
            if got_id == want_id {
                t1_matched_tokens += 1;
                p_t1_ok += 1;
            } else {
                t1_tokens_ok = false;
                p_t1_mismatches += 1;
                if p_t1_mismatches <= 3 {
                    let want_r1_lp = steps[s][0]["logprob"].as_f64().unwrap() as f32;
                    eprintln!("T1 mismatch prompt {pi} step {s}: got {got_id} (lp={:.4}), want {want_id} (lp={:.4}), got_top5={:?}", out.logprobs[s], want_r1_lp, out.top5[s]);
                }
            }
        }
        let got_text = engine
            .tokenizer()
            .unwrap()
            .decode_ids(&out.token_ids)
            .map_err(|e| e.to_string())?;
        if got_text != want_text {
            t1_text_ok = false;
            eprintln!("T1 text mismatch on prompt {pi}");
        }

        // T2 + T4 top-5
        for (s, step_arr) in steps.iter().enumerate() {
            t4_total_steps += 1;
            let want_r1_lp = step_arr[0]["logprob"].as_f64().unwrap() as f32;
            let delta = (out.logprobs[s] - want_r1_lp).abs();
            if delta > p_t2_max {
                p_t2_max = delta;
            }
            if delta > t2_max_delta {
                t2_max_delta = delta;
            }

            let want_r25: HashSet<u32> = step_arr
                .as_array()
                .unwrap()
                .iter()
                .skip(1)
                .take(4)
                .map(|e| e["token_id"].as_u64().unwrap() as u32)
                .collect();
            let got_r25: HashSet<u32> = out.top5[s].iter().skip(1).take(4).map(|(id, _)| *id).collect();
            if want_r25 == got_r25 {
                t4_rank2_5_exact_steps += 1;
            }
        }

        // T3: routed_experts_repr preview
        let repr = res["routed_experts_repr"].as_str().unwrap();
        let preview = parse_routed_experts_repr(repr)?;
        let mut p_t3_miss = 0usize;
        for entry in &preview.entries {
            t3_total_pairs += 1;
            p_t3_tot += 1;
            let got_set: HashSet<u32> = out.routed_experts[entry.token_idx][entry.layer_idx]
                .iter()
                .copied()
                .collect();
            if entry.visible_ids.iter().all(|id| got_set.contains(id)) {
                t3_matched_pairs += 1;
                p_t3_ok += 1;
            } else {
                p_t3_miss += 1;
                if p_t3_miss <= 3 {
                    eprintln!(
                        "T3 mismatch prompt {pi} tok={} layer={}: want_vis={:?} got_top8={:?}",
                        entry.token_idx,
                        entry.layer_idx,
                        entry.visible_ids,
                        out.routed_experts[entry.token_idx][entry.layer_idx]
                    );
                }
            }
        }
        let pt = PromptTiming {
            prompt_idx: pi,
            prompt_tokens: prompt_ids.len(),
            generated_tokens: out.token_ids.len(),
            prefill_ms: out.prefill_ms,
            decode_ms: out.decode_ms,
        };
        eprintln!(
            "prompt {pi} summary: T1={p_t1_ok}/{}  T2_max={p_t2_max:.5}  T3={p_t3_ok}/{p_t3_tot}  prefill={:.2} tok/s ({:.1} ms)  decode={:.2} tok/s ({:.1} ms)",
            want_ids.len(),
            pt.prefill_tok_s(),
            pt.prefill_ms,
            pt.decode_tok_s(),
            pt.decode_ms,
        );
        prompt_timings.push(pt);
    }

    // T3b + T4: compare prompt-0 hook dumps against manifest.jsonl sidecars.
    let manifest_text = std::fs::read_to_string(&manifest_path)
        .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
    let mut t3b_max_delta = 0.0f32;
    let mut t3b_checked_dumps = 0usize;
    let mut t4_rel_errors: BTreeMap<String, f32> = BTreeMap::new();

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
            if max_d > t3b_max_delta {
                t3b_max_delta = max_d;
            }
            t3b_checked_dumps += 1;
        } else {
            let mut diff_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for (&g, &w) in dump.data.iter().zip(want_data.iter()) {
                let d = (g - w) as f64;
                diff_sq += d * d;
                ref_sq += (w as f64) * (w as f64);
            }
            let rel = if ref_sq > 0.0 {
                (diff_sq.sqrt() / ref_sq.sqrt()) as f32
            } else {
                diff_sq.sqrt() as f32
            };
            let entry = t4_rel_errors.entry(tag.to_string()).or_insert(0.0);
            if rel > *entry {
                *entry = rel;
            }
        }
    }

    Ok(GoldenReport {
        t1_tokens_ok,
        t1_text_ok,
        t1_matched_tokens,
        t1_total_tokens,
        t2_ok: t2_max_delta <= 0.25,
        t2_max_delta,
        t3_ok: t3_matched_pairs == t3_total_pairs,
        t3_matched_pairs,
        t3_total_pairs,
        t3b_ok: t3b_max_delta <= 0.25,
        t3b_max_delta,
        t3b_checked_dumps,
        t4_rel_errors,
        t4_rank2_5_exact_steps,
        t4_total_steps,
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
        let trace: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let results = trace["results"].as_array().unwrap();
        assert_eq!(results.len(), 3);

        let expected_lens = [74usize, 68, 74];
        for (i, res) in results.iter().enumerate() {
            let repr = res["routed_experts_repr"].as_str().unwrap();
            let parsed = parse_routed_experts_repr(repr).expect("parse repr");
            assert_eq!(parsed.total_tokens, expected_lens[i]);
            assert_eq!(parsed.num_layers, 40);
            assert_eq!(parsed.top_k, 8);
            assert_eq!(parsed.entries.len(), 36);
        }

        // Spot-check prompt 0 token 0 layer 0 & layer 39, and last token layer 39.
        let p0 = parse_routed_experts_repr(results[0]["routed_experts_repr"].as_str().unwrap())
            .unwrap();
        assert_eq!(p0.entries[0].token_idx, 0);
        assert_eq!(p0.entries[0].layer_idx, 0);
        assert_eq!(p0.entries[0].visible_ids, [38, 26, 249, 131, 155, 162]);
        assert_eq!(p0.entries[5].layer_idx, 39);
        assert_eq!(p0.entries[5].visible_ids, [35, 85, 128, 167, 182, 95]);
        assert_eq!(p0.entries[35].token_idx, 73);
        assert_eq!(p0.entries[35].layer_idx, 39);
        assert_eq!(p0.entries[35].visible_ids, [254, 184, 243, 58, 163, 32]);

        // Malformed row must error cleanly.
        assert!(parse_routed_experts_repr("array([[[1, bad, ...]]], shape=(10, 40, 8))").is_err());
    }

    #[test]
    fn golden_manifest_shapes() {
        let manifest_path = default_trace_dir(&repo_root()).join("captures/manifest.jsonl");
        let text = std::fs::read_to_string(&manifest_path).expect("read manifest.jsonl");
        let (mut embed, mut router, mut layer, mut ple) = (0usize, 0usize, 0usize, 0usize);
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let m: serde_json::Value = serde_json::from_str(line).unwrap();
            let tag = m["tag"].as_str().unwrap();
            let w = m["shape"].as_array().unwrap().last().unwrap().as_u64().unwrap();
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
    #[ignore = "runs full 3x64 golden suite on RTX 5080; run serially outside app.slice with no other GPU server running"]
    fn golden_harness_selftest() {
        let root = repo_root();
        let pack = root.join("models/packs/qwen4-35b-a3b-nvfp4-v0.1.0.pp1");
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
