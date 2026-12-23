//! Gate Q1 & Q2: Quantization quality harness comparing a candidate compact pack (Format v2)
//! against the local Format v1 reference pack:
//!   - Gate Q1: Teacher-forced KLD, Top-1 agreement, and PPL ratio (tests/quality/prompts.json).
//!   - Gate Q2: Greedy task-accuracy check on fixed arithmetic, logic, and coding tasks
//!     (tests/quality/tasks.json), passing if v2 accuracy >= v1 minus at most one item.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use phonon_engine::engine::{Engine, EngineOpts, GenerateOpts};
use phonon_engine::hooks::HookBus;
use phonon_engine::loader::KvMode;
use serde_json::{Value, json};

const TOP_K_REF: usize = 64;

/// Recalibrated Gate Q1 thresholds (2026-12-22, owner-approved).
/// Inherent model sensitivity floor on Qwen4-35B-A3B:
///   - Control A (v1 bf16-KV vs v1 nvfp4-KV): KLD 0.0427, Top-1 94.75%
///   - Control B (v1 + 1-ULP flip on one layer-0 tensor): KLD 0.0467, Top-1 95.20%
///
/// Limit KLD <= 0.052 = Control B + ~10% margin; Top-1 >= 93.5%; PPL ratio <= 1.010.
const Q1_MAX_KLD: f64 = 0.052;
const Q1_MIN_TOP1_PCT: f64 = 93.5;
const Q1_MAX_PPL_RATIO: f64 = 1.010;

/// Gate Q2 allowed regression: v2 may miss at most 1 item relative to v1.
const Q2_MAX_DROP: usize = 1;

struct QualityCase {
    id: String,
    domain: String,
    prompt: String,
    continuation: String,
}

struct RefStep {
    target_id: u32,
    top1_id: u32,
    target_nll: f32,
    top_k: Vec<(u32, f32, f32)>,
}

struct RefCase {
    id: String,
    domain: String,
    prompt_ids: Vec<u32>,
    cont_ids: Vec<u32>,
    steps: Vec<RefStep>,
}

struct RefCache {
    suite_hash: String,
    v1_pack: String,
    cases: Vec<RefCase>,
}

#[derive(Clone)]
enum TaskCheck {
    Exact(String),
    PythonAssert(Vec<String>),
}

#[derive(Clone)]
struct AccuracyTask {
    id: String,
    category: String,
    prompt: String,
    check: TaskCheck,
    max_tokens: usize,
}

#[derive(Clone)]
struct TaskResult {
    id: String,
    category: String,
    passed: bool,
    output: String,
}

struct TaskRefCache {
    suite_hash: String,
    v1_pack: String,
    results: Vec<TaskResult>,
}

fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn parse_suite(bytes: &[u8]) -> Result<Vec<QualityCase>, String> {
    let v: Value = serde_json::from_slice(bytes).map_err(|e| format!("parse suite: {e}"))?;
    let arr = v
        .get("cases")
        .and_then(|c| c.as_array())
        .ok_or("suite missing cases array")?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(QualityCase {
            id: item["id"].as_str().ok_or("case missing id")?.to_string(),
            domain: item["domain"]
                .as_str()
                .ok_or("case missing domain")?
                .to_string(),
            prompt: item["prompt"]
                .as_str()
                .ok_or("case missing prompt")?
                .to_string(),
            continuation: item["continuation"]
                .as_str()
                .ok_or("case missing continuation")?
                .to_string(),
        });
    }
    Ok(out)
}

fn parse_tasks(bytes: &[u8]) -> Result<Vec<AccuracyTask>, String> {
    let v: Value = serde_json::from_slice(bytes).map_err(|e| format!("parse tasks: {e}"))?;
    let arr = v
        .get("tasks")
        .and_then(|c| c.as_array())
        .ok_or("tasks suite missing tasks array")?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let id = item["id"].as_str().ok_or("task missing id")?.to_string();
        let category = item["category"]
            .as_str()
            .ok_or("task missing category")?
            .to_string();
        let prompt = item["prompt"]
            .as_str()
            .ok_or("task missing prompt")?
            .to_string();
        let max_tokens = item["max_tokens"].as_u64().unwrap_or(64) as usize;
        let check = match item["check"].as_str().ok_or("task missing check")? {
            "exact" => TaskCheck::Exact(
                item["expected"]
                    .as_str()
                    .ok_or("exact task missing expected")?
                    .to_string(),
            ),
            "python_assert" => {
                let asserts = item["asserts"]
                    .as_array()
                    .ok_or("python_assert task missing asserts")?
                    .iter()
                    .map(|x| x.as_str().ok_or("bad assert str").map(String::from))
                    .collect::<Result<Vec<_>, _>>()?;
                TaskCheck::PythonAssert(asserts)
            }
            other => return Err(format!("unknown task check '{other}' on {id}")),
        };
        out.push(AccuracyTask {
            id,
            category,
            prompt,
            check,
            max_tokens,
        });
    }
    Ok(out)
}

fn cache_to_json(c: &RefCache) -> Value {
    let cases: Vec<Value> = c
        .cases
        .iter()
        .map(|rc| {
            let steps: Vec<Value> = rc
                .steps
                .iter()
                .map(|s| {
                    json!({
                        "target_id": s.target_id,
                        "top1_id": s.top1_id,
                        "target_nll": s.target_nll,
                        "top_k": s.top_k,
                    })
                })
                .collect();
            json!({
                "id": rc.id,
                "domain": rc.domain,
                "prompt_ids": rc.prompt_ids,
                "cont_ids": rc.cont_ids,
                "steps": steps,
            })
        })
        .collect();
    json!({
        "suite_hash": c.suite_hash,
        "v1_pack": c.v1_pack,
        "cases": cases,
    })
}

fn cache_from_json(v: &Value) -> Result<RefCache, String> {
    let suite_hash = v["suite_hash"]
        .as_str()
        .ok_or("bad cache suite_hash")?
        .to_string();
    let v1_pack = v["v1_pack"]
        .as_str()
        .ok_or("bad cache v1_pack")?
        .to_string();
    let arr = v["cases"].as_array().ok_or("bad cache cases")?;
    let mut cases = Vec::with_capacity(arr.len());
    for item in arr {
        let prompt_ids = item["prompt_ids"]
            .as_array()
            .ok_or("bad prompt_ids")?
            .iter()
            .map(|x| x.as_u64().ok_or("bad u32").map(|n| n as u32))
            .collect::<Result<Vec<_>, _>>()?;
        let cont_ids = item["cont_ids"]
            .as_array()
            .ok_or("bad cont_ids")?
            .iter()
            .map(|x| x.as_u64().ok_or("bad u32").map(|n| n as u32))
            .collect::<Result<Vec<_>, _>>()?;
        let steps_arr = item["steps"].as_array().ok_or("bad steps")?;
        let mut steps = Vec::with_capacity(steps_arr.len());
        for s in steps_arr {
            let top_k_arr = s["top_k"].as_array().ok_or("bad top_k")?;
            let mut top_k = Vec::with_capacity(top_k_arr.len());
            for tk in top_k_arr {
                let a = tk.as_array().ok_or("bad top_k tuple")?;
                top_k.push((
                    a[0].as_u64().ok_or("bad id")? as u32,
                    a[1].as_f64().ok_or("bad p")? as f32,
                    a[2].as_f64().ok_or("bad lp")? as f32,
                ));
            }
            steps.push(RefStep {
                target_id: s["target_id"].as_u64().ok_or("bad target_id")? as u32,
                top1_id: s["top1_id"].as_u64().ok_or("bad top1_id")? as u32,
                target_nll: s["target_nll"].as_f64().ok_or("bad target_nll")? as f32,
                top_k,
            });
        }
        cases.push(RefCase {
            id: item["id"].as_str().ok_or("bad id")?.to_string(),
            domain: item["domain"].as_str().ok_or("bad domain")?.to_string(),
            prompt_ids,
            cont_ids,
            steps,
        });
    }
    Ok(RefCache {
        suite_hash,
        v1_pack,
        cases,
    })
}

fn task_cache_to_json(c: &TaskRefCache) -> Value {
    let results: Vec<Value> = c
        .results
        .iter()
        .map(|r| {
            json!({
                "id": r.id,
                "category": r.category,
                "passed": r.passed,
                "output": r.output,
            })
        })
        .collect();
    json!({
        "suite_hash": c.suite_hash,
        "v1_pack": c.v1_pack,
        "results": results,
    })
}

fn task_cache_from_json(v: &Value) -> Result<TaskRefCache, String> {
    let suite_hash = v["suite_hash"]
        .as_str()
        .ok_or("bad task cache suite_hash")?
        .to_string();
    let v1_pack = v["v1_pack"]
        .as_str()
        .ok_or("bad task cache v1_pack")?
        .to_string();
    let arr = v["results"].as_array().ok_or("bad task cache results")?;
    let mut results = Vec::with_capacity(arr.len());
    for item in arr {
        results.push(TaskResult {
            id: item["id"].as_str().ok_or("bad id")?.to_string(),
            category: item["category"].as_str().ok_or("bad category")?.to_string(),
            passed: item["passed"].as_bool().ok_or("bad passed")?,
            output: item["output"].as_str().ok_or("bad output")?.to_string(),
        });
    }
    Ok(TaskRefCache {
        suite_hash,
        v1_pack,
        results,
    })
}

fn log_softmax_and_topk(logits: &[f32], k: usize) -> (Vec<f32>, u32, Vec<(u32, f32, f32)>) {
    let mut max_v = f32::NEG_INFINITY;
    let mut top1_id = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_v {
            max_v = v;
            top1_id = i as u32;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v - max_v) as f64).exp();
    }
    let log_z = max_v as f64 + sum_exp.ln();
    let log_probs: Vec<f32> = logits.iter().map(|&v| (v as f64 - log_z) as f32).collect();

    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    let mut min_in_top = f32::NEG_INFINITY;
    for (i, &lp) in log_probs.iter().enumerate() {
        if top.len() < k || lp > min_in_top {
            top.push((i as u32, lp));
            top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            if top.len() > k {
                top.truncate(k);
            }
            min_in_top = top.last().unwrap().1;
        }
    }
    let top_k: Vec<(u32, f32, f32)> = top
        .into_iter()
        .map(|(id, lp)| (id, (lp as f64).exp() as f32, lp))
        .collect();
    (log_probs, top1_id, top_k)
}

fn load_engine(pack: &Path, tokenizer: &Path) -> Result<Engine, String> {
    let opts = EngineOpts {
        max_seq_len: 8192,
        kv_mode: KvMode::Nvfp4,
        ..EngineOpts::default()
    };
    Engine::load(pack, Some(tokenizer), opts).map_err(|e| format!("load {}: {e}", pack.display()))
}

fn encode_chat_prompt_no_think(eng: &Engine, user_prompt: &str) -> Result<Vec<u32>, String> {
    let tok = eng
        .tokenizer()
        .ok_or_else(|| "missing tokenizer".to_string())?;
    let im_start = tok
        .token_to_id("<|im_start|>")
        .ok_or("missing <|im_start|> token")?;
    let im_end = tok
        .token_to_id("<|im_end|>")
        .ok_or("missing <|im_end|> token")?;
    let think_open = tok.token_to_id("<think>");
    let think_close = tok.token_to_id("</think>");

    let mut ids = Vec::new();
    ids.push(im_start);
    ids.extend(
        tok.encode_ids(&format!("user\n{user_prompt}"))
            .map_err(|e| format!("encode user prompt: {e}"))?,
    );
    ids.push(im_end);
    ids.extend(
        tok.encode_ids("\n")
            .map_err(|e| format!("encode newline: {e}"))?,
    );
    ids.push(im_start);
    ids.extend(
        tok.encode_ids("assistant\n")
            .map_err(|e| format!("encode assistant header: {e}"))?,
    );
    if let (Some(to), Some(tc)) = (think_open, think_close) {
        ids.push(to);
        ids.push(tc);
    }
    Ok(ids)
}

fn normalize_exact(s: &str) -> String {
    let trimmed = s.trim();
    let stripped = trimmed
        .trim_matches(|c: char| matches!(c, '\x60' | '"' | '\'' | '*' | '.'))
        .trim();
    stripped.to_ascii_lowercase()
}

fn check_exact(output: &str, expected: &str) -> bool {
    let exp = normalize_exact(expected);
    if normalize_exact(output) == exp {
        return true;
    }
    let lines: Vec<&str> = output
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if let Some(&first) = lines.first()
        && normalize_exact(first) == exp
    {
        return true;
    }
    if let Some(&last) = lines.last()
        && normalize_exact(last) == exp
    {
        return true;
    }
    false
}

fn extract_python_code(output: &str) -> String {
    let fence = "\x60\x60\x60";
    if let Some(start) = output.find(fence) {
        let after = &output[start + 3..];
        let body_start = after.find('\n').map(|i| i + 1).unwrap_or(0);
        let body = &after[body_start..];
        if let Some(end) = body.find(fence) {
            return body[..end].trim().to_string();
        }
        return body.trim().to_string();
    }
    output.trim().to_string()
}

fn check_python_assert(output: &str, asserts: &[String]) -> bool {
    let code = extract_python_code(output);
    let script = format!("{code}\n\n{}\n", asserts.join("\n"));
    match Command::new("python3").arg("-c").arg(&script).output() {
        Ok(out) => out.status.success(),
        Err(_) => false,
    }
}

fn run_tasks_on_engine(
    eng: &mut Engine,
    tasks: &[AccuracyTask],
    label: &str,
) -> Result<Vec<TaskResult>, String> {
    let mut out = Vec::with_capacity(tasks.len());
    let mut hooks = HookBus::disabled();
    for task in tasks {
        let prompt_ids = encode_chat_prompt_no_think(eng, &task.prompt)?;
        let gen_opts = GenerateOpts {
            max_tokens: task.max_tokens,
            stop_on_eos: true,
            record_routed_experts: false,
            sampling: None,
        };
        let generated = eng
            .generate(&prompt_ids, gen_opts, &mut hooks)
            .map_err(|e| format!("{label} task {}: {e}", task.id))?;
        let text = eng
            .tokenizer()
            .ok_or("missing tokenizer")?
            .decode_ids(&generated.token_ids)
            .map_err(|e| format!("decode {}: {e}", task.id))?;
        let passed = match &task.check {
            TaskCheck::Exact(exp) => check_exact(&text, exp),
            TaskCheck::PythonAssert(asserts) => check_python_assert(&text, asserts),
        };
        if std::env::var("PHONON_QUALITY_VERBOSE").is_ok() {
            let preview = text.replace('\n', "\\n");
            let preview: String = preview.chars().take(80).collect();
            eprintln!(
                "  [{label}] {:<14} ({:<10}) {} | {:?}",
                task.id,
                task.category,
                if passed { "PASS" } else { "FAIL" },
                preview
            );
        }
        out.push(TaskResult {
            id: task.id.clone(),
            category: task.category.clone(),
            passed,
            output: text,
        });
    }
    Ok(out)
}

fn run_v1_reference_on_engine(
    eng: &mut Engine,
    suite: &[QualityCase],
    suite_hash: &str,
    v1_pack: &Path,
) -> Result<RefCache, String> {
    let mut ref_cases = Vec::with_capacity(suite.len());

    let encoded: Vec<(Vec<u32>, Vec<u32>)> = {
        let tok = eng
            .tokenizer()
            .ok_or_else(|| "missing tokenizer".to_string())?;
        let mut out = Vec::with_capacity(suite.len());
        for c in suite {
            let prompt_ids = tok
                .encode_ids(&c.prompt)
                .map_err(|e| format!("encode prompt {}: {e}", c.id))?;
            let full_text = format!("{}{}", c.prompt, c.continuation);
            let full_ids = tok
                .encode_ids(&full_text)
                .map_err(|e| format!("encode full {}: {e}", c.id))?;
            let cont_ids: Vec<u32> = if full_ids.len() > prompt_ids.len()
                && full_ids[..prompt_ids.len()] == prompt_ids[..]
            {
                full_ids[prompt_ids.len()..].to_vec()
            } else {
                tok.encode_ids(&c.continuation)
                    .map_err(|e| format!("encode cont {}: {e}", c.id))?
            };
            out.push((prompt_ids, cont_ids));
        }
        out
    };

    for (c, (prompt_ids, cont_ids)) in suite.iter().zip(encoded) {
        eng.reset_state();
        let mut last_logits = Vec::new();
        for chunk in prompt_ids.chunks(eng.prefill_chunk_size()) {
            last_logits = eng
                .forward_logits(chunk)
                .map_err(|e| format!("v1 prefill {}: {e}", c.id))?;
        }

        let mut steps = Vec::with_capacity(cont_ids.len());
        for (si, &target_id) in cont_ids.iter().enumerate() {
            let (lps, top1_id, top_k) = log_softmax_and_topk(&last_logits, TOP_K_REF);
            let target_nll = -lps[target_id as usize];
            steps.push(RefStep {
                target_id,
                top1_id,
                target_nll,
                top_k,
            });
            if si + 1 < cont_ids.len() {
                last_logits = eng
                    .forward_logits(&[target_id])
                    .map_err(|e| format!("v1 decode {} step {si}: {e}", c.id))?;
            }
        }
        ref_cases.push(RefCase {
            id: c.id.clone(),
            domain: c.domain.clone(),
            prompt_ids,
            cont_ids,
            steps,
        });
    }

    Ok(RefCache {
        suite_hash: suite_hash.to_string(),
        v1_pack: v1_pack.display().to_string(),
        cases: ref_cases,
    })
}

#[derive(Default)]
struct DomainStats {
    tokens: usize,
    top1_hits: usize,
    kld_sum: f64,
    nll_v1_sum: f64,
    nll_v2_sum: f64,
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut v1_pack = PathBuf::from("models/packs/qwen4-35b-a3b-nvfp4.phonon");
    let mut v2_pack = PathBuf::from("models/packs/qwen4-35b-a3b-nvfp4-v2.phonon");
    let mut tokenizer: Option<PathBuf> = None;
    let mut suite_path = PathBuf::from("tests/quality/prompts.json");
    let mut ref_cache_path = PathBuf::from("target/quality-v1-ref.json");
    let mut tasks_path = PathBuf::from("tests/quality/tasks.json");
    let mut tasks_cache_path = PathBuf::from("target/quality-v1-tasks.json");
    let mut rebuild_ref = false;
    let mut run_q1 = true;
    let mut run_q2 = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--v1" => {
                i += 1;
                v1_pack = PathBuf::from(args.get(i).ok_or("--v1 needs path")?);
            }
            "--v2" => {
                i += 1;
                v2_pack = PathBuf::from(args.get(i).ok_or("--v2 needs path")?);
            }
            "--tokenizer" => {
                i += 1;
                tokenizer = Some(PathBuf::from(args.get(i).ok_or("--tokenizer needs dir")?));
            }
            "--suite" => {
                i += 1;
                suite_path = PathBuf::from(args.get(i).ok_or("--suite needs path")?);
            }
            "--ref-cache" => {
                i += 1;
                ref_cache_path = PathBuf::from(args.get(i).ok_or("--ref-cache needs path")?);
            }
            "--tasks" => {
                i += 1;
                tasks_path = PathBuf::from(args.get(i).ok_or("--tasks needs path")?);
            }
            "--tasks-cache" => {
                i += 1;
                tasks_cache_path = PathBuf::from(args.get(i).ok_or("--tasks-cache needs path")?);
            }
            "--rebuild-ref" => {
                rebuild_ref = true;
            }
            "--skip-tasks" => {
                run_q2 = false;
            }
            "--tasks-only" => {
                run_q1 = false;
                run_q2 = true;
            }
            other => return Err(format!("unknown flag for xtask quality: {other}")),
        }
        i += 1;
    }

    let t0 = Instant::now();

    let (suite, suite_hash, mut ref_cache) = if run_q1 {
        let suite_bytes = std::fs::read(&suite_path)
            .map_err(|e| format!("read suite {}: {e}", suite_path.display()))?;
        let suite_hash = fnv1a_hex(&suite_bytes);
        let suite = parse_suite(&suite_bytes)?;
        let cached = if !rebuild_ref && ref_cache_path.is_file() {
            let bytes = std::fs::read(&ref_cache_path).map_err(|e| e.to_string())?;
            let val: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            let c = cache_from_json(&val)?;
            if c.suite_hash == suite_hash {
                eprintln!(
                    "quality: loaded cached v1 Q1 reference ({} cases) from {}",
                    c.cases.len(),
                    ref_cache_path.display()
                );
                Some(c)
            } else {
                None
            }
        } else {
            None
        };
        (Some(suite), Some(suite_hash), cached)
    } else {
        (None, None, None)
    };

    let (tasks, tasks_hash, mut tasks_ref_cache) = if run_q2 {
        let tasks_bytes = std::fs::read(&tasks_path)
            .map_err(|e| format!("read tasks {}: {e}", tasks_path.display()))?;
        let tasks_hash = fnv1a_hex(&tasks_bytes);
        let tasks = parse_tasks(&tasks_bytes)?;
        let cached = if !rebuild_ref && tasks_cache_path.is_file() {
            let bytes = std::fs::read(&tasks_cache_path).map_err(|e| e.to_string())?;
            let val: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            let c = task_cache_from_json(&val)?;
            if c.suite_hash == tasks_hash {
                eprintln!(
                    "quality: loaded cached v1 Q2 task reference ({} tasks) from {}",
                    c.results.len(),
                    tasks_cache_path.display()
                );
                Some(c)
            } else {
                None
            }
        } else {
            None
        };
        (Some(tasks), Some(tasks_hash), cached)
    } else {
        (None, None, None)
    };

    let tokenizer =
        match phonon_engine::tokenizer::resolve_tokenizer_dir(tokenizer.as_deref(), &v2_pack) {
            Ok(dir) => dir,
            Err(e) if tokenizer.is_none() => {
                let dev_default = PathBuf::from("models/source/nvfp4-official/tokenizer-compat");
                if dev_default.join("tokenizer.json").is_file() {
                    dev_default
                } else {
                    return Err(e);
                }
            }
            Err(e) => return Err(e),
        };

    if (run_q1 && ref_cache.is_none()) || (run_q2 && tasks_ref_cache.is_none()) {
        eprintln!(
            "quality: loading v1 reference pack {}...",
            v1_pack.display()
        );
        let mut eng1 = load_engine(&v1_pack, &tokenizer)?;
        if run_q1 && ref_cache.is_none() {
            let s = suite.as_ref().unwrap();
            let h = suite_hash.as_ref().unwrap();
            eprintln!("quality: capturing v1 Q1 reference on {} cases...", s.len());
            let c = run_v1_reference_on_engine(&mut eng1, s, h, &v1_pack)?;
            if let Some(p) = ref_cache_path.parent() {
                let _ = std::fs::create_dir_all(p);
            }
            std::fs::write(
                &ref_cache_path,
                serde_json::to_vec(&cache_to_json(&c)).unwrap(),
            )
            .map_err(|e| e.to_string())?;
            ref_cache = Some(c);
        }
        if run_q2 && tasks_ref_cache.is_none() {
            let ts = tasks.as_ref().unwrap();
            let h = tasks_hash.as_ref().unwrap();
            eprintln!(
                "quality: capturing v1 Q2 task accuracy on {} tasks...",
                ts.len()
            );
            let results = run_tasks_on_engine(&mut eng1, ts, "v1")?;
            let c = TaskRefCache {
                suite_hash: h.clone(),
                v1_pack: v1_pack.display().to_string(),
                results,
            };
            if let Some(p) = tasks_cache_path.parent() {
                let _ = std::fs::create_dir_all(p);
            }
            std::fs::write(
                &tasks_cache_path,
                serde_json::to_vec_pretty(&task_cache_to_json(&c)).unwrap(),
            )
            .map_err(|e| e.to_string())?;
            tasks_ref_cache = Some(c);
        }
        drop(eng1);
    }

    eprintln!("quality: evaluating v2 pack {}...", v2_pack.display());
    let mut eng2 = load_engine(&v2_pack, &tokenizer)?;

    let mut q1_pass = true;
    if let Some(ref_cache) = ref_cache {
        let t_q1 = Instant::now();
        let mut by_domain: BTreeMap<String, DomainStats> = BTreeMap::new();
        let mut total = DomainStats::default();

        for rc in &ref_cache.cases {
            eng2.reset_state();
            let mut last_logits = Vec::new();
            for chunk in rc.prompt_ids.chunks(eng2.prefill_chunk_size()) {
                last_logits = eng2
                    .forward_logits(chunk)
                    .map_err(|e| format!("v2 prefill {}: {e}", rc.id))?;
            }
            let dstats = by_domain.entry(rc.domain.clone()).or_default();

            let mut c_kld = 0.0f64;
            let mut c_hits = 0usize;
            for (si, rstep) in rc.steps.iter().enumerate() {
                let (lps2, top1_v2, _) = log_softmax_and_topk(&last_logits, 1);
                let target_nll_v2 = -lps2[rstep.target_id as usize] as f64;
                let top1_ok = top1_v2 == rstep.top1_id;

                let mut mass1 = 0.0f64;
                let mut mass2 = 0.0f64;
                for &(id, p1, _) in &rstep.top_k {
                    mass1 += p1 as f64;
                    mass2 += (lps2[id as usize] as f64).exp();
                }
                let mut kl = 0.0f64;
                for &(id, p1, lp1) in &rstep.top_k {
                    let p1f = p1 as f64;
                    if p1f > 0.0 {
                        kl += p1f * (lp1 as f64 - lps2[id as usize] as f64);
                    }
                }
                let tail1 = (1.0 - mass1).max(0.0);
                let tail2 = (1.0 - mass2).max(1e-12);
                if tail1 > 1e-12 {
                    kl += tail1 * (tail1.ln() - tail2.ln());
                }
                if kl < 0.0 {
                    kl = 0.0;
                }

                for st in [&mut *dstats, &mut total] {
                    st.tokens += 1;
                    if top1_ok {
                        st.top1_hits += 1;
                    }
                    st.kld_sum += kl;
                    st.nll_v1_sum += rstep.target_nll as f64;
                    st.nll_v2_sum += target_nll_v2;
                }

                c_kld += kl;
                if top1_ok {
                    c_hits += 1;
                }
                if si + 1 < rc.cont_ids.len() {
                    last_logits = eng2
                        .forward_logits(&[rstep.target_id])
                        .map_err(|e| format!("v2 decode {} step {si}: {e}", rc.id))?;
                }
            }
            if std::env::var("PHONON_QUALITY_VERBOSE").is_ok() {
                let n = rc.steps.len().max(1);
                eprintln!(
                    "  case {:<10} ({:<12}) prompt={:>3} cont={:>3} | kld={:.5} top1={:.1}%",
                    rc.id,
                    rc.domain,
                    rc.prompt_ids.len(),
                    rc.steps.len(),
                    c_kld / (n as f64),
                    100.0 * (c_hits as f64) / (n as f64)
                );
            }
        }

        let mean_kld = total.kld_sum / (total.tokens as f64);
        let top1_pct = 100.0 * (total.top1_hits as f64) / (total.tokens as f64);
        let ppl_v1 = (total.nll_v1_sum / (total.tokens as f64)).exp();
        let ppl_v2 = (total.nll_v2_sum / (total.tokens as f64)).exp();
        let ppl_ratio = ppl_v2 / ppl_v1;

        println!("=== PHONON GATE Q1 QUALITY REPORT (v2 vs local v1) ===");
        println!(
            "Scored {} tokens across {} cases in {:.1}s",
            total.tokens,
            ref_cache.cases.len(),
            t_q1.elapsed().as_secs_f64()
        );
        println!(
            "{:<14} {:>7} {:>10} {:>10} {:>10}",
            "Domain", "Tokens", "Mean KLD", "Top-1 %", "PPL ratio"
        );
        for (dom, st) in &by_domain {
            let dk = st.kld_sum / (st.tokens as f64);
            let dt = 100.0 * (st.top1_hits as f64) / (st.tokens as f64);
            let dp = ((st.nll_v2_sum - st.nll_v1_sum) / (st.tokens as f64)).exp();
            println!(
                "{:<14} {:>7} {:>10.5} {:>9.2}% {:>10.5}",
                dom, st.tokens, dk, dt, dp
            );
        }
        println!(
            "{:<14} {:>7} {:>10.5} {:>9.2}% {:>10.5} (PPL v1={:.4}, v2={:.4})",
            "OVERALL", total.tokens, mean_kld, top1_pct, ppl_ratio, ppl_v1, ppl_v2
        );

        let pass_kld = mean_kld <= Q1_MAX_KLD;
        let pass_top1 = top1_pct >= Q1_MIN_TOP1_PCT;
        let pass_ppl = ppl_ratio <= Q1_MAX_PPL_RATIO;
        println!(
            "Q1 KLD       : {:.5} (limit <= {:.3}) -> {}",
            mean_kld,
            Q1_MAX_KLD,
            if pass_kld { "PASS" } else { "FAIL" }
        );
        println!(
            "Q1 Top-1     : {:.2}% (limit >= {:.1}%) -> {}",
            top1_pct,
            Q1_MIN_TOP1_PCT,
            if pass_top1 { "PASS" } else { "FAIL" }
        );
        println!(
            "Q1 PPL ratio : {:.5} (limit <= {:.3}) -> {}",
            ppl_ratio,
            Q1_MAX_PPL_RATIO,
            if pass_ppl { "PASS" } else { "FAIL" }
        );
        q1_pass = pass_kld && pass_top1 && pass_ppl;
        println!("OVERALL GATE Q1: {}", if q1_pass { "PASS" } else { "FAIL" });
    }

    let mut q2_pass = true;
    if let (Some(tasks), Some(v1_tasks)) = (tasks, tasks_ref_cache) {
        let t_q2 = Instant::now();
        let v2_results = run_tasks_on_engine(&mut eng2, &tasks, "v2")?;

        let mut by_cat: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
        let mut v1_total = 0usize;
        let mut v2_total = 0usize;
        let mut diffs = Vec::new();

        for (r1, r2) in v1_tasks.results.iter().zip(v2_results.iter()) {
            let entry = by_cat.entry(r1.category.clone()).or_insert((0, 0, 0));
            entry.0 += 1;
            if r1.passed {
                entry.1 += 1;
                v1_total += 1;
            }
            if r2.passed {
                entry.2 += 1;
                v2_total += 1;
            }
            if r1.passed != r2.passed {
                diffs.push((
                    r1.id.clone(),
                    r1.passed,
                    r2.passed,
                    r1.output.clone(),
                    r2.output.clone(),
                ));
            }
        }

        let n = tasks.len();
        println!();
        println!("=== PHONON GATE Q2 GREEDY TASK ACCURACY (v2 vs local v1) ===");
        println!(
            "Evaluated {} greedy tasks in {:.1}s",
            n,
            t_q2.elapsed().as_secs_f64()
        );
        println!(
            "{:<14} {:>7} {:>10} {:>10} {:>8}",
            "Category", "Tasks", "v1 Pass", "v2 Pass", "Delta"
        );
        for (cat, (cnt, p1, p2)) in &by_cat {
            let delta = *p2 as isize - *p1 as isize;
            println!(
                "{:<14} {:>7} {:>6}/{:<3} {:>6}/{:<3} {:>+8}",
                cat, cnt, p1, cnt, p2, cnt, delta
            );
        }
        let total_delta = v2_total as isize - v1_total as isize;
        println!(
            "{:<14} {:>7} {:>6}/{:<3} {:>6}/{:<3} {:>+8} (v1={:.1}%, v2={:.1}%)",
            "OVERALL",
            n,
            v1_total,
            n,
            v2_total,
            n,
            total_delta,
            100.0 * (v1_total as f64) / (n as f64),
            100.0 * (v2_total as f64) / (n as f64)
        );
        if !diffs.is_empty() {
            println!("Task outcome differences (v1 vs v2):");
            for (id, p1, p2, o1, o2) in &diffs {
                let s1: String = o1.replace('\n', "\\n").chars().take(60).collect();
                let s2: String = o2.replace('\n', "\\n").chars().take(60).collect();
                println!(
                    "  {:<14} v1={} v2={} | v1={:?} | v2={:?}",
                    id,
                    if *p1 { "PASS" } else { "FAIL" },
                    if *p2 { "PASS" } else { "FAIL" },
                    s1,
                    s2
                );
            }
        }
        let min_required = v1_total.saturating_sub(Q2_MAX_DROP);
        q2_pass = v2_total >= min_required;
        println!(
            "Q2 Accuracy  : v2={}/{} vs v1={}/{} (limit >= {}/{}, max drop {}) -> {}",
            v2_total,
            n,
            v1_total,
            n,
            min_required,
            n,
            Q2_MAX_DROP,
            if q2_pass { "PASS" } else { "FAIL" }
        );
        println!("OVERALL GATE Q2: {}", if q2_pass { "PASS" } else { "FAIL" });
    }

    eprintln!("quality: total elapsed {:.1}s", t0.elapsed().as_secs_f64());

    if q1_pass && q2_pass {
        Ok(())
    } else if !q1_pass && !q2_pass {
        Err("Gate Q1 and Gate Q2 failed".into())
    } else if !q1_pass {
        Err("Gate Q1 failed".into())
    } else {
        Err("Gate Q2 failed".into())
    }
}
