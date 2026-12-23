//! Standard quality evaluation harnesses (cargo xtask eval, cargo xtask golden-g24).
//!
//! Pre-registered thresholds (docs/TESTING.md):
//!   - GSM8K-500: paired accuracy delta >= -3.0 pp vs v2.0.0 baseline on the same card
//!   - MMLU-1140: paired accuracy delta >= -2.0 pp vs v2.0.0 baseline on the same card
//!   - G-24 golden: teacher-forced top-1 >= 93.0% overall, >= 90.0% per domain,
//!     median first-divergence position >= 16 tokens

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use phonon_engine::engine::{Engine, EngineOpts};
use phonon_engine::loader::KvMode;
use serde_json::{Value, json};

pub const GATE_GSM8K_MIN_DELTA_PP: f64 = -3.0;
pub const GATE_MMLU_MIN_DELTA_PP: f64 = -2.0;
pub const GATE_G24_MIN_OVERALL_TOP1_PCT: f64 = 93.0;
pub const GATE_G24_MIN_DOMAIN_TOP1_PCT: f64 = 90.0;
pub const GATE_G24_MIN_MEDIAN_FIRST_DIV: f64 = 16.0;

#[derive(Debug, Clone)]
struct Gsm8kItem {
    id: String,
    question: String,
    gold: String,
}

#[derive(Debug, Clone)]
struct MmluItem {
    id: String,
    subject: String,
    prompt: String,
    gold_idx: usize,
}

#[derive(Debug, Clone)]
pub struct G24Summary {
    pub overall_top1_pct: f64,
    pub mean_kld: f64,
    pub median_first_div: f64,
    pub per_domain_top1_pct: BTreeMap<String, f64>,
    pub passed: bool,
    pub failures: Vec<String>,
}

fn default_cache_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".cache/phonon/eval")
    } else {
        PathBuf::from("/tmp/phonon-eval-cache")
    }
}

fn ensure_datasets(repo_root: &Path, cache_dir: &Path, suite: &str) -> Result<(), String> {
    let need_gsm =
        (suite == "gsm8k500" || suite == "all") && !cache_dir.join("gsm8k-500.jsonl").exists();
    let need_mmlu =
        (suite == "mmlu1140" || suite == "all") && !cache_dir.join("mmlu-1140.jsonl").exists();
    if !need_gsm && !need_mmlu {
        return Ok(());
    }
    let script = repo_root.join("scripts/prepare_eval_datasets.py");
    let status = Command::new("python3")
        .arg(&script)
        .arg("--cache-dir")
        .arg(cache_dir)
        .arg("--suite")
        .arg(suite)
        .status()
        .map_err(|e| format!("failed to run {}: {e}", script.display()))?;
    if !status.success() {
        return Err(format!("prepare_eval_datasets.py exited with {status}"));
    }
    Ok(())
}

fn load_gsm8k(path: &Path) -> Result<Vec<Gsm8kItem>, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut items = Vec::new();
    for (idx, line) in BufReader::new(f).lines().enumerate() {
        let line = line.map_err(|e| format!("read line {idx}: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Value =
            serde_json::from_str(&line).map_err(|e| format!("parse gsm8k line {idx}: {e}"))?;
        items.push(Gsm8kItem {
            id: v["id"].as_str().unwrap_or("").to_string(),
            question: v["question"].as_str().unwrap_or("").to_string(),
            gold: v["gold"].as_str().unwrap_or("").to_string(),
        });
    }
    Ok(items)
}

fn load_mmlu(path: &Path) -> Result<Vec<MmluItem>, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut items = Vec::new();
    for (idx, line) in BufReader::new(f).lines().enumerate() {
        let line = line.map_err(|e| format!("read line {idx}: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Value =
            serde_json::from_str(&line).map_err(|e| format!("parse mmlu line {idx}: {e}"))?;
        items.push(MmluItem {
            id: v["id"].as_str().unwrap_or("").to_string(),
            subject: v["subject"].as_str().unwrap_or("").to_string(),
            prompt: v["prompt"].as_str().unwrap_or("").to_string(),
            gold_idx: v["gold_idx"].as_u64().unwrap_or(0) as usize,
        });
    }
    Ok(items)
}

/// Deterministic final-number extractor for GSM8K outputs.
/// Priority: (1) #### <num>, (2) \boxed{<num>}, (3) last numeric token in text.
pub fn extract_gsm8k_number(text: &str) -> Option<String> {
    if let Some(pos) = text.rfind("####")
        && let Some(num) = first_number_in(&text[pos + 4..])
    {
        return Some(num);
    }
    if let Some(pos) = text.rfind("\\boxed{") {
        let rest = &text[pos + 7..];
        let inner = rest.split('}').next().unwrap_or(rest);
        if let Some(num) = last_number_in(inner) {
            return Some(num);
        }
    }
    last_number_in(text)
}

fn clean_numeric_token(raw: &str) -> Option<String> {
    let stripped = raw.replace(',', "");
    let s = stripped.trim_end_matches('.');
    if s.is_empty() || s == "-" || s == "+" {
        return None;
    }
    let val: f64 = s.parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    if (val - val.round()).abs() < 1e-9 && val.abs() < 1e15 {
        Some(format!("{}", val.round() as i64))
    } else {
        Some(format!("{val}"))
    }
}

fn extract_all_numbers(s: &str) -> Vec<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        let is_sign = (c == b'-' || c == b'+')
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_digit()
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric());
        if c.is_ascii_digit() || is_sign {
            let start = i;
            i += 1;
            let mut saw_dot = false;
            while i < bytes.len() {
                let b = bytes[i];
                if b.is_ascii_digit() || b == b',' {
                    i += 1;
                } else if b == b'.'
                    && !saw_dot
                    && i + 1 < bytes.len()
                    && bytes[i + 1].is_ascii_digit()
                {
                    saw_dot = true;
                    i += 1;
                } else {
                    break;
                }
            }
            if let Some(n) = clean_numeric_token(&s[start..i]) {
                out.push(n);
            }
        } else {
            i += 1;
        }
    }
    out
}

fn first_number_in(s: &str) -> Option<String> {
    extract_all_numbers(s).into_iter().next()
}

fn last_number_in(s: &str) -> Option<String> {
    extract_all_numbers(s).into_iter().last()
}

pub fn gsm8k_matches(predicted: Option<&str>, gold: &str) -> bool {
    let Some(p) = predicted else {
        return false;
    };
    let g = clean_numeric_token(gold).unwrap_or_else(|| gold.trim().to_string());
    p == g
}

fn pick_free_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind port: {e}"))?;
    Ok(listener
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?
        .port())
}

fn http_request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(u16, String), String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| format!("connect 127.0.0.1:{port}: {e}"))?;
    stream.set_read_timeout(Some(Duration::from_secs(300))).ok();
    stream.set_write_timeout(Some(Duration::from_secs(30))).ok();
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write req: {e}"))?;
    let mut resp = String::new();
    stream
        .read_to_string(&mut resp)
        .map_err(|e| format!("read resp: {e}"))?;
    let (head, body_part) = resp
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .ok_or_else(|| format!("bad HTTP status line: {head}"))?;
    let decoded = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked(body_part)?
    } else {
        body_part.to_string()
    };
    Ok((status, decoded))
}

fn decode_chunked(raw: &str) -> Result<String, String> {
    let mut out = String::new();
    let mut rest = raw;
    while let Some((len_line, after)) = rest.split_once("\r\n") {
        let hex = len_line.split(';').next().unwrap_or("").trim();
        let n = usize::from_str_radix(hex, 16).map_err(|e| format!("chunked hex '{hex}': {e}"))?;
        if n == 0 {
            break;
        }
        if after.len() < n {
            return Err("truncated chunked response".into());
        }
        out.push_str(&after[..n]);
        rest = after[n..].strip_prefix("\r\n").unwrap_or(&after[n..]);
    }
    Ok(out)
}

struct ServerGuard {
    child: Child,
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start_eval_server(
    repo_root: &Path,
    bin: &Path,
    model: &Path,
    tokenizer: &Path,
    port: u16,
    concurrency: usize,
) -> Result<(ServerGuard, PathBuf), String> {
    let log_dir = std::env::var("PHONON_SERVER_LOG_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| repo_root.join("logs/server"));
    fs::create_dir_all(&log_dir).map_err(|e| format!("mkdir {}: {e}", log_dir.display()))?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let log_path = log_dir.join(format!("xtask-eval-gsm8k-{ts}-p{port}.log"));
    let log_file =
        File::create(&log_path).map_err(|e| format!("create {}: {e}", log_path.display()))?;
    let log_err = log_file
        .try_clone()
        .map_err(|e| format!("clone log file: {e}"))?;

    if let Ok(manifest) = std::env::var("PHONON_SERVER_LOG_MANIFEST")
        && let Ok(mut mf) = OpenOptions::new().create(true).append(true).open(manifest)
    {
        let _ = writeln!(mf, "{}", log_path.display());
    }

    let child = Command::new(bin)
        .args([
            "serve",
            "--model",
            model.to_str().ok_or("non-utf8 model path")?,
            "--tokenizer",
            tokenizer.to_str().ok_or("non-utf8 tokenizer path")?,
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--context",
            "8192",
            "--kv-cache",
            "nvfp4",
            "--thinking",
            "off",
            "--max-running",
            &concurrency.to_string(),
        ])
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err))
        .spawn()
        .map_err(|e| format!("spawn {}: {e}", bin.display()))?;

    let mut guard = ServerGuard { child };
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(180) {
        if let Ok(Some(st)) = guard.child.try_wait() {
            return Err(format!(
                "phonon serve exited early ({st}); see {}",
                log_path.display()
            ));
        }
        if let Ok((200, _)) = http_request(port, "GET", "/health", None) {
            return Ok((guard, log_path));
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    Err(format!(
        "timed out waiting for phonon serve on port {port}; see {}",
        log_path.display()
    ))
}

fn run_gsm8k500(
    repo_root: &Path,
    bin: &Path,
    model: &Path,
    tokenizer: &Path,
    items: &[Gsm8kItem],
    concurrency: usize,
) -> Result<Value, String> {
    let port = pick_free_port()?;
    let (_guard, log_path) =
        start_eval_server(repo_root, bin, model, tokenizer, port, concurrency)?;
    eprintln!(
        "[eval/gsm8k500] server ready on 127.0.0.1:{port} (c={concurrency}, log={})",
        log_path.display()
    );

    let t0 = Instant::now();
    let next_idx = Arc::new(Mutex::new(0usize));
    let results: Arc<Mutex<Vec<Option<Value>>>> = Arc::new(Mutex::new(vec![None; items.len()]));
    let error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

    std::thread::scope(|s| {
        for _ in 0..concurrency.max(1) {
            let next_idx = Arc::clone(&next_idx);
            let results = Arc::clone(&results);
            let error = Arc::clone(&error);
            s.spawn(move || {
                loop {
                    if error.lock().unwrap().is_some() {
                        break;
                    }
                    let idx = {
                        let mut g = next_idx.lock().unwrap();
                        if *g >= items.len() {
                            break;
                        }
                        let cur = *g;
                        *g += 1;
                        cur
                    };
                    let item = &items[idx];
                    let prompt = format!(
                        "Solve the following math word problem step by step. End your response with #### <number> containing only the final numeric answer.\n\n{}",
                        item.question
                    );
                    let req = json!({
                        "model": "phonon",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": 384,
                        "stream": false
                    });
                    match http_request(port, "POST", "/v1/chat/completions", Some(&req.to_string())) {
                        Ok((200, body)) => match serde_json::from_str::<Value>(&body) {
                            Ok(v) => {
                                let text = v["choices"][0]["message"]["content"]
                                    .as_str()
                                    .unwrap_or("")
                                    .to_string();
                                let pred = extract_gsm8k_number(&text);
                                let ok = gsm8k_matches(pred.as_deref(), &item.gold);
                                results.lock().unwrap()[idx] = Some(json!({
                                    "id": item.id,
                                    "gold": item.gold,
                                    "pred": pred,
                                    "correct": ok,
                                }));
                                if (idx + 1).is_multiple_of(50) || idx + 1 == items.len() {
                                    eprintln!(
                                        "[eval/gsm8k500] {}/{} ({:.1}s)",
                                        idx + 1,
                                        items.len(),
                                        t0.elapsed().as_secs_f64()
                                    );
                                }
                            }
                            Err(e) => {
                                *error.lock().unwrap() = Some(format!("json parse item {}: {e}", item.id));
                                break;
                            }
                        },
                        Ok((code, body)) => {
                            *error.lock().unwrap() = Some(format!("HTTP {code} on {}: {body}", item.id));
                            break;
                        }
                        Err(e) => {
                            *error.lock().unwrap() = Some(format!("HTTP err on {}: {e}", item.id));
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = error.lock().unwrap().take() {
        return Err(err);
    }
    let recs: Vec<Value> = results
        .lock()
        .unwrap()
        .iter()
        .map(|o| o.clone().unwrap_or_else(|| json!({"correct": false})))
        .collect();
    let correct = recs
        .iter()
        .filter(|r| r["correct"].as_bool().unwrap_or(false))
        .count();
    let accuracy_pct = 100.0 * (correct as f64) / (items.len().max(1) as f64);
    Ok(json!({
        "n": items.len(),
        "correct": correct,
        "accuracy_pct": (accuracy_pct * 100.0).round() / 100.0,
        "wall_seconds": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        "items": recs,
    }))
}

fn run_mmlu1140(model: &Path, tokenizer: &Path, items: &[MmluItem]) -> Result<Value, String> {
    let t0 = Instant::now();
    let opts = EngineOpts {
        kv_mode: KvMode::Nvfp4,
        ..EngineOpts::default()
    };
    let mut eng =
        Engine::load(model, Some(tokenizer), opts).map_err(|e| format!("load engine: {e}"))?;

    let labels = [" A", " B", " C", " D"];
    let mut choice_ids = [0usize; 4];
    for (i, tok_str) in labels.iter().enumerate() {
        let ids = eng
            .tokenizer()
            .ok_or("missing tokenizer")?
            .encode_ids(tok_str)
            .map_err(|e| format!("encode '{tok_str}': {e}"))?;
        if ids.len() != 1 {
            return Err(format!(
                "expected single token for '{tok_str}', got {:?}",
                ids
            ));
        }
        choice_ids[i] = ids[0] as usize;
    }

    let mut per_subject: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut recs = Vec::with_capacity(items.len());
    let mut correct = 0usize;

    for (idx, item) in items.iter().enumerate() {
        let prompt_ids = eng
            .tokenizer()
            .ok_or("missing tokenizer")?
            .encode_ids(&item.prompt)
            .map_err(|e| format!("encode {}: {e}", item.id))?;
        eng.reset_state();
        let mut last_logits = Vec::new();
        for chunk in prompt_ids.chunks(eng.prefill_chunk_size()) {
            last_logits = eng
                .forward_logits(chunk)
                .map_err(|e| format!("forward {}: {e}", item.id))?;
        }
        let mut best_c = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (c, &tid) in choice_ids.iter().enumerate() {
            let v = last_logits.get(tid).copied().unwrap_or(f32::NEG_INFINITY);
            if v > best_v {
                best_v = v;
                best_c = c;
            }
        }
        let ok = best_c == item.gold_idx;
        if ok {
            correct += 1;
        }
        let entry = per_subject.entry(item.subject.clone()).or_insert((0, 0));
        entry.0 += usize::from(ok);
        entry.1 += 1;
        recs.push(json!({
            "id": item.id,
            "subject": item.subject,
            "gold_idx": item.gold_idx,
            "pred_idx": best_c,
            "correct": ok,
        }));
        if (idx + 1).is_multiple_of(100) || idx + 1 == items.len() {
            eprintln!(
                "[eval/mmlu1140] {}/{} acc={:.2}% ({:.1}s)",
                idx + 1,
                items.len(),
                100.0 * (correct as f64) / ((idx + 1) as f64),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    let accuracy_pct = 100.0 * (correct as f64) / (items.len().max(1) as f64);
    let subj_json: BTreeMap<String, Value> = per_subject
        .into_iter()
        .map(|(k, (c, n))| {
            (
                k,
                json!({
                    "correct": c,
                    "n": n,
                    "accuracy_pct": (10000.0 * (c as f64) / (n.max(1) as f64)).round() / 100.0
                }),
            )
        })
        .collect();

    Ok(json!({
        "n": items.len(),
        "correct": correct,
        "accuracy_pct": (accuracy_pct * 100.0).round() / 100.0,
        "wall_seconds": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        "by_subject": subj_json,
        "items": recs,
    }))
}

pub fn check_paired_delta(
    suite_name: &str,
    cand_acc: f64,
    base_acc: f64,
    min_delta_pp: f64,
) -> (f64, bool) {
    let delta = cand_acc - base_acc;
    let pass = delta >= min_delta_pp;
    let _ = suite_name;
    (delta, pass)
}

pub fn score_g24_prompts(per_prompt: &[(String, usize, usize, f64, usize)]) -> G24Summary {
    let mut total_match = 0usize;
    let mut total_steps = 0usize;
    let mut total_kld = 0.0f64;
    let mut first_divs = Vec::with_capacity(per_prompt.len());
    let mut by_dom: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    for (dom, m, n, kld, fd) in per_prompt {
        total_match += *m;
        total_steps += *n;
        total_kld += *kld;
        first_divs.push(*fd as f64);
        let e = by_dom.entry(dom.clone()).or_insert((0, 0));
        e.0 += *m;
        e.1 += *n;
    }

    first_divs.sort_by(|a, b| a.total_cmp(b));
    let median_first_div = if first_divs.is_empty() {
        0.0
    } else if first_divs.len().is_multiple_of(2) {
        let mid = first_divs.len() / 2;
        0.5 * (first_divs[mid - 1] + first_divs[mid])
    } else {
        first_divs[first_divs.len() / 2]
    };

    let overall_top1_pct = if total_steps == 0 {
        0.0
    } else {
        100.0 * (total_match as f64) / (total_steps as f64)
    };
    let mean_kld = if total_steps == 0 {
        0.0
    } else {
        total_kld / (total_steps as f64)
    };

    let mut per_domain_top1_pct = BTreeMap::new();
    let mut failures = Vec::new();
    if overall_top1_pct < GATE_G24_MIN_OVERALL_TOP1_PCT {
        failures.push(format!(
            "overall top-1 {:.2}% < {:.1}%",
            overall_top1_pct, GATE_G24_MIN_OVERALL_TOP1_PCT
        ));
    }
    for (dom, (m, n)) in by_dom {
        let pct = if n == 0 {
            0.0
        } else {
            100.0 * (m as f64) / (n as f64)
        };
        if pct < GATE_G24_MIN_DOMAIN_TOP1_PCT {
            failures.push(format!(
                "domain '{dom}' top-1 {:.2}% < {:.1}%",
                pct, GATE_G24_MIN_DOMAIN_TOP1_PCT
            ));
        }
        per_domain_top1_pct.insert(dom, pct);
    }
    if median_first_div < GATE_G24_MIN_MEDIAN_FIRST_DIV {
        failures.push(format!(
            "median first-divergence {:.1} < {:.1}",
            median_first_div, GATE_G24_MIN_MEDIAN_FIRST_DIV
        ));
    }

    G24Summary {
        overall_top1_pct,
        mean_kld,
        median_first_div,
        per_domain_top1_pct,
        passed: failures.is_empty(),
        failures,
    }
}

fn log_softmax_and_argmax(logits: &[f32]) -> (Vec<f32>, u32) {
    let mut max_v = f32::NEG_INFINITY;
    let mut argmax = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_v {
            max_v = v;
            argmax = i as u32;
        }
    }
    let mut sum = 0.0f64;
    for &v in logits {
        sum += ((v - max_v) as f64).exp();
    }
    let log_z = max_v as f64 + sum.ln();
    let lps = logits.iter().map(|&v| (v as f64 - log_z) as f32).collect();
    (lps, argmax)
}

pub fn run_eval(repo_root: &Path, args: &[String]) -> Result<(), String> {
    let mut model: Option<PathBuf> = None;
    let mut tokenizer: Option<PathBuf> = None;
    let mut suite = "all".to_string();
    let mut cache_dir = default_cache_dir();
    let mut out_path: Option<PathBuf> = None;
    let mut baseline_path: Option<PathBuf> = None;
    let mut concurrency: usize = 4;
    let mut phonon_bin = repo_root.join("bin/phonon");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model = Some(PathBuf::from(args.get(i).ok_or("--model needs a path")?));
            }
            "--tokenizer" => {
                i += 1;
                tokenizer = Some(PathBuf::from(
                    args.get(i).ok_or("--tokenizer needs a path")?,
                ));
            }
            "--suite" => {
                i += 1;
                suite = args
                    .get(i)
                    .ok_or("--suite needs gsm8k500|mmlu1140|all")?
                    .clone();
            }
            "--cache-dir" => {
                i += 1;
                cache_dir = PathBuf::from(args.get(i).ok_or("--cache-dir needs a path")?);
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("--out needs a path")?));
            }
            "--baseline" => {
                i += 1;
                baseline_path = Some(PathBuf::from(args.get(i).ok_or("--baseline needs a path")?));
            }
            "--concurrency" => {
                i += 1;
                concurrency = args
                    .get(i)
                    .ok_or("--concurrency needs an integer")?
                    .parse()
                    .map_err(|_| "invalid --concurrency")?;
            }
            "--bin" => {
                i += 1;
                phonon_bin = PathBuf::from(args.get(i).ok_or("--bin needs a path")?);
            }
            other => return Err(format!("unknown eval flag: {other}")),
        }
        i += 1;
    }

    if !matches!(suite.as_str(), "gsm8k500" | "mmlu1140" | "all") {
        return Err(format!(
            "invalid --suite '{suite}' (expected gsm8k500|mmlu1140|all)"
        ));
    }
    let model = model.ok_or("xtask eval requires --model <pack.phonon>")?;
    let tokenizer = phonon_engine::tokenizer::resolve_tokenizer_dir(tokenizer.as_deref(), &model)?;
    ensure_datasets(repo_root, &cache_dir, &suite)?;

    let mut report = serde_json::Map::new();
    report.insert("schema".into(), json!("phonon-eval/1"));
    report.insert("suite".into(), json!(suite));
    report.insert(
        "model_file".into(),
        json!(model.file_name().and_then(|s| s.to_str()).unwrap_or("")),
    );

    if suite == "mmlu1140" || suite == "all" {
        let items = load_mmlu(&cache_dir.join("mmlu-1140.jsonl"))?;
        let res = run_mmlu1140(&model, &tokenizer, &items)?;
        println!(
            "MMLU-1140: {}/{} = {:.2}% ({:.1}s)",
            res["correct"],
            res["n"],
            res["accuracy_pct"].as_f64().unwrap_or(0.0),
            res["wall_seconds"].as_f64().unwrap_or(0.0)
        );
        report.insert("mmlu1140".into(), res);
    }

    if suite == "gsm8k500" || suite == "all" {
        let items = load_gsm8k(&cache_dir.join("gsm8k-500.jsonl"))?;
        let res = run_gsm8k500(
            repo_root,
            &phonon_bin,
            &model,
            &tokenizer,
            &items,
            concurrency,
        )?;
        println!(
            "GSM8K-500: {}/{} = {:.2}% ({:.1}s)",
            res["correct"],
            res["n"],
            res["accuracy_pct"].as_f64().unwrap_or(0.0),
            res["wall_seconds"].as_f64().unwrap_or(0.0)
        );
        report.insert("gsm8k500".into(), res);
    }

    let mut gate_failed = false;
    if let Some(base_p) = baseline_path {
        let base: Value = serde_json::from_str(
            &fs::read_to_string(&base_p).map_err(|e| format!("read baseline: {e}"))?,
        )
        .map_err(|e| format!("parse baseline: {e}"))?;
        let mut deltas = serde_json::Map::new();
        if let (Some(c), Some(b)) = (
            report
                .get("gsm8k500")
                .and_then(|v| v["accuracy_pct"].as_f64()),
            base["gsm8k500"]["accuracy_pct"].as_f64(),
        ) {
            let (d, ok) = check_paired_delta("gsm8k500", c, b, GATE_GSM8K_MIN_DELTA_PP);
            println!(
                "GSM8K-500 delta vs baseline: {d:+.2} pp ({})",
                if ok { "PASS" } else { "FAIL" }
            );
            deltas.insert(
                "gsm8k500_delta_pp".into(),
                json!((d * 100.0).round() / 100.0),
            );
            deltas.insert("gsm8k500_pass".into(), json!(ok));
            if !ok {
                gate_failed = true;
            }
        }
        if let (Some(c), Some(b)) = (
            report
                .get("mmlu1140")
                .and_then(|v| v["accuracy_pct"].as_f64()),
            base["mmlu1140"]["accuracy_pct"].as_f64(),
        ) {
            let (d, ok) = check_paired_delta("mmlu1140", c, b, GATE_MMLU_MIN_DELTA_PP);
            println!(
                "MMLU-1140 delta vs baseline: {d:+.2} pp ({})",
                if ok { "PASS" } else { "FAIL" }
            );
            deltas.insert(
                "mmlu1140_delta_pp".into(),
                json!((d * 100.0).round() / 100.0),
            );
            deltas.insert("mmlu1140_pass".into(), json!(ok));
            if !ok {
                gate_failed = true;
            }
        }
        report.insert("paired_vs_baseline".into(), Value::Object(deltas));
    }

    if let Some(out) = out_path {
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent).ok();
        }
        let body = serde_json::to_string_pretty(&Value::Object(report))
            .map_err(|e| format!("serialize report: {e}"))?;
        fs::write(&out, format!("{body}\n"))
            .map_err(|e| format!("write {}: {e}", out.display()))?;
        println!("wrote {}", out.display());
    }

    if gate_failed {
        return Err("one or more paired eval gates failed".into());
    }
    Ok(())
}

pub fn run_golden_g24(args: &[String]) -> Result<(), String> {
    let mut trace_dir: Option<PathBuf> = None;
    let mut model: Option<PathBuf> = None;
    let mut tokenizer: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--trace" => {
                i += 1;
                trace_dir = Some(PathBuf::from(args.get(i).ok_or("--trace needs a dir")?));
            }
            "--model" => {
                i += 1;
                model = Some(PathBuf::from(args.get(i).ok_or("--model needs a path")?));
            }
            "--tokenizer" => {
                i += 1;
                tokenizer = Some(PathBuf::from(
                    args.get(i).ok_or("--tokenizer needs a path")?,
                ));
            }
            other => return Err(format!("unknown golden-g24 flag: {other}")),
        }
        i += 1;
    }

    let trace_dir = trace_dir.ok_or("golden-g24 requires --trace <dir>")?;
    let model = model.ok_or("golden-g24 requires --model <pack.phonon>")?;
    let tokenizer = phonon_engine::tokenizer::resolve_tokenizer_dir(tokenizer.as_deref(), &model)?;

    let trace_path = trace_dir.join("trace.json");
    let trace: Value = serde_json::from_str(
        &fs::read_to_string(&trace_path)
            .map_err(|e| format!("read {}: {e}", trace_path.display()))?,
    )
    .map_err(|e| format!("parse {}: {e}", trace_path.display()))?;

    let results = trace["results"]
        .as_array()
        .ok_or("trace.json missing results array")?;

    let opts = EngineOpts {
        kv_mode: KvMode::Nvfp4,
        ..EngineOpts::default()
    };
    let mut eng =
        Engine::load(&model, Some(&tokenizer), opts).map_err(|e| format!("load engine: {e}"))?;

    let mut per_prompt = Vec::with_capacity(results.len());
    for item in results {
        let id = item["id"].as_str().unwrap_or("?");
        let domain = item["domain"].as_str().unwrap_or("unknown").to_string();
        let prompt_ids: Vec<u32> = item["prompt_token_ids"]
            .as_array()
            .ok_or_else(|| format!("{id}: missing prompt_token_ids"))?
            .iter()
            .filter_map(|v| v.as_u64().map(|x| x as u32))
            .collect();
        let steps = item["steps"]
            .as_array()
            .ok_or_else(|| format!("{id}: missing steps"))?;

        eng.reset_state();
        let mut last_logits = Vec::new();
        for chunk in prompt_ids.chunks(eng.prefill_chunk_size()) {
            last_logits = eng
                .forward_logits(chunk)
                .map_err(|e| format!("g24 prefill {id}: {e}"))?;
        }

        let mut matched = 0usize;
        let mut sum_kld = 0.0f64;
        let mut first_div = steps.len();
        for (s_idx, st) in steps.iter().enumerate() {
            let ref_tok = st["token_id"].as_u64().unwrap_or(0) as u32;
            let (lps, argmax) = log_softmax_and_argmax(&last_logits);
            if argmax == ref_tok {
                matched += 1;
            } else if first_div == steps.len() {
                first_div = s_idx;
            }
            if let Some(topk) = st["top_logprobs"].as_array() {
                let mut kld_step = 0.0f64;
                for pair in topk {
                    if let (Some(tid), Some(ref_lp)) = (pair[0].as_u64(), pair[1].as_f64()) {
                        let p = ref_lp.exp();
                        let q_lp = lps.get(tid as usize).copied().unwrap_or(-30.0) as f64;
                        kld_step += p * (ref_lp - q_lp);
                    }
                }
                sum_kld += kld_step.max(0.0);
            }
            if s_idx + 1 < steps.len() {
                last_logits = eng
                    .forward_logits(&[ref_tok])
                    .map_err(|e| format!("g24 step {id}[{s_idx}]: {e}"))?;
            }
        }
        println!(
            "[g24] {id} ({domain}): top1={matched}/{} ({:.1}%) first_div={first_div}",
            steps.len(),
            100.0 * (matched as f64) / (steps.len().max(1) as f64)
        );
        per_prompt.push((domain, matched, steps.len(), sum_kld, first_div));
    }

    let summary = score_g24_prompts(&per_prompt);
    println!(
        "Gate G-24: overall top-1={:.2}%, mean KLD={:.4}, median first-div={:.1} => {}",
        summary.overall_top1_pct,
        summary.mean_kld,
        summary.median_first_div,
        if summary.passed { "PASS" } else { "FAIL" }
    );
    for (dom, pct) in &summary.per_domain_top1_pct {
        println!("  domain {dom}: {pct:.2}%");
    }
    if !summary.passed {
        return Err(format!("Gate G-24 failed: {}", summary.failures.join("; ")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gsm8k_extractor_handles_hash_boxed_and_plain() {
        assert_eq!(
            extract_gsm8k_number("Work... #### 1,234").as_deref(),
            Some("1234")
        );
        assert_eq!(
            extract_gsm8k_number("So the answer is \\boxed{-42}.").as_deref(),
            Some("-42")
        );
        assert_eq!(
            extract_gsm8k_number("Total cost is $18.50.").as_deref(),
            Some("18.5")
        );
        assert!(gsm8k_matches(Some("1234"), "1,234"));
        assert!(!gsm8k_matches(Some("1235"), "1,234"));
    }

    #[test]
    fn paired_delta_gate_checks_thresholds() {
        assert!(check_paired_delta("gsm8k500", 82.0, 85.0, GATE_GSM8K_MIN_DELTA_PP).1);
        assert!(!check_paired_delta("gsm8k500", 81.9, 85.0, GATE_GSM8K_MIN_DELTA_PP).1);
        assert!(check_paired_delta("mmlu1140", 78.0, 80.0, GATE_MMLU_MIN_DELTA_PP).1);
        assert!(!check_paired_delta("mmlu1140", 77.9, 80.0, GATE_MMLU_MIN_DELTA_PP).1);
    }

    #[test]
    fn g24_scoring_checks_overall_domain_and_median_first_div() {
        let pass = score_g24_prompts(&[
            ("chat".into(), 122, 128, 3.2, 24),
            ("code".into(), 120, 128, 4.0, 18),
            ("math".into(), 118, 128, 5.1, 16),
        ]);
        assert!(pass.passed, "expected pass, got {:?}", pass.failures);

        let fail_dom = score_g24_prompts(&[
            ("chat".into(), 126, 128, 1.0, 30),
            ("multilingual".into(), 110, 128, 8.0, 12),
        ]);
        assert!(!fail_dom.passed);
        assert!(fail_dom.failures.iter().any(|f| f.contains("multilingual")));
    }
}
