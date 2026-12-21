//! Gate Q1: Teacher-forced quantization quality harness (KLD, Top-1 agreement, PPL ratio)
//! comparing a candidate compact pack (Format v2) against the local Format v1 reference pack.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use phonon_engine::engine::{Engine, EngineOpts};
use phonon_engine::loader::KvMode;
use serde_json::{Value, json};

const TOP_K_REF: usize = 64;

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
    let mut opts = EngineOpts::default();
    opts.max_seq_len = 8192;
    opts.kv_mode = KvMode::Nvfp4;
    Engine::load(pack, Some(tokenizer), opts).map_err(|e| format!("load {}: {e}", pack.display()))
}

fn run_v1_reference(
    suite: &[QualityCase],
    suite_hash: &str,
    v1_pack: &Path,
    tokenizer: &Path,
) -> Result<RefCache, String> {
    let mut eng = load_engine(v1_pack, tokenizer)?;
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

    for (c, (prompt_ids, cont_ids)) in suite.iter().zip(encoded.into_iter()) {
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
    let mut v1_pack = PathBuf::from("./models/packs/qwen4-35b-a3b-nvfp4.phonon");
    let mut v2_pack = PathBuf::from("./models/packs/qwen4-35b-a3b-nvfp4-v2.phonon");
    let mut tokenizer = PathBuf::from("./models/source/nvfp4-official");
    let mut suite_path = PathBuf::from("tests/quality/prompts.json");
    let mut ref_cache_path = PathBuf::from("target/quality-v1-ref.json");
    let mut rebuild_ref = false;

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
                tokenizer = PathBuf::from(args.get(i).ok_or("--tokenizer needs dir")?);
            }
            "--suite" => {
                i += 1;
                suite_path = PathBuf::from(args.get(i).ok_or("--suite needs path")?);
            }
            "--ref-cache" => {
                i += 1;
                ref_cache_path = PathBuf::from(args.get(i).ok_or("--ref-cache needs path")?);
            }
            "--rebuild-ref" => {
                rebuild_ref = true;
            }
            other => return Err(format!("unknown flag for xtask quality: {other}")),
        }
        i += 1;
    }

    let suite_bytes = std::fs::read(&suite_path)
        .map_err(|e| format!("read suite {}: {e}", suite_path.display()))?;
    let suite_hash = fnv1a_hex(&suite_bytes);
    let suite = parse_suite(&suite_bytes)?;

    let t0 = Instant::now();
    let ref_cache: RefCache = if !rebuild_ref && ref_cache_path.is_file() {
        let bytes = std::fs::read(&ref_cache_path).map_err(|e| e.to_string())?;
        let val: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let cached = cache_from_json(&val)?;
        if cached.suite_hash == suite_hash {
            eprintln!(
                "quality: loaded cached v1 reference ({} cases) from {}",
                cached.cases.len(),
                ref_cache_path.display()
            );
            cached
        } else {
            eprintln!("quality: suite changed; regenerating v1 reference...");
            let c = run_v1_reference(&suite, &suite_hash, &v1_pack, &tokenizer)?;
            if let Some(p) = ref_cache_path.parent() {
                let _ = std::fs::create_dir_all(p);
            }
            std::fs::write(
                &ref_cache_path,
                serde_json::to_vec(&cache_to_json(&c)).unwrap(),
            )
            .map_err(|e| e.to_string())?;
            c
        }
    } else {
        eprintln!(
            "quality: capturing v1 reference on {} cases...",
            suite.len()
        );
        let c = run_v1_reference(&suite, &suite_hash, &v1_pack, &tokenizer)?;
        if let Some(p) = ref_cache_path.parent() {
            let _ = std::fs::create_dir_all(p);
        }
        std::fs::write(
            &ref_cache_path,
            serde_json::to_vec(&cache_to_json(&c)).unwrap(),
        )
        .map_err(|e| e.to_string())?;
        c
    };

    eprintln!("quality: evaluating v2 pack {}...", v2_pack.display());
    let mut eng2 = load_engine(&v2_pack, &tokenizer)?;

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
        t0.elapsed().as_secs_f64()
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

    let pass_kld = mean_kld <= 0.015;
    let pass_top1 = top1_pct >= 97.5;
    let pass_ppl = ppl_ratio <= 1.010;
    println!(
        "Q1 KLD       : {:.5} (limit <= 0.015) -> {}",
        mean_kld,
        if pass_kld { "PASS" } else { "FAIL" }
    );
    println!(
        "Q1 Top-1     : {:.2}% (limit >= 97.5%) -> {}",
        top1_pct,
        if pass_top1 { "PASS" } else { "FAIL" }
    );
    println!(
        "Q1 PPL ratio : {:.5} (limit <= 1.010) -> {}",
        ppl_ratio,
        if pass_ppl { "PASS" } else { "FAIL" }
    );
    if pass_kld && pass_top1 && pass_ppl {
        println!("OVERALL GATE Q1: PASS");
        Ok(())
    } else {
        println!("OVERALL GATE Q1: FAIL");
        Err("Gate Q1 failed".into())
    }
}
