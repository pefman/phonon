use std::path::{Path, PathBuf};

use phonon_engine::tokenizer::Tok;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("phonon-engine lives at <repo>/phonon-engine")
        .to_path_buf()
}

fn load_trace_and_tok() -> Option<(serde_json::Value, Tok)> {
    let root = repo_root();
    let trace_path = root.join("tests/golden/vllm-0.36.0rc1.dev461-qwen4-nvfp4/trace.json");
    let tok_dir = root.join("models/source/nvfp4-official/tokenizer-compat");
    if !trace_path.is_file() || !tok_dir.is_dir() {
        eprintln!("skipping tokenizer parity test: trace or tokenizer-compat absent");
        return None;
    }
    let raw = std::fs::read_to_string(&trace_path).expect("read trace.json");
    let trace: serde_json::Value = serde_json::from_str(&raw).expect("parse trace.json");
    let tok = Tok::load(&tok_dir).expect("load tokenizer-compat");
    Some((trace, tok))
}

#[test]
fn tokenizer_parity_prompt_ids() {
    let Some((trace, tok)) = load_trace_and_tok() else {
        return;
    };
    let results = trace["results"].as_array().expect("results array");
    let tokenizations = trace["tokenizations"]
        .as_array()
        .expect("tokenizations array");
    assert_eq!(results.len(), 3);
    assert_eq!(tokenizations.len(), 3);

    for (i, (res, tinfo)) in results.iter().zip(tokenizations.iter()).enumerate() {
        let prompt = res["prompt"].as_str().unwrap();
        let want: Vec<u32> = res["prompt_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let ids_default: Vec<u32> = tinfo["ids_default"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let ids_no_special: Vec<u32> = tinfo["ids_add_special_tokens_false"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();

        assert_eq!(
            want, ids_default,
            "prompt {i}: trace prompt_token_ids != ids_default"
        );
        assert_eq!(
            want, ids_no_special,
            "prompt {i}: trace prompt_token_ids != ids_no_special"
        );

        let got = tok.encode_ids(prompt).expect("encode_ids");
        assert_eq!(got, want, "prompt {i}: encode_ids mismatch for {prompt:?}");
    }
}

#[test]
fn tokenizer_detok_matches_trace_text() {
    let Some((trace, tok)) = load_trace_and_tok() else {
        return;
    };
    let results = trace["results"].as_array().expect("results array");
    for (i, res) in results.iter().enumerate() {
        let ids: Vec<u32> = res["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let want_text = res["text"].as_str().unwrap();
        let got_text = tok.decode_ids(&ids).expect("decode_ids");
        assert_eq!(got_text, want_text, "prompt {i}: detok mismatch");
    }
}
