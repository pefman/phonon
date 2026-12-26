//! Comprehensive schema, UTF-8/escape, and real Qwen4 248K-vocab mask replay & latency tests.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use phonon_grammar::vocab::VocabIndex;
use phonon_grammar::{CompiledGrammar, GrammarMatcher, JsonSchemaSpec, ResponseFormat};
use serde_json::json;

#[test]
fn host_nested_objects_arrays_enums_numbers_and_nullable() {
    let schema = json!({
        "type": "object",
        "properties": {
            "id": {"type": "integer", "minimum": 1, "maximum": 9999},
            "score": {"type": "number", "minimum": 0.0, "maximum": 100.0},
            "status": {"enum": ["pending", "active", "done"]},
            "tag": {"type": ["string", "null"]},
            "items": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "minLength": 1},
                        "qty": {"type": "integer", "minimum": 1}
                    },
                    "required": ["name", "qty"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["id", "score", "status", "items"],
        "additionalProperties": false
    });
    let g = CompiledGrammar::from_json_schema(&schema, true).unwrap();
    let valid = br#"{"id":42,"items":[{"name":"widget","qty":3},{"name":"gear","qty":10}],"score":98.5,"status":"active","tag":null}"#;
    assert!(g.matches_full(valid));
    let valid_omit_opt = br#"{"id":1,"items":[{"name":"x","qty":1}],"score":100,"status":"done"}"#;
    assert!(g.matches_full(valid_omit_opt));
    // Out-of-range id
    assert!(
        !g.matches_full(br#"{"id":0,"items":[{"name":"x","qty":1}],"score":50,"status":"done"}"#)
    );
    // Out-of-range score
    assert!(
        !g.matches_full(
            br#"{"id":1,"items":[{"name":"x","qty":1}],"score":100.5,"status":"done"}"#
        )
    );
    // Empty items violates minItems: 1
    assert!(!g.matches_full(br#"{"id":1,"items":[],"score":50,"status":"done"}"#));
    // Too many items violates maxItems: 3
    assert!(!g.matches_full(br#"{"id":1,"items":[{"name":"a","qty":1},{"name":"b","qty":1},{"name":"c","qty":1},{"name":"d","qty":1}],"score":50,"status":"done"}"#));
    // Extra property violates additionalProperties: false
    assert!(!g.matches_full(
        br#"{"id":1,"items":[{"name":"x","qty":1}],"score":50,"status":"done","extra":1}"#
    ));
}

#[test]
fn host_response_format_deserialization_and_validation() {
    let rf_text: ResponseFormat = serde_json::from_value(json!({"type": "text"})).unwrap();
    assert!(
        CompiledGrammar::from_response_format(&rf_text)
            .unwrap()
            .is_none()
    );

    let rf_obj: ResponseFormat = serde_json::from_value(json!({"type": "json_object"})).unwrap();
    assert!(
        CompiledGrammar::from_response_format(&rf_obj)
            .unwrap()
            .is_some()
    );

    let rf_schema: ResponseFormat = serde_json::from_value(json!({
        "type": "json_schema",
        "json_schema": {
            "name": "person",
            "schema": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": false
            },
            "strict": true
        }
    }))
    .unwrap();
    assert!(
        CompiledGrammar::from_response_format(&rf_schema)
            .unwrap()
            .is_some()
    );

    let empty_name = ResponseFormat::JsonSchema {
        json_schema: JsonSchemaSpec {
            name: "  ".into(),
            description: None,
            schema: json!({"type": "object"}),
            strict: Some(true),
        },
    };
    assert!(CompiledGrammar::from_response_format(&empty_name).is_err());
}

#[test]
fn host_string_escapes_and_utf8_boundaries() {
    let g = CompiledGrammar::from_json_schema(&json!({"type": "string"}), true).unwrap();
    // Valid escapes
    assert!(g.matches_full(br#""hello \"world\" \\ \/ \b \f \n \r \t \u00e9""#));
    // Valid multi-byte UTF-8 (2, 3, 4 bytes)
    assert!(g.matches_full(r#""Malmö 日本語 🚀""#.as_bytes()));
    // Invalid escape \x
    assert!(!g.matches_full(br#""bad\xescape""#));
    // Raw unescaped newline / control char
    assert!(!g.matches_full(b"\"line1\nline2\""));
    // Incomplete \u escape
    assert!(!g.matches_full(br#""\u123""#));
    // Invalid UTF-8 byte 0xFF
    assert!(!g.matches_full(b"\"bad\xffutf8\""));
    // Surrogate UTF-8 ED A0 80 (U+D800) must be rejected
    assert!(!g.matches_full(b"\"\xed\xa0\x80\""));
}

#[test]
fn host_qwen4_vocab_replay_and_latency() {
    // Set PHONON_TOKENIZER to a tokenizer directory (containing tokenizer.json) to run this test.
    let Ok(tok_dir) = std::env::var("PHONON_TOKENIZER") else {
        eprintln!("skipping real-vocab test: PHONON_TOKENIZER not set");
        return;
    };
    let tok_path = Path::new(&tok_dir).join("tokenizer.json");
    let tok_path = tok_path.as_path();
    if !tok_path.is_file() {
        eprintln!(
            "skipping real-vocab test: {} not present",
            tok_path.display()
        );
        return;
    }

    let t0 = Instant::now();
    let vocab = Arc::new(VocabIndex::from_tokenizer_json(tok_path).unwrap());
    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "VocabIndex built for {} tokens in {:.1} ms",
        vocab.vocab_size(),
        build_ms
    );
    assert!(vocab.vocab_size() >= 248_044);

    let schema = json!({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "country": {"type": "string"},
            "population": {"type": "integer", "minimum": 0, "maximum": 50000000},
            "tags": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["city", "country", "population", "tags"],
        "additionalProperties": false
    });
    let compiled = Arc::new(CompiledGrammar::from_json_schema(&schema, true).unwrap());
    let eos = 248046u32;
    let mut matcher = GrammarMatcher::new(compiled.clone(), vocab.clone(), vec![eos], None);

    let sample =
        r#"{"city":"Malmö","country":"Sweden","population":362133,"tags":["coastal","bridge"]}"#
            .as_bytes();
    let mut pos = 0usize;
    let mut logits = vec![0.0f32; 248_320];
    let mut steps = 0usize;
    let mut verified_states = 0usize;

    while pos < sample.len() {
        // Measure uncached mask_logits BEFORE calling current_mask()
        logits.fill(0.0);
        matcher.mask_logits(&mut logits);
        let mask = matcher.current_mask().clone();

        // Verify full 248K replay on selected representative states.
        if matches!(steps, 0 | 2 | 4 | 10 | 15) || pos + 1 == sample.len() {
            let st = matcher.state().clone();
            let g = compiled.grammar();
            for tid in 0..vocab.vocab_size() as u32 {
                if let Some(bytes) = vocab.token_bytes(tid) {
                    let alive = !st.step_bytes(g, bytes).is_dead();
                    assert_eq!(
                        mask.contains(tid),
                        alive,
                        "248K replay mismatch at step {steps} (pos={pos}) for tid={tid} bytes={bytes:?}"
                    );
                }
            }
            verified_states += 1;
        }

        // Pick longest vocab token matching sample[pos..]
        let mut best: Option<(u32, usize)> = None;
        for tid in 0..vocab.vocab_size() as u32 {
            if mask.contains(tid)
                && let Some(bytes) = vocab.token_bytes(tid)
                && sample[pos..].starts_with(bytes)
                && best.is_none_or(|(_, bl)| bytes.len() > bl)
            {
                best = Some((tid, bytes.len()));
            }
        }
        let (chosen_tid, len) = best.unwrap_or_else(|| {
            panic!(
                "no allowed token matched remaining sample at pos={pos}: {:?}",
                String::from_utf8_lossy(&sample[pos..])
            )
        });
        matcher.accept_token(chosen_tid);
        pos += len;
        steps += 1;
    }

    assert!(matcher.is_accepting());
    let end_mask = matcher.current_mask().clone();
    assert!(end_mask.contains(eos));
    let avg_us = (matcher.mask_total_ns as f64) / (steps as f64) / 1000.0;
    eprintln!(
        "Qwen4 248K replay verified on {} states (100% exact over all 248,044 tokens); {} steps, avg uncached mask_logits={:.1} us/tok",
        verified_states, steps, avg_us
    );
}
