//! Byte-level CFG and JSON Schema token-mask engine for Phonon structured output.

pub mod grammar;
pub mod int_range;
pub mod parser;
pub mod regex_ir;
pub mod schema;
pub mod vocab;

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::grammar::Grammar;
use crate::parser::ParserState;
use crate::vocab::{TokenBitMask, VocabIndex};

const MASK_CACHE_CAP: usize = 256;

/// Errors returned when validating or compiling a `response_format` / JSON Schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarError {
    InvalidFormat(String),
    InvalidSchema(String),
    UnsupportedKeyword(String),
}

impl fmt::Display for GrammarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GrammarError::InvalidFormat(s)
            | GrammarError::InvalidSchema(s)
            | GrammarError::UnsupportedKeyword(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for GrammarError {}

/// OpenAI-compatible `response_format.json_schema` payload.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct JsonSchemaSpec {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    pub schema: Value,
    #[serde(default)]
    pub strict: Option<bool>,
}

/// OpenAI-compatible `response_format` request field.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { json_schema: JsonSchemaSpec },
}

/// Compiled grammar ready to instantiate per-request `GrammarMatcher`s.
#[derive(Debug, Clone)]
pub struct CompiledGrammar {
    grammar: Grammar,
}

impl CompiledGrammar {
    /// Compile a `ResponseFormat` into an optional `CompiledGrammar` (`None` for `Text`).
    pub fn from_response_format(fmt: &ResponseFormat) -> Result<Option<Self>, GrammarError> {
        match fmt {
            ResponseFormat::Text => Ok(None),
            ResponseFormat::JsonObject => Ok(Some(Self {
                grammar: schema::compile_json_object_grammar(),
            })),
            ResponseFormat::JsonSchema { json_schema } => {
                if json_schema.name.trim().is_empty() {
                    return Err(GrammarError::InvalidFormat(
                        "response_format.json_schema.name must not be empty".into(),
                    ));
                }
                let strict = json_schema.strict.unwrap_or(true);
                let g = schema::compile_json_schema(&json_schema.schema, strict)?;
                Ok(Some(Self { grammar: g }))
            }
        }
    }

    pub fn from_json_object() -> Self {
        Self {
            grammar: schema::compile_json_object_grammar(),
        }
    }

    pub fn from_json_schema(schema_val: &Value, strict: bool) -> Result<Self, GrammarError> {
        Ok(Self {
            grammar: schema::compile_json_schema(schema_val, strict)?,
        })
    }

    pub fn grammar(&self) -> &Grammar {
        &self.grammar
    }

    /// Check if an entire byte slice is accepted by this grammar.
    pub fn matches_full(&self, bytes: &[u8]) -> bool {
        ParserState::matches_full(&self.grammar, bytes)
    }
}

/// Per-request stateful grammar matcher with state-keyed mask caching and optional
/// deferred activation after `</think>`.
pub struct GrammarMatcher {
    compiled: Arc<CompiledGrammar>,
    vocab: Arc<VocabIndex>,
    stop_token_ids: Vec<u32>,
    activate_after_token: Option<u32>,
    active: bool,
    state: ParserState,
    mask_cache: HashMap<ParserState, TokenBitMask>,
    pub mask_calls: u64,
    pub cache_hits: u64,
    pub mask_total_ns: u64,
}

impl GrammarMatcher {
    /// Create a matcher.
    /// - `stop_token_ids`: EOS / `<|im_end|>` token IDs allowed when the grammar is accepting.
    /// - `activate_after_token`: if `Some(think_close_id)`, the matcher stays inactive
    ///   (unconstrained) until that token ID is emitted, then constrains all subsequent tokens.
    pub fn new(
        compiled: Arc<CompiledGrammar>,
        vocab: Arc<VocabIndex>,
        stop_token_ids: Vec<u32>,
        activate_after_token: Option<u32>,
    ) -> Self {
        let state = ParserState::start(compiled.grammar());
        let active = activate_after_token.is_none();
        Self {
            compiled,
            vocab,
            stop_token_ids,
            activate_after_token,
            active,
            state,
            mask_cache: HashMap::new(),
            mask_calls: 0,
            cache_hits: 0,
            mask_total_ns: 0,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub fn is_accepting(&self) -> bool {
        self.state.is_accepting()
    }

    #[inline]
    pub fn state(&self) -> &ParserState {
        &self.state
    }

    /// Snapshot current state (for rollback).
    pub fn save_state(&self) -> (bool, ParserState) {
        (self.active, self.state.clone())
    }

    /// Restore a previously saved state.
    pub fn restore_state(&mut self, saved: (bool, ParserState)) {
        self.active = saved.0;
        self.state = saved.1;
    }

    /// Compute (or fetch from cache) the allowed-token bitmask for the current state.
    pub fn current_mask(&mut self) -> &TokenBitMask {
        self.mask_calls += 1;
        if self.mask_cache.contains_key(&self.state) {
            self.cache_hits += 1;
            return self.mask_cache.get(&self.state).unwrap();
        }
        let mask =
            self.vocab
                .compute_mask(self.compiled.grammar(), &self.state, &self.stop_token_ids);
        if self.mask_cache.len() >= MASK_CACHE_CAP {
            self.mask_cache.clear();
        }
        self.mask_cache.insert(self.state.clone(), mask);
        self.mask_cache.get(&self.state).unwrap()
    }

    /// Mask disallowed tokens in `logits` to `f32::NEG_INFINITY`.
    /// No-op when `!self.is_active()`.
    pub fn mask_logits(&mut self, logits: &mut [f32]) {
        if !self.active {
            return;
        }
        let t0 = Instant::now();
        let stop_fallback = self.stop_token_ids.first().copied();
        let mask = self.current_mask();
        if mask.is_empty() {
            // Safety fallback: never leave all logits as -inf; allow first stop token.
            logits.fill(f32::NEG_INFINITY);
            if let Some(sid) = stop_fallback
                && (sid as usize) < logits.len()
            {
                logits[sid as usize] = 0.0;
            }
        } else {
            mask.apply_to_logits(logits);
        }
        self.mask_total_ns += t0.elapsed().as_nanos() as u64;
    }

    /// Advance the matcher by one committed token ID.
    pub fn accept_token(&mut self, token_id: u32) {
        if !self.active {
            if self.activate_after_token == Some(token_id) {
                self.active = true;
            }
            return;
        }
        if self.stop_token_ids.contains(&token_id) {
            return;
        }
        if let Some(bytes) = self.vocab.token_bytes(token_id) {
            self.state = self.state.step_bytes(self.compiled.grammar(), bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn host_json_object_accepts_and_rejects() {
        let g = CompiledGrammar::from_json_object();
        assert!(g.matches_full(br#"{}"#));
        assert!(g.matches_full(br#"  { "a": 1, "b": [true, false, null, "hi\n\"there\""], "c": {"nested": -3.14e+2} }"#));
        assert!(!g.matches_full(br#"[]"#));
        assert!(!g.matches_full(br#"{"a": 1,}"#));
        assert!(!g.matches_full(br#"{"a": }"#));
        assert!(!g.matches_full(br#"hello"#));
        assert!(!g.matches_full(br#"{"a": "unterminated}"#));
    }

    #[test]
    fn host_object_required_optional_and_additional_props() {
        let schema = json!({
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "string"},
                "c": {"type": "boolean"}
            },
            "required": ["a", "c"],
            "additionalProperties": false
        });
        let g = CompiledGrammar::from_json_schema(&schema, true).unwrap();
        assert!(g.matches_full(br#"{"a":1,"c":true}"#));
        assert!(g.matches_full(br#"{"a":1,"b":"ok","c":false}"#));
        assert!(!g.matches_full(br#"{}"#));
        assert!(!g.matches_full(br#"{"a":1}"#));
        assert!(!g.matches_full(br#"{"a":1,"c":true,"extra":5}"#));
        assert!(!g.matches_full(br#"{"a":"not_int","c":true}"#));
    }

    #[test]
    fn host_array_min_max_items() {
        let schema = json!({
            "type": "array",
            "items": {"type": "integer", "minimum": 0, "maximum": 9},
            "minItems": 2,
            "maxItems": 3
        });
        let g = CompiledGrammar::from_json_schema(&schema, true).unwrap();
        assert!(!g.matches_full(br#"[]"#));
        assert!(!g.matches_full(br#"[1]"#));
        assert!(g.matches_full(br#"[0, 9]"#));
        assert!(g.matches_full(br#"[1, 2, 3]"#));
        assert!(!g.matches_full(br#"[1, 2, 3, 4]"#));
        assert!(!g.matches_full(br#"[1, 10]"#));
        assert!(!g.matches_full(br#"[-1, 2]"#));
    }

    #[test]
    fn host_integer_ranges_exact() {
        let schema = json!({"type": "integer", "minimum": -15, "maximum": 250});
        let g = CompiledGrammar::from_json_schema(&schema, true).unwrap();
        for v in -20..=260 {
            let s = v.to_string();
            let expected = (-15..=250).contains(&v);
            assert_eq!(g.matches_full(s.as_bytes()), expected, "value={v}");
        }
    }

    #[test]
    fn host_string_escapes_utf8_len_and_pattern() {
        let s_len = json!({"type": "string", "minLength": 2, "maxLength": 4});
        let g_len = CompiledGrammar::from_json_schema(&s_len, true).unwrap();
        assert!(!g_len.matches_full(br#""""#));
        assert!(!g_len.matches_full(br#""a""#));
        assert!(g_len.matches_full(br#""ab""#));
        assert!(g_len.matches_full(br#""a\nb""#));
        assert!(g_len.matches_full(br#""\u0041b""#));
        assert!(g_len.matches_full(r#""åäö""#.as_bytes()));
        assert!(!g_len.matches_full(br#""abcde""#));

        let s_pat = json!({"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$"});
        let g_pat = CompiledGrammar::from_json_schema(&s_pat, true).unwrap();
        assert!(g_pat.matches_full(br#""2026-12-26""#));
        assert!(!g_pat.matches_full(br#""2026-12-2""#));
        assert!(!g_pat.matches_full(br#""abcd-12-26""#));
    }

    #[test]
    fn host_enum_const_anyof_nullable_and_recursive_ref() {
        let schema = json!({
            "$defs": {
                "node": {
                    "type": "object",
                    "properties": {
                        "val": {"type": "integer"},
                        "kind": {"enum": ["leaf", "branch"]},
                        "next": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}
                    },
                    "required": ["val", "kind", "next"],
                    "additionalProperties": false
                }
            },
            "$ref": "#/$defs/node"
        });
        let g = CompiledGrammar::from_json_schema(&schema, true).unwrap();
        assert!(g.matches_full(br#"{"kind":"leaf","next":null,"val":1}"#));
        assert!(g.matches_full(
            br#"{"kind":"branch","next":{"kind":"leaf","next":null,"val":2},"val":1}"#
        ));
        assert!(!g.matches_full(br#"{"kind":"other","next":null,"val":1}"#));
    }

    #[test]
    fn host_strict_rejects_unsupported_keywords_and_invalid_schemas() {
        let bad_kw = json!({"type": "object", "allOf": [{"type": "object"}]});
        assert!(matches!(
            CompiledGrammar::from_json_schema(&bad_kw, true),
            Err(GrammarError::UnsupportedKeyword(_))
        ));
        assert!(CompiledGrammar::from_json_schema(&bad_kw, false).is_ok());

        let bad_ref = json!({"$ref": "#/$defs/does_not_exist"});
        assert!(matches!(
            CompiledGrammar::from_json_schema(&bad_ref, true),
            Err(GrammarError::InvalidSchema(_))
        ));

        let bad_range = json!({"type": "integer", "minimum": 10, "maximum": 5});
        assert!(matches!(
            CompiledGrammar::from_json_schema(&bad_range, true),
            Err(GrammarError::InvalidSchema(_))
        ));
    }

    #[test]
    fn host_token_mask_replay_and_rollback_invariants() {
        let vocab = Arc::new(VocabIndex::from_token_bytes(
            20,
            vec![
                (0, b"{".to_vec()),
                (1, b"}".to_vec()),
                (2, b"\"".to_vec()),
                (3, b"name".to_vec()),
                (4, b":".to_vec()),
                (5, b" ".to_vec()),
                (6, b"hello".to_vec()),
                (7, b"world".to_vec()),
                (8, b"\"name\": \"".to_vec()),
                (9, b"\"}".to_vec()),
                (10, b"123".to_vec()),
                (11, b"\n".to_vec()),
                (12, b"\\n".to_vec()),
                (13, b"\"".to_vec()),
            ],
        ));
        let eos = 19u32;
        let think_close = 18u32;
        let schema = json!({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": false
        });
        let compiled = Arc::new(CompiledGrammar::from_json_schema(&schema, true).unwrap());
        let mut m = GrammarMatcher::new(
            compiled.clone(),
            vocab.clone(),
            vec![eos],
            Some(think_close),
        );

        // Inactive during thinking
        assert!(!m.is_active());
        m.accept_token(6); // "hello" in thinking
        assert!(!m.is_active());
        m.accept_token(think_close);
        assert!(m.is_active());

        // Step through valid JSON using multi-byte boundary-crossing tokens: "{", ""name": "", "hello", "\n", ""}"
        let seq = [0u32, 8, 6, 12, 9];
        for &tid in &seq {
            let mask = m.current_mask().clone();
            // Every allowed regular token must keep parser alive when replayed.
            for check_tid in 0..14u32 {
                let bytes = vocab.token_bytes(check_tid).unwrap();
                let next = m.state().step_bytes(compiled.grammar(), bytes);
                assert_eq!(
                    mask.contains(check_tid),
                    !next.is_dead(),
                    "mask mismatch for token {check_tid} ({:?})",
                    String::from_utf8_lossy(bytes)
                );
            }
            assert!(mask.contains(tid), "expected token {tid} to be allowed");
            assert!(!mask.contains(eos), "EOS must not be allowed mid-JSON");

            let saved = m.save_state();
            m.accept_token(tid);
            let after = m.state().clone();
            m.restore_state(saved);
            m.accept_token(tid);
            assert_eq!(m.state(), &after);
        }

        // Now accepting: EOS must be allowed, no regular tokens allowed.
        let end_mask = m.current_mask().clone();
        assert!(end_mask.contains(eos));
        assert!(!end_mask.contains(0));
        assert!(!end_mask.contains(6));
    }
}
