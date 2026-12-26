//! Structured output ('response_format') validation and 'TokenConstraint' adapter.

use std::sync::Arc;

use phonon_engine::constraint::TokenConstraint;
use phonon_grammar::vocab::VocabIndex;
use phonon_grammar::{CompiledGrammar, GrammarMatcher, ResponseFormat};
use serde_json::Value;

/// Adapter bridging phonon_grammar::GrammarMatcher to phonon_engine::constraint::TokenConstraint.
pub struct GrammarConstraint {
    matcher: GrammarMatcher,
}

impl GrammarConstraint {
    pub fn new(
        compiled: Arc<CompiledGrammar>,
        vocab: Arc<VocabIndex>,
        stop_token_ids: Vec<u32>,
        activate_after_token: Option<u32>,
    ) -> Self {
        Self {
            matcher: GrammarMatcher::new(compiled, vocab, stop_token_ids, activate_after_token),
        }
    }
}

impl TokenConstraint for GrammarConstraint {
    #[inline]
    fn is_active(&self) -> bool {
        self.matcher.is_active()
    }

    #[inline]
    fn mask_logits(&mut self, logits: &mut [f32]) {
        self.matcher.mask_logits(logits);
    }

    #[inline]
    fn accept_token(&mut self, token_id: u32) {
        self.matcher.accept_token(token_id);
    }
}

/// Validate and compile an optional response_format JSON payload.
///
/// Returns:
/// - Ok(None) when response_format is absent or {"type": "text"}.
/// - Ok(Some(Arc<CompiledGrammar>)) for json_object or json_schema.
/// - Err(msg) (for HTTP 400) on invalid format, invalid/unsupported schema,
///   or when combined with active tools.
pub fn compile_request_response_format(
    raw: Option<&Value>,
    has_active_tools: bool,
) -> Result<Option<Arc<CompiledGrammar>>, String> {
    let Some(val) = raw else {
        return Ok(None);
    };
    let fmt: ResponseFormat = serde_json::from_value(val.clone()).map_err(|e| {
        format!(
            "invalid response_format: {e} (expected {{\"type\": \"text\"}}, {{\"type\": \"json_object\"}}, or {{\"type\": \"json_schema\", \"json_schema\": {{...}}}})"
        )
    })?;

    if !matches!(fmt, ResponseFormat::Text) && has_active_tools {
        return Err(
            "response_format cannot be combined with tools unless tool_choice is \"none\"".into(),
        );
    }

    let compiled = CompiledGrammar::from_response_format(&fmt).map_err(|e| e.to_string())?;
    Ok(compiled.map(Arc::new))
}

/// Instantiate a per-request TokenConstraint from an optional compiled grammar.
pub fn build_constraint(
    compiled: Option<Arc<CompiledGrammar>>,
    vocab: Arc<VocabIndex>,
    stop_token_ids: Vec<u32>,
    pre_opened_think: bool,
    think_close_id: Option<u32>,
) -> Option<Box<dyn TokenConstraint>> {
    let compiled = compiled?;
    let activate_after = if pre_opened_think {
        think_close_id
    } else {
        None
    };
    Some(Box::new(GrammarConstraint::new(
        compiled,
        vocab,
        stop_token_ids,
        activate_after,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn host_validates_response_format_and_tools_conflict() {
        assert!(
            compile_request_response_format(None, false)
                .unwrap()
                .is_none()
        );
        assert!(
            compile_request_response_format(Some(&json!({"type": "text"})), true)
                .unwrap()
                .is_none()
        );
        assert!(
            compile_request_response_format(Some(&json!({"type": "json_object"})), false)
                .unwrap()
                .is_some()
        );
        // Tools + json_object -> 400 error
        let err = compile_request_response_format(Some(&json!({"type": "json_object"})), true)
            .unwrap_err();
        assert!(err.contains("tools"), "{err}");

        // Unknown type -> 400 error
        let err =
            compile_request_response_format(Some(&json!({"type": "xml"})), false).unwrap_err();
        assert!(err.contains("invalid response_format"), "{err}");

        // Unsupported schema keyword in strict mode -> 400 error
        let bad = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "bad",
                "schema": {"type": "object", "allOf": [{"type": "object"}]},
                "strict": true
            }
        });
        let err = compile_request_response_format(Some(&bad), false).unwrap_err();
        assert!(err.contains("allOf"), "{err}");
    }
}
