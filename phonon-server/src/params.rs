//! Request-parameter policy for the OpenAI-compatible endpoints.
//!
//! Known parameters that Phonon does not support and that would change the output are
//! rejected with HTTP 400 and an error naming the parameter. Known parameters sent with
//! their harmless default value are accepted. Unknown extra fields are ignored, since
//! many clients send fields such as "user" or vendor extras.
//!
//! To support a parameter later, remove its row from the table (or change its rule).

use serde_json::Value;

/// How a known-but-unsupported parameter is judged.
#[derive(Debug, Clone, Copy)]
pub enum UnsupportedRule {
    /// Reject whenever the field is present and not null.
    Always,
    /// Accept only when the value equals this JSON literal (the harmless default).
    AcceptDefault(&'static str),
    /// Accept when the value is null or an object whose "type" is "text".
    AcceptTextFormat,
}

/// Single table of known parameters that are not supported (yet).
/// Other endpoints can reuse it; update it when a feature lands.
pub const UNSUPPORTED_PARAMS: &[(&str, UnsupportedRule, &str)] = &[
    (
        "n",
        UnsupportedRule::AcceptDefault("1"),
        "only one choice per request is supported",
    ),
    (
        "best_of",
        UnsupportedRule::AcceptDefault("1"),
        "only one choice per request is supported",
    ),
    (
        "response_format",
        UnsupportedRule::AcceptTextFormat,
        "structured output is not supported",
    ),
    (
        "grammar",
        UnsupportedRule::Always,
        "grammar-constrained output is not supported",
    ),
    (
        "guided_json",
        UnsupportedRule::Always,
        "structured output is not supported",
    ),
    (
        "guided_regex",
        UnsupportedRule::Always,
        "structured output is not supported",
    ),
    (
        "guided_choice",
        UnsupportedRule::Always,
        "structured output is not supported",
    ),
    (
        "guided_grammar",
        UnsupportedRule::Always,
        "structured output is not supported",
    ),
    (
        "structured_outputs",
        UnsupportedRule::Always,
        "structured output is not supported",
    ),
];

/// Returns (parameter, message) for the first unsupported parameter found.
pub fn check_unsupported(body: &Value) -> Option<(String, String)> {
    let obj = body.as_object()?;
    for &(name, rule, why) in UNSUPPORTED_PARAMS {
        if why.is_empty() {
            continue;
        }
        let Some(v) = obj.get(name) else {
            continue;
        };
        if v.is_null() {
            continue;
        }
        let ok = match rule {
            UnsupportedRule::Always => false,
            UnsupportedRule::AcceptDefault(lit) => {
                let want: Value = serde_json::from_str(lit).unwrap_or(Value::Null);
                *v == want
            }
            UnsupportedRule::AcceptTextFormat => {
                v.get("type").and_then(|t| t.as_str()) == Some("text")
            }
        };
        if !ok {
            return Some((
                name.to_string(),
                format!("parameter '{name}' is not supported: {why}"),
            ));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn host_rejects_n_greater_than_one() {
        let (p, m) = check_unsupported(&json!({"n": 2})).unwrap();
        assert_eq!(p, "n");
        assert!(m.contains("'n'"), "{m}");
    }

    #[test]
    fn host_accepts_harmless_defaults() {
        assert!(
            check_unsupported(&json!({"n": 1, "best_of": 1, "response_format": {"type": "text"}}))
                .is_none()
        );
        assert!(check_unsupported(&json!({"n": null, "response_format": null})).is_none());
    }

    #[test]
    fn host_rejects_response_format_json() {
        let (p, _) =
            check_unsupported(&json!({"response_format": {"type": "json_object"}})).unwrap();
        assert_eq!(p, "response_format");
        let (p, _) = check_unsupported(
            &json!({"response_format": {"type": "json_schema", "json_schema": {}}}),
        )
        .unwrap();
        assert_eq!(p, "response_format");
    }

    #[test]
    fn host_ignores_unknown_extras() {
        assert!(
            check_unsupported(
                &json!({"user": "abc", "metadata": {"a": 1}, "store": true, "vendor_x": 3})
            )
            .is_none()
        );
    }

    #[test]
    fn host_rejects_grammar_fields() {
        for k in [
            "grammar",
            "guided_json",
            "guided_regex",
            "guided_choice",
            "guided_grammar",
        ] {
            let mut m = serde_json::Map::new();
            m.insert(k.to_string(), json!("x"));
            assert_eq!(check_unsupported(&Value::Object(m)).unwrap().0, k);
        }
    }
}
