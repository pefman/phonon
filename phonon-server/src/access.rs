//! Optional API-key authentication and CORS headers.
//!
//! Both are off by default: with no `--api-key` / `PHONON_API_KEY` and no
//! `--cors-origins`, requests are handled exactly as before and no extra
//! headers are added.

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::openai::{ErrorBody, ErrorResponse};

#[derive(Debug, Clone, Default)]
pub struct AccessConfig {
    /// Accepted API keys. Empty = authentication disabled.
    pub api_keys: Vec<String>,
    /// Allowed CORS origins. Empty = CORS disabled. `["*"]` allows any origin.
    pub cors_origins: Vec<String>,
}

impl AccessConfig {
    pub fn auth_enabled(&self) -> bool {
        !self.api_keys.is_empty()
    }
    pub fn cors_enabled(&self) -> bool {
        !self.cors_origins.is_empty()
    }
}

/// Split a comma-separated list, trimming whitespace and dropping empties.
pub fn split_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Read keys from a file: one per line (blank lines and `#` comments ignored).
pub fn read_key_file(path: &std::path::Path) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read API key file {}: {e}", path.display()))?;
    Ok(text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .flat_map(split_list)
        .collect())
}

/// Constant-time byte comparison (length mismatch returns false).
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn key_matches(keys: &[String], candidate: &str) -> bool {
    let mut ok = false;
    for k in keys {
        // Do not short-circuit, so timing does not reveal which key matched.
        ok |= ct_eq(k.as_bytes(), candidate.as_bytes());
    }
    ok
}

fn unauthorized() -> Response {
    let mut resp = (
        StatusCode::UNAUTHORIZED,
        axum::Json(ErrorResponse {
            error: ErrorBody {
                message: "Incorrect API key provided. Send it as 'Authorization: Bearer <key>' or 'x-api-key: <key>'.".into(),
                r#type: "invalid_request_error",
                code: Some("invalid_api_key".to_string()),
                param: None,
            },
        }),
    )
        .into_response();
    resp.headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    resp
}

fn presented_key(req: &Request) -> Option<String> {
    if let Some(v) = req.headers().get(header::AUTHORIZATION)
        && let Ok(s) = v.to_str()
    {
        let s = s.trim();
        if s.len() > 7 && s[..7].eq_ignore_ascii_case("bearer ") {
            return Some(s[7..].trim().to_string());
        }
    }
    if let Some(v) = req.headers().get("x-api-key")
        && let Ok(s) = v.to_str()
    {
        return Some(s.trim().to_string());
    }
    None
}

fn allowed_origin<'a>(cfg: &'a AccessConfig, origin: &'a str) -> Option<&'a str> {
    if cfg.cors_origins.iter().any(|o| o == "*") {
        Some("*")
    } else if cfg.cors_origins.iter().any(|o| o == origin) {
        Some(origin)
    } else {
        None
    }
}

fn add_cors_headers(resp: &mut Response, allow: &str) {
    let h = resp.headers_mut();
    if let Ok(v) = HeaderValue::from_str(allow) {
        h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, v);
    }
    if allow != "*" {
        h.append(header::VARY, HeaderValue::from_static("Origin"));
    }
}

/// Middleware: CORS preflight + headers, then API-key check (all routes except `GET /health`).
pub async fn access_middleware(
    State(cfg): State<Arc<AccessConfig>>,
    req: Request,
    next: Next,
) -> Response {
    let origin = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let cors_allow = if cfg.cors_enabled() {
        origin
            .as_deref()
            .and_then(|o| allowed_origin(&cfg, o))
            .map(|s| s.to_string())
    } else {
        None
    };

    if cfg.cors_enabled() && req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        if let Some(allow) = &cors_allow {
            add_cors_headers(&mut resp, allow);
            let h = resp.headers_mut();
            h.insert(
                header::ACCESS_CONTROL_ALLOW_METHODS,
                HeaderValue::from_static("GET, POST, OPTIONS"),
            );
            let req_headers = req
                .headers()
                .get(header::ACCESS_CONTROL_REQUEST_HEADERS)
                .cloned()
                .unwrap_or_else(|| {
                    HeaderValue::from_static("authorization, content-type, x-api-key")
                });
            h.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, req_headers);
            h.insert(
                header::ACCESS_CONTROL_MAX_AGE,
                HeaderValue::from_static("600"),
            );
        }
        return resp;
    }

    let is_health = req.method() == Method::GET && req.uri().path() == "/health";
    let mut resp = if cfg.auth_enabled() && !is_health {
        match presented_key(&req) {
            Some(k) if key_matches(&cfg.api_keys, &k) => next.run(req).await,
            _ => unauthorized(),
        }
    } else {
        next.run(req).await
    };

    if let Some(allow) = &cors_allow {
        add_cors_headers(&mut resp, allow);
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_splits_key_lists_and_compares() {
        assert_eq!(split_list(" a, b ,,c"), vec!["a", "b", "c"]);
        assert!(key_matches(&["abc".into(), "xyz".into()], "xyz"));
        assert!(!key_matches(&["abc".into()], "abd"));
        assert!(!key_matches(&["abc".into()], "ab"));
    }

    #[test]
    fn host_cors_origin_matching() {
        let cfg = AccessConfig {
            api_keys: vec![],
            cors_origins: vec!["http://localhost:3000".into()],
        };
        assert_eq!(
            allowed_origin(&cfg, "http://localhost:3000"),
            Some("http://localhost:3000")
        );
        assert_eq!(allowed_origin(&cfg, "http://evil"), None);
        let star = AccessConfig {
            api_keys: vec![],
            cors_origins: vec!["*".into()],
        };
        assert_eq!(allowed_origin(&star, "http://anything"), Some("*"));
    }
}
