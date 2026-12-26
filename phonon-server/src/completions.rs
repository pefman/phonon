//! `POST /v1/completions`, `POST /tokenize`, `POST /detokenize`.

use std::convert::Infallible;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::chat_template::{ChatMessage, RenderOpts, render_qwen4_prompt, resolve_effort};
use crate::generate::{Finish, GenParams, run_generation};
use crate::openai::StopSeq;
use crate::request_params::{SamplingParams, check_context, is_context_error};
use crate::{AppState, api_error, api_error_code, api_error_param, next_req_id, now_unix};

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub prompt: Option<Value>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub logit_bias: Option<std::collections::BTreeMap<String, f32>>,
    #[serde(default)]
    pub stop: Option<StopSeq>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<crate::openai::StreamOptions>,
}

enum Prompt {
    Text(String),
    Tokens(Vec<u32>),
}

fn parse_prompt(v: Option<Value>) -> Result<Prompt, String> {
    match v {
        None | Some(Value::Null) => Ok(Prompt::Text(String::new())),
        Some(Value::String(s)) => Ok(Prompt::Text(s)),
        Some(Value::Array(items)) => {
            if items.is_empty() {
                return Ok(Prompt::Tokens(Vec::new()));
            }
            if items.iter().all(|i| i.is_u64()) {
                let mut ids = Vec::with_capacity(items.len());
                for i in &items {
                    let n = i.as_u64().unwrap();
                    if n > u32::MAX as u64 {
                        return Err("prompt token ids must be 32-bit integers".into());
                    }
                    ids.push(n as u32);
                }
                Ok(Prompt::Tokens(ids))
            } else {
                Err("batched prompts (arrays of strings or arrays of token arrays) are not supported; send one prompt string or one array of token ids".into())
            }
        }
        Some(_) => Err("prompt must be a string or an array of token ids".into()),
    }
}

fn completion_id() -> String {
    next_req_id().replacen("chatcmpl-", "cmpl-", 1)
}

pub async fn handle_completions(
    State(state): State<AppState>,
    Json(body): Json<Value>,
) -> Response {
    if let Some((param, msg)) = crate::params::check_unsupported(&body) {
        return api_error_param(
            StatusCode::BAD_REQUEST,
            msg,
            Some(param),
            Some("unsupported_parameter"),
        );
    }
    let req: CompletionRequest = match serde_json::from_value(body) {
        Ok(r) => r,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                format!("invalid request body: {e}"),
            );
        }
    };
    let prompt = match parse_prompt(req.prompt) {
        Ok(p) => p,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, e),
    };
    let tok = state.tok.clone();
    let prompt_ids = match tokio::task::spawn_blocking(move || match prompt {
        Prompt::Text(s) => tok.encode_ids(&s).map_err(|e| format!("tokenize: {e}")),
        Prompt::Tokens(ids) => Ok(ids),
    })
    .await
    {
        Ok(Ok(ids)) => ids,
        Ok(Err(e)) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, format!("task join: {e}")),
    };
    if prompt_ids.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "prompt must not be empty");
    }

    let explicit = req.max_tokens.is_some();
    let max_tokens = req.max_tokens.unwrap_or(4096).clamp(1, state.max_seq_len);
    if let Err(e) = check_context(prompt_ids.len(), max_tokens, explicit, state.max_seq_len) {
        return api_error_code(
            StatusCode::BAD_REQUEST,
            e,
            "context_length_exceeded",
            Some("prompt"),
        );
    }

    let sampling = match (SamplingParams {
        temperature: req.temperature,
        top_p: req.top_p,
        seed: req.seed,
        top_k: req.top_k,
        min_p: req.min_p,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        logit_bias: req.logit_bias,
    })
    .to_sampling_opts()
    {
        Ok(s) => s,
        Err((param, msg)) => {
            return api_error_param(
                StatusCode::BAD_REQUEST,
                msg,
                Some(param),
                Some("invalid_value"),
            );
        }
    };
    let stop_seqs = req.stop.map(|s| s.into_vec()).unwrap_or_default();
    let stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    let id = completion_id();
    let created = now_unix();

    let params = GenParams {
        req_id: id.clone(),
        prompt_ids,
        max_tokens,
        sampling,
        stop_seqs: stop_seqs.clone(),
        constraint: None,
    };

    if !stream {
        return match run_generation(&state, params, |_| true).await {
            Ok(sum) => {
                let finish_reason = if sum.finish == Finish::Stop {
                    "stop"
                } else {
                    "length"
                };
                state.progress.log_line(&format!(
                    "phonon-server: req={} endpoint=completions stream=false prompt_tok={} cached_tok={} gen_tok={} finish={}",
                    id, sum.prompt_tokens, sum.cached_tokens, sum.completion_tokens, finish_reason
                ));
                Json(json!({
                    "id": id,
                    "object": "text_completion",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "text": sum.text,
                        "logprobs": null,
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": sum.prompt_tokens,
                        "completion_tokens": sum.completion_tokens,
                        "total_tokens": sum.prompt_tokens + sum.completion_tokens,
                        "prompt_tokens_details": {"cached_tokens": sum.cached_tokens},
                    }
                }))
                .into_response()
            }
            Err(e) => gen_error_response(e),
        };
    }

    let (tx, rx) = mpsc::unbounded_channel::<Event>();
    tokio::spawn(async move {
        let send = |v: Value| -> bool { tx.send(Event::default().data(v.to_string())).is_ok() };
        // `pending` holds decoded text not yet streamed; `streamed` counts bytes
        // already sent. Text that could be the start of a stop string is held back.
        let mut pending = String::new();
        let mut streamed = 0usize;
        let stops = stop_seqs.clone();
        let result = run_generation(&state, params, |delta| {
            pending.push_str(delta);
            if stops
                .iter()
                .any(|s| !s.is_empty() && pending.contains(s.as_str()))
            {
                return true;
            }
            let hold = stop_prefix_hold(&pending, &stops);
            let emit_len = pending.len() - hold;
            if emit_len == 0 {
                return true;
            }
            let out: String = pending.drain(..emit_len).collect();
            streamed += out.len();
            send(json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "text": out, "logprobs": null, "finish_reason": null}],
            }))
        })
        .await;
        match result {
            Ok(sum) => {
                let finish_reason = if sum.finish == Finish::Stop {
                    "stop"
                } else {
                    "length"
                };
                // Flush whatever is left of the final (stop-trimmed) text.
                if sum.text.len() > streamed && sum.text.is_char_boundary(streamed) {
                    let rest = sum.text[streamed..].to_string();
                    let _ = send(json!({
                        "id": id,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "text": rest, "logprobs": null, "finish_reason": null}],
                    }));
                }
                let _ = send(json!({
                    "id": id,
                    "object": "text_completion",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "text": "", "logprobs": null, "finish_reason": finish_reason}],
                }));
                if include_usage {
                    let _ = send(json!({
                        "id": id,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": sum.prompt_tokens,
                            "completion_tokens": sum.completion_tokens,
                            "total_tokens": sum.prompt_tokens + sum.completion_tokens,
                            "prompt_tokens_details": {"cached_tokens": sum.cached_tokens},
                        }
                    }));
                }
                state.progress.log_line(&format!(
                    "phonon-server: req={} endpoint=completions stream=true prompt_tok={} cached_tok={} gen_tok={} finish={}",
                    id, sum.prompt_tokens, sum.cached_tokens, sum.completion_tokens, finish_reason
                ));
            }
            Err(e) => {
                let msg = match e {
                    crate::generate::GenError::Submit(m) | crate::generate::GenError::Engine(m) => {
                        m
                    }
                };
                let _ =
                    tx.send(Event::default().data(
                        json!({"error": {"message": msg, "type": "server_error"}}).to_string(),
                    ));
            }
        }
        let _ = tx.send(Event::default().data("[DONE]"));
    });

    let stream = UnboundedReceiverStream::new(rx).map(Ok::<Event, Infallible>);
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// Length of the longest suffix of `text` that is a proper prefix of a stop string.
fn stop_prefix_hold(text: &str, stops: &[String]) -> usize {
    let mut hold = 0;
    for s in stops {
        if s.is_empty() {
            continue;
        }
        let max = s.len().min(text.len());
        for k in (1..max + 1).rev() {
            if k < s.len()
                && text.is_char_boundary(text.len() - k)
                && s.starts_with(&text[text.len() - k..])
            {
                hold = hold.max(k);
                break;
            }
        }
    }
    hold
}

fn gen_error_response(e: crate::generate::GenError) -> Response {
    let msg = match e {
        crate::generate::GenError::Submit(m) | crate::generate::GenError::Engine(m) => m,
    };
    if is_context_error(&msg) {
        api_error_code(
            StatusCode::BAD_REQUEST,
            msg,
            "context_length_exceeded",
            Some("prompt"),
        )
    } else {
        api_error(StatusCode::INTERNAL_SERVER_ERROR, msg)
    }
}

// ---------------------------------------------------------------- tokenize

#[derive(Debug, Clone, Deserialize)]
pub struct TokenizeRequest {
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub messages: Option<Vec<ChatMessage>>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub add_generation_prompt: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<crate::openai::ChatTemplateKwargs>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

pub async fn handle_tokenize(
    State(state): State<AppState>,
    Json(req): Json<TokenizeRequest>,
) -> Response {
    let text = if let Some(messages) = req.messages {
        if messages.is_empty() {
            return api_error(StatusCode::BAD_REQUEST, "messages must not be empty");
        }
        let kwargs = req.chat_template_kwargs.unwrap_or_default();
        let effort_raw = kwargs
            .reasoning_effort
            .as_deref()
            .or(req.reasoning_effort.as_deref());
        let effort =
            match resolve_effort(kwargs.enable_thinking, effort_raw, state.default_thinking) {
                Ok(e) => e,
                Err(m) => return api_error(StatusCode::BAD_REQUEST, m),
            };
        let tools = req.tools.unwrap_or_default();
        match render_qwen4_prompt(
            &messages,
            &RenderOpts {
                effort,
                preserve_thinking: kwargs.preserve_thinking.unwrap_or(true),
                tools: &tools,
                add_generation_prompt: req.add_generation_prompt.unwrap_or(true),
            },
        ) {
            Ok(p) => p,
            Err(m) => return api_error(StatusCode::BAD_REQUEST, m),
        }
    } else if let Some(c) = req.content.or(req.prompt) {
        c
    } else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "provide \"content\" or \"messages\"",
        );
    };

    let tok = state.tok.clone();
    match tokio::task::spawn_blocking(move || tok.encode_ids(&text)).await {
        Ok(Ok(ids)) => Json(json!({"tokens": ids, "count": ids.len()})).into_response(),
        Ok(Err(e)) => api_error(StatusCode::BAD_REQUEST, format!("tokenize: {e}")),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, format!("task join: {e}")),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DetokenizeRequest {
    #[serde(default)]
    pub tokens: Option<Vec<u32>>,
}

pub async fn handle_detokenize(
    State(state): State<AppState>,
    Json(req): Json<DetokenizeRequest>,
) -> Response {
    let Some(ids) = req.tokens else {
        return api_error(StatusCode::BAD_REQUEST, "\"tokens\" is required");
    };
    let tok = state.tok.clone();
    match tokio::task::spawn_blocking(move || tok.decode_ids_raw(&ids)).await {
        Ok(Ok(s)) => Json(json!({"content": s})).into_response(),
        Ok(Err(e)) => api_error(StatusCode::BAD_REQUEST, format!("detokenize: {e}")),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, format!("task join: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_parses_completion_prompts() {
        assert!(matches!(
            parse_prompt(Some(json!("hi"))),
            Ok(Prompt::Text(_))
        ));
        assert!(matches!(
            parse_prompt(Some(json!([1, 2, 3]))),
            Ok(Prompt::Tokens(_))
        ));
        assert!(parse_prompt(Some(json!(["a", "b"]))).is_err());
        assert!(parse_prompt(Some(json!([[1], [2]]))).is_err());
        assert!(parse_prompt(Some(json!(3))).is_err());
    }

    #[test]
    fn host_stop_prefix_hold_and_tail() {
        let stops = vec!["\n\n".to_string()];
        assert_eq!(stop_prefix_hold("abc\n", &stops), 1);
        assert_eq!(stop_prefix_hold("abc", &stops), 0);
    }
}
