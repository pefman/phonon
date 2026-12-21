//! Phonon OpenAI-compatible HTTP server library.

pub mod chat_template;
pub mod openai;

use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use phonon_engine::engine::{Engine, GenerateOpts, SamplingOpts};
use phonon_engine::hooks::HookBus;
use phonon_engine::tokenizer::Tok;
use tokio::sync::{mpsc, Mutex};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;

use crate::chat_template::{render_qwen4_chatml, ChatMessage};
use crate::openai::{
    ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, ErrorBody, ErrorResponse, HealthResponse, ModelObject,
    ModelsResponse, Usage,
};

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<Mutex<Engine>>,
    pub tok: Arc<Tok>,
    pub model_id: String,
    pub max_seq_len: usize,
    pub created_ts: u64,
}

impl AppState {
    pub fn new(engine: Engine, tok: Tok, model_id: impl Into<String>) -> Self {
        let max_seq_len = engine.max_seq_len();
        Self {
            engine: Arc::new(Mutex::new(engine)),
            tok: Arc::new(tok),
            model_id: model_id.into(),
            max_seq_len,
            created_ts: now_unix(),
        }
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn next_req_id() -> String {
    let n = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("chatcmpl-phonon-{n}")
}

fn api_error(status: StatusCode, msg: impl Into<String>) -> Response {
    (
        status,
        Json(ErrorResponse {
            error: ErrorBody {
                message: msg.into(),
                r#type: "invalid_request_error",
            },
        }),
    )
        .into_response()
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .with_state(state)
}

async fn handle_health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        model: state.model_id,
        context: state.max_seq_len,
    })
}

async fn handle_models(State(state): State<AppState>) -> Json<ModelsResponse> {
    Json(ModelsResponse {
        object: "list",
        data: vec![ModelObject {
            id: state.model_id,
            object: "model",
            created: state.created_ts,
            owned_by: "phonon",
            context_length: state.max_seq_len,
            max_model_len: state.max_seq_len,
        }],
    })
}

async fn handle_chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if req.messages.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "messages must not be empty");
    }

    let max_tokens = req.max_tokens.unwrap_or(256).clamp(1, state.max_seq_len);
    let temperature = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(1.0);
    let seed = req.seed.unwrap_or(1);
    let sampling = if temperature > 0.0 {
        Some(SamplingOpts {
            temperature,
            top_p: top_p.clamp(1e-6, 1.0),
            seed,
        })
    } else {
        None
    };
    let stop_seqs: Vec<String> = req.stop.map(|s| s.into_vec()).unwrap_or_default();
    let stream = req.stream.unwrap_or(false);
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    let prompt_text = render_qwen4_chatml(&req.messages, true);
    let req_id = next_req_id();
    let created = now_unix();

    if !stream {
        let engine_arc = state.engine.clone();
        let tok_arc = state.tok.clone();
        let res = tokio::task::spawn_blocking(move || -> Result<(String, usize, usize, String), String> {
            let prompt_ids = tok_arc
                .encode_ids(&prompt_text)
                .map_err(|e| format!("tokenize: {e}"))?;
            let prompt_len = prompt_ids.len();
            let mut eng = engine_arc.blocking_lock();
            let eos_id = eng.eos_token_id();
            let gen_opts = GenerateOpts {
                max_tokens,
                stop_on_eos: true,
                record_routed_experts: false,
                sampling,
            };
            let out = eng
                .generate(&prompt_ids, gen_opts, &mut HookBus::disabled())
                .map_err(|e| format!("generate: {e}"))?;
            let hit_eos = out.token_ids.last().copied() == Some(eos_id);
            let visible_ids: &[u32] = if hit_eos {
                &out.token_ids[..out.token_ids.len().saturating_sub(1)]
            } else {
                &out.token_ids
            };
            let mut text = tok_arc
                .decode_ids(visible_ids)
                .map_err(|e| format!("decode: {e}"))?;
            let mut finish_reason = if hit_eos { "stop" } else { "length" }.to_string();
            for s in &stop_seqs {
                if !s.is_empty() {
                    if let Some(idx) = text.find(s) {
                        text.truncate(idx);
                        finish_reason = "stop".to_string();
                    }
                }
            }
            Ok((text, prompt_len, out.token_ids.len(), finish_reason))
        })
        .await;

        match res {
            Ok(Ok((text, prompt_tokens, completion_tokens, finish_reason))) => Json(
                ChatCompletionResponse {
                    id: req_id,
                    object: "chat.completion",
                    created,
                    model,
                    choices: vec![ChatChoice {
                        index: 0,
                        message: ChatMessage {
                            role: "assistant".into(),
                            content: text,
                        },
                        finish_reason,
                    }],
                    usage: Usage {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens + completion_tokens,
                    },
                },
            )
            .into_response(),
            Ok(Err(e)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
            Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, format!("task join: {e}")),
        }
    } else {
        let (tx, rx) = mpsc::unbounded_channel::<Event>();
        let engine_arc = state.engine.clone();
        let tok_arc = state.tok.clone();
        let req_id_bg = req_id.clone();
        let model_bg = model.clone();

        tokio::task::spawn_blocking(move || {
            let prompt_ids = match tok_arc.encode_ids(&prompt_text) {
                Ok(ids) => ids,
                Err(e) => {
                    let _ = tx.send(Event::default().data(format!("{{\"error\":\"tokenize: {e}\"}}")));
                    return;
                }
            };

            let mut eng = engine_arc.blocking_lock();
            let eos_id = eng.eos_token_id();

            let init_chunk = ChatCompletionChunk {
                id: req_id_bg.clone(),
                object: "chat.completion.chunk",
                created,
                model: model_bg.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: Some("assistant".into()),
                        content: None,
                    },
                    finish_reason: None,
                }],
            };
            if let Ok(s) = serde_json::to_string(&init_chunk) {
                if tx.send(Event::default().data(s)).is_err() {
                    return;
                }
            }

            let mut acc_ids: Vec<u32> = Vec::with_capacity(max_tokens);
            let mut prev_text = String::new();
            let mut hit_stop = false;

            let gen_opts = GenerateOpts {
                max_tokens,
                stop_on_eos: true,
                record_routed_experts: false,
                sampling,
            };

            let gen_res = eng.generate_streaming(
                &prompt_ids,
                gen_opts,
                &mut HookBus::disabled(),
                |tid, _lp| {
                    if tid == eos_id {
                        hit_stop = true;
                        return false;
                    }
                    acc_ids.push(tid);
                    let Ok(full) = tok_arc.decode_ids(&acc_ids) else {
                        return true;
                    };
                    if full.len() <= prev_text.len() || !full.is_char_boundary(prev_text.len()) {
                        return true;
                    }
                    let mut delta = full[prev_text.len()..].to_string();
                    prev_text = full;

                    for s in &stop_seqs {
                        if !s.is_empty() && prev_text.ends_with(s) {
                            hit_stop = true;
                            if delta.ends_with(s) {
                                let new_len = delta.len() - s.len();
                                delta.truncate(new_len);
                            }
                            break;
                        }
                    }

                    if !delta.is_empty() {
                        let chunk = ChatCompletionChunk {
                            id: req_id_bg.clone(),
                            object: "chat.completion.chunk",
                            created,
                            model: model_bg.clone(),
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: ChatDelta {
                                    role: None,
                                    content: Some(delta),
                                },
                                finish_reason: None,
                            }],
                        };
                        if let Ok(s) = serde_json::to_string(&chunk) {
                            if tx.send(Event::default().data(s)).is_err() {
                                return false;
                            }
                        }
                    }
                    !hit_stop
                },
            );

            let finish_reason = match gen_res {
                Ok(_) if hit_stop => "stop",
                Ok(_) => "length",
                Err(_) => "stop",
            };
            let final_chunk = ChatCompletionChunk {
                id: req_id_bg,
                object: "chat.completion.chunk",
                created,
                model: model_bg,
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: None,
                        content: None,
                    },
                    finish_reason: Some(finish_reason.into()),
                }],
            };
            if let Ok(s) = serde_json::to_string(&final_chunk) {
                let _ = tx.send(Event::default().data(s));
            }
            let _ = tx.send(Event::default().data("[DONE]"));
        });

        let stream = UnboundedReceiverStream::new(rx).map(Ok::<Event, Infallible>);
        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    }
}
