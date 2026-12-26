//! Phonon OpenAI-compatible HTTP server library.

pub mod access;
pub mod chat_template;
pub mod cli;
pub mod completions;
pub mod generate;
pub mod metrics;
pub mod openai;
pub mod params;
pub mod parser;
pub mod progress;
pub mod request_params;
pub mod responses;
pub mod scheduler;
pub mod structured;
pub mod tier_flags;

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use phonon_engine::engine::{Engine, GenerateOpts};
use phonon_engine::tokenizer::Tok;
use phonon_grammar::vocab::VocabIndex;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::chat_template::{RenderOpts, render_qwen4_prompt, resolve_effort};
use crate::metrics::{Metrics, RequestTimer};
use crate::openai::{
    ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, ChatResponseMessage, ErrorBody, ErrorResponse,
    HealthResponse, ModelObject, ModelsResponse, PromptTokensDetails, ToolCallDelta,
    ToolCallFunctionDelta, Usage,
};
use crate::parser::{OutputParser, ParseOutput};
use crate::request_params::{
    SamplingParams, ToolChoice, apply_tool_instruction, check_context, is_context_error,
    parse_tool_choice, select_tools,
};
use crate::scheduler::{SchedulerHandle, SubmitRequest, TokenEvent};

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub struct AppState {
    pub scheduler: SchedulerHandle,
    /// Live stderr progress line (disabled unless enabled by the CLI).
    pub progress: Arc<progress::Progress>,
    pub tok: Arc<Tok>,
    pub model_id: String,
    pub max_seq_len: usize,
    pub max_running: usize,
    pub dflash_active: bool,
    pub dflash_block: usize,
    pub default_thinking: bool,
    pub eos_token_id: u32,
    pub im_end_id: Option<u32>,
    pub think_close_id: Option<u32>,
    pub vocab_index: Arc<VocabIndex>,
    pub created_ts: u64,
    /// Prometheus counters (see `GET /metrics`).
    pub metrics: Arc<Metrics>,
}

impl AppState {
    pub fn new(engine: Engine, tok: Tok, model_id: impl Into<String>) -> Self {
        Self::with_thinking(engine, tok, model_id, true)
    }

    pub fn with_thinking(
        engine: Engine,
        tok: Tok,
        model_id: impl Into<String>,
        default_thinking: bool,
    ) -> Self {
        Self::with_options(
            engine,
            tok,
            model_id,
            default_thinking,
            progress::Progress::disabled(),
        )
    }

    pub fn with_options(
        engine: Engine,
        tok: Tok,
        model_id: impl Into<String>,
        default_thinking: bool,
        progress: Arc<progress::Progress>,
    ) -> Self {
        let max_seq_len = engine.max_seq_len();
        let max_running = engine.max_running();
        let dflash_active = engine.dflash_active();
        let dflash_block = engine.dflash_block();
        let eos_token_id = engine.eos_token_id();
        let im_end_id = tok.token_to_id("<|im_end|>");
        let think_close_id = tok.token_to_id("</think>");
        let vocab_index = Arc::new(
            VocabIndex::from_tokenizer_json(tok.tokenizer_json_path())
                .unwrap_or_else(|e| panic!("build VocabIndex: {e}")),
        );
        let metrics = Arc::new(Metrics::new());
        let residency = engine.residency_stats();
        let _ = metrics.tier.set(metrics::TierSnapshot {
            vram_experts: residency.vram_experts,
            ram_experts: residency.ram_experts,
            ssd_experts: residency.ssd_experts,
            total_experts: residency.total_experts,
            vram_expert_bytes: residency.vram_expert_bytes,
            ram_expert_bytes: residency.ram_expert_bytes,
        });
        let scheduler =
            SchedulerHandle::spawn_with_metrics(engine, progress.clone(), metrics.clone());
        Self {
            scheduler,
            progress,
            tok: Arc::new(tok),
            model_id: model_id.into(),
            max_seq_len,
            max_running,
            dflash_active,
            dflash_block,
            default_thinking,
            eos_token_id,
            im_end_id,
            think_close_id,
            vocab_index,
            created_ts: now_unix(),
            metrics,
        }
    }
}

pub(crate) fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(crate) fn next_req_id() -> String {
    let n = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("chatcmpl-phonon-{n}")
}

pub(crate) fn api_error_param(
    status: StatusCode,
    msg: impl Into<String>,
    param: Option<String>,
    code: Option<&str>,
) -> Response {
    (
        status,
        Json(ErrorResponse {
            error: ErrorBody {
                message: msg.into(),
                r#type: "invalid_request_error",
                param,
                code: code.map(|c| c.to_string()),
            },
        }),
    )
        .into_response()
}

pub(crate) fn api_error(status: StatusCode, msg: impl Into<String>) -> Response {
    api_error_param(status, msg, None, None)
}

/// Error response with OpenAI-style `code` and `param` fields.
pub(crate) fn api_error_code(
    status: StatusCode,
    msg: impl Into<String>,
    code: &'static str,
    param: Option<&'static str>,
) -> Response {
    api_error_param(status, msg, param.map(|p| p.to_string()), Some(code))
}

/// Map an engine/scheduler error to a response: a prompt longer than the
/// context is a client error (400 `context_length_exceeded`), others stay 500.
fn engine_error_response(e: String) -> Response {
    if is_context_error(&e) {
        api_error_code(
            StatusCode::BAD_REQUEST,
            e,
            "context_length_exceeded",
            Some("messages"),
        )
    } else {
        api_error(StatusCode::INTERNAL_SERVER_ERROR, e)
    }
}

pub fn build_router(state: AppState) -> Router {
    build_router_with_access(state, access::AccessConfig::default())
}

/// Build the router with optional API-key authentication and CORS.
pub fn build_router_with_access(state: AppState, cfg: access::AccessConfig) -> Router {
    let cfg = Arc::new(cfg);
    Router::new()
        .route("/health", get(handle_health))
        .route("/metrics", get(handle_metrics))
        .route("/v1/models", get(handle_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(completions::handle_completions))
        .route("/v1/responses", post(responses::handle_responses))
        .route("/tokenize", post(completions::handle_tokenize))
        .route("/detokenize", post(completions::handle_detokenize))
        .with_state(state)
        .layer(axum::middleware::from_fn_with_state(
            cfg,
            access::access_middleware,
        ))
}

async fn handle_metrics(State(state): State<AppState>) -> Response {
    let body = metrics::render(
        &state.metrics,
        state.progress.active_count(),
        state.progress.queued_count(),
    );
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        body,
    )
        .into_response()
}

async fn handle_health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        model: state.model_id,
        context: state.max_seq_len,
        thinking: if state.default_thinking { "on" } else { "off" },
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
            dflash: state.dflash_active,
            dflash_block: state.dflash_block,
            max_running: state.max_running,
        }],
    })
}

/// Logprobs field for a streaming choice: None when not requested, otherwise the
/// pending entries (attached to the first chunk emitted for them) or null.
fn lp_field(
    lp: &mut Option<&mut Vec<crate::openai::TokenLogprobInfo>>,
) -> Option<Option<crate::openai::ChoiceLogprobs>> {
    lp.as_mut().map(|v| {
        if v.is_empty() {
            None
        } else {
            Some(crate::openai::ChoiceLogprobs {
                content: std::mem::take(*v),
            })
        }
    })
}

fn emit_parse_output(
    tx: &mpsc::UnboundedSender<Event>,
    req_id: &str,
    created: u64,
    model: &str,
    out: ParseOutput,
    next_stream_tool_idx: &mut usize,
    lp: Option<&mut Vec<crate::openai::TokenLogprobInfo>>,
) -> bool {
    let mut lp = lp;
    if !out.reasoning.is_empty() {
        let chunk = ChatCompletionChunk {
            id: req_id.to_string(),
            object: "chat.completion.chunk",
            created,
            model: model.to_string(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    reasoning_content: Some(out.reasoning),
                    ..Default::default()
                },
                finish_reason: None,
                logprobs: lp_field(&mut lp),
            }],
            usage: None,
        };
        if let Ok(s) = serde_json::to_string(&chunk)
            && tx.send(Event::default().data(s)).is_err()
        {
            return false;
        }
    }

    if !out.content.is_empty() {
        let chunk = ChatCompletionChunk {
            id: req_id.to_string(),
            object: "chat.completion.chunk",
            created,
            model: model.to_string(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    content: Some(out.content),
                    ..Default::default()
                },
                finish_reason: None,
                logprobs: lp_field(&mut lp),
            }],
            usage: None,
        };
        if let Ok(s) = serde_json::to_string(&chunk)
            && tx.send(Event::default().data(s)).is_err()
        {
            return false;
        }
    }

    if !out.tool_calls.is_empty() {
        let deltas: Vec<ToolCallDelta> = out
            .tool_calls
            .into_iter()
            .map(|tc| {
                let idx = *next_stream_tool_idx;
                *next_stream_tool_idx += 1;
                ToolCallDelta {
                    index: idx,
                    id: Some(tc.id),
                    call_type: Some(tc.call_type),
                    function: Some(ToolCallFunctionDelta {
                        name: Some(tc.function.name),
                        arguments: Some(tc.function.arguments),
                    }),
                }
            })
            .collect();
        let chunk = ChatCompletionChunk {
            id: req_id.to_string(),
            object: "chat.completion.chunk",
            created,
            model: model.to_string(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    tool_calls: Some(deltas),
                    ..Default::default()
                },
                finish_reason: None,
                logprobs: lp_field(&mut lp),
            }],
            usage: None,
        };
        if let Ok(s) = serde_json::to_string(&chunk)
            && tx.send(Event::default().data(s)).is_err()
        {
            return false;
        }
    }

    true
}

/// Build the OpenAI logprobs entry for one generated token.
fn token_logprob_info(
    tok: &Tok,
    token_id: u32,
    details: Option<&phonon_engine::sampling::TokenLogprobs>,
    fallback_lp: f32,
    top_n: usize,
) -> crate::openai::TokenLogprobInfo {
    use crate::openai::{TokenLogprobInfo, TopLogprobInfo};
    let describe = |id: u32| -> (String, Option<Vec<u8>>) {
        match tok.token_bytes(id) {
            Some(b) => (String::from_utf8_lossy(&b).into_owned(), Some(b)),
            None => (String::new(), None),
        }
    };
    let (token, bytes) = describe(token_id);
    let (logprob, top) = match details {
        Some(d) => (d.logprob, d.top.clone()),
        None => (fallback_lp, Vec::new()),
    };
    let top_logprobs = if top_n == 0 {
        Vec::new()
    } else {
        top.into_iter()
            .take(top_n)
            .map(|(id, lp)| {
                let (token, bytes) = describe(id);
                TopLogprobInfo {
                    token,
                    logprob: lp,
                    bytes,
                }
            })
            .collect()
    };
    TokenLogprobInfo {
        token,
        logprob,
        bytes,
        top_logprobs,
    }
}

#[cfg(test)]
fn parse_sampling(
    req: &ChatCompletionRequest,
) -> Result<phonon_engine::sampling::SamplerControls, (String, String)> {
    SamplingParams {
        temperature: req.temperature,
        top_p: req.top_p,
        seed: req.seed,
        top_k: req.top_k,
        min_p: req.min_p,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        logit_bias: req.logit_bias.clone(),
    }
    .parse_controls()
}

/// Validate logprobs / top_logprobs. Returns Some(top_n) when logprobs are requested.
fn parse_logprobs(req: &ChatCompletionRequest) -> Result<Option<usize>, (String, String)> {
    let want = req.logprobs.unwrap_or(false);
    if let Some(t) = req.top_logprobs {
        if !want {
            return Err((
                "top_logprobs".into(),
                "parameter 'top_logprobs' requires 'logprobs' to be true".into(),
            ));
        }
        if !(0..=20).contains(&t) {
            return Err((
                "top_logprobs".into(),
                "parameter 'top_logprobs' must be between 0 and 20".into(),
            ));
        }
    }
    Ok(if want {
        Some(req.top_logprobs.unwrap_or(0) as usize)
    } else {
        None
    })
}

async fn handle_chat_completions(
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
    let req: ChatCompletionRequest = match serde_json::from_value(body) {
        Ok(r) => r,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                format!("invalid request body: {e}"),
            );
        }
    };
    let logprobs_top = match parse_logprobs(&req) {
        Ok(v) => v,
        Err((param, msg)) => {
            return api_error_param(StatusCode::BAD_REQUEST, msg, Some(param), None);
        }
    };
    if req.messages.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "messages must not be empty");
    }

    let kwargs = req.chat_template_kwargs.unwrap_or_default();
    let req_effort = kwargs
        .reasoning_effort
        .as_deref()
        .or(req.reasoning_effort.as_deref());
    let effort = match resolve_effort(kwargs.enable_thinking, req_effort, state.default_thinking) {
        Ok(e) => e,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, msg),
    };
    let preserve_thinking = kwargs.preserve_thinking.unwrap_or(true);

    let tool_choice = match parse_tool_choice(req.tool_choice.as_ref()) {
        Ok(c) => c,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, msg),
    };
    let selection = match select_tools(&tool_choice, req.tools.unwrap_or_default(), false) {
        Ok(s) => s,
        Err(msg) => {
            return api_error_code(
                StatusCode::BAD_REQUEST,
                msg,
                "unsupported_parameter",
                Some("tool_choice"),
            );
        }
    };
    let tool_instruction = selection.instruction;
    let active_tools: Vec<Value> = selection.tools;
    let _ = ToolChoice::Auto;

    let compiled_grammar = match structured::compile_request_response_format(
        req.response_format.as_ref(),
        !active_tools.is_empty(),
    ) {
        Ok(g) => g,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, msg),
    };

    let prompt_text = match render_qwen4_prompt(
        &req.messages,
        &RenderOpts {
            effort,
            preserve_thinking,
            tools: &active_tools,
            add_generation_prompt: true,
        },
    ) {
        Ok(p) => p,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, msg),
    };

    let prompt_text = if let Some(instr) = tool_instruction.as_deref() {
        let mut p = prompt_text;
        apply_tool_instruction(&mut p, Some(instr));
        p
    } else {
        prompt_text
    };

    let explicit_max = req.max_completion_tokens.or(req.max_tokens).is_some();
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(4096)
        .clamp(1, state.max_seq_len);
    let sampling = match (SamplingParams {
        temperature: req.temperature,
        top_p: req.top_p,
        seed: req.seed,
        top_k: req.top_k,
        min_p: req.min_p,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        logit_bias: req.logit_bias.clone(),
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
    let stop_seqs: Vec<String> = req.stop.map(|s| s.into_vec()).unwrap_or_default();
    let stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    let req_id = next_req_id();
    let created = now_unix();
    let pre_opened_think = effort.thinking_enabled();
    let im_end_id = state.im_end_id;

    let eos_id = state.eos_token_id;
    let mut stop_token_ids = vec![eos_id];
    if let Some(im_end) = im_end_id
        && !stop_token_ids.contains(&im_end)
    {
        stop_token_ids.push(im_end);
    }

    let tok_arc = state.tok.clone();
    let prompt_ids = match tokio::task::spawn_blocking(move || {
        tok_arc
            .encode_ids(&prompt_text)
            .map_err(|e| format!("tokenize: {e}"))
    })
    .await
    {
        Ok(Ok(ids)) => ids,
        Ok(Err(e)) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => {
            return api_error(StatusCode::INTERNAL_SERVER_ERROR, format!("task join: {e}"));
        }
    };
    let prompt_len = prompt_ids.len();
    if let Err(e) = check_context(prompt_len, max_tokens, explicit_max, state.max_seq_len) {
        return api_error_code(
            StatusCode::BAD_REQUEST,
            e,
            "context_length_exceeded",
            Some("messages"),
        );
    }

    if !stream {
        let scheduler = state.scheduler.clone();
        let progress = state.progress.clone();
        let req_id_bg = req_id.clone();
        let tools_bg = active_tools;

        let prompt_len = prompt_ids.len();

        let (token_tx, mut token_rx) = mpsc::unbounded_channel::<TokenEvent>();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let ticket = progress.enqueue();
        let gen_opts = GenerateOpts {
            max_tokens,
            stop_on_eos: true,
            record_routed_experts: false,
            sampling,
        };
        let constraint = structured::build_constraint(
            compiled_grammar,
            state.vocab_index.clone(),
            stop_token_ids.clone(),
            pre_opened_think,
            state.think_close_id,
        );
        if let Err(e) = scheduler.submit(SubmitRequest {
            req_id: req_id_bg.clone(),
            prompt_ids,
            gen_opts,
            stop_token_ids,
            token_tx,
            cancel_flag: cancel_flag.clone(),
            queue_ticket: ticket,
            logprobs: logprobs_top,
            constraint,
        }) {
            return api_error(StatusCode::INTERNAL_SERVER_ERROR, e);
        }

        let mut acc_ids: Vec<u32> = Vec::with_capacity(max_tokens.min(4096));
        let mut lp_entries: Vec<crate::openai::TokenLogprobInfo> = Vec::new();
        let mut total_gen = 0usize;
        let mut cached_tok = 0usize;
        let mut hit_stop = false;
        let mut timer = RequestTimer::start();
        let tok_arc = state.tok.clone();

        while let Some(ev) = token_rx.recv().await {
            match ev {
                TokenEvent::Token {
                    token_id: tid,
                    logprob,
                    details,
                } => {
                    total_gen += 1;
                    timer.on_token();
                    if tid == eos_id || Some(tid) == im_end_id {
                        hit_stop = true;
                        cancel_flag.store(true, Ordering::Relaxed);
                        break;
                    }
                    acc_ids.push(tid);
                    if let Some(n) = logprobs_top {
                        lp_entries.push(token_logprob_info(
                            &tok_arc,
                            tid,
                            details.as_ref(),
                            logprob,
                            n,
                        ));
                    }
                    if !stop_seqs.is_empty()
                        && let Ok(full) = tok_arc.decode_ids_raw(&acc_ids)
                        && stop_seqs.iter().any(|s| !s.is_empty() && full.ends_with(s))
                    {
                        hit_stop = true;
                        cancel_flag.store(true, Ordering::Relaxed);
                        break;
                    }
                }
                TokenEvent::Prefilled { cached_tokens } => cached_tok = cached_tokens,
                TokenEvent::Done => break,
                TokenEvent::Error(e) => {
                    timer.finish(&state.metrics, prompt_len, cached_tok, true);
                    return engine_error_response(e);
                }
            }
        }

        let mut raw_text = match tok_arc.decode_ids_raw(&acc_ids) {
            Ok(s) => s,
            Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, format!("decode: {e}")),
        };
        for s in &stop_seqs {
            if !s.is_empty()
                && let Some(idx) = raw_text.find(s)
            {
                raw_text.truncate(idx);
                hit_stop = true;
            }
        }

        timer.finish(&state.metrics, prompt_len, cached_tok, false);
        let tools_count = tools_bg.len();
        let mut parser = OutputParser::new(&req_id_bg, pre_opened_think, tools_bg);
        let mut parsed = parser.feed(&raw_text);
        let tail = parser.finish();
        parsed.reasoning.push_str(&tail.reasoning);
        parsed.content.push_str(&tail.content);
        parsed.tool_calls.extend(tail.tool_calls);

        let has_tools = !parsed.tool_calls.is_empty();
        let finish_reason = if has_tools {
            "tool_calls"
        } else if hit_stop {
            "stop"
        } else {
            "length"
        }
        .to_string();

        let content = if has_tools && parsed.content.trim().is_empty() {
            None
        } else {
            Some(parsed.content)
        };
        let reasoning_content = if parsed.reasoning.is_empty() {
            None
        } else {
            Some(parsed.reasoning)
        };
        let tool_calls = if parsed.tool_calls.is_empty() {
            None
        } else {
            Some(parsed.tool_calls)
        };

        let message = ChatResponseMessage {
            role: "assistant".into(),
            content,
            reasoning_content,
            tool_calls,
        };
        progress.log_line(&format!(
            "phonon-server: req={} stream=false effort={} tools={} prompt_tok={} cached_tok={} gen_tok={} tool_calls={} finish={}",
            req_id_bg,
            effort.as_str(),
            tools_count,
            prompt_len,
            cached_tok,
            total_gen,
            message.tool_calls.as_ref().map(|v| v.len()).unwrap_or(0),
            finish_reason
        ));

        Json(ChatCompletionResponse {
            id: req_id,
            object: "chat.completion",
            created,
            model,
            choices: vec![ChatChoice {
                index: 0,
                message,
                finish_reason,
                logprobs: logprobs_top.map(|_| crate::openai::ChoiceLogprobs {
                    content: lp_entries,
                }),
            }],
            usage: Usage {
                prompt_tokens: prompt_len,
                completion_tokens: total_gen,
                total_tokens: prompt_len + total_gen,
                prompt_tokens_details: Some(PromptTokensDetails {
                    cached_tokens: cached_tok,
                }),
            },
        })
        .into_response()
    } else {
        let (tx, rx) = mpsc::unbounded_channel::<Event>();
        let scheduler = state.scheduler.clone();
        let progress = state.progress.clone();
        let tok_arc = state.tok.clone();
        let req_id_bg = req_id.clone();
        let model_bg = model.clone();
        let tools_bg = active_tools;
        let vocab_index_bg = state.vocab_index.clone();
        let think_close_id_bg = state.think_close_id;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_for_stream = cancel_flag.clone();
        let prompt_ids_stream = prompt_ids;

        tokio::spawn(async move {
            let prompt_ids = prompt_ids_stream;
            let prompt_tokens = prompt_ids.len();

            let (token_tx, mut token_rx) = mpsc::unbounded_channel::<TokenEvent>();
            let ticket = progress.enqueue();
            let gen_opts = GenerateOpts {
                max_tokens,
                stop_on_eos: true,
                record_routed_experts: false,
                sampling,
            };
            let constraint = structured::build_constraint(
                compiled_grammar,
                vocab_index_bg,
                stop_token_ids.clone(),
                pre_opened_think,
                think_close_id_bg,
            );
            if let Err(e) = scheduler.submit(SubmitRequest {
                req_id: req_id_bg.clone(),
                prompt_ids,
                gen_opts,
                stop_token_ids,
                token_tx,
                cancel_flag: cancel_flag.clone(),
                queue_ticket: ticket,
                logprobs: logprobs_top,
                constraint,
            }) {
                let _ = tx.send(Event::default().data(format!("{{\"error\":\"{e}\"}}")));
                return;
            }

            let init_chunk = ChatCompletionChunk {
                id: req_id_bg.clone(),
                object: "chat.completion.chunk",
                created,
                model: model_bg.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: Some("assistant".into()),
                        ..Default::default()
                    },
                    finish_reason: None,
                    logprobs: logprobs_top.map(|_| None),
                }],
                usage: None,
            };
            if let Ok(s) = serde_json::to_string(&init_chunk)
                && tx.send(Event::default().data(s)).is_err()
            {
                cancel_flag.store(true, Ordering::Relaxed);
                return;
            }

            let mut acc_ids: Vec<u32> = Vec::with_capacity(max_tokens.min(4096));
            let mut prev_text = String::new();
            let mut hit_stop = false;
            let mut hit_error = false;
            let mut cached_tok = 0usize;
            let mut timer = RequestTimer::start();
            let mut completion_tokens = 0usize;
            let tools_count = tools_bg.len();
            let mut parser = OutputParser::new(&req_id_bg, pre_opened_think, tools_bg);
            let mut next_stream_tool_idx = 0usize;
            let mut pending_lp: Vec<crate::openai::TokenLogprobInfo> = Vec::new();

            while let Some(ev) = token_rx.recv().await {
                match ev {
                    TokenEvent::Token {
                        token_id: tid,
                        logprob,
                        details,
                    } => {
                        completion_tokens += 1;
                        timer.on_token();
                        if tid == eos_id || Some(tid) == im_end_id {
                            hit_stop = true;
                            cancel_flag.store(true, Ordering::Relaxed);
                            break;
                        }
                        acc_ids.push(tid);
                        if let Some(n) = logprobs_top {
                            pending_lp.push(token_logprob_info(
                                &tok_arc,
                                tid,
                                details.as_ref(),
                                logprob,
                                n,
                            ));
                        }
                        let Ok(full) = tok_arc.decode_ids_raw(&acc_ids) else {
                            continue;
                        };
                        if full.len() <= prev_text.len() || !full.is_char_boundary(prev_text.len())
                        {
                            continue;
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
                            let parsed = parser.feed(&delta);
                            if !parsed.is_empty()
                                && !emit_parse_output(
                                    &tx,
                                    &req_id_bg,
                                    created,
                                    &model_bg,
                                    parsed,
                                    &mut next_stream_tool_idx,
                                    logprobs_top.map(|_| &mut pending_lp),
                                )
                            {
                                cancel_flag.store(true, Ordering::Relaxed);
                                return;
                            }
                        }
                        if hit_stop {
                            cancel_flag.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                    TokenEvent::Prefilled { cached_tokens } => cached_tok = cached_tokens,
                    TokenEvent::Done => break,
                    TokenEvent::Error(_) => {
                        hit_error = true;
                        break;
                    }
                }
            }

            let tail = parser.finish();
            if !tail.is_empty() {
                let _ = emit_parse_output(
                    &tx,
                    &req_id_bg,
                    created,
                    &model_bg,
                    tail,
                    &mut next_stream_tool_idx,
                    logprobs_top.map(|_| &mut pending_lp),
                );
            }
            if logprobs_top.is_some() && !pending_lp.is_empty() {
                let chunk = ChatCompletionChunk {
                    id: req_id_bg.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model_bg.clone(),
                    choices: vec![ChatChunkChoice {
                        index: 0,
                        delta: ChatDelta::default(),
                        finish_reason: None,
                        logprobs: Some(Some(crate::openai::ChoiceLogprobs {
                            content: std::mem::take(&mut pending_lp),
                        })),
                    }],
                    usage: None,
                };
                if let Ok(s) = serde_json::to_string(&chunk) {
                    let _ = tx.send(Event::default().data(s));
                }
            }

            timer.finish(&state.metrics, prompt_tokens, cached_tok, hit_error);
            let finish_reason = if parser.tool_call_count() > 0 {
                "tool_calls"
            } else if hit_stop || hit_error {
                "stop"
            } else {
                "length"
            };

            let final_chunk = ChatCompletionChunk {
                id: req_id_bg.clone(),
                object: "chat.completion.chunk",
                created,
                model: model_bg.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta::default(),
                    finish_reason: Some(finish_reason.into()),
                    logprobs: logprobs_top.map(|_| None),
                }],
                usage: None,
            };
            if let Ok(s) = serde_json::to_string(&final_chunk) {
                let _ = tx.send(Event::default().data(s));
            }

            if include_usage {
                let usage_chunk = ChatCompletionChunk {
                    id: req_id_bg.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model_bg,
                    choices: vec![],
                    usage: Some(Usage {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens + completion_tokens,
                        prompt_tokens_details: Some(PromptTokensDetails {
                            cached_tokens: cached_tok,
                        }),
                    }),
                };
                if let Ok(s) = serde_json::to_string(&usage_chunk) {
                    let _ = tx.send(Event::default().data(s));
                }
            }

            progress.log_line(&format!(
                "phonon-server: req={} stream=true effort={} tools={} prompt_tok={} cached_tok={} gen_tok={} tool_calls={} finish={}",
                req_id_bg,
                effort.as_str(),
                tools_count,
                prompt_tokens,
                cached_tok,
                completion_tokens,
                parser.tool_call_count(),
                finish_reason
            ));
            let _ = tx.send(Event::default().data("[DONE]"));
        });

        struct CancelOnDrop(Arc<AtomicBool>);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let guard = CancelOnDrop(cancel_for_stream);
        let stream = UnboundedReceiverStream::new(rx).map(move |ev| {
            let _keep = &guard;
            Ok::<Event, Infallible>(ev)
        });
        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    }
}

#[cfg(test)]
mod sampler_request_tests {
    use super::*;
    use serde_json::json;

    fn req(v: serde_json::Value) -> ChatCompletionRequest {
        let mut o = v.as_object().unwrap().clone();
        o.insert(
            "messages".into(),
            json!([{"role": "user", "content": "Hi"}]),
        );
        serde_json::from_value(Value::Object(o)).unwrap()
    }

    #[test]
    fn host_parse_sampling_defaults_are_inactive() {
        let c = parse_sampling(&req(json!({}))).unwrap();
        assert!(c.is_default());
    }

    #[test]
    fn host_parse_sampling_reads_all_controls() {
        let c = parse_sampling(&req(json!({
            "top_k": 40, "min_p": 0.05, "repetition_penalty": 1.1,
            "presence_penalty": 0.5, "frequency_penalty": -0.25,
            "logit_bias": {"123": 5.0, "7": -100.0, "9": 0.0}
        })))
        .unwrap();
        assert_eq!(c.top_k, 40);
        assert_eq!(c.min_p, 0.05);
        assert_eq!(c.repetition_penalty, 1.1);
        assert_eq!(c.presence_penalty, 0.5);
        assert_eq!(c.frequency_penalty, -0.25);
        let mut b = c.logit_bias.clone();
        b.sort_by_key(|x| x.0);
        assert_eq!(b, vec![(7, -100.0), (123, 5.0)]);
        assert!(!c.is_default());
    }

    #[test]
    fn host_parse_sampling_rejects_out_of_range() {
        for (v, p) in [
            (json!({"top_k": -1}), "top_k"),
            (json!({"min_p": 1.5}), "min_p"),
            (json!({"min_p": -0.1}), "min_p"),
            (json!({"repetition_penalty": 0.0}), "repetition_penalty"),
            (json!({"presence_penalty": 2.5}), "presence_penalty"),
            (json!({"frequency_penalty": -3.0}), "frequency_penalty"),
            (json!({"logit_bias": {"abc": 1.0}}), "logit_bias"),
            (json!({"logit_bias": {"5": 101.0}}), "logit_bias"),
        ] {
            let e = parse_sampling(&req(v.clone())).unwrap_err();
            assert_eq!(e.0, p, "{v}");
        }
    }

    #[test]
    fn host_parse_logprobs_rules() {
        assert_eq!(parse_logprobs(&req(json!({}))).unwrap(), None);
        assert_eq!(
            parse_logprobs(&req(json!({"logprobs": false}))).unwrap(),
            None
        );
        assert_eq!(
            parse_logprobs(&req(json!({"logprobs": true}))).unwrap(),
            Some(0)
        );
        assert_eq!(
            parse_logprobs(&req(json!({"logprobs": true, "top_logprobs": 5}))).unwrap(),
            Some(5)
        );
        assert_eq!(
            parse_logprobs(&req(json!({"top_logprobs": 5})))
                .unwrap_err()
                .0,
            "top_logprobs"
        );
        assert_eq!(
            parse_logprobs(&req(json!({"logprobs": true, "top_logprobs": 21})))
                .unwrap_err()
                .0,
            "top_logprobs"
        );
    }

    #[test]
    fn host_default_choice_has_no_logprobs_field() {
        let c = ChatChoice {
            index: 0,
            message: ChatResponseMessage {
                role: "assistant".into(),
                content: Some("x".into()),
                reasoning_content: None,
                tool_calls: None,
            },
            finish_reason: "stop".into(),
            logprobs: None,
        };
        let s = serde_json::to_string(&c).unwrap();
        assert!(!s.contains("logprobs"), "{s}");
    }

    #[test]
    fn host_logprobs_shape_matches_openai() {
        let c = ChatChoice {
            index: 0,
            message: ChatResponseMessage {
                role: "assistant".into(),
                content: Some("x".into()),
                reasoning_content: None,
                tool_calls: None,
            },
            finish_reason: "stop".into(),
            logprobs: Some(crate::openai::ChoiceLogprobs {
                content: vec![crate::openai::TokenLogprobInfo {
                    token: "x".into(),
                    logprob: -0.5,
                    bytes: Some(vec![120]),
                    top_logprobs: vec![crate::openai::TopLogprobInfo {
                        token: "y".into(),
                        logprob: -1.0,
                        bytes: Some(vec![121]),
                    }],
                }],
            }),
        };
        let v = serde_json::to_value(&c).unwrap();
        assert_eq!(v["logprobs"]["content"][0]["token"], "x");
        assert_eq!(v["logprobs"]["content"][0]["bytes"][0], 120);
        assert_eq!(v["logprobs"]["content"][0]["top_logprobs"][0]["token"], "y");
    }
}
