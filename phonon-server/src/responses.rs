//! `POST /v1/responses` (stateless OpenAI Responses API).
//!
//! The request is converted into the chat message list, rendered with the same
//! chat template as `/v1/chat/completions`, and generated through the shared
//! generation driver. Output is split into reasoning, message and function-call
//! items with the same output parser as chat completions.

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

use crate::chat_template::{
    ChatMessage, RenderOpts, ToolCall, ToolCallFunction, render_qwen4_prompt, resolve_effort,
};
use crate::generate::{Finish, GenParams, run_generation};
use crate::parser::{OutputParser, ParseOutput};
use crate::request_params::{
    SamplingParams, apply_tool_instruction, check_context, is_context_error, parse_tool_choice,
    select_tools,
};
use crate::{AppState, api_error, api_error_code, api_error_param, next_req_id, now_unix};

#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub input: Option<Value>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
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
    pub stream: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub reasoning: Option<Value>,
    #[serde(default)]
    pub text: Option<Value>,
    #[serde(default)]
    pub previous_response_id: Option<Value>,
    #[serde(default)]
    pub store: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<crate::openai::ChatTemplateKwargs>,
}

fn content_text(v: Option<&Value>) -> Result<String, String> {
    match v {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push_str(s);
                    continue;
                }
                let ty = p.get("type").and_then(|t| t.as_str()).unwrap_or("");
                match ty {
                    "input_text" | "output_text" | "text" | "summary_text" | "reasoning_text" => {
                        out.push_str(p.get("text").and_then(|t| t.as_str()).unwrap_or(""));
                    }
                    "refusal" => {
                        out.push_str(p.get("refusal").and_then(|t| t.as_str()).unwrap_or(""));
                    }
                    other => {
                        return Err(format!(
                            "input content part type {other:?} is not supported (text only)"
                        ));
                    }
                }
            }
            Ok(out)
        }
        Some(_) => Err("message content must be a string or a list of content parts".into()),
    }
}

fn output_text(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

/// Convert Responses `input` (+ `instructions`) into chat messages.
pub fn input_to_messages(
    input: Option<&Value>,
    instructions: Option<&str>,
) -> Result<Vec<ChatMessage>, String> {
    let mut msgs: Vec<ChatMessage> = Vec::new();
    if let Some(instr) = instructions
        && !instr.is_empty()
    {
        msgs.push(ChatMessage::text("system", instr));
    }
    match input {
        None | Some(Value::Null) => return Err("\"input\" is required".into()),
        Some(Value::String(s)) => {
            msgs.push(ChatMessage::text("user", s));
            return Ok(msgs);
        }
        Some(Value::Array(items)) => {
            // Reasoning text waiting to be attached to the next assistant item.
            let mut pending_reasoning = String::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    msgs.push(ChatMessage::text("user", s));
                    continue;
                }
                let ty = item
                    .get("type")
                    .and_then(|t| t.as_str())
                    .unwrap_or("message");
                match ty {
                    "message" => {
                        let role = item
                            .get("role")
                            .and_then(|r| r.as_str())
                            .ok_or("input message is missing \"role\"")?;
                        let text = content_text(item.get("content"))?;
                        match role {
                            "assistant" => {
                                let mut m = ChatMessage::text("assistant", text);
                                if !pending_reasoning.is_empty() {
                                    m.reasoning_content =
                                        Some(std::mem::take(&mut pending_reasoning));
                                }
                                msgs.push(m);
                            }
                            "user" | "system" | "developer" => {
                                msgs.push(ChatMessage::text(role, text));
                            }
                            other => {
                                return Err(format!("unsupported input message role {other:?}"));
                            }
                        }
                    }
                    "reasoning" => {
                        let mut t = content_text(item.get("content"))?;
                        if t.is_empty() {
                            t = content_text(item.get("summary"))?;
                        }
                        pending_reasoning.push_str(&t);
                    }
                    "function_call" => {
                        let name = item
                            .get("name")
                            .and_then(|n| n.as_str())
                            .ok_or("function_call item is missing \"name\"")?;
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(|c| c.as_str())
                            .unwrap_or("")
                            .to_string();
                        let arguments = match item.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                            None => "{}".to_string(),
                        };
                        let tc = ToolCall {
                            id: call_id,
                            call_type: "function".into(),
                            function: ToolCallFunction {
                                name: name.to_string(),
                                arguments,
                            },
                        };
                        // Group consecutive calls into one assistant turn.
                        let attach = msgs.last_mut().filter(|m| {
                            m.role == "assistant"
                                && m.tool_calls.is_some()
                                && m.content_text().is_empty()
                        });
                        if let Some(m) = attach {
                            m.tool_calls.as_mut().unwrap().push(tc);
                        } else {
                            let mut m = ChatMessage::text("assistant", "");
                            m.tool_calls = Some(vec![tc]);
                            if !pending_reasoning.is_empty() {
                                m.reasoning_content = Some(std::mem::take(&mut pending_reasoning));
                            }
                            msgs.push(m);
                        }
                    }
                    "function_call_output" => {
                        let call_id = item
                            .get("call_id")
                            .and_then(|c| c.as_str())
                            .unwrap_or("")
                            .to_string();
                        let mut m = ChatMessage::text("tool", output_text(item.get("output")));
                        m.tool_call_id = Some(call_id);
                        msgs.push(m);
                    }
                    other => {
                        return Err(format!("input item type {other:?} is not supported"));
                    }
                }
            }
        }
        Some(_) => return Err("\"input\" must be a string or a list of input items".into()),
    }
    if msgs.iter().all(|m| m.role == "system") {
        return Err("\"input\" must contain at least one message".into());
    }
    Ok(msgs)
}

/// Convert Responses-format tools to the chat tool format the template accepts.
fn normalize_tools(tools: Vec<Value>) -> Vec<Value> {
    tools
}

struct Prepared {
    prompt_text: String,
    tools: Vec<Value>,
    pre_opened_think: bool,
    effort_str: &'static str,
    max_tokens: usize,
    explicit_max: bool,
    sampling: Option<phonon_engine::engine::SamplingOpts>,
    model: String,
    tool_choice_echo: Value,
    compiled_grammar: Option<std::sync::Arc<phonon_grammar::CompiledGrammar>>,
}

fn prepare(state: &AppState, req: &ResponsesRequest) -> Result<Prepared, Response> {
    if req
        .previous_response_id
        .as_ref()
        .is_some_and(|v| !v.is_null())
    {
        return Err(api_error_code(
            StatusCode::BAD_REQUEST,
            "stateful responses are not supported: previous_response_id cannot be used; resend the full conversation in \"input\"",
            "unsupported_parameter",
            Some("previous_response_id"),
        ));
    }
    if req.store == Some(true) {
        return Err(api_error_code(
            StatusCode::BAD_REQUEST,
            "stateful responses are not supported: store=true cannot be used",
            "unsupported_parameter",
            Some("store"),
        ));
    }
    let raw_text_format = req.text.as_ref().and_then(|t| t.get("format")).cloned();

    let messages = input_to_messages(req.input.as_ref(), req.instructions.as_deref())
        .map_err(|e| api_error(StatusCode::BAD_REQUEST, e))?;

    let kwargs = req.chat_template_kwargs.clone().unwrap_or_default();
    let effort_raw = req
        .reasoning
        .as_ref()
        .and_then(|r| r.get("effort"))
        .and_then(|e| e.as_str())
        .or(kwargs.reasoning_effort.as_deref());
    let effort = resolve_effort(kwargs.enable_thinking, effort_raw, state.default_thinking)
        .map_err(|e| api_error(StatusCode::BAD_REQUEST, e))?;

    let choice = parse_tool_choice(req.tool_choice.as_ref())
        .map_err(|e| api_error(StatusCode::BAD_REQUEST, e))?;
    let selection = select_tools(
        &choice,
        normalize_tools(req.tools.clone().unwrap_or_default()),
        false,
    )
    .map_err(|e| {
        api_error_code(
            StatusCode::BAD_REQUEST,
            e,
            "unsupported_parameter",
            Some("tool_choice"),
        )
    })?;

    let mut prompt_text = render_qwen4_prompt(
        &messages,
        &RenderOpts {
            effort,
            preserve_thinking: kwargs.preserve_thinking.unwrap_or(true),
            tools: &selection.tools,
            add_generation_prompt: true,
        },
    )
    .map_err(|e| api_error(StatusCode::BAD_REQUEST, e))?;
    apply_tool_instruction(&mut prompt_text, selection.instruction.as_deref());

    let normalized_rf = if let Some(fmt) = raw_text_format {
        let ty = fmt.get("type").and_then(|t| t.as_str()).unwrap_or("text");
        match ty {
            "text" => Some(json!({"type": "text"})),
            "json_object" => Some(json!({"type": "json_object"})),
            "json_schema" => {
                if fmt.get("json_schema").is_some() {
                    Some(fmt)
                } else {
                    let mut inner = serde_json::Map::new();
                    if let Some(obj) = fmt.as_object() {
                        for (k, v) in obj {
                            if k != "type" {
                                inner.insert(k.clone(), v.clone());
                            }
                        }
                    }
                    Some(json!({"type": "json_schema", "json_schema": Value::Object(inner)}))
                }
            }
            other => {
                return Err(api_error_code(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "text.format type {other:?} is not supported (expected 'text', 'json_object', or 'json_schema')"
                    ),
                    "unsupported_parameter",
                    Some("text.format"),
                ));
            }
        }
    } else {
        None
    };
    let compiled_grammar = crate::structured::compile_request_response_format(
        normalized_rf.as_ref(),
        !selection.tools.is_empty(),
    )
    .map_err(|msg| {
        api_error_code(
            StatusCode::BAD_REQUEST,
            msg,
            "invalid_value",
            Some("text.format"),
        )
    })?;

    Ok(Prepared {
        prompt_text,
        tools: selection.tools,
        pre_opened_think: effort.thinking_enabled(),
        effort_str: effort.as_str(),
        max_tokens: req
            .max_output_tokens
            .unwrap_or(4096)
            .clamp(1, state.max_seq_len),
        explicit_max: req.max_output_tokens.is_some(),
        sampling: (SamplingParams {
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
        .map_err(|(param, msg)| {
            api_error_param(
                StatusCode::BAD_REQUEST,
                msg,
                Some(param),
                Some("invalid_value"),
            )
        })?,
        model: req.model.clone().unwrap_or_else(|| state.model_id.clone()),
        tool_choice_echo: req.tool_choice.clone().unwrap_or(json!("auto")),
        compiled_grammar,
    })
}

/// Collected parsed output.
#[derive(Default)]
struct Collected {
    reasoning: String,
    content: String,
    tool_calls: Vec<ToolCall>,
}

impl Collected {
    fn add(&mut self, out: ParseOutput) {
        self.reasoning.push_str(&out.reasoning);
        self.content.push_str(&out.content);
        self.tool_calls.extend(out.tool_calls);
    }
}

struct Ids {
    resp: String,
    reasoning: String,
    message: String,
}

fn make_ids() -> Ids {
    let n = next_req_id();
    let n = n.trim_start_matches("chatcmpl-phonon-").to_string();
    Ids {
        resp: format!("resp_phonon_{n}"),
        reasoning: format!("rs_phonon_{n}"),
        message: format!("msg_phonon_{n}"),
    }
}

fn fc_id(call_id: &str) -> String {
    format!("fc_{}", call_id.trim_start_matches("call_"))
}

fn reasoning_item(id: &str, text: &str) -> Value {
    json!({
        "type": "reasoning",
        "id": id,
        "summary": [],
        "content": [{"type": "reasoning_text", "text": text}],
    })
}

fn message_item(id: &str, text: &str, status: &str) -> Value {
    json!({
        "type": "message",
        "id": id,
        "status": status,
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    })
}

fn function_call_item(tc: &ToolCall, status: &str) -> Value {
    json!({
        "type": "function_call",
        "id": fc_id(&tc.id),
        "call_id": tc.id,
        "name": tc.function.name,
        "arguments": tc.function.arguments,
        "status": status,
    })
}

fn usage_json(input: usize, output: usize, cached: usize) -> Value {
    json!({
        "input_tokens": input,
        "output_tokens": output,
        "total_tokens": input + output,
        "input_tokens_details": {"cached_tokens": cached},
    })
}

#[allow(clippy::too_many_arguments)]
fn response_object(
    ids: &Ids,
    created: u64,
    model: &str,
    req: &ResponsesRequest,
    tool_choice: &Value,
    status: &str,
    output: Vec<Value>,
    usage: Option<Value>,
    incomplete_reason: Option<&str>,
) -> Value {
    let text_out: String = output
        .iter()
        .filter(|o| o["type"] == "message")
        .filter_map(|o| o["content"][0]["text"].as_str())
        .collect();
    json!({
        "id": ids.resp,
        "object": "response",
        "created_at": created,
        "status": status,
        "error": null,
        "incomplete_details": incomplete_reason.map(|r| json!({"reason": r})),
        "instructions": req.instructions,
        "max_output_tokens": req.max_output_tokens,
        "model": model,
        "output": output,
        "output_text": text_out,
        "parallel_tool_calls": req.parallel_tool_calls.unwrap_or(true),
        "previous_response_id": null,
        "reasoning": req.reasoning.clone().unwrap_or(json!({"effort": null, "summary": null})),
        "store": false,
        "temperature": req.temperature.unwrap_or(0.0),
        "text": {"format": {"type": "text"}},
        "tool_choice": tool_choice,
        "tools": req.tools.clone().unwrap_or_default(),
        "top_p": req.top_p.unwrap_or(1.0),
        "truncation": "disabled",
        "usage": usage,
        "metadata": {},
    })
}

fn build_output(ids: &Ids, c: &Collected, status: &str) -> Vec<Value> {
    let mut out = Vec::new();
    if !c.reasoning.is_empty() {
        out.push(reasoning_item(&ids.reasoning, &c.reasoning));
    }
    if !c.content.is_empty() || c.tool_calls.is_empty() {
        out.push(message_item(&ids.message, &c.content, status));
    }
    for tc in &c.tool_calls {
        out.push(function_call_item(tc, status));
    }
    out
}

async fn tokenize_prompt(state: &AppState, text: String) -> Result<Vec<u32>, Response> {
    let tok = state.tok.clone();
    match tokio::task::spawn_blocking(move || tok.encode_ids(&text)).await {
        Ok(Ok(ids)) => Ok(ids),
        Ok(Err(e)) => Err(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("tokenize: {e}"),
        )),
        Err(e) => Err(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("task join: {e}"),
        )),
    }
}

fn engine_err(msg: String) -> Response {
    if is_context_error(&msg) {
        api_error_code(
            StatusCode::BAD_REQUEST,
            msg,
            "context_length_exceeded",
            Some("input"),
        )
    } else {
        api_error(StatusCode::INTERNAL_SERVER_ERROR, msg)
    }
}

pub async fn handle_responses(State(state): State<AppState>, Json(body): Json<Value>) -> Response {
    if let Some((param, msg)) = crate::params::check_unsupported(&body) {
        return api_error_param(
            StatusCode::BAD_REQUEST,
            msg,
            Some(param),
            Some("unsupported_parameter"),
        );
    }
    let req: ResponsesRequest = match serde_json::from_value(body) {
        Ok(r) => r,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                format!("invalid request body: {e}"),
            );
        }
    };
    let p = match prepare(&state, &req) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let prompt_ids = match tokenize_prompt(&state, p.prompt_text.clone()).await {
        Ok(ids) => ids,
        Err(r) => return r,
    };
    if let Err(e) = check_context(
        prompt_ids.len(),
        p.max_tokens,
        p.explicit_max,
        state.max_seq_len,
    ) {
        return api_error_code(
            StatusCode::BAD_REQUEST,
            e,
            "context_length_exceeded",
            Some("input"),
        );
    }
    let ids = make_ids();
    let created = now_unix();
    let stream = req.stream.unwrap_or(false);
    let parallel = req.parallel_tool_calls.unwrap_or(true);
    let mut stop_token_ids = vec![state.eos_token_id];
    if let Some(im_end) = state.im_end_id
        && !stop_token_ids.contains(&im_end)
    {
        stop_token_ids.push(im_end);
    }
    let constraint = crate::structured::build_constraint(
        p.compiled_grammar,
        state.vocab_index.clone(),
        stop_token_ids,
        p.pre_opened_think,
        state.think_close_id,
    );
    let params = GenParams {
        req_id: ids.resp.clone(),
        prompt_ids,
        max_tokens: p.max_tokens,
        sampling: p.sampling,
        stop_seqs: Vec::new(),
        constraint,
    };

    if !stream {
        let sum = match run_generation(&state, params, |_| true).await {
            Ok(s) => s,
            Err(crate::generate::GenError::Submit(m) | crate::generate::GenError::Engine(m)) => {
                return engine_err(m);
            }
        };
        let mut parser = OutputParser::new(&ids.resp, p.pre_opened_think, p.tools.clone());
        let mut c = Collected::default();
        c.add(parser.feed(&sum.text));
        c.add(parser.finish());
        if !parallel {
            c.tool_calls.truncate(1);
        }
        let length = sum.finish != Finish::Stop;
        let status = if length { "incomplete" } else { "completed" };
        let item_status = if length { "incomplete" } else { "completed" };
        let output = build_output(&ids, &c, item_status);
        state.progress.log_line(&format!(
            "phonon-server: req={} endpoint=responses stream=false effort={} tools={} prompt_tok={} cached_tok={} gen_tok={} tool_calls={} status={}",
            ids.resp, p.effort_str, p.tools.len(), sum.prompt_tokens, sum.cached_tokens,
            sum.completion_tokens, c.tool_calls.len(), status
        ));
        return Json(response_object(
            &ids,
            created,
            &p.model,
            &req,
            &p.tool_choice_echo,
            status,
            output,
            Some(usage_json(
                sum.prompt_tokens,
                sum.completion_tokens,
                sum.cached_tokens,
            )),
            if length {
                Some("max_output_tokens")
            } else {
                None
            },
        ))
        .into_response();
    }

    let (tx, rx) = mpsc::unbounded_channel::<Event>();
    tokio::spawn(async move {
        let mut emitter = StreamEmitter::new(tx.clone(), ids, p.pre_opened_think);
        emitter.created(response_object(
            &emitter.ids,
            created,
            &p.model,
            &req,
            &p.tool_choice_echo,
            "in_progress",
            vec![],
            None,
            None,
        ));

        let mut parser = OutputParser::new(&emitter.ids.resp, p.pre_opened_think, p.tools.clone());
        let mut collected = Collected::default();
        let tx_alive = tx.clone();
        let result = run_generation(&state, params, |delta| {
            if tx_alive.is_closed() {
                return false;
            }
            let out = parser.feed(delta);
            emitter.emit_parsed(&out, parallel, &collected);
            collected.add(out);
            parallel || collected.tool_calls.is_empty()
        })
        .await;

        match result {
            Ok(sum) => {
                let tail = parser.finish();
                emitter.emit_parsed(&tail, parallel, &collected);
                collected.add(tail);
                if !parallel {
                    collected.tool_calls.truncate(1);
                }
                let length = sum.finish == Finish::Length;
                emitter.finish_items(&collected);
                let status = if length { "incomplete" } else { "completed" };
                let output = build_output(&emitter.ids, &collected, "completed");
                let obj = response_object(
                    &emitter.ids,
                    created,
                    &p.model,
                    &req,
                    &p.tool_choice_echo,
                    status,
                    output,
                    Some(usage_json(
                        sum.prompt_tokens,
                        sum.completion_tokens,
                        sum.cached_tokens,
                    )),
                    if length {
                        Some("max_output_tokens")
                    } else {
                        None
                    },
                );
                emitter.event(
                    if length {
                        "response.incomplete"
                    } else {
                        "response.completed"
                    },
                    json!({"response": obj}),
                );
                state.progress.log_line(&format!(
                    "phonon-server: req={} endpoint=responses stream=true effort={} tools={} prompt_tok={} cached_tok={} gen_tok={} tool_calls={} status={}",
                    emitter.ids.resp, p.effort_str, p.tools.len(), sum.prompt_tokens, sum.cached_tokens,
                    sum.completion_tokens, collected.tool_calls.len(), status
                ));
            }
            Err(crate::generate::GenError::Submit(m) | crate::generate::GenError::Engine(m)) => {
                emitter.event(
                    "response.failed",
                    json!({"response": {"id": emitter.ids.resp, "object": "response", "status": "failed", "error": {"code": "server_error", "message": m}}}),
                );
            }
        }
    });

    let stream = UnboundedReceiverStream::new(rx).map(Ok::<Event, Infallible>);
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// Emits Responses streaming events in order.
struct StreamEmitter {
    tx: mpsc::UnboundedSender<Event>,
    ids: Ids,
    seq: u64,
    next_output_index: usize,
    reasoning_index: Option<usize>,
    reasoning_open: bool,
    message_index: Option<usize>,
    message_text: String,
    reasoning_text: String,
    tool_items: Vec<(usize, ToolCall)>,
    thinking: bool,
}

impl StreamEmitter {
    fn new(tx: mpsc::UnboundedSender<Event>, ids: Ids, thinking: bool) -> Self {
        Self {
            tx,
            ids,
            seq: 0,
            next_output_index: 0,
            reasoning_index: None,
            reasoning_open: false,
            message_index: None,
            message_text: String::new(),
            reasoning_text: String::new(),
            tool_items: Vec::new(),
            thinking,
        }
    }

    fn event(&mut self, ty: &str, mut body: Value) {
        body["type"] = json!(ty);
        body["sequence_number"] = json!(self.seq);
        self.seq += 1;
        let _ = self
            .tx
            .send(Event::default().event(ty).data(body.to_string()));
    }

    fn created(&mut self, obj: Value) {
        self.event("response.created", json!({"response": obj.clone()}));
        self.event("response.in_progress", json!({"response": obj}));
    }

    fn open_reasoning(&mut self) {
        if self.reasoning_index.is_some() {
            return;
        }
        let idx = self.next_output_index;
        self.next_output_index += 1;
        self.reasoning_index = Some(idx);
        self.reasoning_open = true;
        self.event(
            "response.output_item.added",
            json!({"output_index": idx, "item": reasoning_item(&self.ids.reasoning, "")}),
        );
    }

    fn close_reasoning(&mut self) {
        if !self.reasoning_open {
            return;
        }
        self.reasoning_open = false;
        let idx = self.reasoning_index.unwrap();
        self.event(
            "response.reasoning_text.done",
            json!({"item_id": self.ids.reasoning, "output_index": idx, "content_index": 0, "text": self.reasoning_text}),
        );
        self.event(
            "response.output_item.done",
            json!({"output_index": idx, "item": reasoning_item(&self.ids.reasoning, &self.reasoning_text)}),
        );
    }

    fn open_message(&mut self) {
        if self.message_index.is_some() {
            return;
        }
        self.close_reasoning();
        let idx = self.next_output_index;
        self.next_output_index += 1;
        self.message_index = Some(idx);
        self.event(
            "response.output_item.added",
            json!({"output_index": idx, "item": message_item(&self.ids.message, "", "in_progress")}),
        );
        self.event(
            "response.content_part.added",
            json!({"item_id": self.ids.message, "output_index": idx, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}}),
        );
    }

    fn emit_parsed(&mut self, out: &ParseOutput, parallel: bool, so_far: &Collected) {
        if !out.reasoning.is_empty() {
            self.open_reasoning();
            self.reasoning_text.push_str(&out.reasoning);
            let idx = self.reasoning_index.unwrap();
            self.event(
                "response.reasoning_text.delta",
                json!({"item_id": self.ids.reasoning, "output_index": idx, "content_index": 0, "delta": out.reasoning}),
            );
        }
        if !out.content.is_empty() {
            self.open_message();
            self.message_text.push_str(&out.content);
            let idx = self.message_index.unwrap();
            self.event(
                "response.output_text.delta",
                json!({"item_id": self.ids.message, "output_index": idx, "content_index": 0, "delta": out.content, "logprobs": []}),
            );
        }
        for tc in &out.tool_calls {
            if !parallel && (!self.tool_items.is_empty() || !so_far.tool_calls.is_empty()) {
                break;
            }
            self.close_reasoning();
            let idx = self.next_output_index;
            self.next_output_index += 1;
            let mut started = tc.clone();
            started.function.arguments = String::new();
            self.event(
                "response.output_item.added",
                json!({"output_index": idx, "item": function_call_item(&started, "in_progress")}),
            );
            self.event(
                "response.function_call_arguments.delta",
                json!({"item_id": fc_id(&tc.id), "output_index": idx, "delta": tc.function.arguments}),
            );
            self.event(
                "response.function_call_arguments.done",
                json!({"item_id": fc_id(&tc.id), "output_index": idx, "arguments": tc.function.arguments}),
            );
            self.event(
                "response.output_item.done",
                json!({"output_index": idx, "item": function_call_item(tc, "completed")}),
            );
            self.tool_items.push((idx, tc.clone()));
        }
    }

    fn finish_items(&mut self, c: &Collected) {
        let _ = self.thinking;
        self.close_reasoning();
        if self.message_index.is_none() && c.tool_calls.is_empty() {
            self.open_message();
        }
        if let Some(idx) = self.message_index {
            self.event(
                "response.output_text.done",
                json!({"item_id": self.ids.message, "output_index": idx, "content_index": 0, "text": self.message_text, "logprobs": []}),
            );
            self.event(
                "response.content_part.done",
                json!({"item_id": self.ids.message, "output_index": idx, "content_index": 0, "part": {"type": "output_text", "text": self.message_text, "annotations": []}}),
            );
            self.event(
                "response.output_item.done",
                json!({"output_index": idx, "item": message_item(&self.ids.message, &self.message_text, "completed")}),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_converts_string_input_and_instructions() {
        let m = input_to_messages(Some(&json!("Hello")), Some("Be brief")).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].role, "system");
        assert_eq!(m[1].role, "user");
        assert_eq!(m[1].content_text(), "Hello");
    }

    #[test]
    fn host_converts_item_list_with_function_calls() {
        let input = json!([
            {"role": "user", "content": [{"type": "input_text", "text": "Weather?"}]},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Need tool"}]},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Malmo\"}"},
            {"type": "function_call", "call_id": "call_2", "name": "get_time", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "sunny"},
            {"type": "function_call_output", "call_id": "call_2", "output": "noon"}
        ]);
        let m = input_to_messages(Some(&input), None).unwrap();
        assert_eq!(m.len(), 4);
        assert_eq!(m[0].content_text(), "Weather?");
        assert_eq!(m[1].role, "assistant");
        let calls = m[1].tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(m[1].reasoning_content.as_deref(), Some("Need tool"));
        assert_eq!(m[2].role, "tool");
        assert_eq!(m[2].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(m[3].content_text(), "noon");
    }

    #[test]
    fn host_rejects_bad_input() {
        assert!(input_to_messages(None, None).is_err());
        assert!(
            input_to_messages(Some(&json!([{"type": "item_reference", "id": "x"}])), None).is_err()
        );
        assert!(
            input_to_messages(
                Some(&json!([{"role":"user","content":[{"type":"input_image","image_url":"x"}]}])),
                None
            )
            .is_err()
        );
        assert!(input_to_messages(Some(&json!([])), Some("only instructions")).is_err());
    }

    #[test]
    fn host_stream_event_order() {
        let (tx, mut rx) = mpsc::unbounded_channel::<Event>();
        let mut e = StreamEmitter::new(tx, make_ids(), true);
        e.created(json!({}));
        e.emit_parsed(
            &ParseOutput {
                reasoning: "thinking".into(),
                content: String::new(),
                tool_calls: vec![],
            },
            true,
            &Collected::default(),
        );
        e.emit_parsed(
            &ParseOutput {
                reasoning: String::new(),
                content: "Hi".into(),
                tool_calls: vec![],
            },
            true,
            &Collected::default(),
        );
        let c = Collected {
            reasoning: "thinking".into(),
            content: "Hi".into(),
            tool_calls: vec![],
        };
        e.finish_items(&c);
        e.event("response.completed", json!({"response": {}}));
        drop(e);
        let mut types = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            let dbg = format!("{ev:?}");
            types.push(dbg);
        }
        let joined = types.join("\n");
        let order = [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.reasoning_text.delta",
            "response.reasoning_text.done",
            "response.output_text.delta",
            "response.output_text.done",
            "response.completed",
        ];
        let mut pos = 0;
        for name in order {
            let found = joined[pos..]
                .find(name)
                .unwrap_or_else(|| panic!("missing {name} in {joined}"));
            pos += found + name.len();
        }
    }
}
