//! Qwen4 ChatML prompt renderer with thinking/reasoning effort and tool calling.
//!
//! Matches `models/source/nvfp4-official/tokenizer-compat/chat_template.jinja`.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// OpenAI chat message content: plain string or array of structured content parts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<Value>),
}

impl MessageContent {
    pub fn render_text(&self) -> String {
        match self {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Parts(parts) => {
                let mut out = String::new();
                for item in parts {
                    if let Some(s) = item.as_str() {
                        out.push_str(s);
                    } else if let Some(obj) = item.as_object() {
                        match obj.get("type").and_then(|v| v.as_str()) {
                            Some("text") => {
                                if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                                    out.push_str(t);
                                }
                            }
                            Some("image") | Some("image_url") => {
                                out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                            }
                            Some("video") | Some("video_url") => {
                                out.push_str("<|vision_start|><|video_pad|><|vision_end|>");
                            }
                            Some("audio") | Some("audio_url") => {
                                out.push_str("<|audio_start|><|audio_pad|><|audio_end|>");
                            }
                            _ => {}
                        }
                    }
                }
                out
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ToolCallFunction,
}

/// Incoming OpenAI chat message (supports system, developer, user, assistant, tool).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContent>,
    #[serde(default, alias = "reasoning")]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(MessageContent::Text(content.into())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn content_text(&self) -> String {
        self.content
            .as_ref()
            .map(MessageContent::render_text)
            .unwrap_or_default()
    }
}

/// Resolved Qwen4 reasoning effort level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::Off => "off",
            ReasoningEffort::Low => "low",
            ReasoningEffort::High => "high",
            ReasoningEffort::XHigh => "xhigh",
        }
    }

    pub fn thinking_enabled(self) -> bool {
        self != ReasoningEffort::Off
    }

    pub fn parse_alias(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" => Ok(ReasoningEffort::Off),
            "low" | "minimal" => Ok(ReasoningEffort::Low),
            "high" | "medium" | "on" | "true" => Ok(ReasoningEffort::High),
            "xhigh" | "max" => Ok(ReasoningEffort::XHigh),
            other => Err(format!(
                "unsupported reasoning_effort {other:?} (expected off|low|high|xhigh)"
            )),
        }
    }
}

/// Resolve effective Qwen4 `effort` from per-request `enable_thinking`,
/// `reasoning_effort`, and server default `default_thinking`.
pub fn resolve_effort(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    default_thinking: bool,
) -> Result<ReasoningEffort, String> {
    let parsed_effort = match reasoning_effort {
        Some(s) => Some(ReasoningEffort::parse_alias(s)?),
        None => None,
    };

    match (enable_thinking, parsed_effort) {
        (None, Some(e)) => Ok(e),
        (None, None) => Ok(if default_thinking {
            ReasoningEffort::High
        } else {
            ReasoningEffort::Off
        }),
        (Some(true), Some(ReasoningEffort::Off)) => Err(
            "conflicting thinking settings: enable_thinking=true with reasoning_effort=off"
                .to_string(),
        ),
        (Some(true), Some(e)) => Ok(e),
        (Some(true), None) => Ok(ReasoningEffort::High),
        (Some(false), Some(e)) if e != ReasoningEffort::Off => Err(format!(
            "conflicting thinking settings: enable_thinking=false with reasoning_effort={}",
            e.as_str()
        )),
        (Some(false), _) => Ok(ReasoningEffort::Off),
    }
}

#[derive(Debug, Clone)]
pub struct RenderOpts<'a> {
    pub effort: ReasoningEffort,
    pub preserve_thinking: bool,
    pub tools: &'a [Value],
    pub add_generation_prompt: bool,
}

impl Default for RenderOpts<'_> {
    fn default() -> Self {
        Self {
            effort: ReasoningEffort::High,
            preserve_thinking: true,
            tools: &[],
            add_generation_prompt: true,
        }
    }
}

fn render_tools_block(tools: &[Value]) -> Result<String, String> {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        let obj = tool
            .as_object()
            .ok_or_else(|| format!("unexpected tool spec: expected object, got {tool}"))?;
        let normalized = if obj.get("type").and_then(|v| v.as_str()) == Some("function")
            && obj.contains_key("function")
        {
            tool.clone()
        } else if let Some(func) = obj.get("function") {
            json!({ "type": "function", "function": func })
        } else {
            json!({ "type": "function", "function": tool })
        };
        let serialized =
            serde_json::to_string(&normalized).map_err(|e| format!("serialize tool: {e}"))?;
        out.push_str(&serialized);
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    Ok(out)
}

fn render_tool_calls_block(tool_calls: &[ToolCall]) -> String {
    let mut out = String::new();
    for tc in tool_calls {
        out.push_str("<tool_call>\n<function=");
        out.push_str(&tc.function.name);
        out.push_str(">\n");
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&tc.function.arguments) {
            for (k, v) in map {
                out.push_str("<parameter=");
                out.push_str(&k);
                out.push_str(">\n");
                match v {
                    Value::String(s) => out.push_str(&s),
                    other => out.push_str(&other.to_string()),
                }
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

/// Reorder consecutive `role: "tool"` messages after an assistant message to match
/// the order of `tool_calls[].id` when every `tool_call_id` resolves, per
/// `chat_template.jinja`.
fn reorder_tool_messages(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, ChatMessage)> = Vec::new();
    let mut unresolved = false;

    let flush_pending = |pending: &mut Vec<(Option<usize>, ChatMessage)>,
                         unresolved: &mut bool,
                         out: &mut Vec<ChatMessage>| {
        if !*unresolved {
            pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
        }
        for (_, msg) in pending.drain(..) {
            out.push(msg);
        }
        *unresolved = false;
    };

    for msg in messages {
        if msg.role.trim() != "tool" {
            flush_pending(&mut pending, &mut unresolved, &mut out);
            if msg.role.trim() == "assistant" {
                call_ids = msg
                    .tool_calls
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .map(|c| c.id.clone())
                    .collect();
            }
            out.push(msg.clone());
        } else {
            let pos = msg
                .tool_call_id
                .as_deref()
                .and_then(|cid| call_ids.iter().position(|id| id == cid));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, msg.clone()));
        }
    }
    flush_pending(&mut pending, &mut unresolved, &mut out);
    out
}

/// Render OpenAI messages + tools + thinking options into Qwen4 ChatML format,
/// matching `models/source/nvfp4-official/tokenizer-compat/chat_template.jinja`.
pub fn render_qwen4_prompt(
    messages: &[ChatMessage],
    opts: &RenderOpts<'_>,
) -> Result<String, String> {
    let mut out = String::new();

    // System preamble with reasoning effort (+ optional tools XML block).
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(opts.effort.as_str());
    out.push('.');
    if !opts.tools.is_empty() {
        out.push_str("\n\n");
        out.push_str(&render_tools_block(opts.tools)?);
    }
    out.push_str("<|im_end|>\n");

    let ordered = reorder_tool_messages(messages);

    let last_user_idx: Option<usize> = if !opts.preserve_thinking {
        ordered
            .iter()
            .enumerate()
            .rev()
            .find(|(_, m)| m.role.trim() == "user")
            .map(|(i, _)| i)
    } else {
        None
    };

    for (idx, m) in ordered.iter().enumerate() {
        let role = match m.role.trim() {
            "developer" => "system",
            other => other,
        };
        match role {
            "system" | "user" => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&m.content_text());
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = if !opts.preserve_thinking
                    && last_user_idx.map(|lu| idx < lu).unwrap_or(false)
                {
                    ""
                } else {
                    m.reasoning_content.as_deref().unwrap_or("").trim()
                };
                let content = m.content_text();
                let content = content.trim();
                out.push_str("<|im_start|>assistant\n<think>");
                out.push_str(reasoning);
                out.push_str("</think>");
                out.push_str(content);
                if let Some(tcs) = m.tool_calls.as_deref()
                    && !tcs.is_empty()
                {
                    out.push_str(&render_tool_calls_block(tcs));
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&m.content_text());
                out.push_str("\n<|im_end|>\n");
            }
            other => {
                return Err(format!(
                    "unexpected message role {other:?} (supported: system, developer, user, assistant, tool)"
                ));
            }
        }
    }

    if opts.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if opts.effort == ReasoningEffort::Off {
            out.push_str("</think>");
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_resolves_effort_and_conflicts() {
        assert_eq!(
            resolve_effort(None, None, true).unwrap(),
            ReasoningEffort::High
        );
        assert_eq!(
            resolve_effort(None, None, false).unwrap(),
            ReasoningEffort::Off
        );
        assert_eq!(
            resolve_effort(Some(false), None, true).unwrap(),
            ReasoningEffort::Off
        );
        assert_eq!(
            resolve_effort(Some(true), None, false).unwrap(),
            ReasoningEffort::High
        );
        assert_eq!(
            resolve_effort(Some(true), Some("low"), false).unwrap(),
            ReasoningEffort::Low
        );
        assert_eq!(
            resolve_effort(None, Some("medium"), false).unwrap(),
            ReasoningEffort::High
        );
        assert_eq!(
            resolve_effort(None, Some("none"), true).unwrap(),
            ReasoningEffort::Off
        );
        assert!(resolve_effort(Some(true), Some("off"), true).is_err());
        assert!(resolve_effort(Some(false), Some("high"), true).is_err());
    }

    #[test]
    fn host_renders_thinking_on_and_off_generation_prompts() {
        let msgs = vec![ChatMessage::text("user", "Hello!")];

        let on = render_qwen4_prompt(
            &msgs,
            &RenderOpts {
                effort: ReasoningEffort::High,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            on,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n<think>"
        );

        let off = render_qwen4_prompt(
            &msgs,
            &RenderOpts {
                effort: ReasoningEffort::Off,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            off,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
    }

    #[test]
    fn host_renders_tools_and_reorders_tool_results() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"]
                }
            }
        })];
        let msgs = vec![
            ChatMessage::text("developer", "Be concise."),
            ChatMessage::text("user", "Read a and b"),
            ChatMessage {
                role: "assistant".into(),
                content: None,
                reasoning_content: Some("Need both files.".into()),
                tool_calls: Some(vec![
                    ToolCall {
                        id: "call_1".into(),
                        call_type: "function".into(),
                        function: ToolCallFunction {
                            name: "read_file".into(),
                            arguments: r#"{"path":"a.txt"}"#.into(),
                        },
                    },
                    ToolCall {
                        id: "call_2".into(),
                        call_type: "function".into(),
                        function: ToolCallFunction {
                            name: "read_file".into(),
                            arguments: r#"{"path":"b.txt"}"#.into(),
                        },
                    },
                ]),
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text("B-BODY".into())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("call_2".into()),
                name: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text("A-BODY".into())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
                name: None,
            },
        ];

        let rendered = render_qwen4_prompt(
            &msgs,
            &RenderOpts {
                effort: ReasoningEffort::High,
                preserve_thinking: true,
                tools: &tools,
                add_generation_prompt: true,
            },
        )
        .unwrap();

        assert!(rendered.contains("# Tools\n\nYou may call one or more functions"));
        assert!(rendered.contains("<|im_start|>system\nBe concise.<|im_end|>\n"));
        assert!(rendered.contains("<think>Need both files.</think><tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>"));
        let pos_a = rendered
            .find("<|im_start|>tool\nA-BODY\n<|im_end|>\n")
            .unwrap();
        let pos_b = rendered
            .find("<|im_start|>tool\nB-BODY\n<|im_end|>\n")
            .unwrap();
        assert!(
            pos_a < pos_b,
            "tool results should be reordered to match tool_calls order"
        );
    }

    #[test]
    fn host_renders_content_part_arrays() {
        let msg: ChatMessage = serde_json::from_str(
            r#"{"role":"user","content":[{"type":"text","text":"Hello "},{"type":"text","text":"world"}]}"#,
        )
        .unwrap();
        assert_eq!(msg.content_text(), "Hello world");
    }
}
