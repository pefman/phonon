//! Streaming and non-streaming output parser for Qwen4 `<think>...</think>`
//! reasoning blocks and `<tool_call>...</tool_call>` XML function calls.
//!
//! Tool-call format and JSON-Schema value decoding match
//! `models/source/nvfp4-official/qwen4_detector.py`.

use serde_json::{Map, Value};

use crate::chat_template::{ToolCall, ToolCallFunction};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ParseOutput {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

impl ParseOutput {
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty() && self.tool_calls.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    InThinking,
    Normal,
    InToolCall,
}

/// Incremental state machine for separating Qwen4 thinking text, normal answer
/// content, and XML tool calls across arbitrary streaming chunk boundaries.
pub struct OutputParser {
    state: State,
    buf: String,
    req_id: String,
    tools: Vec<Value>,
    next_tool_idx: usize,
    trim_leading_after_think: bool,
    saw_any_normal: bool,
}

impl OutputParser {
    /// Create a parser. Set `pre_opened_think = true` when the rendered prompt
    /// ended with `<|im_start|>assistant\n<think>` (thinking enabled).
    pub fn new(req_id: impl Into<String>, pre_opened_think: bool, tools: Vec<Value>) -> Self {
        Self {
            state: if pre_opened_think {
                State::InThinking
            } else {
                State::Normal
            },
            buf: String::new(),
            req_id: req_id.into(),
            tools,
            next_tool_idx: 0,
            trim_leading_after_think: false,
            saw_any_normal: false,
        }
    }

    /// Number of tool calls emitted so far.
    pub fn tool_call_count(&self) -> usize {
        self.next_tool_idx
    }

    /// Feed a new decoded text chunk and return any ready deltas.
    pub fn feed(&mut self, chunk: &str) -> ParseOutput {
        self.buf.push_str(chunk);
        let mut out = ParseOutput::default();
        self.drain(&mut out, false);
        out
    }

    /// Flush all remaining buffered text at end-of-stream.
    pub fn finish(&mut self) -> ParseOutput {
        let mut out = ParseOutput::default();
        self.drain(&mut out, true);
        out
    }

    fn drain(&mut self, out: &mut ParseOutput, eof: bool) {
        loop {
            match self.state {
                State::InThinking => {
                    // Strip an optional redundant leading `<think>` if emitted
                    // when the prompt already pre-opened it.
                    if self.buf.starts_with(THINK_OPEN)
                        && out.reasoning.is_empty()
                        && !self.saw_any_normal
                    {
                        self.buf.drain(..THINK_OPEN.len());
                    }
                    if let Some(pos) = self.buf.find(THINK_CLOSE) {
                        out.reasoning.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + THINK_CLOSE.len());
                        self.state = State::Normal;
                        self.trim_leading_after_think = true;
                        continue;
                    }
                    if eof {
                        out.reasoning.push_str(&self.buf);
                        self.buf.clear();
                        break;
                    }
                    let hold = partial_suffix_len(&self.buf, THINK_CLOSE);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        out.reasoning.push_str(&self.buf[..emit_len]);
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                State::Normal => {
                    if self.trim_leading_after_think {
                        let trimmed_len = self
                            .buf
                            .find(|c: char| c != '\n' && c != '\r')
                            .unwrap_or(self.buf.len());
                        if trimmed_len > 0 {
                            self.buf.drain(..trimmed_len);
                        }
                        if !self.buf.is_empty() {
                            self.trim_leading_after_think = false;
                        } else {
                            break;
                        }
                    }

                    // Defensive fallback: if thinking was off or not pre-opened,
                    // yet the model starts with `<think>`, parse it cleanly.
                    if !self.saw_any_normal {
                        if self.buf.starts_with(THINK_OPEN) {
                            self.buf.drain(..THINK_OPEN.len());
                            self.state = State::InThinking;
                            continue;
                        }
                        if !eof && THINK_OPEN.starts_with(&self.buf) {
                            break;
                        }
                    }

                    if let Some(pos) = self.buf.find(TOOL_OPEN) {
                        if pos > 0 {
                            out.content.push_str(&self.buf[..pos]);
                            self.saw_any_normal = true;
                            self.buf.drain(..pos);
                        }
                        self.state = State::InToolCall;
                        continue;
                    }

                    if eof {
                        if !self.buf.is_empty() {
                            out.content.push_str(&self.buf);
                            self.saw_any_normal = true;
                            self.buf.clear();
                        }
                        break;
                    }

                    let hold = partial_suffix_len(&self.buf, TOOL_OPEN);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        out.content.push_str(&self.buf[..emit_len]);
                        self.saw_any_normal = true;
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                State::InToolCall => {
                    if let Some(end_pos) = self.buf.find(TOOL_CLOSE) {
                        let block_end = end_pos + TOOL_CLOSE.len();
                        let block = self.buf[..block_end].to_string();
                        self.buf.drain(..block_end);
                        if let Some(tc) = self.parse_tool_call_block(&block) {
                            out.tool_calls.push(tc);
                        }
                        self.state = State::Normal;
                        self.trim_leading_after_think = true;
                        continue;
                    }
                    // Wait for `</tool_call>` (or drop incomplete tool call on EOF,
                    // matching `qwen4_detector.py`).
                    if eof {
                        self.buf.clear();
                    }
                    break;
                }
            }
        }
    }

    fn parse_tool_call_block(&mut self, block: &str) -> Option<ToolCall> {
        let normalized = block.replace("\r\n", "\n");
        let inner = normalized
            .strip_prefix(TOOL_OPEN)?
            .strip_suffix(TOOL_CLOSE)?
            .trim();

        let func_start = inner.find("<function=")?;
        let after_eq = &inner[func_start + "<function=".len()..];
        let gt = after_eq.find('>')?;
        let name = after_eq[..gt].trim();
        if name.is_empty() {
            return None;
        }
        let after_name = &after_eq[gt + 1..];
        let body = match after_name.rfind("</function>") {
            Some(end) => &after_name[..end],
            None => after_name,
        };

        let schemas = tool_properties(name, &self.tools);
        let args_map = parse_parameters(body, &schemas);
        let arguments = Value::Object(args_map).to_string();

        let idx = self.next_tool_idx;
        self.next_tool_idx += 1;
        Some(ToolCall {
            id: format!("call_{}_{}", self.req_id, idx),
            call_type: "function".into(),
            function: ToolCallFunction {
                name: name.to_string(),
                arguments,
            },
        })
    }
}

/// Length of the longest suffix of `text` that is a strict prefix of `tag`.
fn partial_suffix_len(text: &str, tag: &str) -> usize {
    let max_len = text.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        let start = text.len() - len;
        if text.is_char_boundary(start) && tag.starts_with(&text[start..]) {
            return len;
        }
    }
    0
}

fn parse_parameters(body: &str, schemas: &Map<String, Value>) -> Map<String, Value> {
    let mut map = Map::new();
    let mut rest = body;
    while let Some(p_start) = rest.find("<parameter=") {
        let after_eq = &rest[p_start + "<parameter=".len()..];
        let Some(gt) = after_eq.find('>') else {
            break;
        };
        let key = after_eq[..gt].trim();
        let after_tag = &after_eq[gt + 1..];
        // Skip the single newline after `<parameter=key>` if present.
        let val_start = after_tag.strip_prefix('\n').unwrap_or(after_tag);
        let Some(close_pos) = val_start.find("</parameter>") else {
            break;
        };
        // Strip the single trailing newline before `</parameter>` if present.
        let raw_val = val_start[..close_pos]
            .strip_suffix('\n')
            .unwrap_or(&val_start[..close_pos]);
        let schema = schemas.get(key);
        map.insert(key.to_string(), decode_value(raw_val, schema));
        rest = &val_start[close_pos + "</parameter>".len()..];
    }
    map
}

fn tool_properties(function_name: &str, tools: &[Value]) -> Map<String, Value> {
    for tool in tools {
        if tool.get("type").and_then(|v| v.as_str()) != Some("function") {
            continue;
        }
        let Some(func) = tool.get("function") else {
            continue;
        };
        if func.get("name").and_then(|v| v.as_str()) != Some(function_name) {
            continue;
        }
        if let Some(props) = func
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        {
            return props.clone();
        }
    }
    Map::new()
}

fn schema_type(schema: Option<&Value>) -> Option<String> {
    let obj = schema?.as_object()?;
    if let Some(direct) = obj.get("type") {
        if let Some(s) = direct.as_str() {
            return Some(s.to_ascii_lowercase());
        }
        if let Some(arr) = direct.as_array() {
            for item in arr {
                if let Some(s) = item.as_str()
                    && s != "null"
                {
                    return Some(s.to_ascii_lowercase());
                }
            }
            return Some("null".to_string());
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(choices) = obj.get(key).and_then(|v| v.as_array()) {
            for choice in choices {
                if let Some(t) = schema_type(Some(choice))
                    && t != "null"
                {
                    return Some(t);
                }
            }
        }
    }
    if obj.contains_key("properties") {
        return Some("object".to_string());
    }
    if obj.contains_key("items") {
        return Some("array".to_string());
    }
    if let Some(vals) = obj.get("enum").and_then(|v| v.as_array()) {
        let non_null: Vec<&Value> = vals.iter().filter(|v| !v.is_null()).collect();
        if non_null.is_empty() {
            return Some("null".to_string());
        }
        if non_null.iter().all(|v| v.is_string()) {
            return Some("string".to_string());
        }
        if non_null.iter().all(|v| v.is_boolean()) {
            return Some("boolean".to_string());
        }
        if non_null.iter().all(|v| v.is_i64() || v.is_u64()) {
            return Some("integer".to_string());
        }
        if non_null.iter().all(|v| v.is_number()) {
            return Some("number".to_string());
        }
    }
    None
}

fn decode_value(raw: &str, schema: Option<&Value>) -> Value {
    let kind = schema_type(schema);
    if kind.as_deref() == Some("string") {
        return Value::String(raw.to_string());
    }
    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        return Value::String(raw.to_string());
    };
    match kind.as_deref() {
        Some("integer") => {
            if val.is_i64() || val.is_u64() {
                val
            } else if let Some(f) = val.as_f64() {
                if f.fract() == 0.0 {
                    Value::from(f as i64)
                } else {
                    Value::String(raw.to_string())
                }
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("number") => {
            if val.is_number() {
                val
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("boolean") => {
            if val.is_boolean() {
                val
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("object") => {
            if val.is_object() {
                val
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("array") => {
            if val.is_array() {
                val
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("null") => {
            if val.is_null() {
                Value::Null
            } else {
                Value::String(raw.to_string())
            }
        }
        _ => val,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn sample_tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "line": { "type": "integer" },
                        "dry_run": { "type": "boolean" },
                        "tags": { "type": "array", "items": { "type": "string" } }
                    }
                }
            }
        })]
    }

    #[test]
    fn host_trims_crlf_after_think() {
        let mut p = OutputParser::new("req-crlf", true, vec![]);
        let a = p.feed("Reasoning.</think>\r\n\r\nAnswer.");
        let b = p.finish();
        assert_eq!(a.reasoning + &b.reasoning, "Reasoning.");
        assert_eq!(a.content + &b.content, "Answer.");
    }

    #[test]
    fn host_splits_pre_opened_thinking_and_answer() {
        let mut p = OutputParser::new("req1", true, vec![]);
        let a = p.feed("Let me think about France.</think>\n\nThe capital of France is Paris.");
        let b = p.finish();
        assert_eq!(a.reasoning + &b.reasoning, "Let me think about France.");
        assert_eq!(a.content + &b.content, "The capital of France is Paris.");
        assert!(a.tool_calls.is_empty() && b.tool_calls.is_empty());
    }

    #[test]
    fn host_parses_thinking_off_without_reasoning() {
        let mut p = OutputParser::new("req2", false, vec![]);
        let a = p.feed("The capital of France is Paris.");
        let b = p.finish();
        assert!(a.reasoning.is_empty() && b.reasoning.is_empty());
        assert_eq!(a.content + &b.content, "The capital of France is Paris.");
    }

    #[test]
    fn host_parses_tool_calls_with_schema_types_and_streaming_byte_by_byte() {
        let raw = "Plan: edit file.</think>\nI'll update it now.\n<tool_call>\n<function=edit_file>\n<parameter=path>\n123\n</parameter>\n<parameter=line>\n42\n</parameter>\n<parameter=dry_run>\nfalse\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call>";

        let mut p = OutputParser::new("req3", true, sample_tools());
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();

        // Feed 1 char at a time to stress mid-tag splits (`</think>`, `<tool_call>`, `</tool_call>`).
        for ch in raw.chars() {
            let mut s = [0u8; 4];
            let out = p.feed(ch.encode_utf8(&mut s));
            reasoning.push_str(&out.reasoning);
            content.push_str(&out.content);
            calls.extend(out.tool_calls);
        }
        let end = p.finish();
        reasoning.push_str(&end.reasoning);
        content.push_str(&end.content);
        calls.extend(end.tool_calls);

        assert_eq!(reasoning, "Plan: edit file.");
        assert_eq!(content, "I'll update it now.\n");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "edit_file");
        let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        // `path` has schema type `string`, so "123" stays a string (not int 123).
        assert_eq!(args["path"], json!("123"));
        assert_eq!(args["line"], json!(42));
        assert_eq!(args["dry_run"], json!(false));
        assert_eq!(args["tags"], json!(["a", "b"]));
    }

    #[test]
    fn host_parses_multiple_tool_calls_in_one_turn() {
        let raw = "</think><tool_call>\n<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=b>\n<parameter=y>\nhello\n</parameter>\n</function>\n</tool_call>";
        let mut p = OutputParser::new("req4", true, vec![]);
        let mut calls = p.feed(raw).tool_calls;
        calls.extend(p.finish().tool_calls);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "a");
        assert_eq!(calls[1].function.name, "b");
        assert_eq!(calls[0].id, "call_req4_0");
        assert_eq!(calls[1].id, "call_req4_1");
    }
}
