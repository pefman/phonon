//! OpenAI-compatible request/response/SSE types for /v1/chat/completions, /v1/models, /health.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::chat_template::{ChatMessage, ToolCall};

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ChatTemplateKwargs {
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopSeq>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Keep only the top_k most likely tokens (0 = disabled).
    #[serde(default)]
    pub top_k: Option<i64>,
    /// Keep tokens with probability >= min_p * best probability (0 = disabled).
    #[serde(default)]
    pub min_p: Option<f32>,
    /// Multiplicative penalty for tokens already in the prompt or output (1 = disabled).
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    /// Subtracted from logits of tokens already in the prompt or output (0 = disabled).
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    /// Subtracted per occurrence from logits of tokens already in the prompt or output.
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// Token id (as string) -> bias in [-100, 100] added to the logits.
    #[serde(default)]
    pub logit_bias: Option<std::collections::BTreeMap<String, f32>>,
    /// Return log-probabilities of the output tokens.
    #[serde(default)]
    pub logprobs: Option<bool>,
    /// Number of most likely tokens to return per position (0..=20); requires logprobs.
    #[serde(default)]
    pub top_logprobs: Option<i64>,
    #[serde(default)]
    pub response_format: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopSeq {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSeq {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            StopSeq::Single(s) => vec![s],
            StopSeq::Multiple(v) => v,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    /// OpenAI-style prompt token details (cached prompt-prefix tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponseMessage {
    pub role: String,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatResponseMessage,
    pub finish_reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChoiceLogprobs>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunctionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallDelta {
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub call_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<ToolCallFunctionDelta>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChunkChoice {
    pub index: usize,
    pub delta: ChatDelta,
    pub finish_reason: Option<String>,
    /// Present (possibly null) on every choice when the request asked for logprobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Option<ChoiceLogprobs>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelObject {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
    pub context_length: usize,
    pub max_model_len: usize,
    pub dflash: bool,
    pub dflash_block: usize,
    pub max_running: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsResponse {
    pub object: &'static str,
    pub data: Vec<ModelObject>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub model: String,
    pub context: usize,
    pub thinking: &'static str,
}

/// OpenAI-style log-probability content for one choice.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceLogprobs {
    pub content: Vec<TokenLogprobInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopLogprobInfo {
    pub token: String,
    pub logprob: f32,
    pub bytes: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenLogprobInfo {
    pub token: String,
    pub logprob: f32,
    pub bytes: Option<Vec<u8>>,
    pub top_logprobs: Vec<TopLogprobInfo>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ErrorBody {
    pub message: String,
    pub r#type: &'static str,
    /// Request parameter that caused the error, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
    /// Machine-readable error code (OpenAI style), e.g. `context_length_exceeded`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorBody,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_deserializes_minimal_and_full_requests() {
        let minimal: ChatCompletionRequest =
            serde_json::from_str(r#"{"messages":[{"role":"user","content":"Hi"}]}"#).unwrap();
        assert_eq!(minimal.messages.len(), 1);
        assert!(minimal.stream.is_none());
        assert!(minimal.max_tokens.is_none());
        assert!(minimal.chat_template_kwargs.is_none());

        let full: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"qwen4","messages":[{"role":"user","content":"Hi"}],"max_completion_tokens":32,"temperature":0.7,"top_p":0.9,"stream":true,"stream_options":{"include_usage":true},"seed":42,"stop":["\n\n"],"chat_template_kwargs":{"enable_thinking":false}}"#,
        )
        .unwrap();
        assert_eq!(full.max_completion_tokens, Some(32));
        assert_eq!(full.stream, Some(true));
        assert_eq!(full.stream_options.unwrap().include_usage, Some(true));
        assert_eq!(full.stop.unwrap().into_vec(), vec!["\n\n".to_string()]);
        assert_eq!(
            full.chat_template_kwargs.unwrap().enable_thinking,
            Some(false)
        );
    }

    #[test]
    fn host_serializes_chunk_without_null_delta_fields() {
        let chunk = ChatCompletionChunk {
            id: "chatcmpl-1".into(),
            object: "chat.completion.chunk",
            created: 1700000000,
            model: "qwen4-35b-a3b-nvfp4".into(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    content: Some("Hello".into()),
                    ..Default::default()
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
        };
        let s = serde_json::to_string(&chunk).unwrap();
        assert!(!s.contains("\"role\""));
        assert!(!s.contains("\"reasoning_content\""));
        assert!(!s.contains("\"tool_calls\""));
        assert!(!s.contains("\"usage\""));
        assert!(s.contains("\"content\":\"Hello\""));
    }

    #[test]
    fn host_serializes_models_and_health_with_context() {
        let models = ModelsResponse {
            object: "list",
            data: vec![ModelObject {
                id: "qwen4-35b-a3b-nvfp4".into(),
                object: "model",
                created: 1700000000,
                owned_by: "phonon",
                context_length: 131072,
                max_model_len: 131072,
                dflash: false,
                dflash_block: 0,
                max_running: 1,
            }],
        };
        let v: serde_json::Value = serde_json::to_value(&models).unwrap();
        let m = &v["data"][0];
        assert_eq!(m["id"], "qwen4-35b-a3b-nvfp4");
        assert_eq!(m["object"], "model");
        assert_eq!(m["created"], 1700000000);
        assert_eq!(m["owned_by"], "phonon");
        assert_eq!(m["context_length"], 131072);
        assert_eq!(m["max_model_len"], 131072);

        let health = HealthResponse {
            status: "ok",
            model: "qwen4-35b-a3b-nvfp4".into(),
            context: 131072,
            thinking: "on",
        };
        let hv: serde_json::Value = serde_json::to_value(&health).unwrap();
        assert_eq!(hv["status"], "ok");
        assert_eq!(hv["context"], 131072);
        assert_eq!(hv["thinking"], "on");
    }
}
