//! OpenAI-compatible request/response/SSE types for /v1/chat/completions, /v1/models, /health.

use serde::{Deserialize, Serialize};

use crate::chat_template::ChatMessage;

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopSeq>,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatMessage,
    pub finish_reason: String,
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
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChunkChoice {
    pub index: usize,
    pub delta: ChatDelta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelObject {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
    pub context_length: usize,
    pub max_model_len: usize,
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
}

#[derive(Debug, Clone, Serialize)]
pub struct ErrorBody {
    pub message: String,
    pub r#type: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorBody,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserializes_minimal_and_full_requests() {
        let minimal: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"Hi"}]}"#,
        )
        .unwrap();
        assert_eq!(minimal.messages.len(), 1);
        assert!(minimal.stream.is_none());
        assert!(minimal.max_tokens.is_none());

        let full: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"qwen4","messages":[{"role":"user","content":"Hi"}],"max_tokens":32,"temperature":0.7,"top_p":0.9,"stream":true,"seed":42,"stop":["\n\n"]}"#,
        )
        .unwrap();
        assert_eq!(full.max_tokens, Some(32));
        assert_eq!(full.stream, Some(true));
        assert_eq!(full.stop.unwrap().into_vec(), vec!["\n\n".to_string()]);
    }

    #[test]
    fn serializes_chunk_without_null_delta_fields() {
        let chunk = ChatCompletionChunk {
            id: "chatcmpl-1".into(),
            object: "chat.completion.chunk",
            created: 1700000000,
            model: "qwen4-35b-a3b-nvfp4".into(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role: None,
                    content: Some("Hello".into()),
                },
                finish_reason: None,
            }],
        };
        let s = serde_json::to_string(&chunk).unwrap();
        assert!(!s.contains("\"role\""));
        assert!(s.contains("\"content\":\"Hello\""));
    }

    #[test]
    fn serializes_models_and_health_with_context() {
        let models = ModelsResponse {
            object: "list",
            data: vec![ModelObject {
                id: "qwen4-35b-a3b-nvfp4".into(),
                object: "model",
                created: 1700000000,
                owned_by: "phonon",
                context_length: 131072,
                max_model_len: 131072,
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
        };
        let hv: serde_json::Value = serde_json::to_value(&health).unwrap();
        assert_eq!(hv["status"], "ok");
        assert_eq!(hv["context"], 131072);
    }
}
