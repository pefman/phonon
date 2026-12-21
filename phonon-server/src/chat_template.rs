//! Qwen4 ChatML prompt renderer.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Render OpenAI chat messages into Qwen4 ChatML format:
///   <|im_start|>{role}\n{content}<|im_end|>\n
/// followed by <|im_start|>assistant\n when add_generation_prompt is true.
pub fn render_qwen4_chatml(messages: &[ChatMessage], add_generation_prompt: bool) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(m.role.trim());
        out.push('\n');
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_single_user_turn() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "Hello!".into(),
        }];
        assert_eq!(
            render_qwen4_chatml(&msgs, true),
            "<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn renders_system_and_multi_turn() {
        let msgs = vec![
            ChatMessage { role: "system".into(), content: "Be concise.".into() },
            ChatMessage { role: "user".into(), content: "2+2?".into() },
            ChatMessage { role: "assistant".into(), content: "4".into() },
            ChatMessage { role: "user".into(), content: "3+3?".into() },
        ];
        let rendered = render_qwen4_chatml(&msgs, true);
        assert!(rendered.starts_with("<|im_start|>system\nBe concise.<|im_end|>\n"));
        assert!(rendered.ends_with("<|im_start|>user\n3+3?<|im_end|>\n<|im_start|>assistant\n"));
        assert!(!render_qwen4_chatml(&msgs, false).ends_with("<|im_start|>assistant\n"));
    }
}
