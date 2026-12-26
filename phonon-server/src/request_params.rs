//! Shared conversion from request fields to engine generation options.
//!
//! Every generation endpoint (`/v1/chat/completions`, `/v1/completions`,
//! `/v1/responses`) builds its [`SamplingOpts`] here, so new sampling fields
//! only need to be plumbed in one place.

use phonon_engine::engine::SamplingOpts;
use serde_json::Value;

/// Sampling fields common to all generation endpoints.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplingParams {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub seed: Option<u64>,
    pub top_k: Option<i64>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub logit_bias: Option<std::collections::BTreeMap<String, f32>>,
}

impl SamplingParams {
    /// Validate extended sampler controls.
    pub fn parse_controls(
        &self,
    ) -> Result<phonon_engine::sampling::SamplerControls, (String, String)> {
        use phonon_engine::sampling::SamplerControls;
        let mut c = SamplerControls::default();
        if let Some(k) = self.top_k {
            if k < 0 {
                return Err(("top_k".into(), "parameter 'top_k' must be >= 0".into()));
            }
            c.top_k = k.min(u32::MAX as i64) as u32;
        }
        if let Some(m) = self.min_p {
            if !(0.0..=1.0).contains(&m) {
                return Err((
                    "min_p".into(),
                    "parameter 'min_p' must be between 0 and 1".into(),
                ));
            }
            c.min_p = m;
        }
        if let Some(r) = self.repetition_penalty {
            if r <= 0.0 || !r.is_finite() {
                return Err((
                    "repetition_penalty".into(),
                    "parameter 'repetition_penalty' must be > 0".into(),
                ));
            }
            c.repetition_penalty = r;
        }
        if let Some(p) = self.presence_penalty {
            if !(-2.0..=2.0).contains(&p) {
                return Err((
                    "presence_penalty".into(),
                    "parameter 'presence_penalty' must be between -2 and 2".into(),
                ));
            }
            c.presence_penalty = p;
        }
        if let Some(f) = self.frequency_penalty {
            if !(-2.0..=2.0).contains(&f) {
                return Err((
                    "frequency_penalty".into(),
                    "parameter 'frequency_penalty' must be between -2 and 2".into(),
                ));
            }
            c.frequency_penalty = f;
        }
        if let Some(bias) = &self.logit_bias {
            for (k, &v) in bias {
                let Ok(id) = k.parse::<u32>() else {
                    return Err((
                        "logit_bias".into(),
                        format!("parameter 'logit_bias' has invalid token id '{k}'"),
                    ));
                };
                if !(-100.0..=100.0).contains(&v) {
                    return Err((
                        "logit_bias".into(),
                        "parameter 'logit_bias' values must be between -100 and 100".into(),
                    ));
                }
                if v != 0.0 {
                    c.logit_bias.push((id, v));
                }
            }
        }
        Ok(c)
    }

    /// Convert to engine options. Temperature 0 without extra controls stays
    /// greedy and returns `None`, exactly as in earlier versions.
    pub fn to_sampling_opts(&self) -> Result<Option<SamplingOpts>, (String, String)> {
        let controls = self.parse_controls()?;
        let temperature = self.temperature.unwrap_or(0.0);
        let top_p = self.top_p.unwrap_or(1.0);
        let seed = self.seed.unwrap_or(1);
        if temperature > 0.0 || !controls.is_default() {
            Ok(Some(SamplingOpts {
                temperature,
                top_p: top_p.clamp(1e-6, 1.0),
                seed,
                controls,
            }))
        } else {
            Ok(None)
        }
    }
}

/// Parsed `tool_choice`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    /// Force a call to the named function.
    Named(String),
}

/// Parse `tool_choice` in the chat-completions form (`"auto"`, `"none"`,
/// `"required"`, `{"type":"function","function":{"name":...}}`) or the
/// Responses form (`{"type":"function","name":...}`).
///
/// Unknown string values are treated as `auto`, matching earlier behaviour.
pub fn parse_tool_choice(v: Option<&Value>) -> Result<ToolChoice, String> {
    let Some(v) = v else {
        return Ok(ToolChoice::Auto);
    };
    if v.is_null() {
        return Ok(ToolChoice::Auto);
    }
    if let Some(s) = v.as_str() {
        return Ok(match s.trim().to_ascii_lowercase().as_str() {
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => ToolChoice::Auto,
        });
    }
    if let Some(obj) = v.as_object() {
        let ty = obj
            .get("type")
            .and_then(|t| t.as_str())
            .unwrap_or("function");
        if ty != "function" {
            return Err(format!(
                "tool_choice type {ty:?} is not supported (expected \"function\")"
            ));
        }
        let name = obj
            .get("function")
            .and_then(|f| f.get("name"))
            .or_else(|| obj.get("name"))
            .and_then(|n| n.as_str());
        return match name {
            Some(n) if !n.is_empty() => Ok(ToolChoice::Named(n.to_string())),
            _ => Err("tool_choice object must name a function".to_string()),
        };
    }
    Err("tool_choice must be a string or an object".to_string())
}

/// Name of a tool spec in chat form (`{"type":"function","function":{"name"}}`)
/// or Responses form (`{"type":"function","name"}`).
pub fn tool_name(tool: &Value) -> Option<&str> {
    tool.get("function")
        .and_then(|f| f.get("name"))
        .or_else(|| tool.get("name"))
        .and_then(|n| n.as_str())
}

/// Result of applying `tool_choice` to the request's tools.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolSelection {
    /// Tools rendered into the prompt.
    pub tools: Vec<Value>,
    /// Extra instruction appended to the system preamble (named choice only).
    pub instruction: Option<String>,
}

/// Apply `tool_choice`. `required_supported` says whether constrained decoding
/// can enforce `"required"`; when false, `"required"` is rejected with 400
/// rather than silently treated as `auto`.
pub fn select_tools(
    choice: &ToolChoice,
    tools: Vec<Value>,
    required_supported: bool,
) -> Result<ToolSelection, String> {
    match choice {
        ToolChoice::None => Ok(ToolSelection {
            tools: Vec::new(),
            instruction: None,
        }),
        ToolChoice::Auto => Ok(ToolSelection {
            tools,
            instruction: None,
        }),
        ToolChoice::Required => {
            if tools.is_empty() {
                return Err("tool_choice \"required\" needs at least one tool".to_string());
            }
            if !required_supported {
                return Err(
                    "tool_choice \"required\" is not supported; use \"auto\" or name a function"
                        .to_string(),
                );
            }
            Ok(ToolSelection {
                tools,
                instruction: Some(
                    "You must call one of the functions above. Do not answer without a function call."
                        .to_string(),
                ),
            })
        }
        ToolChoice::Named(name) => {
            let picked: Vec<Value> = tools
                .iter()
                .filter(|t| tool_name(t) == Some(name.as_str()))
                .cloned()
                .collect();
            if picked.is_empty() {
                return Err(format!(
                    "tool_choice names function {name:?}, which is not in tools"
                ));
            }
            Ok(ToolSelection {
                tools: picked,
                instruction: Some(format!(
                    "You must call the function `{name}`. Do not answer without calling it."
                )),
            })
        }
    }
}

/// Append a tool-choice instruction inside the leading system block of a
/// rendered Qwen4 prompt (`<|im_start|>system\n...\n\n<tools>...` or plain).
pub fn apply_tool_instruction(prompt: &mut String, instruction: Option<&str>) {
    let Some(instr) = instruction else {
        return;
    };
    // Insert before the end of the first system block.
    if let Some(end) = prompt.find("<|im_end|>") {
        prompt.insert_str(end, &format!("\n\n{instr}"));
    } else {
        prompt.push_str(instr);
    }
}

/// Check prompt length against the context. Returns an error message when the
/// prompt alone does not fit, or when the client explicitly asked for
/// `max_tokens` and prompt + max_tokens exceeds the context.
pub fn check_context(
    prompt_len: usize,
    max_tokens: usize,
    max_tokens_explicit: bool,
    max_seq_len: usize,
) -> Result<(), String> {
    if prompt_len > max_seq_len {
        return Err(format!(
            "This model's maximum context length is {max_seq_len} tokens. However, your prompt contains {prompt_len} tokens. Please reduce the length of the prompt."
        ));
    }
    if max_tokens_explicit && prompt_len + max_tokens > max_seq_len {
        return Err(format!(
            "This model's maximum context length is {max_seq_len} tokens. However, you requested {max_tokens} output tokens and your prompt contains {prompt_len} tokens, for a total of {} tokens. Please reduce the length of the prompt or the number of requested output tokens.",
            prompt_len + max_tokens
        ));
    }
    Ok(())
}

/// True when an engine error message reports a prompt longer than the context.
pub fn is_context_error(msg: &str) -> bool {
    msg.contains("exceeds max_seq_len")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn host_sampling_params_match_previous_defaults() {
        assert!(
            SamplingParams::default()
                .to_sampling_opts()
                .unwrap()
                .is_none()
        );
        let s = SamplingParams {
            temperature: Some(0.7),
            top_p: Some(0.0),
            seed: None,
            ..Default::default()
        }
        .to_sampling_opts()
        .unwrap()
        .unwrap();
        assert_eq!(s.temperature, 0.7);
        assert_eq!(s.top_p, 1e-6);
        assert_eq!(s.seed, 1);
    }

    #[test]
    fn host_parses_tool_choice_forms() {
        assert_eq!(parse_tool_choice(None).unwrap(), ToolChoice::Auto);
        assert_eq!(
            parse_tool_choice(Some(&json!("none"))).unwrap(),
            ToolChoice::None
        );
        assert_eq!(
            parse_tool_choice(Some(&json!("REQUIRED"))).unwrap(),
            ToolChoice::Required
        );
        assert_eq!(
            parse_tool_choice(Some(&json!({"type":"function","function":{"name":"f"}}))).unwrap(),
            ToolChoice::Named("f".into())
        );
        assert_eq!(
            parse_tool_choice(Some(&json!({"type":"function","name":"g"}))).unwrap(),
            ToolChoice::Named("g".into())
        );
        assert!(parse_tool_choice(Some(&json!({"type":"function"}))).is_err());
        assert!(parse_tool_choice(Some(&json!(5))).is_err());
    }

    #[test]
    fn host_selects_tools_for_choice() {
        let tools = vec![
            json!({"type":"function","function":{"name":"a"}}),
            json!({"type":"function","name":"b"}),
        ];
        let none = select_tools(&ToolChoice::None, tools.clone(), false).unwrap();
        assert!(none.tools.is_empty());
        let auto = select_tools(&ToolChoice::Auto, tools.clone(), false).unwrap();
        assert_eq!(auto.tools.len(), 2);
        assert!(auto.instruction.is_none());
        let named = select_tools(&ToolChoice::Named("b".into()), tools.clone(), false).unwrap();
        assert_eq!(named.tools.len(), 1);
        assert!(named.instruction.unwrap().contains("`b`"));
        assert!(select_tools(&ToolChoice::Named("zzz".into()), tools.clone(), false).is_err());
        assert!(select_tools(&ToolChoice::Required, tools.clone(), false).is_err());
        assert!(select_tools(&ToolChoice::Required, tools, true).is_ok());
    }

    #[test]
    fn host_inserts_tool_instruction_in_system_block() {
        let mut p = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n".to_string();
        apply_tool_instruction(&mut p, Some("You must call the function `b`."));
        assert!(p.starts_with("<|im_start|>system\nReasoning effort is set to high.\n\nYou must call the function `b`.<|im_end|>"));
        let before = p.clone();
        apply_tool_instruction(&mut p, None);
        assert_eq!(p, before);
    }

    #[test]
    fn host_context_check() {
        assert!(check_context(100, 10, true, 1000).is_ok());
        assert!(check_context(1001, 10, false, 1000).is_err());
        assert!(check_context(1000, 10, false, 1000).is_ok());
        // default max_tokens is not enforced, explicit is
        assert!(check_context(900, 4096, false, 1000).is_ok());
        assert!(check_context(900, 200, true, 1000).is_err());
        assert!(is_context_error(
            "generate: prompt length 9000 exceeds max_seq_len 8192"
        ));
    }
}
