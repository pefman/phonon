//! HuggingFace `tokenizers` (1.0) glue for Qwen4-35B-A3B.
//!
//! v0.2.0 runs raw prompts (no chat template, no automatic BOS/EOS wrapping),
//! matching how the frozen golden trace was captured (`prompt_token_ids ==
//! ids_default == ids_add_special_tokens_false` on all three trace prompts).

use std::path::Path;

use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

use crate::{EngineError, EngineResult};

/// Loaded Qwen4 tokenizer backed by `tokenizer.json`.
pub struct Tok {
    inner: Tokenizer,
}

impl Tok {
    /// Load from a directory containing `tokenizer.json`, or a checkpoint root
    /// containing `tokenizer-compat/tokenizer.json`.
    pub fn load(tokenizer_dir: &Path) -> EngineResult<Self> {
        let direct = tokenizer_dir.join("tokenizer.json");
        let compat = tokenizer_dir.join("tokenizer-compat/tokenizer.json");
        let file = if direct.is_file() {
            direct
        } else if compat.is_file() {
            compat
        } else {
            return Err(EngineError::Tokenizer(format!(
                "tokenizer.json not found under {}",
                tokenizer_dir.display()
            )));
        };
        let inner = tokenizers::from_file(&file)
            .map_err(|e| EngineError::Tokenizer(format!("load {}: {e}", file.display())))?;
        Ok(Self { inner })
    }

    /// Look up the vocabulary ID for a token string (including special tokens
    /// such as `<|im_end|>`, `<think>`, `</think>`).
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Encode raw prompt text into token IDs (no special tokens added).
    pub fn encode_ids(&self, text: &str) -> EngineResult<Vec<u32>> {
        let mut opts = EncodeOptions::default();
        opts.add_special_tokens = false;
        let mut ids = Vec::new();
        self.inner
            .encode_into(text, &opts, &mut ids)
            .map_err(|e| EngineError::Tokenizer(format!("encode failed: {e}")))?;
        Ok(ids.into_iter().map(|t| t.id()).collect())
    }

    /// Decode generated token IDs into text (skipping special tokens, matching
    /// vLLM's detokenized `text` field in `trace.json`).
    pub fn decode_ids(&self, ids: &[u32]) -> EngineResult<String> {
        let mut opts = DecodeOptions::default();
        opts.skip_special_tokens = true;
        self.inner
            .decode(ids, &opts)
            .map_err(|e| EngineError::Tokenizer(format!("decode failed: {e}")))
    }

    /// Decode generated token IDs preserving special tokens (`<think>`,
    /// `</think>`, `<tool_call>`, `</tool_call>`, `<|im_end|>`), used by
    /// `phonon-server` so thinking and tool-call markers are parsed accurately.
    pub fn decode_ids_raw(&self, ids: &[u32]) -> EngineResult<String> {
        let mut opts = DecodeOptions::default();
        opts.skip_special_tokens = false;
        self.inner
            .decode(ids, &opts)
            .map_err(|e| EngineError::Tokenizer(format!("decode_raw failed: {e}")))
    }
}
