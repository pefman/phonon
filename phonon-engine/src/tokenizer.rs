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
    json_path: std::path::PathBuf,
}

/// Resolve the tokenizer directory: an explicit `--tokenizer` wins; otherwise
/// look next to the model pack (where `hf download` puts `tokenizer.json`).
pub fn resolve_tokenizer_dir(
    explicit: Option<&Path>,
    model: &Path,
) -> Result<std::path::PathBuf, String> {
    if let Some(dir) = explicit {
        return Ok(dir.to_path_buf());
    }
    let parent = match model.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => std::path::PathBuf::from("."),
    };
    if parent.join("tokenizer.json").is_file() {
        return Ok(parent);
    }
    Err(format!(
        "no tokenizer.json found next to the model ({}); pass --tokenizer <DIR> pointing at a directory that contains tokenizer.json",
        parent.display()
    ))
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
        // The server loads the tokenizer once before the engine and the engine loads
        // it again; reuse the first load when the same file is requested again.
        static CACHE: std::sync::Mutex<Option<(std::path::PathBuf, Tokenizer)>> =
            std::sync::Mutex::new(None);
        let key = std::fs::canonicalize(&file).unwrap_or_else(|_| file.clone());
        if let Ok(cache) = CACHE.lock()
            && let Some((cached_key, cached)) = cache.as_ref()
            && *cached_key == key
        {
            return Ok(Self {
                inner: cached.clone(),
                json_path: key,
            });
        }
        let inner = tokenizers::from_file(&file)
            .map_err(|e| EngineError::Tokenizer(format!("load {}: {e}", file.display())))?;
        if let Ok(mut cache) = CACHE.lock() {
            *cache = Some((key.clone(), inner.clone()));
        }
        Ok(Self {
            inner,
            json_path: key,
        })
    }

    /// Look up the vocabulary ID for a token string (including special tokens
    /// such as `<|im_end|>`, `<think>`, `</think>`).
    /// Path to the loaded \`tokenizer.json\` file.
    pub fn tokenizer_json_path(&self) -> &Path {
        &self.json_path
    }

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

    /// Vocabulary piece for a token id (byte-level BPE form, e.g. with the leading-space marker).
    pub fn id_to_piece(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    /// Raw bytes a token id contributes to the output. Byte-level BPE pieces are mapped
    /// back to their bytes; added special tokens are plain text and map to themselves.
    pub fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let piece = self.inner.id_to_token(id)?;
        let map = byte_level_inverse();
        let mut out = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            match map.get(&ch) {
                Some(&b) => out.push(b),
                None => out.extend_from_slice(ch.to_string().as_bytes()),
            }
        }
        Some(out)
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

/// Inverse of the GPT-2 / byte-level BPE byte-to-unicode mapping.
fn byte_level_inverse() -> &'static std::collections::HashMap<char, u8> {
    static MAP: std::sync::OnceLock<std::collections::HashMap<char, u8>> =
        std::sync::OnceLock::new();
    MAP.get_or_init(|| {
        let mut direct: Vec<u32> = Vec::new();
        direct.extend(33..=126);
        direct.extend(161..=172);
        direct.extend(174..=255);
        let mut map = std::collections::HashMap::new();
        let mut n = 0u32;
        for b in 0u32..256 {
            let ch = if direct.contains(&b) {
                b
            } else {
                let c = 256 + n;
                n += 1;
                c
            };
            if let Some(c) = char::from_u32(ch) {
                map.insert(c, b as u8);
            }
        }
        map
    })
}

#[cfg(test)]
mod resolve_tests {
    use super::resolve_tokenizer_dir;
    use std::path::Path;

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("phonon-tokres-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn host_explicit_tokenizer_wins() {
        let r = resolve_tokenizer_dir(Some(Path::new("/x/tok")), Path::new("/y/m.phonon")).unwrap();
        assert_eq!(r, Path::new("/x/tok"));
    }

    #[test]
    fn host_falls_back_to_model_directory() {
        let d = tmp("found");
        std::fs::write(d.join("tokenizer.json"), "{}").unwrap();
        let r = resolve_tokenizer_dir(None, &d.join("m.phonon")).unwrap();
        assert_eq!(r, d);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn host_missing_tokenizer_is_a_clear_error() {
        let d = tmp("missing");
        let e = resolve_tokenizer_dir(None, &d.join("m.phonon")).unwrap_err();
        assert!(
            e.contains("--tokenizer") && e.contains("tokenizer.json"),
            "{e}"
        );
        let _ = std::fs::remove_dir_all(&d);
    }
}
