//! Shared generation driver for the endpoints added in 2.4.0
//! (`/v1/completions`, `/v1/responses`). `/v1/chat/completions` keeps its
//! original code path unchanged.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use phonon_engine::engine::{GenerateOpts, SamplingOpts};
use tokio::sync::mpsc;

use crate::AppState;
use crate::metrics::RequestTimer;
use crate::scheduler::{SubmitRequest, TokenEvent};

pub struct GenParams {
    pub req_id: String,
    pub prompt_ids: Vec<u32>,
    pub max_tokens: usize,
    pub sampling: Option<SamplingOpts>,
    pub stop_seqs: Vec<String>,
    pub constraint: Option<Box<dyn phonon_engine::constraint::TokenConstraint>>,
}

/// Incrementally decoded generated text.
#[derive(Debug, Default)]
pub struct TextAccum {
    pub ids: Vec<u32>,
    pub text: String,
}

impl TextAccum {
    /// Append a token and return the newly decoded text (may be empty while a
    /// multi-byte character is incomplete).
    pub fn push(&mut self, tok: &phonon_engine::tokenizer::Tok, id: u32) -> String {
        self.ids.push(id);
        let Ok(full) = tok.decode_ids_raw(&self.ids) else {
            return String::new();
        };
        if full.len() <= self.text.len() || !full.is_char_boundary(self.text.len()) {
            return String::new();
        }
        let delta = full[self.text.len()..].to_string();
        self.text = full;
        delta
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// EOS / end-of-turn token or a stop string.
    Stop,
    /// max_tokens or the context limit reached.
    Length,
    /// The caller asked to stop (e.g. client disconnected).
    Cancelled,
}

#[derive(Debug)]
pub struct GenSummary {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub finish: Finish,
    /// Raw generated text, with any stop string removed.
    pub text: String,
}

#[derive(Debug)]
pub enum GenError {
    Submit(String),
    Engine(String),
}

/// Run one generation. `on_delta` receives decoded text pieces as they arrive;
/// return `false` from it to cancel generation (client disconnected).
pub async fn run_generation<F>(
    state: &AppState,
    params: GenParams,
    mut on_delta: F,
) -> Result<GenSummary, GenError>
where
    F: FnMut(&str) -> bool,
{
    let prompt_tokens = params.prompt_ids.len();
    let (token_tx, mut token_rx) = mpsc::unbounded_channel::<TokenEvent>();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let ticket = state.progress.enqueue();
    let mut timer = RequestTimer::start();

    let mut stop_token_ids = vec![state.eos_token_id];
    if let Some(im_end) = state.im_end_id
        && !stop_token_ids.contains(&im_end)
    {
        stop_token_ids.push(im_end);
    }

    state
        .scheduler
        .submit(SubmitRequest {
            req_id: params.req_id.clone(),
            prompt_ids: params.prompt_ids,
            gen_opts: GenerateOpts {
                max_tokens: params.max_tokens,
                stop_on_eos: true,
                record_routed_experts: false,
                sampling: params.sampling,
            },
            stop_token_ids,
            token_tx,
            cancel_flag: cancel_flag.clone(),
            queue_ticket: ticket,
            logprobs: None,
            constraint: params.constraint,
        })
        .map_err(GenError::Submit)?;

    // Cancel the engine request if this future is dropped (client disconnect).
    struct CancelOnDrop(Arc<AtomicBool>);
    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    let _guard = CancelOnDrop(cancel_flag.clone());

    let mut acc = TextAccum::default();
    let mut completion_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut finish = Finish::Length;
    let mut failed = false;
    let mut engine_err = None;

    while let Some(ev) = token_rx.recv().await {
        match ev {
            TokenEvent::Token { token_id: tid, .. } => {
                completion_tokens += 1;
                timer.on_token();
                if tid == state.eos_token_id || Some(tid) == state.im_end_id {
                    finish = Finish::Stop;
                    cancel_flag.store(true, Ordering::Relaxed);
                    break;
                }
                let delta = acc.push(&state.tok, tid);
                if !params.stop_seqs.is_empty()
                    && params
                        .stop_seqs
                        .iter()
                        .any(|s| !s.is_empty() && acc.text.ends_with(s))
                {
                    finish = Finish::Stop;
                    cancel_flag.store(true, Ordering::Relaxed);
                    break;
                }
                if !delta.is_empty() && !on_delta(&delta) {
                    finish = Finish::Cancelled;
                    cancel_flag.store(true, Ordering::Relaxed);
                    break;
                }
            }
            TokenEvent::Prefilled { cached_tokens: c } => cached_tokens = c,
            TokenEvent::Done => break,
            TokenEvent::Error(e) => {
                failed = true;
                engine_err = Some(e);
                break;
            }
        }
    }

    timer.finish(&state.metrics, prompt_tokens, cached_tokens, failed);
    if let Some(e) = engine_err {
        return Err(GenError::Engine(e));
    }

    let mut text = acc.text;
    for s in &params.stop_seqs {
        if !s.is_empty()
            && let Some(idx) = text.find(s.as_str())
        {
            text.truncate(idx);
            finish = Finish::Stop;
        }
    }

    Ok(GenSummary {
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        finish,
        text,
    })
}
