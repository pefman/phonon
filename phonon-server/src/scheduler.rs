//! Dedicated Engine worker thread and FIFO request scheduler.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc as std_mpsc, Arc};
use std::thread;

use phonon_engine::engine::{Engine, GenerateOpts};
use phonon_engine::hooks::HookBus;
use tokio::sync::mpsc as tokio_mpsc;

use crate::progress::{Progress, QueueTicket};

/// Events streamed from the GPU worker thread back to an HTTP request handler.
#[derive(Debug)]
pub enum TokenEvent {
    /// Emitted for each generated token.
    Token { token_id: u32, logprob: f32 },
    /// Normal completion (max_tokens, stop token, or cancelled).
    Done,
    /// Engine error during prefill or decode.
    Error(String),
}

/// Request submitted by an HTTP handler to the GPU worker thread.
pub struct SubmitRequest {
    pub req_id: String,
    pub prompt_ids: Vec<u32>,
    pub gen_opts: GenerateOpts,
    pub stop_token_ids: Vec<u32>,
    pub token_tx: tokio_mpsc::UnboundedSender<TokenEvent>,
    pub cancel_flag: Arc<AtomicBool>,
    pub queue_ticket: QueueTicket,
}

enum SchedulerCmd {
    Submit(SubmitRequest),
}

/// Cloneable handle to the dedicated Engine worker thread.
#[derive(Clone)]
pub struct SchedulerHandle {
    cmd_tx: std_mpsc::Sender<SchedulerCmd>,
}

impl SchedulerHandle {
    /// Spawn the dedicated OS worker thread owning Engine.
    pub fn spawn(mut engine: Engine, progress: Arc<Progress>) -> Self {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<SchedulerCmd>();
        engine.set_prefill_progress(Some(progress.prefill_counter()));

        thread::Builder::new()
            .name("phonon-scheduler".into())
            .spawn(move || {
                scheduler_loop(engine, progress, cmd_rx);
            })
            .expect("spawn phonon-scheduler thread");

        Self { cmd_tx }
    }

    /// Submit a tokenized generation request into the FIFO queue.
    pub fn submit(&self, req: SubmitRequest) -> Result<(), String> {
        self.cmd_tx
            .send(SchedulerCmd::Submit(req))
            .map_err(|_| "scheduler worker thread has exited".to_string())
    }
}

fn is_cancelled(req: &SubmitRequest) -> bool {
    req.cancel_flag.load(Ordering::Relaxed) || req.token_tx.is_closed()
}

fn scheduler_loop(
    mut engine: Engine,
    progress: Arc<Progress>,
    cmd_rx: std_mpsc::Receiver<SchedulerCmd>,
) {
    let mut queue: VecDeque<SubmitRequest> = VecDeque::new();

    loop {
        // Drain any newly arrived requests into the FIFO queue.
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                SchedulerCmd::Submit(req) => queue.push_back(req),
            }
        }

        // If queue is empty, block waiting for the next submission (or shutdown).
        if queue.is_empty() {
            match cmd_rx.recv() {
                Ok(SchedulerCmd::Submit(req)) => queue.push_back(req),
                Err(_) => break,
            }
            while let Ok(cmd) = cmd_rx.try_recv() {
                match cmd {
                    SchedulerCmd::Submit(req) => queue.push_back(req),
                }
            }
        }

        // Strict FIFO admission (Phase 1: step 1 slot at a time; Phase 2 enables T=2..N batched decode).
        let Some(req) = queue.pop_front() else {
            continue;
        };
        if is_cancelled(&req) {
            drop(req.queue_ticket);
            continue;
        }

        let rp = progress.begin(req.queue_ticket, req.prompt_ids.len());
        engine.set_cancel_flag(Some(req.cancel_flag.clone()));

        let stop_ids = &req.stop_token_ids;
        let token_tx = &req.token_tx;
        let cancel_flag = &req.cancel_flag;

        let res = engine.generate_streaming(
            &req.prompt_ids,
            req.gen_opts,
            &mut HookBus::disabled(),
            |tid, lp| {
                if cancel_flag.load(Ordering::Relaxed) || token_tx.is_closed() {
                    return false;
                }
                rp.token();
                if token_tx.send(TokenEvent::Token { token_id: tid, logprob: lp }).is_err() {
                    cancel_flag.store(true, Ordering::Relaxed);
                    return false;
                }
                if stop_ids.contains(&tid) {
                    return false;
                }
                true
            },
        );

        engine.set_cancel_flag(None);
        rp.finish();

        match res {
            Ok(_) => {
                let _ = req.token_tx.send(TokenEvent::Done);
            }
            Err(e) => {
                let _ = req.token_tx.send(TokenEvent::Error(format!("generate: {e}")));
            }
        }
    }
}
