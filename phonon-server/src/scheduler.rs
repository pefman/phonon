//! Dedicated Engine worker thread and continuous-batching FIFO request scheduler.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};
use std::thread;

use phonon_engine::constraint::TokenConstraint;
use phonon_engine::dflash2::SoloDFlashState;
use phonon_engine::engine::{Engine, GenerateOpts};
use phonon_engine::hooks::HookBus;
use tokio::sync::mpsc as tokio_mpsc;

use crate::progress::{Progress, QueueTicket, RequestProgress};

/// Bounded prefill chunk size used when at least one other slot is actively decoding,
/// keeping streaming decode inter-token latency smooth while new prompts prefill.
const INTERLEAVED_PREFILL_CHUNK: usize = 512;

/// Events streamed from the GPU worker thread back to an HTTP request handler.
#[derive(Debug)]
pub enum TokenEvent {
    /// Emitted for each generated token.
    Token {
        token_id: u32,
        logprob: f32,
        /// Raw-model logprob details, present only when the request asked for logprobs.
        details: Option<phonon_engine::sampling::TokenLogprobs>,
    },
    /// Prompt tokens reused from the prefix cache (sent once, before the first token).
    Prefilled { cached_tokens: usize },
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
    /// Some(top_n) when the request asked for logprobs (top_n alternatives per token).
    pub logprobs: Option<usize>,
    pub stop_token_ids: Vec<u32>,
    pub token_tx: tokio_mpsc::UnboundedSender<TokenEvent>,
    pub cancel_flag: Arc<AtomicBool>,
    pub queue_ticket: QueueTicket,
    pub constraint: Option<Box<dyn TokenConstraint>>,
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
    pub fn spawn(engine: Engine, progress: Arc<Progress>) -> Self {
        Self::spawn_with_metrics(engine, progress, Arc::new(crate::metrics::Metrics::new()))
    }

    /// Spawn the worker thread and record DFlash 2 acceptance statistics in `metrics`.
    pub fn spawn_with_metrics(
        mut engine: Engine,
        progress: Arc<Progress>,
        metrics: Arc<crate::metrics::Metrics>,
    ) -> Self {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<SchedulerCmd>();
        engine.set_prefill_progress(Some(progress.prefill_counter()));
        progress.set_max_running(engine.max_running());

        thread::Builder::new()
            .name("phonon-scheduler".into())
            .spawn(move || {
                if engine.max_running() <= 1 {
                    scheduler_loop_solo(engine, progress, metrics, cmd_rx);
                } else {
                    scheduler_loop_batched(engine, progress, cmd_rx);
                }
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

/// N=1 solo scheduler loop: delegates directly to Engine::generate_streaming so
/// --max-running 1 stays 100% bit-identical to pre-batching behaviour.
fn scheduler_loop_solo(
    mut engine: Engine,
    progress: Arc<Progress>,
    metrics: Arc<crate::metrics::Metrics>,
    cmd_rx: std_mpsc::Receiver<SchedulerCmd>,
) {
    let mut queue: VecDeque<SubmitRequest> = VecDeque::new();
    let prefix_hit = engine.prefix_hit_counter();

    loop {
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                SchedulerCmd::Submit(req) => queue.push_back(req),
            }
        }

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

        let Some(mut req) = queue.pop_front() else {
            continue;
        };
        if is_cancelled(&req) {
            drop(req.queue_ticket);
            continue;
        }

        let rp = progress.begin(req.queue_ticket, req.prompt_ids.len());
        engine.set_cancel_flag(Some(req.cancel_flag.clone()));
        phonon_engine::sampling::set_logprob_capture(req.logprobs);

        let stop_ids = &req.stop_token_ids;
        let token_tx = &req.token_tx;
        let cancel_flag = &req.cancel_flag;
        let mut first_token = true;

        let res = engine.generate_streaming_constrained(
            &req.prompt_ids,
            req.gen_opts,
            req.constraint.as_deref_mut(),
            &mut HookBus::disabled(),
            |tid, lp| {
                if cancel_flag.load(Ordering::Relaxed) || token_tx.is_closed() {
                    return false;
                }
                if first_token {
                    first_token = false;
                    let _ = token_tx.send(TokenEvent::Prefilled {
                        cached_tokens: prefix_hit.load(Ordering::Relaxed),
                    });
                }
                rp.token();
                if token_tx
                    .send(TokenEvent::Token {
                        token_id: tid,
                        logprob: lp,
                        details: if req.logprobs.is_some() {
                            phonon_engine::sampling::pop_token_logprobs()
                        } else {
                            None
                        },
                    })
                    .is_err()
                {
                    cancel_flag.store(true, Ordering::Relaxed);
                    return false;
                }
                !stop_ids.contains(&tid)
            },
        );

        engine.set_cancel_flag(None);
        phonon_engine::sampling::set_logprob_capture(None);
        rp.finish();

        if let Ok(g) = &res
            && let Some(st) = &g.dflash_stats
        {
            metrics.record_dflash(
                st.draft_steps,
                st.draft_tokens_proposed,
                st.draft_tokens_accepted,
            );
        }

        match res {
            Ok(_) => {
                let _ = req.token_tx.send(TokenEvent::Done);
            }
            Err(e) => {
                let _ = req
                    .token_tx
                    .send(TokenEvent::Error(format!("generate: {e}")));
            }
        }
    }
}

enum SlotPhase {
    Prefilling { offset: usize, prefix_begun: bool },
    Decoding { last_tok: u32, generated: usize },
}

struct ActiveSlot {
    slot_id: usize,
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
    cached_tokens: usize,
    gen_opts: GenerateOpts,
    stop_token_ids: Vec<u32>,
    token_tx: tokio_mpsc::UnboundedSender<TokenEvent>,
    cancel_flag: Arc<AtomicBool>,
    rp: RequestProgress,
    phase: SlotPhase,
    rng_state: u64,
    logprobs: Option<usize>,
    constraint: Option<Box<dyn TokenConstraint>>,
}

impl ActiveSlot {
    fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Relaxed) || self.token_tx.is_closed()
    }

    fn is_prefilling(&self) -> bool {
        matches!(self.phase, SlotPhase::Prefilling { .. })
    }

    fn is_decoding(&self) -> bool {
        matches!(self.phase, SlotPhase::Decoding { .. })
    }

    fn constraint_active(&self) -> bool {
        self.constraint.as_deref().is_some_and(|c| c.is_active())
    }

    fn emit_token(&mut self, token_id: u32, logprob: f32) -> bool {
        let details = if self.logprobs.is_some() {
            phonon_engine::sampling::pop_token_logprobs()
        } else {
            None
        };
        if self.is_cancelled() {
            return false;
        }
        self.generated_ids.push(token_id);
        self.rp.token();
        if self
            .token_tx
            .send(TokenEvent::Token {
                token_id,
                logprob,
                details,
            })
            .is_err()
        {
            self.cancel_flag.store(true, Ordering::Relaxed);
            return false;
        }
        !(self.gen_opts.stop_on_eos && self.stop_token_ids.contains(&token_id))
    }
}

fn finish_slot(
    engine: &mut Engine,
    free_slots: &mut VecDeque<usize>,
    dflash_state: &mut Option<SoloDFlashState>,
    slot: ActiveSlot,
    err: Option<String>,
) {
    let sid = slot.slot_id;
    let cancelled = slot.is_cancelled();
    let had_error = err.is_some();
    let full_tokens = if !had_error && !cancelled && !slot.generated_ids.is_empty() {
        let mut toks = Vec::with_capacity(slot.prompt_ids.len() + slot.generated_ids.len());
        toks.extend_from_slice(&slot.prompt_ids);
        toks.extend_from_slice(&slot.generated_ids);
        Some(toks)
    } else {
        None
    };
    slot.rp.finish();
    match err {
        None => {
            let _ = slot.token_tx.send(TokenEvent::Done);
        }
        Some(msg) => {
            let _ = slot.token_tx.send(TokenEvent::Error(msg));
        }
    }
    let _ = engine.finish_slot_prefix(sid, full_tokens.as_deref(), had_error);
    if dflash_state.as_ref().is_some_and(|d| d.slot_id == sid) {
        *dflash_state = None;
    }
    free_slots.push_back(sid);
}

/// N >= 2 continuous-batching scheduler loop:
/// - Strict FIFO admission into free slots (0..max_running).
/// - Chunked prefill interleaving (512-token chunks while other slots decode).
/// - Batched GPU decode across all Decoding slots (bitwise batch-invariant).
/// - Dynamic DFlash 2: active when exactly 1 slot is running, paused when 2+ run, resumed at 1.
fn scheduler_loop_batched(
    mut engine: Engine,
    progress: Arc<Progress>,
    cmd_rx: std_mpsc::Receiver<SchedulerCmd>,
) {
    let max_running = engine.max_running();
    let eos_id = engine.eos_token_id();
    let max_seq_len = engine.max_seq_len();
    let full_prefill_chunk = engine.prefill_chunk_size();
    let prefill_counter = progress.prefill_counter();

    let mut queue: VecDeque<SubmitRequest> = VecDeque::new();
    let mut free_slots: VecDeque<usize> = (0..max_running).collect();
    let mut active: Vec<ActiveSlot> = Vec::with_capacity(max_running);
    let mut dflash_state: Option<SoloDFlashState> = None;

    loop {
        // 1. Drain newly arrived requests into the FIFO queue.
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                SchedulerCmd::Submit(req) => queue.push_back(req),
            }
        }

        // If completely idle, block waiting for the next request (or shutdown).
        if active.is_empty() && queue.is_empty() {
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

        // 2. Evict any cancelled active slots immediately before stepping.
        let mut i = 0;
        while i < active.len() {
            if active[i].is_cancelled() {
                let removed = active.remove(i);
                finish_slot(
                    &mut engine,
                    &mut free_slots,
                    &mut dflash_state,
                    removed,
                    None,
                );
            } else {
                i += 1;
            }
        }

        // 3. Strict FIFO admission while free slots exist.
        while !free_slots.is_empty() {
            let Some(mut req) = queue.pop_front() else {
                break;
            };
            if is_cancelled(&req) {
                drop(req.queue_ticket);
                continue;
            }
            if req.prompt_ids.is_empty() {
                let _ = req.token_tx.send(TokenEvent::Error("empty prompt".into()));
                drop(req.queue_ticket);
                continue;
            }
            if req.gen_opts.stop_on_eos && !req.stop_token_ids.contains(&eos_id) {
                req.stop_token_ids.push(eos_id);
            }
            let slot_id = free_slots.pop_front().unwrap();
            engine.begin_slot_sampler(slot_id, req.gen_opts.sampling.clone(), &req.prompt_ids);
            let rng_state = req
                .gen_opts
                .sampling
                .as_ref()
                .map(|s| s.seed.max(1))
                .unwrap_or(1);
            let rp = progress.begin(req.queue_ticket, req.prompt_ids.len());
            active.push(ActiveSlot {
                slot_id,
                prompt_ids: req.prompt_ids,
                generated_ids: Vec::new(),
                cached_tokens: 0,
                gen_opts: req.gen_opts,
                stop_token_ids: req.stop_token_ids,
                token_tx: req.token_tx,
                cancel_flag: req.cancel_flag,
                rp,
                phase: SlotPhase::Prefilling {
                    offset: 0,
                    prefix_begun: false,
                },
                rng_state,
                logprobs: req.logprobs,
                constraint: req.constraint,
            });
        }

        // Dynamic DFlash 2 rule: pause whenever 2+ slots are active.
        if active.len() >= 2 {
            dflash_state = None;
        }

        if active.is_empty() {
            continue;
        }

        // 4. Interleaved chunked prefill: run 1 chunk for the oldest Prefilling slot.
        let any_decoding = active.iter().any(|s| s.is_decoding());
        if let Some(pidx) = active.iter().position(|s| s.is_prefilling()) {
            let chunk_limit = if any_decoding {
                INTERLEAVED_PREFILL_CHUNK.min(full_prefill_chunk)
            } else {
                full_prefill_chunk
            };
            let (slot_id, mut offset, prefix_begun, prompt_len, fast_greedy) = {
                let s = &active[pidx];
                let SlotPhase::Prefilling {
                    offset,
                    prefix_begun,
                } = s.phase
                else {
                    unreachable!()
                };
                (
                    s.slot_id,
                    offset,
                    prefix_begun,
                    s.prompt_ids.len(),
                    s.gen_opts.sampling.is_none()
                        && s.logprobs.is_none()
                        && !s.constraint_active(),
                )
            };
            if !prefix_begun {
                match engine.begin_slot_prefix(slot_id, &active[pidx].prompt_ids) {
                    Ok(cached) => {
                        offset = cached;
                        active[pidx].cached_tokens = cached;
                        active[pidx].phase = SlotPhase::Prefilling {
                            offset: cached,
                            prefix_begun: true,
                        };
                        prefill_counter.store(cached, Ordering::Relaxed);
                    }
                    Err(e) => {
                        let failed = active.remove(pidx);
                        finish_slot(
                            &mut engine,
                            &mut free_slots,
                            &mut dflash_state,
                            failed,
                            Some(format!("prefix restore: {e}")),
                        );
                        continue;
                    }
                }
            }
            let end = ((offset / chunk_limit + 1) * chunk_limit).min(prompt_len);
            let is_last = end == prompt_len;
            let chunk_vec = active[pidx].prompt_ids[offset..end].to_vec();

            match engine.prefill_slot_chunk(slot_id, &chunk_vec, is_last, fast_greedy) {
                Ok(maybe_out) => {
                    prefill_counter.store(end, Ordering::Relaxed);
                    let _ = engine.snapshot_slot_prefix(slot_id, end);
                    if is_last {
                        let _ = active[pidx].token_tx.send(TokenEvent::Prefilled {
                            cached_tokens: active[pidx].cached_tokens,
                        });
                        let step_out = maybe_out.expect("last prefill chunk must return StepOut");
                        let slot_id = active[pidx].slot_id;
                        phonon_engine::sampling::set_logprob_capture(active[pidx].logprobs);
                        let (tok_id, lp) = {
                            let s = &mut active[pidx];
                            engine.sample_slot_step_out_constrained(
                                slot_id,
                                step_out,
                                &mut s.rng_state,
                                s.constraint.as_deref_mut(),
                            )
                        };
                        engine.push_slot_sampler_token(slot_id, tok_id);
                        let keep_going = active[pidx].emit_token(tok_id, lp);
                        let max_toks = active[pidx].gen_opts.max_tokens;
                        let pos_now = engine.slot_pos(slot_id);
                        if !keep_going || max_toks <= 1 || pos_now >= max_seq_len {
                            let finished = active.remove(pidx);
                            finish_slot(
                                &mut engine,
                                &mut free_slots,
                                &mut dflash_state,
                                finished,
                                None,
                            );
                        } else {
                            active[pidx].phase = SlotPhase::Decoding {
                                last_tok: tok_id,
                                generated: 1,
                            };
                        }
                    } else {
                        active[pidx].phase = SlotPhase::Prefilling {
                            offset: end,
                            prefix_begun: true,
                        };
                    }
                }
                Err(e) => {
                    let failed = active.remove(pidx);
                    finish_slot(
                        &mut engine,
                        &mut free_slots,
                        &mut dflash_state,
                        failed,
                        Some(format!("prefill: {e}")),
                    );
                }
            }
        }

        // 5. Batched decode step across all Decoding slots.
        let decoding_indices: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| {
                if s.is_decoding() && !s.is_cancelled() {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();

        if decoding_indices.is_empty() {
            continue;
        }

        // Dynamic DFlash 2 path: active when exactly 1 slot is running and DFlash 2 is enabled.
        // Drop stale dflash_state if its slot is no longer active.
        if let Some(ref ds) = dflash_state
            && !active.iter().any(|s| s.slot_id == ds.slot_id)
        {
            dflash_state = None;
        }

        if active.len() == 1 && decoding_indices.len() == 1 && engine.dflash_enabled() {
            let idx = decoding_indices[0];
            let slot_id = active[idx].slot_id;
            let (last_tok, generated) = match active[idx].phase {
                SlotPhase::Decoding {
                    last_tok,
                    generated,
                } => (last_tok, generated),
                _ => unreachable!(),
            };
            let max_toks = active[idx].gen_opts.max_tokens;
            let sampling = active[idx].gen_opts.sampling.clone();
            let remaining = max_toks.saturating_sub(generated);

            let primed_for_this = dflash_state.as_ref().is_some_and(|d| d.slot_id == slot_id);
            if !primed_for_this {
                // If fresh right after prefill (generated == 1) and taps are already captured, prime directly;
                // otherwise (resumed after batch pause) run 1 exact B=1 step to capture fresh tap and prime.
                if generated == 1 && engine.slot_pos(slot_id) > 0 {
                    match engine.dflash_prime_from_last_capture(slot_id) {
                        Ok(mut st) => {
                            phonon_engine::sampling::set_logprob_capture(active[idx].logprobs);
                            let slot = &mut active[idx];
                            match engine.dflash_solo_decode_step_constrained(
                                &mut st,
                                last_tok,
                                remaining,
                                sampling,
                                &mut slot.rng_state,
                                slot.constraint.as_deref_mut(),
                            ) {
                                Ok(emitted) => {
                                    let mut cur_gen = generated;
                                    let mut cur_tok = last_tok;
                                    let mut done = false;
                                    for (tid, lp) in emitted {
                                        engine.push_slot_sampler_token(slot_id, tid);
                                        let keep = active[idx].emit_token(tid, lp);
                                        cur_gen += 1;
                                        cur_tok = tid;
                                        if !keep || cur_gen >= max_toks {
                                            done = true;
                                            break;
                                        }
                                    }
                                    let pos_now = engine.slot_pos(slot_id);
                                    if done || pos_now >= max_seq_len {
                                        let finished = active.remove(idx);
                                        dflash_state = None;
                                        finish_slot(
                                            &mut engine,
                                            &mut free_slots,
                                            &mut dflash_state,
                                            finished,
                                            None,
                                        );
                                    } else {
                                        active[idx].phase = SlotPhase::Decoding {
                                            last_tok: cur_tok,
                                            generated: cur_gen,
                                        };
                                        dflash_state = Some(st);
                                    }
                                }
                                Err(e) => {
                                    let failed = active.remove(idx);
                                    dflash_state = None;
                                    finish_slot(
                                        &mut engine,
                                        &mut free_slots,
                                        &mut dflash_state,
                                        failed,
                                        Some(format!("dflash decode: {e}")),
                                    );
                                }
                            }
                        }
                        Err(_) => {
                            dflash_state = None;
                        }
                    }
                } else {
                    let b1_greedy = sampling.is_none()
                        && active[idx].logprobs.is_none()
                        && !active[idx].constraint_active();
                    match engine.decode_batch_step(&[(slot_id, last_tok)], b1_greedy) {
                        Ok(outs) => {
                            phonon_engine::sampling::set_logprob_capture(active[idx].logprobs);
                            let slot = &mut active[idx];
                            let (tok_id, lp) = engine.sample_slot_step_out_constrained(
                                slot_id,
                                outs.into_iter().next().unwrap(),
                                &mut slot.rng_state,
                                slot.constraint.as_deref_mut(),
                            );
                            engine.push_slot_sampler_token(slot_id, tok_id);
                            let keep_going = active[idx].emit_token(tok_id, lp);
                            let new_gen = generated + 1;
                            let pos_now = engine.slot_pos(slot_id);
                            if !keep_going || new_gen >= max_toks || pos_now >= max_seq_len {
                                let finished = active.remove(idx);
                                dflash_state = None;
                                finish_slot(
                                    &mut engine,
                                    &mut free_slots,
                                    &mut dflash_state,
                                    finished,
                                    None,
                                );
                            } else {
                                active[idx].phase = SlotPhase::Decoding {
                                    last_tok: tok_id,
                                    generated: new_gen,
                                };
                                dflash_state = engine.dflash_prime_from_last_capture(slot_id).ok();
                            }
                        }
                        Err(e) => {
                            let failed = active.remove(idx);
                            dflash_state = None;
                            finish_slot(
                                &mut engine,
                                &mut free_slots,
                                &mut dflash_state,
                                failed,
                                Some(format!("decode: {e}")),
                            );
                        }
                    }
                }
            } else {
                let mut st = dflash_state.take().unwrap();
                phonon_engine::sampling::set_logprob_capture(active[idx].logprobs);
                let slot = &mut active[idx];
                match engine.dflash_solo_decode_step_constrained(
                    &mut st,
                    last_tok,
                    remaining,
                    sampling,
                    &mut slot.rng_state,
                    slot.constraint.as_deref_mut(),
                ) {
                    Ok(emitted) => {
                        let mut cur_gen = generated;
                        let mut cur_tok = last_tok;
                        let mut done = false;
                        for (tid, lp) in emitted {
                            engine.push_slot_sampler_token(slot_id, tid);
                            let keep = active[idx].emit_token(tid, lp);
                            cur_gen += 1;
                            cur_tok = tid;
                            if !keep || cur_gen >= max_toks {
                                done = true;
                                break;
                            }
                        }
                        let pos_now = engine.slot_pos(slot_id);
                        if done || pos_now >= max_seq_len {
                            let finished = active.remove(idx);
                            dflash_state = None;
                            finish_slot(
                                &mut engine,
                                &mut free_slots,
                                &mut dflash_state,
                                finished,
                                None,
                            );
                        } else {
                            active[idx].phase = SlotPhase::Decoding {
                                last_tok: cur_tok,
                                generated: cur_gen,
                            };
                            dflash_state = Some(st);
                        }
                    }
                    Err(e) => {
                        let failed = active.remove(idx);
                        dflash_state = None;
                        finish_slot(
                            &mut engine,
                            &mut free_slots,
                            &mut dflash_state,
                            failed,
                            Some(format!("dflash decode: {e}")),
                        );
                    }
                }
            }
            continue;
        }

        // Standard batched decode step (B = 1..=max_running).
        let items: Vec<(usize, u32)> = decoding_indices
            .iter()
            .map(|&idx| {
                let s = &active[idx];
                let SlotPhase::Decoding { last_tok, .. } = s.phase else {
                    unreachable!()
                };
                (s.slot_id, last_tok)
            })
            .collect();
        let all_greedy = decoding_indices
            .iter()
            .all(|&idx| {
                active[idx].gen_opts.sampling.is_none()
                    && active[idx].logprobs.is_none()
                    && !active[idx].constraint_active()
            });

        match engine.decode_batch_step(&items, all_greedy) {
            Ok(outs) => {
                let mut to_finish: Vec<usize> = Vec::new();
                for (&idx, step_out) in decoding_indices.iter().zip(outs) {
                    let slot_id_s = active[idx].slot_id;
                    phonon_engine::sampling::set_logprob_capture(active[idx].logprobs);
                    let slot = &mut active[idx];
                    let (tok_id, lp) = engine.sample_slot_step_out_constrained(
                        slot_id_s,
                        step_out,
                        &mut slot.rng_state,
                        slot.constraint.as_deref_mut(),
                    );
                    engine.push_slot_sampler_token(slot_id_s, tok_id);
                    let keep_going = active[idx].emit_token(tok_id, lp);
                    let (new_gen, max_toks, slot_id) = {
                        let s = &mut active[idx];
                        let SlotPhase::Decoding {
                            ref mut last_tok,
                            ref mut generated,
                        } = s.phase
                        else {
                            unreachable!()
                        };
                        *last_tok = tok_id;
                        *generated += 1;
                        (*generated, s.gen_opts.max_tokens, s.slot_id)
                    };
                    if !keep_going || new_gen >= max_toks || engine.slot_pos(slot_id) >= max_seq_len
                    {
                        to_finish.push(idx);
                    }
                }
                // Remove finished slots in reverse index order so indices stay valid.
                to_finish.sort_unstable_by(|a, b| b.cmp(a));
                for idx in to_finish {
                    let finished = active.remove(idx);
                    finish_slot(
                        &mut engine,
                        &mut free_slots,
                        &mut dflash_state,
                        finished,
                        None,
                    );
                }
            }
            Err(e) => {
                let msg = format!("decode_batch_step: {e}");
                let mut to_fail = decoding_indices;
                to_fail.sort_unstable_by(|a, b| b.cmp(a));
                for idx in to_fail {
                    let failed = active.remove(idx);
                    finish_slot(
                        &mut engine,
                        &mut free_slots,
                        &mut dflash_state,
                        failed,
                        Some(msg.clone()),
                    );
                }
            }
        }
    }
}
