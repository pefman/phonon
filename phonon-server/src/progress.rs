//! Live request progress line for phonon serve (stderr).
//!
//! Hot path stays lock-free: request threads only touch atomics; a render
//! thread redraws one ANSI line at ~10 Hz. No GPU syncs are added.

use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Redraw interval (~10 Hz).
pub const REDRAW: Duration = Duration::from_millis(100);
const BAR_WIDTH: usize = 24;

/// Resolve the progress mode: flag > env PHONON_PROGRESS > auto (stderr is a TTY).
pub fn parse_mode(raw: &str) -> Option<bool> {
    match raw {
        "on" => Some(true),
        "off" => Some(false),
        _ => None,
    }
}

/// Shared progress state. Cheap to clone via Arc.
#[derive(Debug)]
pub struct Progress {
    enabled: bool,
    epoch: Instant,
    queued: AtomicUsize,
    active_count: AtomicUsize,
    max_running: AtomicUsize,
    prompt_total: AtomicUsize,
    prefill_done: Arc<AtomicUsize>,
    generated: AtomicUsize,
    /// ns since epoch; 0 = unset.
    start_ns: AtomicU64,
    first_tok_ns: AtomicU64,
    /// Batch aggregate counters (reset when active_count transitions into >= 2).
    batch_tokens: AtomicUsize,
    batch_start_ns: AtomicU64,
    /// Serializes terminal writes (render thread, summary, log lines). Never held on the decode path.
    term: Mutex<bool>, // true = a live line is currently drawn
}

/// Snapshot used for formatting (pure; unit-tested).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Snapshot {
    pub queued: usize,
    pub active: usize,
    pub max_running: usize,
    pub prompt_total: usize,
    pub prefill_done: usize,
    pub generated: usize,
    pub elapsed: Duration,
    /// Time from first token to now (decode phase), if decoding.
    pub decode_elapsed: Option<Duration>,
    /// Aggregate tokens generated across active batch slots (used when active >= 2).
    pub batch_tokens: usize,
    /// Elapsed time since the current multi-slot batch started decoding.
    pub batch_elapsed: Option<Duration>,
}

impl Progress {
    pub fn new(enabled: bool) -> Arc<Self> {
        let p = Arc::new(Self {
            enabled,
            epoch: Instant::now(),
            queued: AtomicUsize::new(0),
            active_count: AtomicUsize::new(0),
            max_running: AtomicUsize::new(1),
            prompt_total: AtomicUsize::new(0),
            prefill_done: Arc::new(AtomicUsize::new(0)),
            generated: AtomicUsize::new(0),
            start_ns: AtomicU64::new(0),
            first_tok_ns: AtomicU64::new(0),
            batch_tokens: AtomicUsize::new(0),
            batch_start_ns: AtomicU64::new(0),
            term: Mutex::new(false),
        });
        if enabled {
            let r = Arc::clone(&p);
            std::thread::Builder::new()
                .name("phonon-progress".into())
                .spawn(move || {
                    loop {
                        std::thread::sleep(REDRAW);
                        r.redraw();
                    }
                })
                .ok();
        }
        p
    }

    pub fn disabled() -> Arc<Self> {
        Self::new(false)
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Record the server's configured --max-running capacity for multi-slot live display.
    pub fn set_max_running(&self, n: usize) {
        self.max_running.store(n.max(1), Relaxed);
    }

    /// Counter the engine bumps after each prefill chunk.
    pub fn prefill_counter(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.prefill_done)
    }

    fn now_ns(&self) -> u64 {
        (self.epoch.elapsed().as_nanos() as u64).max(1)
    }

    /// Requests waiting for an engine slot.
    pub fn queued_count(&self) -> usize {
        self.queued.load(Relaxed)
    }

    /// Requests currently running on the engine.
    pub fn active_count(&self) -> usize {
        self.active_count.load(Relaxed)
    }

    /// A request is waiting for the engine.
    pub fn enqueue(self: &Arc<Self>) -> QueueTicket {
        self.queued.fetch_add(1, Relaxed);
        QueueTicket(Some(Arc::clone(self)))
    }

    /// The request got an engine slot; start tracking its progress.
    pub fn begin(self: &Arc<Self>, ticket: QueueTicket, prompt_tokens: usize) -> RequestProgress {
        drop(ticket);
        let now = self.now_ns();
        let prev_active = self.active_count.fetch_add(1, Relaxed);
        if prev_active == 0 {
            self.prompt_total.store(prompt_tokens, Relaxed);
            self.prefill_done.store(0, Relaxed);
            self.generated.store(0, Relaxed);
            self.first_tok_ns.store(0, Relaxed);
            self.start_ns.store(now, Relaxed);
            self.batch_tokens.store(0, Relaxed);
            self.batch_start_ns.store(0, Relaxed);
        } else if prev_active == 1 {
            // Entering multi-slot batch mode: reset aggregate batch counters.
            self.batch_tokens.store(0, Relaxed);
            self.batch_start_ns.store(0, Relaxed);
        }
        RequestProgress {
            p: Arc::clone(self),
            prompt_total: prompt_tokens,
            generated: AtomicUsize::new(0),
            start_ns: now,
            first_tok_ns: AtomicU64::new(0),
            done: false,
        }
    }

    fn snapshot(&self) -> Snapshot {
        let now = self.now_ns();
        let start = self.start_ns.load(Relaxed);
        let first = self.first_tok_ns.load(Relaxed);
        let bstart = self.batch_start_ns.load(Relaxed);
        Snapshot {
            queued: self.queued.load(Relaxed),
            active: self.active_count.load(Relaxed),
            max_running: self.max_running.load(Relaxed),
            prompt_total: self.prompt_total.load(Relaxed),
            prefill_done: self.prefill_done.load(Relaxed),
            generated: self.generated.load(Relaxed),
            elapsed: Duration::from_nanos(now.saturating_sub(start)),
            decode_elapsed: (first != 0).then(|| Duration::from_nanos(now.saturating_sub(first))),
            batch_tokens: self.batch_tokens.load(Relaxed),
            batch_elapsed: (bstart != 0).then(|| Duration::from_nanos(now.saturating_sub(bstart))),
        }
    }

    fn redraw(&self) {
        let Ok(mut drawn) = self.term.lock() else {
            return;
        };
        let line = if self.active_count.load(Relaxed) > 0 {
            format_live(&self.snapshot())
        } else {
            let q = self.queued.load(Relaxed);
            if q == 0 {
                if *drawn {
                    let _ = write!(std::io::stderr(), "\r\x1b[2K");
                    *drawn = false;
                }
                return;
            }
            format!("phonon: idle, {q} queued")
        };
        let mut e = std::io::stderr().lock();
        let _ = write!(e, "\r\x1b[2K{line}");
        let _ = e.flush();
        *drawn = true;
    }

    /// Print a log line without corrupting the live line (clears it first; the
    /// render thread redraws on its next tick).
    pub fn log_line(&self, msg: &str) {
        let Ok(mut drawn) = self.term.lock() else {
            eprintln!("{msg}");
            return;
        };
        let mut e = std::io::stderr().lock();
        if *drawn {
            let _ = write!(e, "\r\x1b[2K");
            *drawn = false;
        }
        let _ = writeln!(e, "{msg}");
    }
}

/// Held while a request waits for the engine scheduler.
pub struct QueueTicket(Option<Arc<Progress>>);
impl Drop for QueueTicket {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            p.queued.fetch_sub(1, Relaxed);
        }
    }
}

/// Per-request handle; owned by the request slot.
pub struct RequestProgress {
    p: Arc<Progress>,
    prompt_total: usize,
    generated: AtomicUsize,
    start_ns: u64,
    first_tok_ns: AtomicU64,
    done: bool,
}

impl RequestProgress {
    /// Called once per generated token (relaxed atomics, no locks).
    #[inline]
    pub fn token(&self) {
        let now = self.p.now_ns();
        if self.generated.fetch_add(1, Relaxed) == 0 {
            self.first_tok_ns.store(now, Relaxed);
        }
        if self.p.generated.fetch_add(1, Relaxed) == 0 {
            self.p.first_tok_ns.store(now, Relaxed);
        }
        if self.p.active_count.load(Relaxed) >= 2 && self.p.batch_tokens.fetch_add(1, Relaxed) == 0
        {
            self.p.batch_start_ns.store(now, Relaxed);
        }
    }

    /// End the request: decrement active count and print this request's one-line summary (TTY mode only).
    pub fn finish(mut self) {
        self.done = true;
        let p = &self.p;
        let now = p.now_ns();
        let gen_count = self.generated.load(Relaxed);
        let first = self.first_tok_ns.load(Relaxed);
        let total = Duration::from_nanos(now.saturating_sub(self.start_ns));
        let ttft = (first != 0).then(|| Duration::from_nanos(first.saturating_sub(self.start_ns)));
        let decode_elapsed = (first != 0).then(|| Duration::from_nanos(now.saturating_sub(first)));
        p.active_count.fetch_sub(1, Relaxed);
        if !p.enabled {
            return;
        }
        p.log_line(&format_summary(
            self.prompt_total,
            gen_count,
            ttft,
            decode_elapsed,
            total,
        ));
    }
}

impl Drop for RequestProgress {
    fn drop(&mut self) {
        if !self.done {
            self.p.active_count.fetch_sub(1, Relaxed);
        }
    }
}

fn bar(done: usize, total: usize, width: usize) -> String {
    let filled = (done.min(total) * width).checked_div(total).unwrap_or(0);
    format!("{}{}", "█".repeat(filled), "░".repeat(width - filled))
}

/// Decode rate: tokens after the first over the time since the first token.
pub fn decode_rate(generated: usize, decode_elapsed: Option<Duration>) -> Option<f64> {
    let d = decode_elapsed?.as_secs_f64();
    (generated > 1 && d > 0.0).then(|| (generated - 1) as f64 / d)
}

fn queued_suffix(q: usize) -> String {
    if q > 0 {
        format!("  | {q} queued")
    } else {
        String::new()
    }
}

/// The live line (no ANSI control codes).
pub fn format_live(s: &Snapshot) -> String {
    if s.active >= 2 {
        let cap = s.max_running.max(s.active);
        let rate_str = decode_rate(s.batch_tokens, s.batch_elapsed)
            .map(|agg| {
                let per = agg / (s.active as f64);
                format!("{agg:.1} tok/s ({per:.1}/req)")
            })
            .unwrap_or_else(|| "-- tok/s".into());
        return format!(
            "phonon: batch {}/{} active  {}  {} tok{}",
            s.active,
            cap,
            rate_str,
            s.batch_tokens,
            queued_suffix(s.queued)
        );
    }

    let secs = s.elapsed.as_secs_f64();
    if s.decode_elapsed.is_none() {
        let pct = (s.prefill_done.min(s.prompt_total) * 100)
            .checked_div(s.prompt_total)
            .unwrap_or(0);
        format!(
            "phonon: prefill [{}] {}/{} tok {:>3}%  {:.1}s{}",
            bar(s.prefill_done, s.prompt_total, BAR_WIDTH),
            s.prefill_done.min(s.prompt_total),
            s.prompt_total,
            pct,
            secs,
            queued_suffix(s.queued)
        )
    } else {
        let rate = decode_rate(s.generated, s.decode_elapsed)
            .map(|r| format!("{r:.1} tok/s"))
            .unwrap_or_else(|| "-- tok/s".into());
        format!(
            "phonon: decode {} tok  {}  {:.1}s  (prompt {}){}",
            s.generated,
            rate,
            secs,
            s.prompt_total,
            queued_suffix(s.queued)
        )
    }
}

/// The summary line printed when a request finishes.
pub fn format_summary(
    prompt: usize,
    generated: usize,
    ttft: Option<Duration>,
    decode_elapsed: Option<Duration>,
    total: Duration,
) -> String {
    let ttft = ttft
        .map(|d| format!("{} ms", d.as_millis()))
        .unwrap_or_else(|| "-".into());
    let rate = decode_rate(generated, decode_elapsed)
        .map(|r| format!("{r:.1} tok/s"))
        .unwrap_or_else(|| "-".into());
    format!(
        "phonon: done  prompt {prompt} tok  gen {generated} tok  ttft {ttft}  decode {rate}  total {:.2}s",
        total.as_secs_f64()
    )
}

/// Auto mode: on iff stderr is a terminal.
pub fn auto_enabled() -> bool {
    std::io::stderr().is_terminal()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(done: usize, gen_: usize, dec: Option<u64>, q: usize) -> Snapshot {
        Snapshot {
            queued: q,
            active: 1,
            max_running: 1,
            prompt_total: 2000,
            prefill_done: done,
            generated: gen_,
            elapsed: Duration::from_millis(1500),
            decode_elapsed: dec.map(Duration::from_millis),
            batch_tokens: 0,
            batch_elapsed: None,
        }
    }

    #[test]
    fn host_mode_parse() {
        assert_eq!(parse_mode("on"), Some(true));
        assert_eq!(parse_mode("off"), Some(false));
        assert_eq!(parse_mode("yes"), None);
    }

    #[test]
    fn host_prefill_line() {
        let l = format_live(&snap(1000, 0, None, 0));
        assert!(l.starts_with("phonon: prefill ["), "{l}");
        assert!(l.contains("1000/2000 tok  50%"), "{l}");
        assert_eq!(l.matches('█').count(), 12);
        assert!(!l.contains("queued"));
        assert!(!l.contains('\x1b'));
    }

    #[test]
    fn host_prefill_clamps_and_empty() {
        let l = format_live(&snap(5000, 0, None, 0));
        assert!(l.contains("2000/2000 tok 100%"), "{l}");
        let mut s = snap(0, 0, None, 0);
        s.prompt_total = 0;
        assert!(format_live(&s).contains("0/0 tok   0%"));
    }

    #[test]
    fn host_decode_line_and_queue() {
        let l = format_live(&snap(2000, 11, Some(1000), 2));
        assert!(l.contains("decode 11 tok  10.0 tok/s  1.5s"), "{l}");
        assert!(l.ends_with("| 2 queued"), "{l}");
        let l1 = format_live(&snap(2000, 1, Some(0), 0));
        assert!(l1.contains("-- tok/s"), "{l1}");
    }

    #[test]
    fn host_batch_live_line() {
        let s = Snapshot {
            queued: 3,
            active: 4,
            max_running: 4,
            prompt_total: 1024,
            prefill_done: 1024,
            generated: 100,
            elapsed: Duration::from_secs(2),
            decode_elapsed: Some(Duration::from_secs(1)),
            batch_tokens: 121,
            batch_elapsed: Some(Duration::from_secs(1)),
        };
        let l = format_live(&s);
        assert_eq!(
            l,
            "phonon: batch 4/4 active  120.0 tok/s (30.0/req)  121 tok  | 3 queued"
        );
    }

    #[test]
    fn host_batch_live_line_before_rate() {
        let s = Snapshot {
            queued: 0,
            active: 2,
            max_running: 4,
            prompt_total: 512,
            prefill_done: 512,
            generated: 1,
            elapsed: Duration::from_millis(200),
            decode_elapsed: None,
            batch_tokens: 1,
            batch_elapsed: Some(Duration::ZERO),
        };
        let l = format_live(&s);
        assert_eq!(l, "phonon: batch 2/4 active  -- tok/s  1 tok");
    }

    #[test]
    fn host_summary_line() {
        let l = format_summary(
            1024,
            257,
            Some(Duration::from_millis(760)),
            Some(Duration::from_millis(4000)),
            Duration::from_millis(4760),
        );
        assert_eq!(
            l,
            "phonon: done  prompt 1024 tok  gen 257 tok  ttft 760 ms  decode 64.0 tok/s  total 4.76s"
        );
        assert!(format_summary(5, 0, None, None, Duration::ZERO).contains("ttft -  decode -"));
    }

    #[test]
    fn host_handles_queue_and_counters() {
        let p = Progress::disabled();
        p.set_max_running(4);
        let t1 = p.enqueue();
        let t2 = p.enqueue();
        assert_eq!(p.snapshot().queued, 2);
        let r1 = p.begin(t1, 100);
        assert_eq!(p.snapshot().queued, 1);
        assert_eq!(p.snapshot().active, 1);
        p.prefill_counter().store(100, Relaxed);
        r1.token();
        r1.token();
        let r2 = p.begin(t2, 200);
        assert_eq!(p.snapshot().active, 2);
        r1.token();
        r2.token();
        assert_eq!(p.snapshot().batch_tokens, 2);
        r1.finish();
        assert_eq!(p.snapshot().active, 1);
        r2.finish();
        assert_eq!(p.snapshot().active, 0);
        assert_eq!(p.snapshot().queued, 0);
    }

    #[test]
    fn host_redraw_interval_is_10hz() {
        assert_eq!(REDRAW.as_millis(), 100);
    }
}
