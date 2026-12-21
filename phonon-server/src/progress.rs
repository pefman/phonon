//! Live request progress line for `phonon serve` (stderr).
//!
//! Hot path stays lock-free: request threads only touch atomics; a render
//! thread redraws one ANSI line at ~10 Hz. No GPU syncs are added.

use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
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
    active: AtomicBool,
    prompt_total: AtomicUsize,
    prefill_done: Arc<AtomicUsize>,
    generated: AtomicUsize,
    /// ns since epoch; 0 = unset.
    start_ns: AtomicU64,
    first_tok_ns: AtomicU64,
    /// Serializes terminal writes (render thread, summary, log lines). Never held on the decode path.
    term: Mutex<bool>, // true = a live line is currently drawn
}

/// Snapshot used for formatting (pure; unit-tested).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Snapshot {
    pub queued: usize,
    pub prompt_total: usize,
    pub prefill_done: usize,
    pub generated: usize,
    pub elapsed: Duration,
    /// Time from first token to now (decode phase), if decoding.
    pub decode_elapsed: Option<Duration>,
}

impl Progress {
    pub fn new(enabled: bool) -> Arc<Self> {
        let p = Arc::new(Self {
            enabled,
            epoch: Instant::now(),
            queued: AtomicUsize::new(0),
            active: AtomicBool::new(false),
            prompt_total: AtomicUsize::new(0),
            prefill_done: Arc::new(AtomicUsize::new(0)),
            generated: AtomicUsize::new(0),
            start_ns: AtomicU64::new(0),
            first_tok_ns: AtomicU64::new(0),
            term: Mutex::new(false),
        });
        if enabled {
            let r = Arc::clone(&p);
            std::thread::Builder::new()
                .name("phonon-progress".into())
                .spawn(move || loop {
                    std::thread::sleep(REDRAW);
                    r.redraw();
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

    /// Counter the engine bumps after each prefill chunk.
    pub fn prefill_counter(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.prefill_done)
    }

    fn now_ns(&self) -> u64 {
        (self.epoch.elapsed().as_nanos() as u64).max(1)
    }

    /// A request is waiting for the engine.
    pub fn enqueue(self: &Arc<Self>) -> QueueTicket {
        self.queued.fetch_add(1, Relaxed);
        QueueTicket(Some(Arc::clone(self)))
    }

    /// The request got the engine; start a live line.
    pub fn begin(self: &Arc<Self>, ticket: QueueTicket, prompt_tokens: usize) -> RequestProgress {
        drop(ticket);
        self.prompt_total.store(prompt_tokens, Relaxed);
        self.prefill_done.store(0, Relaxed);
        self.generated.store(0, Relaxed);
        self.first_tok_ns.store(0, Relaxed);
        self.start_ns.store(self.now_ns(), Relaxed);
        self.active.store(true, Relaxed);
        RequestProgress { p: Arc::clone(self), done: false }
    }

    fn snapshot(&self) -> Snapshot {
        let now = self.now_ns();
        let start = self.start_ns.load(Relaxed);
        let first = self.first_tok_ns.load(Relaxed);
        Snapshot {
            queued: self.queued.load(Relaxed),
            prompt_total: self.prompt_total.load(Relaxed),
            prefill_done: self.prefill_done.load(Relaxed),
            generated: self.generated.load(Relaxed),
            elapsed: Duration::from_nanos(now.saturating_sub(start)),
            decode_elapsed: (first != 0).then(|| Duration::from_nanos(now.saturating_sub(first))),
        }
    }

    fn redraw(&self) {
        let Ok(mut drawn) = self.term.lock() else { return };
        let line = if self.active.load(Relaxed) {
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

/// Held while a request waits for the engine lock.
pub struct QueueTicket(Option<Arc<Progress>>);
impl Drop for QueueTicket {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            p.queued.fetch_sub(1, Relaxed);
        }
    }
}

/// Per-request handle; owned by the request thread.
pub struct RequestProgress {
    p: Arc<Progress>,
    done: bool,
}

impl RequestProgress {
    /// Called once per generated token (two relaxed atomics, no locks).
    #[inline]
    pub fn token(&self) {
        if self.p.generated.fetch_add(1, Relaxed) == 0 {
            self.p.first_tok_ns.store(self.p.now_ns(), Relaxed);
        }
    }

    /// End the request: replace the live line with a one-line summary (TTY mode only).
    pub fn finish(mut self) {
        self.done = true;
        let p = &self.p;
        let s = p.snapshot();
        p.active.store(false, Relaxed);
        if !p.enabled {
            return;
        }
        let first = p.first_tok_ns.load(Relaxed);
        let start = p.start_ns.load(Relaxed);
        let ttft = (first != 0).then(|| Duration::from_nanos(first.saturating_sub(start)));
        p.log_line(&format_summary(s.prompt_total, s.generated, ttft, s.decode_elapsed, s.elapsed));
    }
}

impl Drop for RequestProgress {
    fn drop(&mut self) {
        if !self.done {
            self.p.active.store(false, Relaxed);
        }
    }
}

fn bar(done: usize, total: usize, width: usize) -> String {
    let filled = if total == 0 { 0 } else { (done.min(total) * width) / total };
    format!("{}{}", "█".repeat(filled), "░".repeat(width - filled))
}

/// Decode rate: tokens after the first over the time since the first token.
pub fn decode_rate(generated: usize, decode_elapsed: Option<Duration>) -> Option<f64> {
    let d = decode_elapsed?.as_secs_f64();
    (generated > 1 && d > 0.0).then(|| (generated - 1) as f64 / d)
}

fn queued_suffix(q: usize) -> String {
    if q > 0 { format!("  | {q} queued") } else { String::new() }
}

/// The live line (no ANSI control codes).
pub fn format_live(s: &Snapshot) -> String {
    let secs = s.elapsed.as_secs_f64();
    if s.decode_elapsed.is_none() {
        let pct = if s.prompt_total == 0 { 0 } else { s.prefill_done.min(s.prompt_total) * 100 / s.prompt_total };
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
            s.generated, rate, secs, s.prompt_total, queued_suffix(s.queued)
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
    let ttft = ttft.map(|d| format!("{} ms", d.as_millis())).unwrap_or_else(|| "-".into());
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
            prompt_total: 2000,
            prefill_done: done,
            generated: gen_,
            elapsed: Duration::from_millis(1500),
            decode_elapsed: dec.map(Duration::from_millis),
        }
    }

    #[test]
    fn mode_parse() {
        assert_eq!(parse_mode("on"), Some(true));
        assert_eq!(parse_mode("off"), Some(false));
        assert_eq!(parse_mode("yes"), None);
    }

    #[test]
    fn prefill_line() {
        let l = format_live(&snap(1000, 0, None, 0));
        assert!(l.starts_with("phonon: prefill ["), "{l}");
        assert!(l.contains("1000/2000 tok  50%"), "{l}");
        assert_eq!(l.matches('█').count(), 12);
        assert!(!l.contains("queued"));
        assert!(!l.contains('\x1b'));
    }

    #[test]
    fn prefill_clamps_and_empty() {
        let l = format_live(&snap(5000, 0, None, 0));
        assert!(l.contains("2000/2000 tok 100%"), "{l}");
        let mut s = snap(0, 0, None, 0);
        s.prompt_total = 0;
        assert!(format_live(&s).contains("0/0 tok   0%"));
    }

    #[test]
    fn decode_line_and_queue() {
        let l = format_live(&snap(2000, 11, Some(1000), 2));
        assert!(l.contains("decode 11 tok  10.0 tok/s  1.5s"), "{l}");
        assert!(l.ends_with("| 2 queued"), "{l}");
        let l1 = format_live(&snap(2000, 1, Some(0), 0));
        assert!(l1.contains("-- tok/s"), "{l1}");
    }

    #[test]
    fn summary_line() {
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
    fn handles_queue_and_counters() {
        let p = Progress::disabled();
        let t1 = p.enqueue();
        let t2 = p.enqueue();
        assert_eq!(p.snapshot().queued, 2);
        let r = p.begin(t1, 100);
        assert_eq!(p.snapshot().queued, 1);
        p.prefill_counter().store(100, Relaxed);
        r.token();
        r.token();
        let s = p.snapshot();
        assert_eq!((s.prefill_done, s.generated), (100, 2));
        assert!(s.decode_elapsed.is_some());
        r.finish();
        assert!(!p.active.load(Relaxed));
        drop(t2);
        assert_eq!(p.snapshot().queued, 0);
    }

    #[test]
    fn redraw_interval_is_10hz() {
        assert_eq!(REDRAW.as_millis(), 100);
    }
}
