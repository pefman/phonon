//! Prometheus text-format metrics for `GET /metrics`.
//!
//! Counters are plain atomics updated once per request (not per token), so the
//! generation hot path is unaffected.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Tier placement snapshot taken at startup.
#[derive(Debug, Clone, Copy, Default)]
pub struct TierSnapshot {
    pub vram_experts: usize,
    pub ram_experts: usize,
    pub ssd_experts: usize,
    pub total_experts: usize,
    pub vram_expert_bytes: usize,
    pub ram_expert_bytes: usize,
}

#[derive(Debug, Default)]
pub struct Metrics {
    pub requests_total: AtomicU64,
    pub requests_failed_total: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub generated_tokens_total: AtomicU64,
    pub prefix_cache_hits_total: AtomicU64,
    pub prefix_cached_tokens_total: AtomicU64,
    /// TTFT in microseconds.
    ttft_us_sum: AtomicU64,
    ttft_count: AtomicU64,
    /// Decode time (first token to last token) in microseconds.
    decode_us_sum: AtomicU64,
    decode_tokens_total: AtomicU64,
    pub dflash_steps_total: AtomicU64,
    pub dflash_proposed_total: AtomicU64,
    pub dflash_accepted_total: AtomicU64,
    pub tier: std::sync::OnceLock<TierSnapshot>,
}

impl Metrics {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_dflash(&self, steps: usize, proposed: usize, accepted: usize) {
        self.dflash_steps_total.fetch_add(steps as u64, Relaxed);
        self.dflash_proposed_total
            .fetch_add(proposed as u64, Relaxed);
        self.dflash_accepted_total
            .fetch_add(accepted as u64, Relaxed);
    }
}

/// Per-request timing tracker. Created when a generation request is submitted.
#[derive(Debug)]
pub struct RequestTimer {
    start: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
    tokens: u64,
}

impl RequestTimer {
    pub fn start() -> Self {
        Self {
            start: Instant::now(),
            first: None,
            last: None,
            tokens: 0,
        }
    }

    pub fn on_token(&mut self) {
        let now = Instant::now();
        if self.first.is_none() {
            self.first = Some(now);
        }
        self.last = Some(now);
        self.tokens += 1;
    }

    /// Record the finished request.
    pub fn finish(self, m: &Metrics, prompt_tokens: usize, cached_tokens: usize, failed: bool) {
        m.requests_total.fetch_add(1, Relaxed);
        if failed {
            m.requests_failed_total.fetch_add(1, Relaxed);
        }
        m.prompt_tokens_total
            .fetch_add(prompt_tokens as u64, Relaxed);
        m.generated_tokens_total.fetch_add(self.tokens, Relaxed);
        if cached_tokens > 0 {
            m.prefix_cache_hits_total.fetch_add(1, Relaxed);
            m.prefix_cached_tokens_total
                .fetch_add(cached_tokens as u64, Relaxed);
        }
        if let Some(first) = self.first {
            let ttft = first.duration_since(self.start).as_micros() as u64;
            m.ttft_us_sum.fetch_add(ttft, Relaxed);
            m.ttft_count.fetch_add(1, Relaxed);
            if let Some(last) = self.last
                && self.tokens > 1
            {
                let dec = last.duration_since(first).as_micros() as u64;
                m.decode_us_sum.fetch_add(dec, Relaxed);
                m.decode_tokens_total.fetch_add(self.tokens - 1, Relaxed);
            }
        }
    }
}

fn metric(out: &mut String, name: &str, help: &str, kind: &str, value: impl std::fmt::Display) {
    out.push_str(&format!(
        "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}\n"
    ));
}

/// Render the Prometheus exposition.
pub fn render(m: &Metrics, running: usize, queued: usize) -> String {
    let mut o = String::with_capacity(4096);
    metric(
        &mut o,
        "phonon_requests_total",
        "Generation requests finished.",
        "counter",
        m.requests_total.load(Relaxed),
    );
    metric(
        &mut o,
        "phonon_requests_failed_total",
        "Generation requests that ended with an engine error.",
        "counter",
        m.requests_failed_total.load(Relaxed),
    );
    metric(
        &mut o,
        "phonon_requests_running",
        "Requests currently running on the engine.",
        "gauge",
        running,
    );
    metric(
        &mut o,
        "phonon_requests_queued",
        "Requests waiting for an engine slot.",
        "gauge",
        queued,
    );
    metric(
        &mut o,
        "phonon_prompt_tokens_total",
        "Prompt tokens processed.",
        "counter",
        m.prompt_tokens_total.load(Relaxed),
    );
    metric(
        &mut o,
        "phonon_generated_tokens_total",
        "Tokens generated.",
        "counter",
        m.generated_tokens_total.load(Relaxed),
    );
    metric(
        &mut o,
        "phonon_prefix_cache_hits_total",
        "Requests that reused a cached prompt prefix.",
        "counter",
        m.prefix_cache_hits_total.load(Relaxed),
    );
    metric(
        &mut o,
        "phonon_prefix_cached_tokens_total",
        "Prompt tokens served from the prefix cache.",
        "counter",
        m.prefix_cached_tokens_total.load(Relaxed),
    );
    let ttft_sum = m.ttft_us_sum.load(Relaxed) as f64 / 1e6;
    metric(
        &mut o,
        "phonon_time_to_first_token_seconds_sum",
        "Sum of time from request submission to first generated token.",
        "counter",
        format_args!("{ttft_sum:.6}"),
    );
    metric(
        &mut o,
        "phonon_time_to_first_token_seconds_count",
        "Requests counted in the time-to-first-token sum.",
        "counter",
        m.ttft_count.load(Relaxed),
    );
    let dec_sum = m.decode_us_sum.load(Relaxed) as f64 / 1e6;
    let dec_tok = m.decode_tokens_total.load(Relaxed);
    metric(
        &mut o,
        "phonon_decode_seconds_sum",
        "Sum of decode time from first to last generated token.",
        "counter",
        format_args!("{dec_sum:.6}"),
    );
    metric(
        &mut o,
        "phonon_decode_tokens_total",
        "Tokens counted in the decode time sum (generated tokens minus one per request).",
        "counter",
        dec_tok,
    );
    let tps = if dec_sum > 0.0 {
        dec_tok as f64 / dec_sum
    } else {
        0.0
    };
    metric(
        &mut o,
        "phonon_decode_tokens_per_second",
        "Average decode speed since startup.",
        "gauge",
        format_args!("{tps:.3}"),
    );
    let steps = m.dflash_steps_total.load(Relaxed);
    let proposed = m.dflash_proposed_total.load(Relaxed);
    let accepted = m.dflash_accepted_total.load(Relaxed);
    metric(
        &mut o,
        "phonon_dflash_draft_steps_total",
        "DFlash 2 draft/verify steps (solo path).",
        "counter",
        steps,
    );
    metric(
        &mut o,
        "phonon_dflash_draft_tokens_proposed_total",
        "DFlash 2 draft tokens proposed (solo path).",
        "counter",
        proposed,
    );
    metric(
        &mut o,
        "phonon_dflash_draft_tokens_accepted_total",
        "DFlash 2 draft tokens accepted (solo path).",
        "counter",
        accepted,
    );
    let rate = if proposed > 0 {
        accepted as f64 / proposed as f64
    } else {
        0.0
    };
    metric(
        &mut o,
        "phonon_dflash_acceptance_rate",
        "Accepted draft tokens / proposed draft tokens.",
        "gauge",
        format_args!("{rate:.4}"),
    );
    let al = if steps > 0 {
        (steps + accepted) as f64 / steps as f64
    } else {
        0.0
    };
    metric(
        &mut o,
        "phonon_dflash_mean_accept_length",
        "Average tokens emitted per DFlash 2 verify step.",
        "gauge",
        format_args!("{al:.4}"),
    );
    let t = m.tier.get().copied().unwrap_or_default();
    metric(
        &mut o,
        "phonon_tier_experts_vram",
        "Experts placed in VRAM.",
        "gauge",
        t.vram_experts,
    );
    metric(
        &mut o,
        "phonon_tier_experts_ram",
        "Experts placed in pinned host RAM.",
        "gauge",
        t.ram_experts,
    );
    metric(
        &mut o,
        "phonon_tier_experts_ssd",
        "Experts left on SSD.",
        "gauge",
        t.ssd_experts,
    );
    metric(
        &mut o,
        "phonon_tier_experts_total",
        "Total experts.",
        "gauge",
        t.total_experts,
    );
    metric(
        &mut o,
        "phonon_tier_vram_expert_bytes",
        "Bytes of expert weights in VRAM.",
        "gauge",
        t.vram_expert_bytes,
    );
    metric(
        &mut o,
        "phonon_tier_ram_expert_bytes",
        "Bytes of expert weights in pinned host RAM.",
        "gauge",
        t.ram_expert_bytes,
    );
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_metrics_render_prometheus_format() {
        let m = Metrics::new();
        let mut t = RequestTimer::start();
        t.on_token();
        t.on_token();
        t.finish(&m, 10, 4, false);
        m.record_dflash(4, 12, 6);
        let _ = m.tier.set(TierSnapshot {
            vram_experts: 5,
            ram_experts: 3,
            ssd_experts: 0,
            total_experts: 8,
            vram_expert_bytes: 100,
            ram_expert_bytes: 50,
        });
        let s = render(&m, 1, 2);
        assert!(s.contains("phonon_requests_total 1\n"));
        assert!(s.contains("phonon_prompt_tokens_total 10\n"));
        assert!(s.contains("phonon_generated_tokens_total 2\n"));
        assert!(s.contains("phonon_prefix_cache_hits_total 1\n"));
        assert!(s.contains("phonon_prefix_cached_tokens_total 4\n"));
        assert!(s.contains("phonon_requests_running 1\n"));
        assert!(s.contains("phonon_requests_queued 2\n"));
        assert!(s.contains("phonon_dflash_acceptance_rate 0.5000\n"));
        assert!(s.contains("phonon_tier_experts_vram 5\n"));
        assert!(s.contains("# TYPE phonon_requests_queued gauge\n"));
    }
}
