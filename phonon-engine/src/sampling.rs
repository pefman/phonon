//! Top-p sampling helpers shared by the decode paths and DFlash 2 verification.

pub fn logits_to_top_p_probs(logits: &[f32], temperature: f32, top_p: f32) -> Vec<f32> {
    let temp = temperature.max(1e-5);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&l| ((l - max_l) / temp).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
    }
    if top_p < 1.0 {
        let mut idx: Vec<usize> = (0..probs.len()).collect();
        idx.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        let mut cum = 0.0f32;
        let mut keep_n = 0usize;
        for &i in &idx {
            cum += probs[i];
            keep_n += 1;
            if cum >= top_p {
                break;
            }
        }
        for &i in &idx[keep_n..] {
            probs[i] = 0.0;
        }
        let renorm: f32 = probs.iter().sum();
        if renorm > 0.0 {
            let inv = 1.0 / renorm;
            for p in &mut probs {
                *p *= inv;
            }
        }
    }
    probs
}

pub fn next_uniform_f32(rng_state: &mut u64) -> f32 {
    let mut x = *rng_state;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *rng_state = x;
    ((x >> 40) as f32) / ((1u32 << 24) as f32)
}

pub fn sample_from_probs(probs: &[f32], rng_state: &mut u64) -> (u32, f32) {
    let u = next_uniform_f32(rng_state);
    let mut acc = 0.0f32;
    let mut chosen = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            acc += p;
            chosen = i;
            if acc >= u {
                break;
            }
        }
    }
    (chosen as u32, probs[chosen].max(1e-30).ln())
}

// ---------------------------------------------------------------------------
// Extended sampler controls (top_k, min_p, penalties, logit_bias).
//
// These are only used when a request sets at least one of them. The default
// path keeps using `sample_top_p` / `logits_to_top_p_probs` unchanged.
// ---------------------------------------------------------------------------

/// Extra per-request sampler controls beyond temperature / top_p.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplerControls {
    /// Keep only the `top_k` most likely tokens. 0 = disabled.
    pub top_k: u32,
    /// Keep tokens whose probability is at least `min_p` times the best token's. 0 = disabled.
    pub min_p: f32,
    /// Multiplicative penalty for tokens already seen (> 0, 1 = disabled).
    pub repetition_penalty: f32,
    /// Subtracted from logits of tokens already seen (0 = disabled).
    pub presence_penalty: f32,
    /// Subtracted once per occurrence from logits of tokens already seen (0 = disabled).
    pub frequency_penalty: f32,
    /// `(token_id, bias)` pairs added to the raw logits.
    pub logit_bias: Vec<(u32, f32)>,
}

impl Default for SamplerControls {
    fn default() -> Self {
        Self {
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
        }
    }
}

impl SamplerControls {
    /// True when no control changes the output (all at their defaults).
    pub fn is_default(&self) -> bool {
        self.top_k == 0
            && self.min_p <= 0.0
            && self.repetition_penalty == 1.0
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
            && self.logit_bias.is_empty()
    }

    /// True when the controls depend on the tokens seen so far.
    pub fn needs_history(&self) -> bool {
        self.repetition_penalty != 1.0
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
    }
}

/// Token occurrence counts over the penalty window (prompt + generated tokens so far).
#[derive(Debug, Clone, Default)]
pub struct TokenHistory {
    counts: std::collections::HashMap<u32, u32>,
}

impl TokenHistory {
    pub fn from_tokens(tokens: &[u32]) -> Self {
        let mut h = Self::default();
        h.extend(tokens);
        h
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        for &t in tokens {
            *self.counts.entry(t).or_insert(0) += 1;
        }
    }

    pub fn push(&mut self, token: u32) {
        *self.counts.entry(token).or_insert(0) += 1;
    }

    pub fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.counts.iter().map(|(&k, &v)| (k, v))
    }
}

/// Apply logit_bias and penalties to a copy of the raw logits.
/// Order: logit_bias, then repetition penalty, then presence / frequency penalties.
pub fn adjust_logits(
    logits: &[f32],
    controls: &SamplerControls,
    history: Option<&TokenHistory>,
) -> Vec<f32> {
    let mut out = logits.to_vec();
    for &(id, bias) in &controls.logit_bias {
        if let Some(l) = out.get_mut(id as usize) {
            *l += bias;
        }
    }
    if controls.needs_history()
        && let Some(h) = history
    {
        let rep = controls.repetition_penalty;
        for (id, count) in h.iter() {
            let Some(l) = out.get_mut(id as usize) else {
                continue;
            };
            if rep != 1.0 {
                if *l > 0.0 {
                    *l /= rep;
                } else {
                    *l *= rep;
                }
            }
            *l -= controls.presence_penalty;
            *l -= controls.frequency_penalty * count as f32;
        }
    }
    out
}

fn sorted_desc_indices(probs: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
    idx
}

fn renormalize(probs: &mut [f32]) {
    let s: f32 = probs.iter().sum();
    if s > 0.0 {
        let inv = 1.0 / s;
        for p in probs {
            *p *= inv;
        }
    }
}

/// Full sampling distribution with the extended controls.
///
/// `logits` must already have logit_bias and penalties applied (see `adjust_logits`).
/// Order: temperature -> top_k -> top_p -> min_p.
/// With only temperature and top_p active this matches `logits_to_top_p_probs`.
pub fn logits_to_sampling_probs(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    controls: &SamplerControls,
) -> Vec<f32> {
    let temp = temperature.max(1e-5);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&l| ((l - max_l) / temp).exp()).collect();
    renormalize(&mut probs);

    let top_k = controls.top_k as usize;
    if top_k > 0 && top_k < probs.len() {
        let idx = sorted_desc_indices(&probs);
        for &i in &idx[top_k..] {
            probs[i] = 0.0;
        }
        renormalize(&mut probs);
    }

    if top_p < 1.0 {
        let idx = sorted_desc_indices(&probs);
        let mut cum = 0.0f32;
        let mut keep_n = 0usize;
        for &i in &idx {
            cum += probs[i];
            keep_n += 1;
            if cum >= top_p {
                break;
            }
        }
        for &i in &idx[keep_n..] {
            probs[i] = 0.0;
        }
        renormalize(&mut probs);
    }

    if controls.min_p > 0.0 {
        let p_max = probs.iter().copied().fold(0.0f32, f32::max);
        let threshold = controls.min_p * p_max;
        for p in &mut probs {
            if *p < threshold {
                *p = 0.0;
            }
        }
        renormalize(&mut probs);
    }
    probs
}

/// Greedy choice after adjustments: argmax of the adjusted logits (lowest id on ties).
pub fn argmax_adjusted(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best as u32
}

fn logsumexp(logits: &[f32]) -> (f32, f64) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f64;
    for &l in logits {
        sum_exp += ((l - max_l) as f64).exp();
    }
    (max_l, sum_exp.ln())
}

/// Raw model log-probabilities (log-softmax of the unmodified logits) for `ids`.
pub fn raw_logprobs_for(logits: &[f32], ids: &[u32]) -> Vec<f32> {
    let (max_l, lse) = logsumexp(logits);
    ids.iter()
        .map(|&id| {
            logits
                .get(id as usize)
                .map(|&l| ((l as f64) - (max_l as f64) - lse) as f32)
                .unwrap_or(f32::NEG_INFINITY)
        })
        .collect()
}

/// Top-`n` tokens by raw model log-probability, descending (lowest id first on ties).
pub fn raw_top_logprobs(logits: &[f32], n: usize) -> Vec<(u32, f32)> {
    if n == 0 || logits.is_empty() {
        return Vec::new();
    }
    let (max_l, lse) = logsumexp(logits);
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(n + 1);
    for (id, &l) in logits.iter().enumerate() {
        if !l.is_finite() {
            continue;
        }
        if best.len() < n || l > best[n - 1].1 {
            best.push((id as u32, l));
            best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if best.len() > n {
                best.truncate(n);
            }
        }
    }
    best.into_iter()
        .map(|(id, l)| (id, ((l as f64) - (max_l as f64) - lse) as f32))
        .collect()
}

#[cfg(test)]
mod control_tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn host_default_controls_match_top_p_probs() {
        let logits = vec![0.1f32, 2.5, 2.4, -1.0, 1.8, 0.0, 2.5];
        for &(t, p) in &[(0.7f32, 0.9f32), (1.0, 1.0), (0.3, 0.5)] {
            let a = logits_to_top_p_probs(&logits, t, p);
            let b = logits_to_sampling_probs(&logits, t, p, &SamplerControls::default());
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(&b) {
                assert!(close(*x, *y), "{x} vs {y}");
            }
        }
    }

    #[test]
    fn host_top_k_keeps_k_most_likely() {
        let logits = vec![0.0f32, 3.0, 2.0, 1.0, 2.5];
        let c = SamplerControls {
            top_k: 2,
            ..Default::default()
        };
        let p = logits_to_sampling_probs(&logits, 1.0, 1.0, &c);
        let kept: Vec<usize> = (0..p.len()).filter(|&i| p[i] > 0.0).collect();
        assert_eq!(kept, vec![1, 4]);
        assert!(close(p.iter().sum::<f32>(), 1.0));
    }

    #[test]
    fn host_top_k_zero_or_large_is_off() {
        let logits = vec![0.0f32, 3.0, 2.0];
        let base = logits_to_top_p_probs(&logits, 1.0, 1.0);
        for k in [0u32, 3, 100] {
            let c = SamplerControls {
                top_k: k,
                ..Default::default()
            };
            let p = logits_to_sampling_probs(&logits, 1.0, 1.0, &c);
            for (x, y) in base.iter().zip(&p) {
                assert!(close(*x, *y));
            }
        }
    }

    #[test]
    fn host_min_p_threshold_relative_to_best() {
        let logits = vec![4.0f32, 3.0, 1.0, 0.0];
        let full = logits_to_top_p_probs(&logits, 1.0, 1.0);
        let c = SamplerControls {
            min_p: 0.3,
            ..Default::default()
        };
        let p = logits_to_sampling_probs(&logits, 1.0, 1.0, &c);
        for i in 0..4 {
            if full[i] < 0.3 * full[0] {
                assert_eq!(p[i], 0.0, "token {i} should be cut");
            } else {
                assert!(p[i] > 0.0, "token {i} should be kept");
            }
        }
        assert!(close(p.iter().sum::<f32>(), 1.0));
    }

    #[test]
    fn host_repetition_penalty_divides_positive_and_multiplies_negative() {
        let logits = vec![2.0f32, -2.0, 1.0];
        let c = SamplerControls {
            repetition_penalty: 2.0,
            ..Default::default()
        };
        let h = TokenHistory::from_tokens(&[0, 1]);
        let a = adjust_logits(&logits, &c, Some(&h));
        assert!(close(a[0], 1.0));
        assert!(close(a[1], -4.0));
        assert!(close(a[2], 1.0));
    }

    #[test]
    fn host_presence_and_frequency_penalties() {
        let logits = vec![2.0f32, 2.0, 2.0];
        let c = SamplerControls {
            presence_penalty: 0.5,
            frequency_penalty: 0.25,
            ..Default::default()
        };
        let h = TokenHistory::from_tokens(&[1, 1, 1, 2]);
        let a = adjust_logits(&logits, &c, Some(&h));
        assert!(close(a[0], 2.0));
        assert!(close(a[1], 2.0 - 0.5 - 0.75));
        assert!(close(a[2], 2.0 - 0.5 - 0.25));
    }

    #[test]
    fn host_negative_penalties_reward_seen_tokens() {
        let logits = vec![1.0f32, 1.0];
        let c = SamplerControls {
            presence_penalty: -1.0,
            ..Default::default()
        };
        let h = TokenHistory::from_tokens(&[0]);
        let a = adjust_logits(&logits, &c, Some(&h));
        assert!(close(a[0], 2.0));
        assert!(close(a[1], 1.0));
    }

    #[test]
    fn host_logit_bias_adds_and_ignores_out_of_range() {
        let logits = vec![1.0f32, 1.0];
        let c = SamplerControls {
            logit_bias: vec![(1, 5.0), (99, 3.0)],
            ..Default::default()
        };
        let a = adjust_logits(&logits, &c, None);
        assert!(close(a[0], 1.0));
        assert!(close(a[1], 6.0));
    }

    #[test]
    fn host_order_bias_then_penalties_then_filters() {
        // Bias lifts token 2 above token 0; repetition penalty then lowers token 2 again.
        let logits = vec![3.0f32, 0.0, 1.0, 2.0];
        let c = SamplerControls {
            logit_bias: vec![(2, 4.0)],
            repetition_penalty: 2.0,
            top_k: 2,
            ..Default::default()
        };
        let h = TokenHistory::from_tokens(&[2]);
        let adj = adjust_logits(&logits, &c, Some(&h));
        // token 2: 1 + 4 = 5, then / 2 = 2.5
        assert!(close(adj[2], 2.5));
        assert_eq!(argmax_adjusted(&adj), 0);
        let p = logits_to_sampling_probs(&adj, 1.0, 1.0, &c);
        let kept: Vec<usize> = (0..p.len()).filter(|&i| p[i] > 0.0).collect();
        assert_eq!(kept, vec![0, 2]);
    }

    #[test]
    fn host_penalties_can_change_greedy_choice() {
        let logits = vec![1.0f32, 1.5, 0.2];
        let c = SamplerControls {
            repetition_penalty: 2.0,
            ..Default::default()
        };
        let h = TokenHistory::from_tokens(&[1]);
        let adj = adjust_logits(&logits, &c, Some(&h));
        assert_eq!(argmax_adjusted(&logits), 1);
        assert_eq!(argmax_adjusted(&adj), 0);
    }

    #[test]
    fn host_same_seed_same_sample_with_controls() {
        let logits: Vec<f32> = (0..50).map(|i| ((i * 37) % 11) as f32 * 0.3).collect();
        let c = SamplerControls {
            top_k: 10,
            min_p: 0.05,
            ..Default::default()
        };
        let p = logits_to_sampling_probs(&logits, 0.8, 0.95, &c);
        let mut s1 = 123u64;
        let mut s2 = 123u64;
        let a: Vec<u32> = (0..20).map(|_| sample_from_probs(&p, &mut s1).0).collect();
        let b: Vec<u32> = (0..20).map(|_| sample_from_probs(&p, &mut s2).0).collect();
        assert_eq!(a, b);
        for t in a {
            assert!(p[t as usize] > 0.0);
        }
    }

    #[test]
    fn host_raw_top_logprobs_matches_sorted_logsoftmax() {
        let logits = vec![0.1f32, 2.5, 2.4, -1.0, 1.8, 2.5];
        let top = raw_top_logprobs(&logits, 3);
        let ids: Vec<u32> = top.iter().map(|x| x.0).collect();
        assert_eq!(ids, vec![1, 5, 2]);
        let lp = raw_logprobs_for(&logits, &[1, 5, 2, 3]);
        for i in 0..3 {
            assert!(close(top[i].1, lp[i]));
        }
        let z: f32 = (0..logits.len() as u32)
            .map(|i| raw_logprobs_for(&logits, &[i])[0].exp())
            .sum();
        assert!(close(z, 1.0));
    }
}

thread_local! {
    static LOGPROB_TOP_N: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static LOGPROB_QUEUE: std::cell::RefCell<std::collections::VecDeque<TokenLogprobs>> =
        const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
}

/// Raw-model log-probability details for one generated token.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TokenLogprobs {
    /// Log-probability of the chosen token under the raw model distribution.
    pub logprob: f32,
    /// Top alternatives `(token_id, raw logprob)`, descending.
    pub top: Vec<(u32, f32)>,
}

/// Enable (`Some(top_n)`) or disable (`None`) per-token logprob capture on this thread.
/// While enabled, decode paths produce full logits and record one entry per emitted token.
pub fn set_logprob_capture(top_n: Option<usize>) {
    LOGPROB_TOP_N.with(|c| c.set(top_n));
    LOGPROB_QUEUE.with(|q| q.borrow_mut().clear());
}

/// Requested number of top alternatives, if capture is enabled.
pub fn logprob_capture() -> Option<usize> {
    LOGPROB_TOP_N.with(|c| c.get())
}

/// Record logprob details for one emitted token from its full logits (no-op when disabled).
pub fn record_token_logprobs(logits: &[f32], chosen: u32) {
    if let Some(n) = logprob_capture() {
        let lp = raw_logprobs_for(logits, &[chosen])[0];
        let top = raw_top_logprobs(logits, n);
        LOGPROB_QUEUE.with(|q| {
            q.borrow_mut().push_back(TokenLogprobs { logprob: lp, top });
        });
    }
}

/// Record logprob details when only the top-5 `(id, raw logprob)` are known.
pub fn record_token_logprobs_top5(top5: &[(u32, f32)], chosen: u32, chosen_lp: f32) {
    if let Some(n) = logprob_capture() {
        let lp = top5
            .iter()
            .find(|&&(id, _)| id == chosen)
            .map(|&(_, lp)| lp)
            .unwrap_or(chosen_lp);
        let top = top5.iter().take(n).copied().collect();
        LOGPROB_QUEUE.with(|q| {
            q.borrow_mut().push_back(TokenLogprobs { logprob: lp, top });
        });
    }
}

/// Take the details recorded for the next emitted token (FIFO).
pub fn pop_token_logprobs() -> Option<TokenLogprobs> {
    LOGPROB_QUEUE.with(|q| q.borrow_mut().pop_front())
}

thread_local! {
    static PENDING_LOGITS: std::cell::RefCell<Option<Vec<f32>>> = const { std::cell::RefCell::new(None) };
}

/// Remember the logits of the token being chosen so its raw logprob can be recorded
/// once the chosen id is known (no-op when capture is disabled).
pub fn record_token_logprobs_pending(logits: &[f32]) {
    if logprob_capture().is_some() {
        PENDING_LOGITS.with(|p| *p.borrow_mut() = Some(logits.to_vec()));
    }
}

/// Finish recording the pending token with the chosen id.
pub fn finish_token_logprobs(chosen: u32) {
    if logprob_capture().is_some() {
        let l = PENDING_LOGITS.with(|p| p.borrow_mut().take());
        if let Some(l) = l {
            record_token_logprobs(&l, chosen);
        }
    }
}
