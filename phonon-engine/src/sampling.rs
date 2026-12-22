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
