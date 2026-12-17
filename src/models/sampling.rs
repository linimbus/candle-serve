use rand::Rng;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 20,
            repetition_penalty: 1.1,
            seed: None,
        }
    }
}

/// Sample a token id from raw logits.
pub fn sample(
    logits: &mut [f32],
    generated: &[u32],
    params: &SamplingParams,
    rng: &mut impl Rng,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }

    if params.repetition_penalty != 1.0 {
        for &id in generated {
            let i = id as usize;
            if i < logits.len() {
                let v = logits[i];
                logits[i] = if v > 0.0 {
                    v / params.repetition_penalty
                } else {
                    v * params.repetition_penalty
                };
            }
        }
    }

    if params.temperature <= 1e-5 {
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > best_v {
                best_v = v;
                best = i;
            }
        }
        return best as u32;
    }

    let temp = params.temperature.max(1e-5);
    let mut candidates: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.is_finite().then_some((i, v / temp)))
        .collect();
    if candidates.is_empty() {
        return 0;
    }
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    if params.top_k > 0 && params.top_k < candidates.len() {
        candidates.truncate(params.top_k);
    }

    // Softmax over the remaining candidates.
    let max = candidates[0].1;
    let mut probs: Vec<f32> = candidates.iter().map(|(_, v)| (v - max).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return candidates[0].0 as u32;
    }
    for p in probs.iter_mut() {
        *p /= sum;
    }

    let top_p = params.top_p.clamp(1e-6, 1.0);
    if top_p < 1.0 {
        let mut cumulative = 0.0f32;
        let mut keep = probs.len();
        for (i, p) in probs.iter().enumerate() {
            cumulative += p;
            if cumulative >= top_p {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep.max(1));
        candidates.truncate(keep.max(1));
        let sum: f32 = probs.iter().sum();
        for p in probs.iter_mut() {
            *p /= sum;
        }
    }

    let r: f32 = rng.gen();
    let mut cumulative = 0.0f32;
    for (i, p) in probs.iter().enumerate() {
        cumulative += p;
        if r <= cumulative {
            return candidates[i].0 as u32;
        }
    }
    candidates.last().map(|(i, _)| *i as u32).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn params() -> SamplingParams {
        SamplingParams {
            max_tokens: 4,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: Some(42),
        }
    }

    #[test]
    fn greedy_picks_max_logit() {
        let mut logits = vec![0.1, 0.2, 9.0, -3.0];
        let mut rng = StdRng::seed_from_u64(1);
        assert_eq!(sample(&mut logits, &[], &params(), &mut rng), 2);
    }

    #[test]
    fn top_k_one_is_greedy() {
        let mut p = params();
        p.temperature = 1.0;
        p.top_k = 1;
        let mut logits = vec![0.0, 1.0, 2.0];
        let mut rng = StdRng::seed_from_u64(1);
        assert_eq!(sample(&mut logits, &[], &p, &mut rng), 2);
    }

    #[test]
    fn seeded_sampling_is_reproducible() {
        let mut p = params();
        p.temperature = 2.0;
        let mut a = vec![0.2, 0.5, 0.1, 0.3];
        let mut b = vec![0.2, 0.5, 0.1, 0.3];
        let mut rng_a = StdRng::seed_from_u64(7);
        let mut rng_b = StdRng::seed_from_u64(7);
        for _ in 0..10 {
            assert_eq!(
                sample(&mut a, &[], &p, &mut rng_a),
                sample(&mut b, &[], &p, &mut rng_b)
            );
        }
    }
}
