//! Sampling, plain generation and speculative decoding.
//!
//! Speculative decoding (Leviathan et al. 2023 / Chen et al. 2023): the draft proposes k tokens
//! autoregressively; the target scores [last committed token, d1..dk] in ONE `forward_batch` (k+1 logits).
//!   greedy (temp = 0): accept the longest prefix where argmax(target) == d_i, then append the target's own
//!     token at the first mismatch (or a bonus token if all k were accepted). Output == plain greedy decoding
//!     of the target (up to ties / batch-vs-single numerical noise).
//!   temp > 0: accept d_i with probability min(1, p_i(d_i) / q_i(d_i)); on rejection sample from
//!     norm(max(0, p_i - q_i)); if all accepted sample the bonus from p_k. The output distribution equals
//!     sampling from the target (with the same temperature / top-p transform applied to both models).
//! KV caches are rolled back to the accepted prefix (`Session::sync` keeps the common prefix).

use crate::model::{HeadMode, Session};
use std::time::Instant;

/// Sampling settings. The defaults reproduce plain greedy / temperature sampling exactly.
///
/// Repetition controls (applied to the logits before argmax / temperature, over the last `repeat_last_n`
/// tokens of prompt + output, like llama.cpp):
///   repeat_penalty     CTRL-style: logit / p if logit > 0 else logit * p, for every token already seen (1 = off)
///   frequency_penalty  logit -= f * count(token)                         (0 = off)
///   presence_penalty   logit -= p if the token was seen at all           (0 = off)
///   no_repeat_ngram    ban any token that would repeat an n-gram already in the window (0 = off)
/// After temperature: min_p drops tokens with prob < min_p * max_prob (0 = off), then top-k / top-p.
#[derive(Clone, Copy, Debug)]
pub struct SampleCfg {
    pub temp: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub no_repeat_ngram: usize,
    /// first `skip_prefix` tokens of the history are ignored by the repetition controls (e.g. the chat prompt:
    /// the answer must be allowed to reuse the question's words). Set by the generators to the prompt length
    /// when `penalize_prompt` is false.
    pub penalize_prompt: bool,
    /// internal: number of leading history tokens the repetition controls ignore (set by the generators)
    pub skip_prefix: usize,
    /// the first new token may not be an end-of-sequence one, so that the answer is never empty
    pub no_empty: bool,
}
impl Default for SampleCfg {
    fn default() -> Self {
        SampleCfg {
            temp: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 1,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            no_repeat_ngram: 0,
            penalize_prompt: true,
            skip_prefix: 0,
            no_empty: false,
        }
    }
}
impl SampleCfg {
    /// Command-line flags shared by trit-run and trit-gpu:
    /// --temp --top-p --top-k --min-p --seed --repeat-penalty --repeat-last-n --frequency-penalty
    /// --presence-penalty --no-repeat-ngram
    pub fn from_args(get: &dyn Fn(&str) -> Option<String>) -> SampleCfg {
        let d = SampleCfg::default();
        fn p<T: std::str::FromStr>(get: &dyn Fn(&str) -> Option<String>, k: &str, dflt: T) -> T {
            match get(k) {
                Some(v) => v.parse().unwrap_or_else(|_| panic!("bad value for {k}: {v}")),
                None => dflt,
            }
        }
        SampleCfg {
            temp: p(get, "--temp", d.temp),
            top_p: p(get, "--top-p", d.top_p),
            top_k: p(get, "--top-k", d.top_k),
            seed: p(get, "--seed", d.seed),
            min_p: p(get, "--min-p", d.min_p),
            repeat_penalty: p(get, "--repeat-penalty", d.repeat_penalty),
            repeat_last_n: p(get, "--repeat-last-n", d.repeat_last_n),
            frequency_penalty: p(get, "--frequency-penalty", d.frequency_penalty),
            presence_penalty: p(get, "--presence-penalty", d.presence_penalty),
            no_repeat_ngram: p(get, "--no-repeat-ngram", d.no_repeat_ngram),
            penalize_prompt: d.penalize_prompt, // callers turn this off in chat mode
            skip_prefix: 0,
            no_empty: d.no_empty,
        }
    }

    /// True if any history-dependent logit adjustment is on.
    pub fn penalties(&self) -> bool {
        self.repeat_penalty != 1.0 || self.frequency_penalty != 0.0 || self.presence_penalty != 0.0 || self.no_repeat_ngram > 0
    }
}

/// Apply the repetition controls to `logits` given the token history `hist` (prompt + output so far).
/// Returns None when nothing applies (callers then use the raw logits / precomputed argmax).
pub fn adjust(logits: &[f32], hist: &[u32], c: &SampleCfg) -> Option<Vec<f32>> {
    let hist = &hist[c.skip_prefix.min(hist.len())..];
    if !c.penalties() || hist.is_empty() {
        return None;
    }
    let mut l = logits.to_vec();
    let win = &hist[hist.len().saturating_sub(c.repeat_last_n.max(1))..];
    if c.repeat_penalty != 1.0 || c.frequency_penalty != 0.0 || c.presence_penalty != 0.0 {
        let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for &t in win {
            *counts.entry(t).or_insert(0) += 1;
        }
        for (&t, &n) in &counts {
            let v = &mut l[t as usize];
            if c.repeat_penalty != 1.0 {
                *v = if *v > 0.0 { *v / c.repeat_penalty } else { *v * c.repeat_penalty };
            }
            *v -= c.frequency_penalty * n as f32 + if n > 0 { c.presence_penalty } else { 0.0 };
        }
    }
    let ng = c.no_repeat_ngram;
    if ng > 0 && win.len() >= ng {
        let pre = &win[win.len() - (ng - 1)..]; // last n-1 tokens
        for st in 0..=win.len() - ng {
            if &win[st..st + ng - 1] == pre {
                l[win[st + ng - 1] as usize] = f32::NEG_INFINITY;
            }
        }
    }
    Some(l)
}

fn argmax(l: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..l.len() {
        if l[i] > l[best] {
            best = i;
        }
    }
    best as u32
}

/// Greedy choice honouring the repetition controls.
fn greedy_pick(logits: &[f32], argmax_raw: u32, hist: &[u32], c: &SampleCfg) -> u32 {
    match adjust(logits, hist, c) {
        Some(l) => argmax(&l),
        None => argmax_raw,
    }
}

/// Sampling distribution honouring the repetition controls.
fn probs_h(logits: &[f32], hist: &[u32], c: &SampleCfg) -> Vec<f32> {
    match adjust(logits, hist, c) {
        Some(l) => probs(&l, c),
        None => probs(logits, c),
    }
}

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Dense probability vector after temperature, top-k and top-p (tokens outside get 0).
/// Top-p sorts only candidates with p >= 1e-6 * p_max (the dropped tail is negligible).
pub fn probs(logits: &[f32], c: &SampleCfg) -> Vec<f32> {
    let t = c.temp.max(1e-6);
    let mx = logits.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let mut p: Vec<f32> = logits.iter().map(|&v| ((v - mx) / t).exp()).collect();
    if c.min_p > 0.0 {
        // max prob after exp(.. - mx) is 1, so the cut is relative to that
        p.iter_mut().for_each(|v| if *v < c.min_p { *v = 0.0 });
    }
    let s: f32 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= s);
    let need_k = c.top_k > 0 && c.top_k < p.len();
    if c.top_p < 1.0 || need_k {
        let mut cand: Vec<u32> = (0..p.len() as u32).filter(|&i| p[i as usize] >= 1e-6 * (1.0 / s)).collect();
        cand.sort_unstable_by(|&a, &b| p[b as usize].total_cmp(&p[a as usize]));
        let mut keep = cand.len();
        if need_k {
            keep = keep.min(c.top_k);
        }
        let mut cum = 0f32;
        for (i, &tok) in cand.iter().enumerate().take(keep) {
            cum += p[tok as usize];
            if cum >= c.top_p {
                keep = i + 1;
                break;
            }
        }
        let mut q = vec![0f32; p.len()];
        let mut z = 0f32;
        for &tok in &cand[..keep] {
            q[tok as usize] = p[tok as usize];
            z += p[tok as usize];
        }
        q.iter_mut().for_each(|v| *v /= z);
        p = q;
    }
    p
}

pub fn sample_from(p: &[f32], rng: &mut Rng) -> u32 {
    let r = rng.uniform() * p.iter().sum::<f32>();
    let mut cum = 0f32;
    let mut last = 0;
    for (i, &v) in p.iter().enumerate() {
        if v > 0.0 {
            cum += v;
            last = i;
            if cum > r {
                return i as u32;
            }
        }
    }
    last as u32
}

#[derive(Default, Debug, Clone)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub prompt_s: f64,
    pub gen_tokens: usize,
    pub gen_s: f64,
    /// speculative only
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub draft_s: f64,
    pub verify_s: f64,
}
impl GenStats {
    pub fn prompt_tps(&self) -> f64 {
        self.prompt_tokens as f64 / self.prompt_s.max(1e-9)
    }
    pub fn gen_tps(&self) -> f64 {
        self.gen_tokens as f64 / self.gen_s.max(1e-9)
    }
    pub fn accept_rate(&self) -> f64 {
        self.accepted as f64 / self.drafted.max(1) as f64
    }
}

/// The tokens `sample_top` draws from, with their weights (not normalized), best first: top-k on the raw logits (one pass
/// over the vocabulary, no sort of it), then temperature, min-p and top-p over those k candidates, as Hugging Face does.
/// For a 262k vocabulary the dense path costs milliseconds.
fn top_candidates(l: &[f32], c: &SampleCfg) -> Vec<(u32, f32)> {
    let k = c.top_k.min(l.len()).max(1);
    let mut top: Vec<(f32, u32)> = l.iter().take(k).enumerate().map(|(i, &v)| (v, i as u32)).collect();
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut floor = top[k - 1].0;
    for (i, &v) in l.iter().enumerate().skip(k) {
        if v > floor {
            let at = top.partition_point(|e| e.0 >= v);
            top.insert(at, (v, i as u32));
            top.pop();
            floor = top[k - 1].0;
        }
    }
    let (t, mx) = (c.temp.max(1e-6), top[0].0);
    let mut p: Vec<f32> = top.iter().map(|e| ((e.0 - mx) / t).exp()).collect();
    if c.min_p > 0.0 {
        p.iter_mut().for_each(|v| if *v < c.min_p { *v = 0.0 });
    }
    let total: f32 = p.iter().sum();
    let mut keep = k;
    if c.top_p < 1.0 {
        let mut cum = 0f32;
        for (i, &v) in p.iter().enumerate() {
            cum += v / total;
            if cum >= c.top_p {
                keep = i + 1;
                break;
            }
        }
    }
    top.iter().zip(&p).take(keep).map(|(e, &w)| (e.1, w)).collect()
}

/// One draw from weighted candidates, skipping `skip` (a rejected draft token) if given.
fn draw(cands: &[(u32, f32)], skip: Option<u32>, rng: &mut Rng) -> u32 {
    let z: f32 = cands.iter().filter(|e| Some(e.0) != skip).map(|e| e.1).sum();
    let r = rng.uniform() * z;
    let mut cum = 0f32;
    let mut last = cands[0].0;
    for &(t, w) in cands {
        if Some(t) == skip || w <= 0.0 {
            continue;
        }
        cum += w;
        last = t;
        if cum > r {
            return t;
        }
    }
    last
}

fn sample_top(l: &[f32], c: &SampleCfg, rng: &mut Rng) -> u32 {
    draw(&top_candidates(l, c), None, rng)
}

/// Next token from `logits` given history `hist` (the tokens before the position being predicted).
fn pick(logits: &[f32], argmax: u32, hist: &[u32], c: &SampleCfg, rng: &mut Rng) -> u32 {
    if c.temp <= 0.0 {
        greedy_pick(logits, argmax, hist, c)
    } else if c.top_k > 0 && c.top_k < logits.len() {
        match adjust(logits, hist, c) {
            Some(l) => sample_top(&l, c, rng),
            None => sample_top(logits, c, rng),
        }
    } else {
        sample_from(&probs_h(logits, hist, c), rng)
    }
}

/// Prefill all but the last prompt token (timed as prompt processing).
fn prefill(s: &mut Session, prompt: &[u32]) -> f64 {
    let t = Instant::now();
    if prompt.len() > 1 {
        s.sync(&prompt[..prompt.len() - 1], 0);
    }
    t.elapsed().as_secs_f64()
}

/// Plain autoregressive generation. `on_token` is called for every new token (streaming output).
pub fn generate(s: &mut Session, prompt: &[u32], n: usize, c: &SampleCfg, on_token: &mut dyn FnMut(u32)) -> (Vec<u32>, GenStats) {
    generate_until(s, prompt, n, c, &mut |t| {
        on_token(t);
        true
    })
}

/// `generate` that ends early once `on_token` returns false (stop strings, a client that went away).
pub fn generate_until(s: &mut Session, prompt: &[u32], n: usize, c: &SampleCfg, on_token: &mut dyn FnMut(u32) -> bool) -> (Vec<u32>, GenStats) {
    generate_constrained(s, prompt, n, c, None, on_token)
}

/// `generate_until` with the output optionally kept inside a grammar.
pub fn generate_constrained(
    s: &mut Session,
    prompt: &[u32],
    n: usize,
    c: &SampleCfg,
    mut constraint: Option<&mut crate::grammar::Constraint>,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> (Vec<u32>, GenStats) {
    assert!(!prompt.is_empty());
    let mut st = GenStats { prompt_tokens: prompt.len() - 1, ..Default::default() };
    st.prompt_s = prefill(s, prompt);
    let cc = SampleCfg { skip_prefix: if c.penalize_prompt { 0 } else { prompt.len() }, ..*c };
    let c = &cc;
    let mut rng = Rng::new(c.seed);
    let mut seq = prompt.to_vec();
    let mdl: &crate::model::Model = s.m;
    let cfg = &mdl.cfg;
    let t0 = Instant::now();
    for step in 0..n {
        let lg = s.sync(&seq, 1);
        // greedy without repetition controls only needs the best allowed token; else up to 64 for sampling
        let need = if c.temp <= 0.0 && !c.penalties() { 1 } else { 64 };
        let tok = match constraint.as_ref().and_then(|k| k.mask_n(lg.last(), need)) {
            Some((masked, best)) => pick(&masked, best, &seq, c, &mut rng),
            None if step == 0 && c.no_empty => {
                let mut l = lg.last().to_vec();
                for (t, v) in l.iter_mut().enumerate() {
                    if cfg.is_eos(t as u32) {
                        *v = f32::NEG_INFINITY;
                    }
                }
                let best = argmax(&l);
                pick(&l, best, &seq, c, &mut rng)
            }
            None => pick(lg.last(), lg.argmax[0], &seq, c, &mut rng),
        };
        if let Some(k) = constraint.as_mut() {
            k.accept(tok);
        }
        seq.push(tok);
        let more = on_token(tok);
        st.gen_tokens += 1;
        if !more || cfg.is_eos(tok) {
            break;
        }
    }
    st.gen_s = t0.elapsed().as_secs_f64();
    (seq[prompt.len()..].to_vec(), st)
}

/// Speculative decoding without a second model ("prompt lookup"): the draft is whatever followed the last time the current
/// last tokens occurred in the prompt or the output so far, checked together in one batch (the weights are read once for
/// the whole batch, which is where decoding is bound). Acceptance keeps the output distribution exactly: greedy takes a
/// draft token only if it is the argmax; sampling takes token d with probability p(d) (the draft is a single guess), else
/// draws from p without d. Needs top-k sampling (or greedy), no repetition penalties and no grammar; otherwise it is plain
/// generation. `k_max` = longest draft.
pub fn generate_ngram(s: &mut Session, prompt: &[u32], n: usize, c: &SampleCfg, k_max: usize, on_token: &mut dyn FnMut(u32) -> bool) -> (Vec<u32>, GenStats) {
    generate_spec(s, prompt, n, c, k_max, false, on_token)
}

/// `generate_ngram`, optionally with the backend's multi-token-prediction drafter (`Backend::mtp_draft`) as a second source
/// of drafts: used where the text gives no good match, so a repeat is taken from the text and everything else is
/// guessed by the drafter.
pub fn generate_spec(s: &mut Session, prompt: &[u32], n: usize, c: &SampleCfg, k_max: usize, use_mtp: bool, on_token: &mut dyn FnMut(u32) -> bool) -> (Vec<u32>, GenStats) {
    assert!(!prompt.is_empty());
    let greedy = c.temp <= 0.0;
    if c.penalties() || (!greedy && !(c.top_k > 0 && c.top_k < s.m.cfg.vocab)) || k_max == 0 {
        return generate_constrained(s, prompt, n, c, None, on_token);
    }
    let mut st = GenStats { prompt_tokens: prompt.len() - 1, ..Default::default() };
    if use_mtp {
        s.be.set_want_hidden(true);
    }
    st.prompt_s = prefill(s, prompt);
    let mut rng = Rng::new(c.seed);
    let mut seq = prompt.to_vec();
    let mut hid: Vec<f32> = Vec::new(); // the target's final hidden state where the newest token was predicted
    let eos = |t: u32| s.m.cfg.is_eos(t);
    // where each 3-gram (then 2-gram) last ended, over the tokens before the last one
    let mut tri: std::collections::HashMap<[u32; 3], usize> = std::collections::HashMap::new();
    let mut bi: std::collections::HashMap<[u32; 2], usize> = std::collections::HashMap::new();
    let mut indexed = 0usize; // grams ending before this position are in
    // how sure the drafter must be of the first token, and of each later one, to be trusted (TRIT_MTP_TAU, TRIT_MTP_TAU2)
    let env_f = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (tau, tau2) = (env_f("TRIT_MTP_TAU", 0.8), env_f("TRIT_MTP_TAU2", 0.8));
    // drafts that keep missing cost a verification each: per kind of match (3-gram, 2-gram), the recent number of accepted
    // tokens per draft; below the bar the kind rests, with an occasional probe so that it can recover
    // (the rest doubles each time a probe misses, up to 64 steps)
    let (mut recent, mut rested, mut rest_for) = ([1.0f32, 0.5, 1.0], [0usize; 3], [6usize; 3]);
    let t0 = Instant::now();
    let mut gen = 0usize;
    'outer: while gen < n {
        // index the grams that end before the last token
        while indexed + 1 < seq.len() {
            if indexed >= 2 {
                tri.insert([seq[indexed - 2], seq[indexed - 1], seq[indexed]], indexed);
            }
            if indexed >= 1 {
                bi.insert([seq[indexed - 1], seq[indexed]], indexed);
            }
            indexed += 1;
        }
        let end = seq.len();
        let found = if end >= 3 { tri.get(&[seq[end - 3], seq[end - 2], seq[end - 1]]).copied() } else { None }
            .map(|j| (j, k_max, 0))
            .or_else(|| if end >= 2 { bi.get(&[seq[end - 2], seq[end - 1]]).map(|&j| (j, k_max.min(3), 1)) } else { None });
        let mut kind = 0;
        // a source may rest after misses (see `recent`); it is tried again now and then
        fn ready(kd: usize, recent: &mut [f32; 3], rested: &mut [usize; 3], rest_for: &[usize; 3]) -> bool {
            rested[kd] += (recent[kd] < 0.3) as usize;
            if recent[kd] < 0.3 && rested[kd] < rest_for[kd] {
                return false;
            }
            if recent[kd] < 0.3 {
                (rested[kd], recent[kd]) = (0, 0.4); // probe
            }
            true
        }
        let mut drafts: Vec<u32> = Vec::new();
        if gen > 0 {
            // order: a 3-gram repeat from the text, then the drafter, then a 2-gram repeat
            if let Some((j, k, 0)) = found {
                if ready(0, &mut recent, &mut rested, &rest_for) {
                    kind = 0;
                    drafts = seq[j + 1..(j + 1 + k.min(n - gen)).min(end)].to_vec();
                }
            }
            if drafts.is_empty() && use_mtp && !hid.is_empty() && ready(2, &mut recent, &mut rested, &rest_for) {
                // the drafter's chain stops at the first token it is not sure of; an empty chain counts as a miss, so
                // that on text where it is rarely sure it is asked less and less often
                match s.be.mtp_draft(s.m, &s.kv, seq[end - 1], end - 1, &hid, k_max.min(n - gen), (tau, tau2)) {
                    Some(d) if !d.is_empty() => {
                        kind = 2;
                        drafts = d.iter().map(|e| e.0).collect();
                    }
                    Some(_) => {
                        recent[2] *= 0.7;
                        rest_for[2] = (rest_for[2] * 2).min(64);
                    }
                    None => {}
                }
            }
            if drafts.is_empty() {
                if let Some((j, k, 1)) = found {
                    if ready(1, &mut recent, &mut rested, &rest_for) {
                        kind = 1;
                        drafts = seq[j + 1..(j + 1 + k.min(n - gen)).min(end)].to_vec();
                    }
                }
            }
        }
        let mdl: &crate::model::Model = s.m;
        let mut new: Vec<u32> = Vec::with_capacity(drafts.len() + 1);
        if drafts.is_empty() {
            let lg = s.sync(&seq, 1);
            let tok = if gen == 0 && c.no_empty {
                let mut l = lg.last().to_vec();
                for (t, v) in l.iter_mut().enumerate() {
                    if mdl.cfg.is_eos(t as u32) {
                        *v = f32::NEG_INFINITY;
                    }
                }
                pick(&l, argmax(&l), &seq, c, &mut rng)
            } else {
                pick(lg.last(), lg.argmax[0], &seq, c, &mut rng)
            };
            new.push(tok);
            if use_mtp {
                hid = lg.hidden.clone();
            }
        } else {
            let k = drafts.len();
            let mut dseq = seq.clone();
            dseq.extend_from_slice(&drafts);
            let lg = s.sync(&dseq, k + 1);
            st.rounds += 1;
            st.drafted += k;
            let mut all = true;
            for (i, &d) in drafts.iter().enumerate() {
                if greedy {
                    let t = lg.argmax[i];
                    new.push(t);
                    if t != d {
                        all = false;
                        break;
                    }
                } else {
                    let cands = top_candidates(lg.row(i), c);
                    let z: f32 = cands.iter().map(|e| e.1).sum();
                    let pd = cands.iter().find(|e| e.0 == d).map_or(0.0, |e| e.1 / z);
                    if rng.uniform() < pd {
                        new.push(d);
                    } else {
                        new.push(draw(&cands, Some(d), &mut rng));
                        all = false;
                        break;
                    }
                }
            }
            let got = new.len() - (!all) as usize;
            st.accepted += got;
            recent[kind] = 0.7 * recent[kind] + 0.3 * got as f32;
            rest_for[kind] = if got > 0 { 6 } else { (rest_for[kind] * 2).min(64) };
            if all {
                new.push(pick(lg.row(k), lg.argmax[k], &dseq, c, &mut rng));
            }
            if use_mtp {
                // the hidden state at the position that produced the newest token: row `got` of the batch
                let dm = lg.hidden.len() / (k + 1).max(1);
                hid = lg.hidden.get(got * dm..(got + 1) * dm).map_or_else(Vec::new, |r| r.to_vec());
            }
        }
        for &t in &new {
            seq.push(t);
            gen += 1;
            st.gen_tokens += 1;
            if !on_token(t) || eos(t) || gen >= n {
                break 'outer;
            }
        }
    }
    st.gen_s = t0.elapsed().as_secs_f64();
    (seq[prompt.len()..].to_vec(), st)
}

/// Speculative decoding with a draft model; k = tokens proposed per round.
pub fn generate_speculative(target: &mut Session, draft: &mut Session, prompt: &[u32], n: usize, k: usize, c: &SampleCfg, on_token: &mut dyn FnMut(u32)) -> (Vec<u32>, GenStats) {
    assert!(!prompt.is_empty() && k >= 1);
    let mut st = GenStats { prompt_tokens: prompt.len() - 1, ..Default::default() };
    st.prompt_s = prefill(target, prompt) + prefill(draft, prompt);
    let cc = SampleCfg { skip_prefix: if c.penalize_prompt { 0 } else { prompt.len() }, ..*c };
    let c = &cc;
    let mut rng = Rng::new(c.seed);
    let mut seq = prompt.to_vec();
    let mdl: &crate::model::Model = target.m;
    let cfg = &mdl.cfg;
    let greedy = c.temp <= 0.0;
    let t0 = Instant::now();
    'outer: while st.gen_tokens < n {
        st.rounds += 1;
        let kk = k.min(n - st.gen_tokens); // do not draft past the budget
        // 1. draft proposes kk tokens
        let td = Instant::now();
        let mut drafts: Vec<u32> = Vec::with_capacity(kk);
        let mut qs: Vec<Vec<f32>> = Vec::new();
        let mut dseq = seq.clone();
        for _ in 0..kk {
            let lg = draft.sync(&dseq, 1);
            let tok = if greedy {
                greedy_pick(lg.last(), lg.argmax[0], &dseq, c)
            } else {
                let q = probs_h(lg.last(), &dseq, c);
                let t = sample_from(&q, &mut rng);
                qs.push(q);
                t
            };
            drafts.push(tok);
            dseq.push(tok);
            if cfg.is_eos(tok) {
                break;
            }
        }
        st.draft_s += td.elapsed().as_secs_f64();
        st.drafted += drafts.len();
        // 2. target verifies [last committed, d1..dk] in one batch -> len+1 logits
        let tv = Instant::now();
        let lg = target.sync(&dseq, drafts.len() + 1);
        st.verify_s += tv.elapsed().as_secs_f64();
        // 3. accept
        let mut new: Vec<u32> = Vec::with_capacity(drafts.len() + 1);
        let mut all = true;
        let base = seq.len(); // row i predicts the token after dseq[..base + i]
        for (i, &d) in drafts.iter().enumerate() {
            if greedy {
                let t = greedy_pick(lg.row(i), lg.argmax[i], &dseq[..base + i], c);
                if t == d {
                    new.push(d);
                } else {
                    new.push(t);
                    all = false;
                    break;
                }
            } else {
                let p = probs_h(lg.row(i), &dseq[..base + i], c);
                let q = &qs[i];
                let (pd, qd) = (p[d as usize], q[d as usize]);
                if qd > 0.0 && rng.uniform() < (pd / qd).min(1.0) {
                    new.push(d);
                } else {
                    let mut res: Vec<f32> = p.iter().zip(q).map(|(a, b)| (a - b).max(0.0)).collect();
                    if res.iter().sum::<f32>() <= 0.0 {
                        res = p;
                    }
                    new.push(sample_from(&res, &mut rng));
                    all = false;
                    break;
                }
            }
        }
        let n_acc = if all { drafts.len() } else { new.len() - 1 };
        st.accepted += n_acc;
        if all && !cfg.is_eos(*drafts.last().unwrap()) {
            let i = drafts.len();
            new.push(pick(lg.row(i), lg.argmax[i], &dseq[..base + i], c, &mut rng));
        }
        for &t in &new {
            seq.push(t);
            on_token(t);
            st.gen_tokens += 1;
            if cfg.is_eos(t) || st.gen_tokens >= n {
                break 'outer;
            }
        }
    }
    st.gen_s = t0.elapsed().as_secs_f64();
    let out = seq[prompt.len()..].to_vec();
    (out, st)
}

/// Prompt-lookup drafting (Saxena 2023): propose the continuation of the most recent earlier occurrence of
/// the trailing n-gram (n = max_n..1) of `seq`, up to k tokens. Free to compute, so it pays off whenever the
/// target's k+1-token verification costs less than (1 + accepted) single steps.
pub fn lookup_draft(seq: &[u32], k: usize, max_n: usize) -> Vec<u32> {
    let l = seq.len();
    for n in (1..=max_n.min(l.saturating_sub(1))).rev() {
        let pat = &seq[l - n..];
        for st in (0..l - n).rev() {
            if &seq[st..st + n] == pat {
                let from = st + n;
                let to = (from + k).min(l);
                if to > from {
                    return seq[from..to].to_vec();
                }
            }
        }
    }
    Vec::new()
}

/// Speculative decoding with the prompt-lookup drafter (q = one-hot on the proposed token, so the sampling
/// acceptance rule is: accept with probability p(d), on rejection sample from p with d removed).
pub fn generate_lookup(target: &mut Session, prompt: &[u32], n: usize, k: usize, max_n: usize, c: &SampleCfg, on_token: &mut dyn FnMut(u32)) -> (Vec<u32>, GenStats) {
    assert!(!prompt.is_empty() && k >= 1);
    let mut st = GenStats { prompt_tokens: prompt.len() - 1, ..Default::default() };
    st.prompt_s = prefill(target, prompt);
    let cc = SampleCfg { skip_prefix: if c.penalize_prompt { 0 } else { prompt.len() }, ..*c };
    let c = &cc;
    let mut rng = Rng::new(c.seed);
    let mut seq = prompt.to_vec();
    let mdl: &crate::model::Model = target.m;
    let cfg = &mdl.cfg;
    let greedy = c.temp <= 0.0;
    let t0 = Instant::now();
    'outer: while st.gen_tokens < n {
        st.rounds += 1;
        let drafts = lookup_draft(&seq, k.min(n - st.gen_tokens), max_n);
        st.drafted += drafts.len();
        let mut dseq = seq.clone();
        dseq.extend_from_slice(&drafts);
        let tv = Instant::now();
        let lg = target.sync(&dseq, drafts.len() + 1);
        st.verify_s += tv.elapsed().as_secs_f64();
        let mut new = Vec::with_capacity(drafts.len() + 1);
        let mut all = true;
        let base = seq.len(); // row i predicts the token after dseq[..base + i]
        for (i, &d) in drafts.iter().enumerate() {
            if greedy {
                let t = greedy_pick(lg.row(i), lg.argmax[i], &dseq[..base + i], c);
                new.push(t);
                if t != d {
                    all = false;
                    break;
                }
            } else {
                let mut p = probs_h(lg.row(i), &dseq[..base + i], c);
                if rng.uniform() < p[d as usize] {
                    new.push(d);
                } else {
                    p[d as usize] = 0.0;
                    if p.iter().sum::<f32>() <= 0.0 {
                        p[d as usize] = 1.0;
                    }
                    new.push(sample_from(&p, &mut rng));
                    all = false;
                    break;
                }
            }
        }
        st.accepted += if all { drafts.len() } else { new.len() - 1 };
        if all {
            let i = drafts.len();
            new.push(pick(lg.row(i), lg.argmax[i], &dseq[..base + i], c, &mut rng));
        }
        for &t in &new {
            seq.push(t);
            on_token(t);
            st.gen_tokens += 1;
            if cfg.is_eos(t) || st.gen_tokens >= n {
                break 'outer;
            }
        }
    }
    st.gen_s = t0.elapsed().as_secs_f64();
    (seq[prompt.len()..].to_vec(), st)
}

pub fn default_mode(screen: bool) -> HeadMode {
    if screen {
        HeadMode::TwoStage(64)
    } else {
        HeadMode::Q8
    }
}
