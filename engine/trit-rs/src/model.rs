//! Qwen3 model: weights, KV cache and the generic forward pass, written against the [`Backend`] trait.
//!
//! Numerics (validated against converter/pipeline/calib.py): no BOS, RMSNorm eps from the file, per-head q_norm /
//! k_norm (RMSNorm over head_dim) before NEOX RoPE (base from the file, angles in f64), GQA (q head h uses kv
//! head h / (n_head / n_kv)), softmax attention scaled by 1/sqrt(head_dim), SwiGLU, optional online Hadamard
//! before ffn_down, final RMSNorm + output head. Activations are f32; the matvec kernels quantize their
//! input to int8 per 64 (ternary/mixed2) or per 32 (Q8/Q4) as the kernels in this crate do.

use crate::act::TPrep;
use crate::formats::{F32Mat, Q8};
use crate::had::HadDown;
use crate::head::Q4;
use crate::mixed::Mixed2;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Config {
    pub n_layer: usize,
    pub d_model: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_base: f64,
    pub eos: Option<u32>,
    /// further end-of-sequence ids (gemma4: <eos>, <turn|>, <|tool_response>); `is_eos` checks both
    pub eos_ids: Vec<u32>,
    /// per-layer K/V row width (0 = layer keeps no cache); empty = kv_dim() for every layer
    pub kv_dims: Vec<usize>,
}
impl Config {
    pub fn is_eos(&self, t: u32) -> bool {
        self.eos == Some(t) || self.eos_ids.contains(&t)
    }
    pub fn layer_kv_dim(&self, l: usize) -> usize {
        if self.kv_dims.is_empty() {
            self.kv_dim()
        } else {
            self.kv_dims[l]
        }
    }
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.n_kv * self.head_dim
    }
}

/// Weight formats a linear layer can have on the CPU backend.
pub enum LinKind {
    Mixed2(Mixed2),
    Q8(Q8),
    Q4(Q4),
    F32(F32Mat),
    Qat(crate::qat::QatMat),
}

/// A linear layer y = W x, W (rows, cols). `id` is unique within the process so a device backend can map
/// it to uploaded buffers.
pub struct Linear {
    pub id: usize,
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub kind: LinKind,
}

static NEXT_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
impl Linear {
    pub fn new(name: &str, kind: LinKind) -> Linear {
        let (rows, cols) = match &kind {
            LinKind::Mixed2(m) => (m.rows, m.cols),
            LinKind::Q8(m) => (m.rows, m.cols),
            LinKind::Q4(m) => (m.rows, m.cols),
            LinKind::F32(m) => (m.rows, m.cols),
            LinKind::Qat(m) => (m.rows, m.cols),
        };
        Linear { id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed), name: name.to_string(), rows, cols, kind }
    }
    pub fn nbytes(&self) -> usize {
        match &self.kind {
            LinKind::Mixed2(m) => m.nbytes(),
            LinKind::Q8(m) => m.w.len() + 2 * m.d.len(), // as stored (fp16 scales)
            LinKind::Q4(m) => m.nbytes(),
            LinKind::F32(m) => m.nbytes(),
            LinKind::Qat(m) => m.nbytes(),
        }
    }
    pub fn act_kind(&self) -> ActKind {
        match &self.kind {
            LinKind::Mixed2(_) => ActKind::TwoBit,
            LinKind::Q8(_) => ActKind::Q8,
            LinKind::Q4(_) => ActKind::Q4,
            LinKind::F32(_) | LinKind::Qat(_) => ActKind::F32,
        }
    }
    pub fn format_name(&self) -> &'static str {
        match &self.kind {
            LinKind::Mixed2(_) => "mixed2",
            LinKind::Q8(_) => "q8_0",
            LinKind::Q4(_) => "q4_0",
            LinKind::F32(_) => "f32",
            LinKind::Qat(m) => match m.bits {
                2 => "qat2",
                4 => "qat4",
                _ => "qat8",
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActKind {
    TwoBit,
    Q8,
    Q4,
    F32,
}

/// Prepared (quantized/permuted) activation for one input vector.
pub enum Prep {
    T(TPrep),
    Q8(crate::Q8Prep),
    Q4(crate::head::Q4Prep),
    F32,
}
pub fn make_prep(k: ActKind, x: &[f32]) -> Prep {
    match k {
        ActKind::TwoBit => Prep::T(crate::act::prep_2bit(x)),
        ActKind::Q8 => Prep::Q8(crate::prep_q8(x)),
        ActKind::Q4 => Prep::Q4(crate::head::prep_q4(x)),
        ActKind::F32 => Prep::F32,
    }
}

pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
}

/// Output head: Q8 (exact rescoring / single-stage) + optional Q4 screen for the two-stage head.
pub struct Head {
    pub q8: Arc<Q8>,
    pub screen: Option<Q4>,
}

pub enum Embedding {
    Q8(Arc<Q8>),
    F32(F32Mat),
    /// QAT int2 rows with one scale per row (gemma4)
    Qat(Arc<crate::qat::QatMat>),
}
impl Embedding {
    pub fn row(&self, r: usize, out: &mut [f32]) {
        match self {
            Embedding::Q8(m) => {
                let c = m.cols;
                for (j, o) in out.iter_mut().enumerate() {
                    *o = m.w[r * c + j] as f32 * m.d[(r * c + j) / 32];
                }
            }
            Embedding::F32(m) => out.copy_from_slice(&m.w[r * m.cols..(r + 1) * m.cols]),
            Embedding::Qat(m) => m.dequant_row(r, out),
        }
    }
}

pub struct Model {
    pub name: String,
    pub cfg: Config,
    pub embd: Embedding,
    pub layers: Vec<Layer>,
    pub output_norm: Vec<f32>,
    pub head: Head,
    pub had: Option<HadDown>,
    pub vocab: Vec<Vec<u8>>,
    /// GGUF to use with llama-tokenize
    pub tokenizer_gguf: Option<String>,
    pub flags: String,
    /// gemma4 (format v2) model data; None = Qwen3 layout (`layers`)
    pub g4: Option<Box<crate::gemma4::G4>>,
    /// HF tokenizer.json embedded in the file (gemma4); None = llama-tokenize with `tokenizer_gguf`
    pub tokenizer_json: Option<Vec<u8>>,
    /// BOS id to prepend to plain-text prompts (None = no BOS, Qwen3)
    pub bos: Option<u32>,
}
impl Model {
    pub fn body_bytes(&self) -> usize {
        if let Some(g) = &self.g4 {
            return g.body_bytes();
        }
        self.layers.iter().map(|l| [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down].iter().map(|x| x.nbytes()).sum::<usize>()).sum()
    }
    pub fn describe(&self) -> String {
        if let Some(g) = &self.g4 {
            return g.describe(self);
        }
        let l0 = &self.layers[0];
        let mut fm = std::collections::BTreeMap::<&str, usize>::new();
        for l in &self.layers {
            for x in [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down] {
                *fm.entry(x.format_name()).or_default() += 1;
            }
        }
        format!(
            "{}: {} layers d={} heads {}/{} hd={} ff={} vocab={} | linears {:?} (blk0 q: {}) body {:.1} MB | head q8{} | had_down={} {}",
            self.name,
            self.cfg.n_layer,
            self.cfg.d_model,
            self.cfg.n_head,
            self.cfg.n_kv,
            self.cfg.head_dim,
            self.cfg.d_ff,
            self.cfg.vocab,
            fm,
            l0.q.format_name(),
            self.body_bytes() as f64 / 1e6,
            if self.head.screen.is_some() { "+q4 screen" } else { "" },
            self.had.is_some(),
            self.flags
        )
    }
}

/// KV cache for one sequence: per layer K and V as [pos][n_kv*head_dim] f32.
pub struct KvCache {
    pub len: usize,
    pub kv_dim: usize,
    /// per-layer row width (gemma4: 256 / 512 / 0 for KV-shared layers)
    pub dims: Vec<usize>,
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    /// expected final length (prompt + tokens to generate, 0 = unknown): a device backend sizes its cache once
    pub reserve: usize,
    /// shortest length the cache can be rolled back to (a device backend that drops old sliding-window keys sets
    /// it); a shorter rollback has to start from 0
    pub floor: usize,
}
impl KvCache {
    pub fn new(cfg: &Config) -> KvCache {
        let dims = (0..cfg.n_layer).map(|l| cfg.layer_kv_dim(l)).collect();
        KvCache { len: 0, kv_dim: cfg.kv_dim(), dims, k: vec![Vec::new(); cfg.n_layer], v: vec![Vec::new(); cfg.n_layer], reserve: 0, floor: 0 }
    }
    /// Drop positions >= n (rollback after rejected speculative tokens).
    pub fn truncate(&mut self, n: usize) {
        assert!(n <= self.len && (n == 0 || n >= self.floor));
        self.len = n;
        if n == 0 {
            self.floor = 0;
        }
        for ((k, v), &dd) in self.k.iter_mut().zip(self.v.iter_mut()).zip(&self.dims) {
            k.truncate(n * dd);
            v.truncate(n * dd);
        }
    }
    pub fn bytes(&self) -> usize {
        self.k.iter().chain(self.v.iter()).map(|x| 4 * x.len()).sum()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HeadMode {
    /// Q4 screen over the vocabulary, the top-k rows rescored with Q8 (falls back to Q8 without a screen)
    TwoStage(usize),
    /// all logits from the Q8 head
    Q8,
}

/// Logits for tokens [from, n) of a forward batch: `data` is (n - from) x vocab, `argmax` per row.
pub struct Logits {
    pub vocab: usize,
    pub data: Vec<f32>,
    pub argmax: Vec<u32>,
    /// final (normed) hidden states of the same rows, (n - from) x d_model: only when the backend was asked for them
    /// (`Backend::set_want_hidden`), else empty
    pub hidden: Vec<f32>,
}
impl Logits {
    pub fn rows(&self) -> usize {
        self.argmax.len()
    }
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.vocab..(i + 1) * self.vocab]
    }
    pub fn last(&self) -> &[f32] {
        self.row(self.rows() - 1)
    }
}

/// Compute backend. The CPU implementation is [`crate::cpu::CpuBackend`]; a device backend (trit-gpu) can
/// implement the primitives (host slices in/out, weights identified by `Linear::id`) or override
/// [`Backend::forward_batch`] entirely to keep activations and the KV cache on the device.
///
/// Shapes: all activations are row-major with one row per token (n rows).
pub trait Backend: Sync {
    fn name(&self) -> String;
    /// For every j: ys[j] (n x ws[j].rows) = x (n x cols) @ ws[j]^T. All ws share `cols` (e.g. q/k/v, gate/up),
    /// so the activation quantization is done once.
    fn matmul(&self, ws: &[&Linear], x: &[f32], n: usize, ys: &mut [&mut [f32]]);
    /// Causal GQA attention for n new tokens at positions pos0..pos0+n. q: n x q_dim (normed + roped);
    /// k, v: (pos0+n) x kv_dim (the layer's cache, already containing the new tokens). out: n x q_dim.
    fn attention(&self, cfg: &Config, q: &[f32], n: usize, pos0: usize, k: &[f32], v: &[f32], out: &mut [f32]);
    /// In place u <- u Hd for n rows of 6144.
    fn had_down(&self, h: &HadDown, u: &mut [f32], n: usize);
    /// Logits for n final hidden states x (n x d_model, already output-normed) into logits (n x vocab);
    /// returns the argmax of each row (exact Q8 argmax over the rescored candidates in two-stage mode).
    fn head(&self, head: &Head, x: &[f32], n: usize, mode: HeadMode, logits: &mut [f32]) -> Vec<u32>;
    /// Process `tokens` at positions kv.len.. (appending to the KV cache); logits for tokens[from..].
    fn forward_batch(&self, m: &Model, kv: &mut KvCache, tokens: &[u32], from: usize, mode: HeadMode) -> Logits {
        forward_generic(self, m, kv, tokens, from, mode)
    }
    /// Return the final hidden states with the logits (see `Logits::hidden`).
    fn set_want_hidden(&self, _on: bool) {}
    /// Load a multi-token-prediction drafter (Gemma 4 "assistant" model) from a directory holding its safetensors.
    fn load_mtp(&self, _dir: &str) -> Result<(), String> {
        Err("this backend has no multi-token-prediction drafter".into())
    }
    /// Draft up to `k` tokens after `last`, the newest token of the sequence, which sits at position `ctx` (positions
    /// 0..ctx are in the cache, its own key-value entries are not), given the target's final hidden state at position
    /// ctx - 1. Each draft comes with the drafter's own probability for it; the chain stops before the first token whose
    /// probability is below `min_conf` (for the first token, for later ones). None when there is no drafter.
    fn mtp_draft(&self, _m: &Model, _kv: &KvCache, _last: u32, _ctx: usize, _hidden: &[f32], _k: usize, _min_conf: (f32, f32)) -> Option<Vec<(u32, f32)>> {
        None
    }
    /// CPU thread pool of the backend (used by the host-side parts of the gemma4 forward); None = default pool
    fn cpu_pool(&self) -> Option<Arc<crate::pool::Pool>> {
        None
    }
}

// ------------------------------------------------------------------------------------------ elementwise ops
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut acc = [0f32; 8];
    let mut ch = x.chunks_exact(8);
    for c in &mut ch {
        for i in 0..8 {
            acc[i] += c[i] * c[i];
        }
    }
    let mut ss: f32 = acc.iter().sum();
    ss += ch.remainder().iter().map(|v| v * v).sum::<f32>();
    let r = 1.0 / (ss / n as f32 + eps).sqrt();
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(w) {
        *o = v * r * g;
    }
}
pub fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len();
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let r = 1.0 / (ss / n as f32 + eps).sqrt();
    for (v, &g) in x.iter_mut().zip(w) {
        *v = *v * r * g;
    }
}

/// cos/sin for one position (NEOX, angles in f64 like calib.py)
pub fn rope_table(pos: usize, hd: usize, base: f64, cos: &mut [f32], sin: &mut [f32]) {
    for i in 0..hd / 2 {
        let inv = 1.0 / base.powf((2 * i) as f64 / hd as f64);
        let a = pos as f64 * inv;
        cos[i] = a.cos() as f32;
        sin[i] = a.sin() as f32;
    }
}
pub fn rope_apply(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let h = x.len() / 2;
    for i in 0..h {
        let (a, b) = (x[i], x[i + h]);
        x[i] = a * cos[i] - b * sin[i];
        x[i + h] = b * cos[i] + a * sin[i];
    }
}
#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Optional per-op timing (env TRIT_PROFILE=1): accumulated nanoseconds of [qkv, o, gate/up, down, attention,
/// head, other] over all forward calls; printed by `profile_report`.
pub static PROF: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];
pub const PROF_NAMES: [&str; 7] = ["qkv", "attn_out", "gate_up", "down", "attention", "head", "other"];
fn prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TRIT_PROFILE").is_some())
}
struct Tm(Option<std::time::Instant>);
impl Tm {
    fn new() -> Tm {
        Tm(if prof_on() { Some(std::time::Instant::now()) } else { None })
    }
    fn lap(&mut self, i: usize) {
        if let Some(t) = self.0 {
            let now = std::time::Instant::now();
            PROF[i].fetch_add((now - t).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            self.0 = Some(now);
        }
    }
}
pub fn profile_report() -> String {
    let v: Vec<u64> = PROF.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
    let tot: u64 = v.iter().sum::<u64>().max(1);
    PROF_NAMES.iter().zip(&v).map(|(n, &x)| format!("{n} {:.1}ms ({:.0}%)", x as f64 / 1e6, 100.0 * x as f64 / tot as f64)).collect::<Vec<_>>().join(" | ")
}

/// Generic forward of a token batch using the backend primitives.
pub fn forward_generic<B: Backend + ?Sized>(be: &B, m: &Model, kv: &mut KvCache, tokens: &[u32], from: usize, mode: HeadMode) -> Logits {
    if m.g4.is_some() {
        return crate::gemma4::forward(be, m, kv, tokens, from, mode);
    }
    let c = &m.cfg;
    let n = tokens.len();
    assert!(n > 0 && from <= n);
    let (d, qd, kvd, hd, ff) = (c.d_model, c.q_dim(), c.kv_dim(), c.head_dim, c.d_ff);
    let pos0 = kv.len;
    let mut x = vec![0f32; n * d];
    for (t, &tok) in tokens.iter().enumerate() {
        m.embd.row(tok as usize, &mut x[t * d..(t + 1) * d]);
    }
    let mut h = vec![0f32; n * d];
    let mut q = vec![0f32; n * qd];
    let mut kn = vec![0f32; n * kvd];
    let mut vn = vec![0f32; n * kvd];
    let mut att = vec![0f32; n * qd];
    let mut o = vec![0f32; n * d];
    let mut g = vec![0f32; n * ff];
    let mut u = vec![0f32; n * ff];
    let mut cos = vec![0f32; n * hd / 2];
    let mut sin = vec![0f32; n * hd / 2];
    for t in 0..n {
        rope_table(pos0 + t, hd, c.rope_base, &mut cos[t * hd / 2..(t + 1) * hd / 2], &mut sin[t * hd / 2..(t + 1) * hd / 2]);
    }
    let mut tm = Tm::new();
    for (li, l) in m.layers.iter().enumerate() {
        for t in 0..n {
            rmsnorm(&x[t * d..(t + 1) * d], &l.attn_norm, c.eps, &mut h[t * d..(t + 1) * d]);
        }
        tm.lap(6);
        be.matmul(&[&l.q, &l.k, &l.v], &h, n, &mut [&mut q, &mut kn, &mut vn]);
        tm.lap(0);
        for t in 0..n {
            let (cs, sn) = (&cos[t * hd / 2..(t + 1) * hd / 2], &sin[t * hd / 2..(t + 1) * hd / 2]);
            for hh in q[t * qd..(t + 1) * qd].chunks_exact_mut(hd) {
                rmsnorm_inplace(hh, &l.q_norm, c.eps);
                rope_apply(hh, cs, sn);
            }
            for hh in kn[t * kvd..(t + 1) * kvd].chunks_exact_mut(hd) {
                rmsnorm_inplace(hh, &l.k_norm, c.eps);
                rope_apply(hh, cs, sn);
            }
        }
        kv.k[li].extend_from_slice(&kn);
        kv.v[li].extend_from_slice(&vn);
        tm.lap(6);
        be.attention(c, &q, n, pos0, &kv.k[li], &kv.v[li], &mut att);
        tm.lap(4);
        be.matmul(&[&l.o], &att, n, &mut [&mut o]);
        tm.lap(1);
        for (a, b) in x.iter_mut().zip(&o) {
            *a += b;
        }
        for t in 0..n {
            rmsnorm(&x[t * d..(t + 1) * d], &l.ffn_norm, c.eps, &mut h[t * d..(t + 1) * d]);
        }
        tm.lap(6);
        be.matmul(&[&l.gate, &l.up], &h, n, &mut [&mut g, &mut u]);
        tm.lap(2);
        for (a, b) in g.iter_mut().zip(&u) {
            *a = silu(*a) * b;
        }
        if let Some(hd_) = &m.had {
            be.had_down(hd_, &mut g, n);
        }
        tm.lap(6);
        be.matmul(&[&l.down], &g, n, &mut [&mut o]);
        tm.lap(3);
        for (a, b) in x.iter_mut().zip(&o) {
            *a += b;
        }
    }
    kv.len = pos0 + n;
    let nl = n - from;
    if nl == 0 {
        return Logits { vocab: c.vocab, data: Vec::new(), argmax: Vec::new(), hidden: Vec::new() };
    }
    let mut hf = vec![0f32; nl * d];
    for t in 0..nl {
        rmsnorm(&x[(from + t) * d..(from + t + 1) * d], &m.output_norm, c.eps, &mut hf[t * d..(t + 1) * d]);
    }
    let mut data = vec![0f32; nl * c.vocab];
    tm.lap(6);
    let argmax = be.head(&m.head, &hf, nl, mode, &mut data);
    tm.lap(5);
    Logits { vocab: c.vocab, data, argmax, hidden: Vec::new() }
}

/// A sequence being decoded by one model: the KV cache plus the tokens it holds.
pub struct Session<'a> {
    pub be: &'a dyn Backend,
    pub m: &'a Model,
    pub kv: KvCache,
    pub toks: Vec<u32>,
    pub mode: HeadMode,
    /// max tokens per forward_batch call (prompt processing)
    pub chunk: usize,
}
impl<'a> Session<'a> {
    pub fn new(be: &'a dyn Backend, m: &'a Model, mode: HeadMode) -> Session<'a> {
        Session { be, m, kv: KvCache::new(&m.cfg), toks: Vec::new(), mode, chunk: 64 }
    }
    pub fn reset(&mut self) {
        self.kv.truncate(0);
        self.toks.clear();
    }
    /// Make the cache hold exactly `seq` (keeping the common prefix), returning the logits of the last
    /// `n_logits` tokens of `seq` (they must be among the newly processed ones; n_logits may be 0).
    /// If the cache already holds all of `seq` the last token is re-processed (needed to get its logits).
    pub fn sync(&mut self, seq: &[u32], n_logits: usize) -> Logits {
        let mut p = self.toks.iter().zip(seq).take_while(|(a, b)| a == b).count();
        if p + n_logits > seq.len() {
            p = seq.len().saturating_sub(n_logits.max(1));
        }
        if p < self.toks.len() {
            if p < self.kv.floor {
                p = 0; // keys needed from there on are gone: read the sequence again
            }
            self.kv.truncate(p);
            self.toks.truncate(p);
        }
        self.kv.reserve = self.kv.reserve.max(seq.len());
        let new = &seq[p..];
        assert!(!new.is_empty() || n_logits == 0);
        let mut out = Logits { vocab: self.m.cfg.vocab, data: Vec::new(), argmax: Vec::new(), hidden: Vec::new() };
        let first_logit = new.len() - n_logits; // index within `new`
        let mut i = 0;
        while i < new.len() {
            let j = (i + self.chunk).min(new.len());
            let from = first_logit.clamp(i, j) - i;
            let lg = self.be.forward_batch(self.m, &mut self.kv, &new[i..j], from, self.mode);
            out.data.extend_from_slice(&lg.data);
            out.argmax.extend_from_slice(&lg.argmax);
            out.hidden.extend_from_slice(&lg.hidden);
            self.toks.extend_from_slice(&new[i..j]);
            i = j;
        }
        out
    }
}
