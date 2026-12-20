//! EmbeddingGemma 2 text encoder (arch "eg2-text", written by converter/eg2/export.py): q4_0 linears in an online
//! Hadamard basis, ternary token table, bidirectional attention, mean pooling, L2 normalisation.

use crate::had::Had;
use crate::head::Q4;
use crate::loader::{u16s, f32s, TritFile};
use crate::formats::f16_to_f32;
use crate::model::{Backend, LinKind, Linear};
use crate::pool::{par_rows, Pool, SyncPtr};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

type Res<T> = Result<T, String>;

pub struct Lin {
    pub w: Linear,
    pub had: Had,
}

pub struct Layer {
    pub q: Lin,
    pub k: Lin,
    pub v: Lin,
    pub o: Lin,
    pub gate: Lin,
    pub up: Lin,
    pub down: Lin,
    pub ple_gate: Lin,
    pub ple_proj: Lin,
    pub norms: [Vec<f32>; 7], // input, post_attn, pre_ff, post_ff, post_ple, q, k
    pub hd: usize,
    pub nkv: usize,
    pub full: bool,
    pub scalar: f32,
}

pub struct Eg2 {
    pub d: usize,
    pub nh: usize,
    pub p: usize,
    pub out: usize,
    pub window: usize,
    pub eps: f32,
    pub embed_scale: f32,
    pub theta: [f64; 2],
    pub codes: Vec<u8>,
    pub scales: Vec<u16>,
    pub ple: Lin,
    pub ple_norm: Vec<f32>,
    pub layers: Vec<Layer>,
    pub norm: Vec<f32>,
    pub proj: Lin,
}

pub fn lin(tf: &mut TritFile, name: &str, block: Option<usize>) -> Res<Lin> {
    let s = tf.shape(name);
    let (rows, cols) = (s[0], s[1]);
    let (qs, d) = (tf.array(name, "qs")?, u16s(&tf.array(name, "d")?));
    let n = block.unwrap_or(cols);
    let had = Had::new(n, "sylvester", &vec![1i8; n])?;
    Ok(Lin { w: Linear::new(name, LinKind::Q4(Q4::new(rows, cols, qs, d, None))), had })
}

fn vecf(tf: &mut TritFile, name: &str) -> Res<Vec<f32>> {
    Ok(f32s(&tf.array(name, "data")?))
}

/// x (n x cols) -> x Hn/sqrt(n), the basis the weights were quantized in.
fn rotated(pool: &Pool, x: &[f32], had: &Had) -> Vec<f32> {
    let mut o = x.to_vec();
    let n = had.n;
    let p = SyncPtr(o.as_mut_ptr());
    par_rows(pool, x.len() / n, &|a, b| {
        let p = p;
        for r in a..b {
            // SAFETY: the row ranges handed to the threads are disjoint.
            had.transform(unsafe { std::slice::from_raw_parts_mut(p.0.add(r * n), n) });
        }
    });
    o
}

pub fn apply_n<B: Backend + ?Sized, const N: usize>(be: &B, pool: &Pool, ls: [&Lin; N], x: &[f32], n: usize) -> [Vec<f32>; N] {
    let xr = rotated(pool, x, &ls[0].had);
    let mut ys: [Vec<f32>; N] = std::array::from_fn(|i| vec![0f32; n * ls[i].w.rows]);
    let ws = ls.map(|l| &l.w);
    let mut refs: Vec<&mut [f32]> = ys.iter_mut().map(|y| y.as_mut_slice()).collect();
    be.matmul(&ws, &xr, n, &mut refs);
    ys
}

pub fn apply<B: Backend + ?Sized>(be: &B, pool: &Pool, l: &Lin, x: &[f32], n: usize) -> Vec<f32> {
    let [y] = apply_n(be, pool, [l], x, n);
    y
}

/// RMSNorm of every `d`-wide row; `w` empty = no weight.
pub fn rms(x: &mut [f32], d: usize, w: &[f32], eps: f32) {
    for r in x.chunks_exact_mut(d) {
        let ss: f32 = r.iter().map(|v| v * v).sum();
        let s = 1.0 / (ss / d as f32 + eps).sqrt();
        if w.is_empty() {
            r.iter_mut().for_each(|v| *v *= s);
        } else {
            r.iter_mut().zip(w).for_each(|(v, g)| *v *= s * g);
        }
    }
}

pub fn gelu(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v = crate::gemma4::gelu_tanh(*v));
}

/// NEOX rotary embedding on every head of token position `pos`.
fn rope(x: &mut [f32], hd: usize, pos: usize, theta: f64) {
    let h = hd / 2;
    let cs: Vec<(f32, f32)> = (0..h)
        .map(|i| {
            let (s, c) = ((pos as f64 * theta.powf(-2.0 * i as f64 / hd as f64)) as f32).sin_cos();
            (c, s)
        })
        .collect();
    for head in x.chunks_exact_mut(hd) {
        let (a, b) = head.split_at_mut(h);
        for i in 0..h {
            let (u, v, (c, s)) = (a[i], b[i], cs[i]);
            a[i] = u * c - v * s;
            b[i] = v * c + u * s;
        }
    }
}

/// Threaded `attend` over every head of one sequence.
#[allow(clippy::too_many_arguments)]
pub fn attention(pool: &Pool, q: &[f32], k: &[f32], v: &[f32], n: usize, nh: usize, nkv: usize, hd: usize, window: Option<usize>, out: &mut [f32]) {
    let (op, next) = (SyncPtr(out.as_mut_ptr()), AtomicUsize::new(0));
    pool.run(&|_| {
        let op = op;
        loop {
            let h = next.fetch_add(1, Relaxed);
            if h >= nh {
                break;
            }
            attend(q, k, v, n, nh, nkv, hd, window, h, op);
        }
    });
}

/// Bidirectional attention of one sequence (scale 1, GQA). `window`: |i - j| <= window.
#[allow(clippy::too_many_arguments)]
fn attend(q: &[f32], k: &[f32], v: &[f32], n: usize, nh: usize, nkv: usize, hd: usize, window: Option<usize>, h: usize, out: SyncPtr<f32>) {
    let (qd, kvd, rep) = (nh * hd, nkv * hd, nh / nkv);
    let mut sc = vec![0f32; n];
    for i in 0..n {
        let (lo, hi) = window.map_or((0, n), |w| (i.saturating_sub(w), (i + w + 1).min(n)));
        {
            let kh = h / rep;
            let qv = &q[i * qd + h * hd..][..hd];
            let mut mx = f32::NEG_INFINITY;
            for j in lo..hi {
                let mut acc = [0f32; 8];
                for (a, b) in qv.chunks_exact(8).zip(k[j * kvd + kh * hd..][..hd].chunks_exact(8)) {
                    for z in 0..8 {
                        acc[z] += a[z] * b[z];
                    }
                }
                sc[j] = acc.iter().sum();
                mx = mx.max(sc[j]);
            }
            let mut sum = 0f32;
            for s in sc[lo..hi].iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            // SAFETY: only this job writes head `h`; slices of different heads do not overlap.
            let o = unsafe { std::slice::from_raw_parts_mut(out.0.add(i * qd + h * hd), hd) };
            for j in lo..hi {
                let w = sc[j] / sum;
                for (a, b) in o.iter_mut().zip(&v[j * kvd + kh * hd..][..hd]) {
                    *a += w * b;
                }
            }
        }
    }
}

impl Eg2 {
    pub fn load(path: &str) -> Res<Eg2> {
        let mut tf = TritFile::open(path)?;
        if tf.header.at("arch").str() != "eg2-text" {
            return Err(format!("{path}: not an eg2-text file"));
        }
        let c = tf.header.at("config").clone();
        let types: Vec<bool> = c.at("layer_types").arr().iter().map(|v| v.str() == "full_attention").collect();
        let ints = |k: &str| -> Vec<usize> { c.at(k).arr().iter().map(|v| v.usize()).collect() };
        let (hds, nkvs) = (ints("layer_head_dim"), ints("layer_n_head_kv"));
        let scalars: Vec<f32> = c.at("layer_scalar").arr().iter().map(|v| v.f64() as f32).collect();
        let mut layers = Vec::new();
        for i in 0..c.at("n_layer").usize() {
            let mut l = |n: &str| lin(&mut tf, &format!("layers.{i}.{n}"), None);
            let (q, k, v, o) = (l("self_attn.q_proj")?, l("self_attn.k_proj")?, l("self_attn.v_proj")?, l("self_attn.o_proj")?);
            let (gate, up, down) = (l("mlp.gate_proj")?, l("mlp.up_proj")?, l("mlp.down_proj")?);
            let (ple_gate, ple_proj) = (l("ple_block.per_layer_input_gate")?, l("ple_block.per_layer_projection")?);
            let names = ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm",
                "ple_block.post_per_layer_input_norm", "self_attn.q_norm", "self_attn.k_norm"];
            let mut norms: [Vec<f32>; 7] = Default::default();
            for (slot, n) in norms.iter_mut().zip(names) {
                *slot = vecf(&mut tf, &format!("layers.{i}.{n}"))?;
            }
            layers.push(Layer { q, k, v, o, gate, up, down, ple_gate, ple_proj, norms, hd: hds[i], nkv: nkvs[i], full: types[i], scalar: scalars[i] });
        }
        Ok(Eg2 {
            d: c.at("d_model").usize(),
            nh: c.at("n_head").usize(),
            p: c.at("ple_dim").usize(),
            out: c.at("embedding_dim").usize(),
            window: c.at("sliding_window").usize(),
            eps: c.at("rms_eps").f64() as f32,
            embed_scale: c.at("embed_scale").f64() as f32,
            theta: [c.at("theta_sliding").f64(), c.at("theta_full").f64()],
            codes: tf.array("embed", "codes_t5")?,
            scales: u16s(&tf.array("embed", "theta")?),
            ple: lin(&mut tf, "ple", None)?,
            ple_norm: vecf(&mut tf, "ple.per_layer_projection_norm")?,
            norm: vecf(&mut tf, "norm")?,
            proj: lin(&mut tf, "out", None)?,
            layers,
        })
    }

    pub fn dim(&self) -> usize {
        self.out
    }

    /// Token table row, scaled.
    pub fn row(&self, id: usize, out: &mut [f32]) {
        let groups = self.d / 64;
        for (g, blk) in out.chunks_exact_mut(64).enumerate() {
            let at = id * groups + g;
            let s = f16_to_f32(self.scales[at]) * self.embed_scale;
            for (k, five) in blk.chunks_mut(5).enumerate() {
                let mut b = self.codes[at * 13 + k];
                for v in five {
                    *v = ((b % 3) as i32 - 1) as f32 * s;
                    b /= 3;
                }
            }
        }
    }

    /// Embeddings (docs x dim, L2-normalised) of a batch of token sequences. The linears run on all tokens of the
    /// batch at once; attention stays inside each sequence.
    pub fn encode<B: Backend + ?Sized>(&self, be: &B, docs: &[Vec<u32>]) -> Vec<f32> {
        self.encode_soft(be, docs, &[], [u32::MAX; 2])
    }

    /// Input rows of the batch: token table rows, except that the ids in `special` take the next row of `soft`.
    pub fn input_rows(&self, docs: &[Vec<u32>], soft: &[f32], special: [u32; 2]) -> Vec<f32> {
        let mut x = vec![0f32; docs.iter().map(|t| t.len()).sum::<usize>() * self.d];
        let mut next = soft.chunks_exact(self.d);
        for (r, &id) in x.chunks_exact_mut(self.d).zip(docs.iter().flatten()) {
            if special.contains(&id) {
                r.copy_from_slice(next.next().expect("fewer soft tokens than placeholders"));
            } else {
                self.row(id as usize, r);
            }
        }
        x
    }

    pub fn encode_soft<B: Backend + ?Sized>(&self, be: &B, docs: &[Vec<u32>], soft: &[f32], special: [u32; 2]) -> Vec<f32> {
        let pool = be.cpu_pool().unwrap_or_else(|| crate::pool::pool(crate::default_threads()));
        let (d, p, nh, eps, nl) = (self.d, self.p, self.nh, self.eps, self.layers.len());
        let n: usize = docs.iter().map(|t| t.len()).sum();
        let mut x = self.input_rows(docs, soft, special);
        let mut ple = apply(be, &pool, &self.ple, &x, n);
        let scale = (d as f32).powf(-0.5);
        ple.iter_mut().for_each(|v| *v *= scale);
        rms(&mut ple, p, &self.ple_norm, eps);
        let add = |x: &mut [f32], y: &[f32]| x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
        for (li, l) in self.layers.iter().enumerate() {
            let [in_n, post_attn, pre_ff, post_ff, post_ple, q_n, k_n] = &l.norms;
            let (qd, kvd) = (nh * l.hd, l.nkv * l.hd);
            let mut a = x.clone();
            rms(&mut a, d, in_n, eps);
            let [mut q, mut k, mut v] = apply_n(be, &pool, [&l.q, &l.k, &l.v], &a, n);
            rms(&mut q, l.hd, q_n, eps);
            rms(&mut k, l.hd, k_n, eps);
            rms(&mut v, l.hd, &[], eps);
            let theta = self.theta[l.full as usize];
            let mut att = vec![0f32; n * qd];
            let mut starts = Vec::with_capacity(docs.len());
            let mut at = 0;
            for doc in docs {
                for pos in 0..doc.len() {
                    rope(&mut q[(at + pos) * qd..][..qd], l.hd, pos, theta);
                    rope(&mut k[(at + pos) * kvd..][..kvd], l.hd, pos, theta);
                }
                starts.push(at);
                at += doc.len();
            }
            let w = if l.full { None } else { Some(self.window) };
            let (op, next) = (SyncPtr(att.as_mut_ptr()), AtomicUsize::new(0));
            pool.run(&|_| {
                let op = op;
                loop {
                    let j = next.fetch_add(1, Relaxed);
                    if j >= docs.len() * nh {
                        break;
                    }
                    let (di, h) = (j / nh, j % nh);
                    let (at, m) = (starts[di], docs[di].len());
                    // SAFETY: `at * qd` is inside `att`.
                    let out = SyncPtr(unsafe { op.0.add(at * qd) });
                    attend(&q[at * qd..][..m * qd], &k[at * kvd..][..m * kvd], &v[at * kvd..][..m * kvd], m, nh, l.nkv, l.hd, w, h, out);
                }
            });
            let mut o = apply(be, &pool, &l.o, &att, n);
            rms(&mut o, d, post_attn, eps);
            add(&mut x, &o);
            let mut a = x.clone();
            rms(&mut a, d, pre_ff, eps);
            let [mut g, u] = apply_n(be, &pool, [&l.gate, &l.up], &a, n);
            gelu(&mut g);
            g.iter_mut().zip(&u).for_each(|(a, b)| *a *= b);
            let mut o = apply(be, &pool, &l.down, &g, n);
            rms(&mut o, d, post_ff, eps);
            add(&mut x, &o);
            let mut g = apply(be, &pool, &l.ple_gate, &x, n);
            gelu(&mut g);
            for (t, r) in g.chunks_exact_mut(p).enumerate() {
                r.iter_mut().zip(&ple[(t * nl + li) * p..][..p]).for_each(|(a, b)| *a *= b);
            }
            let mut o = apply(be, &pool, &l.ple_proj, &g, n);
            rms(&mut o, d, post_ple, eps);
            add(&mut x, &o);
            x.iter_mut().for_each(|v| *v *= l.scalar);
        }
        rms(&mut x, d, &self.norm, eps);
        let h = apply(be, &pool, &self.proj, &x, n);
        pool_normalize(&h, docs, self.out)
    }
}

/// Mean over each sequence's token rows of `h` (tokens x dim), L2-normalised.
pub fn pool_normalize(h: &[f32], docs: &[Vec<u32>], dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; docs.len() * dim];
    let mut at = 0;
    for (e, doc) in out.chunks_exact_mut(dim).zip(docs) {
        for r in h[at * dim..][..doc.len() * dim].chunks_exact(dim) {
            e.iter_mut().zip(r).for_each(|(a, b)| *a += b);
        }
        let norm = e.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        e.iter_mut().for_each(|v| *v /= norm);
        at += doc.len();
    }
    out
}

/// CLI body shared by the CPU and CUDA binaries: `MODEL TOKENS.txt OUT.f32 [batch]` (one token-id list per line).
pub fn cli(args: &[String], mut encode: impl FnMut(&[Vec<u32>]) -> Res<Vec<f32>>) -> Res<()> {
    let text = std::fs::read_to_string(&args[1]).map_err(|e| e.to_string())?;
    let docs: Vec<Vec<u32>> = text.lines().map(|l| l.split_whitespace().map(|v| v.parse().unwrap()).collect()).collect();
    let batch = args.get(3).map_or(16, |v| v.parse().unwrap());
    encode(&docs[..1])?; // warm-up (kernel compilation, device upload)
    let t = std::time::Instant::now();
    let mut out: Vec<f32> = Vec::new();
    for c in docs.chunks(batch) {
        out.extend(encode(c)?);
    }
    let s = t.elapsed().as_secs_f64();
    let tokens: usize = docs.iter().map(|d| d.len()).sum();
    println!("{} texts, {tokens} tokens, batch {batch}: {s:.3} s, {:.0} tok/s", docs.len(), tokens as f64 / s);
    std::fs::write(&args[2], out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| e.to_string())
}
