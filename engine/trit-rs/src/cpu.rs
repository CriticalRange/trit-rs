//! CPU implementation of [`Backend`]: AVX2/VNNI kernels of this crate on the persistent thread pool.
//!
//! Batched matmul (n tokens): rows are split over threads; inside a thread's chunk, sub-blocks of `SUB` rows
//! are run for every token before moving on, so each weight byte is streamed from DRAM once per batch and
//! re-read from L1/L2 for the other tokens (decode is memory bound, so n tokens cost much less than n matvecs).
//! All matrices of one call (q/k/v, gate/up) share one dispatch and one activation preparation.

use crate::had::HadDown;
use crate::kernels::{self, simd_level, Simd};
use crate::model::*;
use crate::pool::{Pool, SyncPtr};
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

const SUB: usize = 16;

pub struct CpuBackend {
    pub pool: Arc<Pool>,
    /// debug: f32 activations against dequantized weights (f64 dot), no int8 activation quantization
    pub exact: bool,
}
impl CpuBackend {
    pub fn new(threads: usize) -> CpuBackend {
        CpuBackend { pool: crate::pool::pool(threads), exact: std::env::var_os("TRIT_EXACT").is_some() }
    }
    /// One activation prep per (kind, token); preps for n > 1 tokens run on the pool.
    fn preps(&self, kinds: &[ActKind], x: &[f32], n: usize, cols: usize) -> Vec<(ActKind, Vec<Prep>)> {
        let mut out: Vec<(ActKind, Vec<Prep>)> = Vec::new();
        for &k in kinds {
            if out.iter().any(|(kk, _)| *kk == k) {
                continue;
            }
            let v: Vec<Prep> = if n == 1 || k == ActKind::F32 {
                (0..n).map(|t| make_prep(k, &x[t * cols..(t + 1) * cols])).collect()
            } else {
                let slots: Vec<Mutex<Option<Prep>>> = (0..n).map(|_| Mutex::new(None)).collect();
                let next = AtomicUsize::new(0);
                self.pool.run(&|_| loop {
                    let t = next.fetch_add(1, Relaxed);
                    if t >= n {
                        break;
                    }
                    *slots[t].lock().unwrap() = Some(make_prep(k, &x[t * cols..(t + 1) * cols]));
                });
                slots.into_iter().map(|s| s.into_inner().unwrap().unwrap()).collect()
            };
            out.push((k, v));
        }
        out
    }
}

/// Dequantized weight w[r, c] of any linear format.
pub fn lin_dequant_row(w: &LinKind, r: usize, out: &mut [f32]) {
    match w {
        LinKind::Mixed2(m) => m.dequant_row(r, out),
        LinKind::Q8(m) => {
            for (c, o) in out.iter_mut().enumerate() {
                *o = m.w[r * m.cols + c] as f32 * m.d[(r * m.cols + c) / 32];
            }
        }
        LinKind::Q4(m) => {
            for (c, o) in out.iter_mut().enumerate() {
                *o = m.dequant(r, c);
            }
        }
        LinKind::F32(m) => out.copy_from_slice(&m.w[r * m.cols..(r + 1) * m.cols]),
        LinKind::Qat(m) => m.dequant_row(r, out),
    }
}
unsafe fn exact_rows(w: &LinKind, cols: usize, x: &[f32], y: *mut f32, r0: usize, r1: usize) {
    let mut row = vec![0f32; cols];
    for r in r0..r1 {
        lin_dequant_row(w, r, &mut row);
        *y.add(r) = row.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
    }
}

/// Run rows r0..r1 of `w` for one token. y points at that token's output row (indexed by row).
#[inline]
unsafe fn lin_rows(w: &Linear, p: &Prep, x: &[f32], y: *mut f32, r0: usize, r1: usize, s: Simd, exact: bool) {
    if exact {
        return exact_rows(&w.kind, w.cols, x, y, r0, r1);
    }
    match (&w.kind, p) {
        (LinKind::Mixed2(m), Prep::T(p)) => m.rows_into(p, y, r0, r1, s),
        (LinKind::Q8(m), Prep::Q8(p)) => kernels::q8_simd_rows(m, &p.xq, &p.sx, y, r0, r1, s),
        (LinKind::Q4(m), Prep::Q4(p)) => crate::head::q4_simd_rows(m, p, y, r0, r1, s),
        (LinKind::F32(m), Prep::F32) => kernels::f32_simd_rows(m, x, y, r0, r1, s),
        _ => panic!("{}: activation prep does not match the weight format", w.name),
    }
}

#[derive(Clone, Copy)]
struct Cand(f32, u32);
impl PartialEq for Cand {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    // reversed: BinaryHeap = min-heap on the logit
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.total_cmp(&self.0).then(self.1.cmp(&o.1))
    }
}
#[inline]
fn heap_push(h: &mut BinaryHeap<Cand>, k: usize, v: f32, i: u32) {
    if h.len() < k {
        h.push(Cand(v, i));
    } else if v > h.peek().unwrap().0 {
        h.pop();
        h.push(Cand(v, i));
    }
}

fn argmax(y: &[f32]) -> u32 {
    let mut b = 0;
    for (i, &v) in y.iter().enumerate() {
        if v > y[b] {
            b = i;
        }
    }
    b as u32
}

impl Backend for CpuBackend {
    fn name(&self) -> String {
        format!("cpu ({:?}, {} threads{})", simd_level(), self.pool.threads(), if self.exact { ", EXACT f32 debug" } else { "" })
    }

    fn matmul(&self, ws: &[&Linear], x: &[f32], n: usize, ys: &mut [&mut [f32]]) {
        assert_eq!(ws.len(), ys.len());
        let cols = ws[0].cols;
        assert_eq!(x.len(), n * cols);
        // QAT linears round their input with their own scale: each runs on its own
        if ws.iter().any(|w| matches!(w.kind, LinKind::Qat(_))) {
            for (w, y) in ws.iter().zip(ys.iter_mut()) {
                match &w.kind {
                    LinKind::Qat(m) => m.matmul(&self.pool, x, n, y),
                    _ => self.matmul(&[*w], x, n, &mut [&mut **y]),
                }
            }
            return;
        }
        for (w, y) in ws.iter().zip(ys.iter()) {
            assert_eq!(w.cols, cols);
            assert_eq!(y.len(), n * w.rows);
        }
        let kinds: Vec<ActKind> = ws.iter().map(|w| w.act_kind()).collect();
        let preps = if self.exact { vec![(ActKind::F32, (0..n).map(|_| Prep::F32).collect())] } else { self.preps(&kinds, x, n, cols) };
        let kinds: Vec<ActKind> = if self.exact { vec![ActKind::F32; ws.len()] } else { kinds };
        let pk: Vec<&Vec<Prep>> = kinds.iter().map(|k| &preps.iter().find(|(kk, _)| kk == k).unwrap().1).collect();
        // concatenated row space
        let mut starts = vec![0usize];
        for w in ws {
            starts.push(starts.last().unwrap() + w.rows);
        }
        let total = *starts.last().unwrap();
        let yps: Vec<SyncPtr<f32>> = ys.iter_mut().map(|y| SyncPtr(y.as_mut_ptr())).collect();
        let s = simd_level();
        let nthr = self.pool.threads();
        let chunk = if nthr == 1 { total } else { (total / (nthr * 4)).clamp(16, 512).next_multiple_of(16) };
        let next = AtomicUsize::new(0);
        let work = |_tid: usize| loop {
            let g0 = next.fetch_add(chunk, Relaxed);
            if g0 >= total {
                break;
            }
            let g1 = (g0 + chunk).min(total);
            // split [g0, g1) at matrix boundaries
            let mut a = g0;
            while a < g1 {
                let j = starts.partition_point(|&st| st <= a) - 1;
                let b = g1.min(starts[j + 1]);
                let (w, r0, r1) = (ws[j], a - starts[j], b - starts[j]);
                let mut s0 = r0;
                while s0 < r1 {
                    let s1 = (s0 + SUB).min(r1);
                    for t in 0..n {
                        unsafe {
                            lin_rows(w, &pk[j][t], &x[t * cols..(t + 1) * cols], yps[j].0.add(t * w.rows), s0, s1, s, self.exact);
                        }
                    }
                    s0 = s1;
                }
                a = b;
            }
        };
        if nthr == 1 {
            work(0)
        } else {
            self.pool.run(&work)
        }
    }

    fn cpu_pool(&self) -> Option<Arc<Pool>> {
        Some(self.pool.clone())
    }

    fn attention(&self, cfg: &Config, q: &[f32], n: usize, pos0: usize, k: &[f32], v: &[f32], out: &mut [f32]) {
        let (nh, hd, kvd) = (cfg.n_head, cfg.head_dim, cfg.kv_dim());
        let rep = nh / cfg.n_kv;
        let qd = cfg.q_dim();
        assert!(k.len() >= (pos0 + n) * kvd);
        let scale = 1.0 / (hd as f32).sqrt();
        let op = SyncPtr(out.as_mut_ptr());
        let jobs = n * nh;
        let next = AtomicUsize::new(0);
        let work = |_tid: usize| {
            let op = op;
            let mut sc: Vec<f32> = Vec::new();
            loop {
                let j = next.fetch_add(1, Relaxed);
                if j >= jobs {
                    break;
                }
                let (t, h) = (j / nh, j % nh);
                let kh = h / rep;
                let np = pos0 + t + 1;
                let qv = &q[t * qd + h * hd..t * qd + (h + 1) * hd];
                sc.resize(np, 0.0);
                let mut mx = f32::NEG_INFINITY;
                for (p, s) in sc.iter_mut().enumerate() {
                    let kv_ = &k[p * kvd + kh * hd..p * kvd + (kh + 1) * hd];
                    let mut acc = [0f32; 8];
                    for (a, b) in qv.chunks_exact(8).zip(kv_.chunks_exact(8)) {
                        for i in 0..8 {
                            acc[i] += a[i] * b[i];
                        }
                    }
                    *s = acc.iter().sum::<f32>() * scale;
                    mx = mx.max(*s);
                }
                let mut sum = 0f32;
                for s in sc.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum;
                let o = unsafe { std::slice::from_raw_parts_mut(op.0.add(t * qd + h * hd), hd) };
                o.fill(0.0);
                for (p, &w) in sc.iter().enumerate() {
                    let vv = &v[p * kvd + kh * hd..p * kvd + (kh + 1) * hd];
                    let w = w * inv;
                    for (a, b) in o.iter_mut().zip(vv) {
                        *a += w * b;
                    }
                }
            }
        };
        if jobs * (pos0 + n) < 512 || self.pool.threads() == 1 {
            work(0)
        } else {
            self.pool.run(&work)
        }
    }

    fn had_down(&self, h: &HadDown, u: &mut [f32], n: usize) {
        let d = u.len() / n;
        if n == 1 {
            h.transform(u);
            return;
        }
        let up = SyncPtr(u.as_mut_ptr());
        let next = AtomicUsize::new(0);
        self.pool.run(&|_| {
            let up = up;
            loop {
                let t = next.fetch_add(1, Relaxed);
                if t >= n {
                    break;
                }
                h.transform(unsafe { std::slice::from_raw_parts_mut(up.0.add(t * d), d) });
            }
        });
    }

    fn head(&self, head: &Head, x: &[f32], n: usize, mode: HeadMode, logits: &mut [f32]) -> Vec<u32> {
        let q8 = &*head.q8;
        let (vocab, d) = (q8.rows, q8.cols);
        assert_eq!(logits.len(), n * vocab);
        let s = simd_level();
        let yp = SyncPtr(logits.as_mut_ptr());
        let nthr = self.pool.threads();
        let q8p: Vec<crate::Q8Prep> = (0..n).map(|t| crate::prep_q8(&x[t * d..(t + 1) * d])).collect();
        let k = match (mode, &head.screen) {
            (HeadMode::TwoStage(k), Some(_)) if !self.exact => k.clamp(1, vocab),
            _ => 0,
        };
        let exact = self.exact;
        let q8k = if exact { Some(LinKind::Q8(q8.clone())) } else { None };
        if k == 0 {
            // full Q8 head
            let chunk = (vocab / (nthr * 4)).clamp(64, 4096).next_multiple_of(16);
            let next = AtomicUsize::new(0);
            self.pool.run(&|_| loop {
                let yp = yp;
                let r0 = next.fetch_add(chunk, Relaxed);
                if r0 >= vocab {
                    break;
                }
                let r1 = (r0 + chunk).min(vocab);
                let mut s0 = r0;
                while s0 < r1 {
                    let s1 = (s0 + 64).min(r1);
                    for (t, p) in q8p.iter().enumerate() {
                        if exact {
                            unsafe { exact_rows(q8k.as_ref().unwrap(), d, &x[t * d..(t + 1) * d], yp.0.add(t * vocab), s0, s1) };
                        } else {
                            unsafe { kernels::q8_simd_rows(q8, &p.xq, &p.sx, yp.0.add(t * vocab), s0, s1, s) };
                        }
                    }
                    s0 = s1;
                }
            });
            return (0..n).map(|t| argmax(&logits[t * vocab..(t + 1) * vocab])).collect();
        }
        let q4 = head.screen.as_ref().unwrap();
        let q4p: Vec<crate::head::Q4Prep> = (0..n).map(|t| crate::head::prep_q4(&x[t * d..(t + 1) * d])).collect();
        let chunk = (vocab / (nthr * 4)).clamp(64, 4096).next_multiple_of(16);
        let next = AtomicUsize::new(0);
        let all: Mutex<Vec<Vec<Cand>>> = Mutex::new(vec![Vec::new(); n]);
        self.pool.run(&|_| {
            let yp = yp;
            let mut heaps: Vec<BinaryHeap<Cand>> = (0..n).map(|_| BinaryHeap::with_capacity(k + 1)).collect();
            loop {
                let r0 = next.fetch_add(chunk, Relaxed);
                if r0 >= vocab {
                    break;
                }
                let r1 = (r0 + chunk).min(vocab);
                let mut s0 = r0;
                while s0 < r1 {
                    let s1 = (s0 + 64).min(r1);
                    for (t, p) in q4p.iter().enumerate() {
                        unsafe {
                            let yt = yp.0.add(t * vocab);
                            crate::head::q4_simd_rows(q4, p, yt, s0, s1, s);
                            for r in s0..s1 {
                                heap_push(&mut heaps[t], k, *yt.add(r), r as u32);
                            }
                        }
                    }
                    s0 = s1;
                }
            }
            let mut a = all.lock().unwrap();
            for (t, h) in heaps.into_iter().enumerate() {
                a[t].extend(h.into_vec());
            }
        });
        let mut cands = all.into_inner().unwrap();
        let mut idx: Vec<(usize, u32)> = Vec::with_capacity(n * k);
        for (t, c) in cands.iter_mut().enumerate() {
            if c.len() > k {
                c.select_nth_unstable(k - 1);
                c.truncate(k);
            }
            idx.extend(c.iter().map(|c| (t, c.1)));
        }
        // rescore candidates with Q8
        let nidx = idx.len();
        let nx = AtomicUsize::new(0);
        let rescore = |_tid: usize| loop {
            let yp = yp;
            let i0 = nx.fetch_add(32, Relaxed);
            if i0 >= nidx {
                break;
            }
            for &(t, r) in &idx[i0..(i0 + 32).min(nidx)] {
                let r = r as usize;
                unsafe { kernels::q8_simd_rows(q8, &q8p[t].xq, &q8p[t].sx, yp.0.add(t * vocab), r, r + 1, s) };
            }
        };
        if nidx >= 256 {
            self.pool.run(&rescore)
        } else {
            rescore(0)
        }
        let mut best = vec![(f32::NEG_INFINITY, 0u32); n];
        for &(t, r) in &idx {
            let v = logits[t * vocab + r as usize];
            if v > best[t].0 || (v == best[t].0 && r < best[t].1) {
                best[t] = (v, r);
            }
        }
        best.into_iter().map(|b| b.1).collect()
    }
}
