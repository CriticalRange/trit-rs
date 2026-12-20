//! Output-head kernels (vocab x d_model, d_model = 2048):
//!  * `Q4`    : 4-bit codes u in 0..15 per weight, fp16 d per 32 (+ optional fp16 min m per 32).
//!              value = d*(u-8) (sym, Q4_0-like, 4.5 bpw) or d*u + m (asym, Q4_1-like, 5.0 bpw).
//!              Nibble layout as llama.cpp Q4_0: per 32 weights 16 bytes, byte j = u[j] | u[j+16] << 4.
//!  * `Q2A`   : 2-bit asym per 64: value = d*c + m, c in 0..3, packed like the "2bit" format
//!              (byte i = weights 4i..4i+3, LSB first), fp16 d and m per 64 (2.5 bpw).
//!  * ternary screen = the existing `TwoBit` ternary kernel (codes t+1, fp16 alpha per 64, 2.25 bpw).
//!  * two-stage head: low-bit screen over all rows with a fused per-thread top-k, then the k best rows
//!    recomputed with the Q8 head; other logits keep their screened value.
#![allow(clippy::missing_safety_doc)]

use crate::act::{self, TPrep};
use crate::formats::{f16_to_f32, Q8, TwoBit, BLOCK, GROUP};
use crate::kernels::{simd_level, Simd, Ternary};
use crate::pool::{Pool, SyncPtr};
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

#[derive(Clone)]
pub struct Q4 {
    pub rows: usize,
    pub cols: usize,
    pub qs: Vec<u8>,
    pub d: Vec<u16>,
    pub m: Option<Vec<u16>>,
}
impl Q4 {
    pub fn new(rows: usize, cols: usize, qs: Vec<u8>, d: Vec<u16>, m: Option<Vec<u16>>) -> Q4 {
        assert!(cols % BLOCK == 0);
        assert_eq!(qs.len(), rows * cols / 2);
        assert_eq!(d.len(), rows * cols / 32);
        if let Some(m) = &m {
            assert_eq!(m.len(), d.len());
        }
        Q4 { rows, cols, qs, d, m }
    }
    pub fn nbytes(&self) -> usize {
        self.qs.len() + 2 * self.d.len() + self.m.as_ref().map_or(0, |m| 2 * m.len())
    }
    /// pack signed codes q (-8..7, sym) or unsigned u (0..15, asym) given as u = code (+8 if sym)
    pub fn pack(rows: usize, cols: usize, u: &[u8]) -> Vec<u8> {
        let mut qs = vec![0u8; rows * cols / 2];
        for (s, o) in u.chunks_exact(32).zip(qs.chunks_exact_mut(16)) {
            for j in 0..16 {
                o[j] = (s[j] & 15) | ((s[j + 16] & 15) << 4);
            }
        }
        qs
    }
    #[inline]
    fn code(&self, r: usize, c: usize) -> u8 {
        let i = r * self.cols + c;
        let (sb, j) = (i / 32, i % 32);
        let b = self.qs[sb * 16 + j % 16];
        if j < 16 {
            b & 15
        } else {
            b >> 4
        }
    }
    pub fn dequant(&self, r: usize, c: usize) -> f32 {
        let g = (r * self.cols + c) / 32;
        let d = f16_to_f32(self.d[g]);
        let u = self.code(r, c) as f32;
        match &self.m {
            Some(m) => d * u + f16_to_f32(m[g]),
            None => d * (u - 8.0),
        }
    }
}

#[derive(Clone)]
pub struct Q2A {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
    pub d: Vec<u16>,
    pub m: Vec<u16>,
}
impl Q2A {
    pub fn new(rows: usize, cols: usize, data: Vec<u8>, d: Vec<u16>, m: Vec<u16>) -> Q2A {
        assert!(cols % BLOCK == 0);
        assert_eq!(data.len(), rows * cols / 4);
        assert_eq!(d.len(), rows * cols / GROUP);
        assert_eq!(m.len(), d.len());
        Q2A { rows, cols, data, d, m }
    }
    pub fn nbytes(&self) -> usize {
        self.data.len() + 2 * self.d.len() + 2 * self.m.len()
    }
    pub fn dequant(&self, r: usize, c: usize) -> f32 {
        let i = r * self.cols + c;
        let code = (self.data[i / 4] >> (2 * (i % 4))) & 3;
        f16_to_f32(self.d[i / GROUP]) * code as f32 + f16_to_f32(self.m[i / GROUP])
    }
}

// ------------------------------------------------------------------------------------------ helpers
#[inline(always)]
unsafe fn dp<const V: bool>(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
    if V {
        _mm256_dpbusd_avx_epi32(acc, a, b)
    } else {
        _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1)))
    }
}
#[inline(always)]
unsafe fn ld(p: *const i8, slot: usize) -> __m256i {
    _mm256_loadu_si256((p as *const __m256i).add(slot))
}
#[inline(always)]
unsafe fn hsum256(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
}

// ------------------------------------------------------------------------------------------ Q4
/// x prepared for Q4: int8 per 32; perm per pair of 32-subblocks: [lo16(s0) lo16(s1)] [hi16(s0) hi16(s1)]
pub struct Q4Prep {
    pub perm: Vec<i8>,
    pub xq: Vec<i8>,
    pub sx: Vec<f32>,
    /// sx * sum(q) per 32
    pub sxsum: Vec<f32>,
}
pub fn prep_q4(x: &[f32]) -> Q4Prep {
    let q = act::quantize(x, 32);
    let mut perm = vec![0i8; x.len()];
    for p in 0..x.len() / 64 {
        let (s0, s1) = (2 * p * 32, (2 * p + 1) * 32);
        let o = &mut perm[p * 64..p * 64 + 64];
        o[..16].copy_from_slice(&q.xq[s0..s0 + 16]);
        o[16..32].copy_from_slice(&q.xq[s1..s1 + 16]);
        o[32..48].copy_from_slice(&q.xq[s0 + 16..s0 + 32]);
        o[48..64].copy_from_slice(&q.xq[s1 + 16..s1 + 32]);
    }
    let sxsum = q.sx.iter().zip(&q.sumq).map(|(a, b)| a * b).collect();
    Q4Prep { perm, xq: q.xq, sx: q.sx, sxsum }
}

#[inline(always)]
unsafe fn q4_rows<const V: bool>(m: &Q4, p: &Q4Prep, y: *mut f32, r0: usize, r1: usize) {
    let nb = m.cols / BLOCK;
    let z = _mm256_setzero_si256();
    let m15 = _mm256_set1_epi8(15);
    let idx = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    let m8 = _mm256_set1_ps(-8.0);
    for row in r0..r1 {
        let qs = m.qs.as_ptr().add(row * m.cols / 2);
        let dr = m.d.as_ptr().add(row * m.cols / 32);
        let mut acc = _mm256_setzero_ps();
        let mut accm = _mm256_setzero_ps();
        for blk in 0..nb {
            let mut a = [z; 4];
            for (pi, ap) in a.iter_mut().enumerate() {
                let v = _mm256_loadu_si256(qs.add(blk * 128 + pi * 32) as *const __m256i);
                let xb = p.perm.as_ptr().add(blk * 256 + pi * 64);
                let lo = _mm256_and_si256(v, m15);
                let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m15);
                *ap = dp::<V>(dp::<V>(z, lo, ld(xb, 0)), hi, ld(xb, 1));
            }
            // a[p] lanes 0-3 = subblock 2p, 4-7 = 2p+1 -> h = [s0,s2,s4,s6 | s1,s3,s5,s7]
            let h = _mm256_hadd_epi32(_mm256_hadd_epi32(a[0], a[1]), _mm256_hadd_epi32(a[2], a[3]));
            let d8 = _mm256_cvtph_ps(_mm_loadu_si128(dr.add(blk * 8) as *const __m128i));
            let dsx = _mm256_mul_ps(d8, _mm256_loadu_ps(p.sx.as_ptr().add(blk * 8)));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(h), _mm256_permutevar8x32_ps(dsx, idx), acc);
            let mins = match &m.m {
                Some(mm) => _mm256_cvtph_ps(_mm_loadu_si128(mm.as_ptr().add(row * m.cols / 32 + blk * 8) as *const __m128i)),
                None => _mm256_mul_ps(d8, m8),
            };
            accm = _mm256_fmadd_ps(mins, _mm256_loadu_ps(p.sxsum.as_ptr().add(blk * 8)), accm);
        }
        *y.add(row) = hsum256(_mm256_add_ps(acc, accm));
    }
}
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn q4_rows_vnni(m: &Q4, p: &Q4Prep, y: *mut f32, r0: usize, r1: usize) {
    q4_rows::<true>(m, p, y, r0, r1)
}
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_rows_avx2(m: &Q4, p: &Q4Prep, y: *mut f32, r0: usize, r1: usize) {
    q4_rows::<false>(m, p, y, r0, r1)
}
pub unsafe fn q4_simd_rows(m: &Q4, p: &Q4Prep, y: *mut f32, r0: usize, r1: usize, s: Simd) {
    match s {
        Simd::Avx2Vnni => q4_rows_vnni(m, p, y, r0, r1),
        Simd::Avx2 => q4_rows_avx2(m, p, y, r0, r1),
        Simd::None => q4_scalar_rows(m, p, y, r0, r1),
    }
}
/// scalar int8-activation path (same math)
pub unsafe fn q4_scalar_rows(m: &Q4, p: &Q4Prep, y: *mut f32, r0: usize, r1: usize) {
    for r in r0..r1 {
        let mut acc = 0f32;
        for s in 0..m.cols / 32 {
            let mut si = 0i32;
            for j in 0..32 {
                si += m.code(r, s * 32 + j) as i32 * p.xq[s * 32 + j] as i32;
            }
            let g = r * m.cols / 32 + s;
            let d = f16_to_f32(m.d[g]);
            let mn = m.m.as_ref().map_or(-8.0 * d, |mm| f16_to_f32(mm[g]));
            acc += d * p.sx[s] * si as f32 + mn * p.sxsum[s];
        }
        *y.add(r) = acc;
    }
}

// ------------------------------------------------------------------------------------------ Q2A
#[inline(always)]
unsafe fn q2a_rows<const V: bool>(m: &Q2A, p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    let nb = m.cols / BLOCK;
    let ng = m.cols / GROUP;
    let m3 = _mm256_set1_epi8(3);
    let z = _mm256_setzero_si256();
    let idx = _mm256_setr_epi32(0, 0, 2, 2, 1, 1, 3, 3);
    let (perm, sx, sq) = (p.perm.as_ptr(), p.q.sx.as_ptr(), p.q.sumq.as_ptr());
    for row in r0..r1 {
        let base = m.data.as_ptr().add(row * nb * 64);
        let (dr, mr) = (m.d.as_ptr().add(row * ng), m.m.as_ptr().add(row * ng));
        let mut accf = _mm256_setzero_ps();
        let mut corr = _mm_setzero_ps();
        for blk in 0..nb {
            let mut acc = [z, z];
            for (h, a) in acc.iter_mut().enumerate() {
                let v = _mm256_loadu_si256(base.add(blk * 64 + h * 32) as *const __m256i);
                let xb = perm.add(blk * 256 + h * 128);
                let mut t = dp::<V>(z, _mm256_and_si256(v, m3), ld(xb, 0));
                t = dp::<V>(t, _mm256_and_si256(_mm256_srli_epi16(v, 2), m3), ld(xb, 1));
                t = dp::<V>(t, _mm256_and_si256(_mm256_srli_epi16(v, 4), m3), ld(xb, 2));
                *a = dp::<V>(t, _mm256_and_si256(_mm256_srli_epi16(v, 6), m3), ld(xb, 3));
            }
            let hh = _mm256_hadd_epi32(acc[0], acc[1]);
            let sx4 = _mm_loadu_ps(sx.add(blk * 4));
            let d4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(dr.add(blk * 4) as *const __m128i)), sx4);
            let mn4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(mr.add(blk * 4) as *const __m128i)), sx4);
            accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hh), _mm256_permutevar8x32_ps(_mm256_set_m128(d4, d4), idx), accf);
            corr = _mm_fmadd_ps(mn4, _mm_loadu_ps(sq.add(blk * 4)), corr);
        }
        let c = _mm_add_ps(corr, _mm_movehl_ps(corr, corr));
        *y.add(row) = hsum256(accf) + _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps(c, c, 1)));
    }
}
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn q2a_rows_vnni(m: &Q2A, p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    q2a_rows::<true>(m, p, y, r0, r1)
}
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q2a_rows_avx2(m: &Q2A, p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    q2a_rows::<false>(m, p, y, r0, r1)
}
pub unsafe fn q2a_simd_rows(m: &Q2A, p: &TPrep, y: *mut f32, r0: usize, r1: usize, s: Simd) {
    match s {
        Simd::Avx2Vnni => q2a_rows_vnni(m, p, y, r0, r1),
        Simd::Avx2 => q2a_rows_avx2(m, p, y, r0, r1),
        Simd::None => q2a_scalar_rows(m, p, y, r0, r1),
    }
}
pub unsafe fn q2a_scalar_rows(m: &Q2A, p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    for r in r0..r1 {
        let mut acc = 0f32;
        for g in 0..m.cols / GROUP {
            let mut si = 0i32;
            for j in 0..GROUP {
                let i = r * m.cols + g * GROUP + j;
                si += ((m.data[i / 4] >> (2 * (i % 4))) & 3) as i32 * p.q.xq[g * GROUP + j] as i32;
            }
            let gi = r * m.cols / GROUP + g;
            acc += f16_to_f32(m.d[gi]) * p.q.sx[g] * si as f32 + f16_to_f32(m.m[gi]) * p.q.sx[g] * p.q.sumq[g];
        }
        *y.add(r) = acc;
    }
}

// ------------------------------------------------------------------------------------------ heads
/// A full-vocab head usable as a single-stage head or as the screen of a two-stage head.
pub enum Head<'a> {
    Q8(&'a Q8),
    Q4(&'a Q4),
    Q2A(&'a Q2A),
    Tern(&'a TwoBit, &'a [u16]),
}
pub enum HeadPrep {
    Q8(crate::Q8Prep),
    Q4(Q4Prep),
    T(TPrep),
}
impl Head<'_> {
    pub fn rows(&self) -> usize {
        match self {
            Head::Q8(m) => m.rows,
            Head::Q4(m) => m.rows,
            Head::Q2A(m) => m.rows,
            Head::Tern(m, _) => m.rows,
        }
    }
    pub fn nbytes(&self) -> usize {
        match self {
            Head::Q8(m) => m.nbytes(),
            Head::Q4(m) => m.nbytes(),
            Head::Q2A(m) => m.nbytes(),
            Head::Tern(m, s) => m.nbytes() + 2 * s.len(),
        }
    }
    pub fn prepare(&self, x: &[f32]) -> HeadPrep {
        match self {
            Head::Q8(_) => HeadPrep::Q8(crate::prep_q8(x)),
            Head::Q4(_) => HeadPrep::Q4(prep_q4(x)),
            Head::Q2A(_) => HeadPrep::T(act::prep_2bit(x)),
            Head::Tern(m, _) => HeadPrep::T(m.prepare(x)),
        }
    }
    /// rows r0..r1 into y (indexed by row)
    pub unsafe fn rows_into(&self, p: &HeadPrep, y: *mut f32, r0: usize, r1: usize, s: Simd, simd: bool) {
        match (self, p) {
            (Head::Q8(m), HeadPrep::Q8(p)) => {
                if simd {
                    crate::kernels::q8_simd_rows(m, &p.xq, &p.sx, y, r0, r1, s)
                } else {
                    crate::kernels::q8_scalar_rows(m, &p.xq, &p.sx, y, r0, r1)
                }
            }
            (Head::Q4(m), HeadPrep::Q4(p)) => {
                if simd {
                    q4_simd_rows(m, p, y, r0, r1, s)
                } else {
                    q4_scalar_rows(m, p, y, r0, r1)
                }
            }
            (Head::Q2A(m), HeadPrep::T(p)) => {
                if simd {
                    q2a_simd_rows(m, p, y, r0, r1, s)
                } else {
                    q2a_scalar_rows(m, p, y, r0, r1)
                }
            }
            (Head::Tern(m, sc), HeadPrep::T(p)) => {
                if simd {
                    m.simd_rows(sc, p, y, r0, r1, s)
                } else {
                    let ys = std::slice::from_raw_parts_mut(y.add(r0), r1 - r0);
                    crate::kernels::scalar_q8_rows(*m, sc, p, ys, r0)
                }
            }
            _ => panic!("prep does not match head"),
        }
    }
}

/// Single-stage head: all logits.
pub fn head_matvec(h: &Head, p: &HeadPrep, y: &mut [f32], pool: &Pool, simd: bool) {
    assert_eq!(y.len(), h.rows());
    let yp = SyncPtr(y.as_mut_ptr());
    let s = simd_level();
    crate::pool::par_rows(pool, h.rows(), &|r0, r1| {
        let yp = yp;
        unsafe { h.rows_into(p, yp.0, r0, r1, s, simd) }
    });
}

#[derive(Clone, Copy)]
struct Cand(f32, u32);
impl PartialEq for Cand {
    fn eq(&self, o: &Self) -> bool {
        self.0.total_cmp(&o.0).is_eq()
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    // reversed: BinaryHeap becomes a min-heap on the logit (ties: larger index is "smaller")
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.total_cmp(&self.0).then(self.1.cmp(&o.1))
    }
}

/// Push y[r0..r1] into a size-k min-heap.
#[inline]
fn topk_scan(heap: &mut std::collections::BinaryHeap<Cand>, y: &[f32], r0: usize, k: usize) {
    for (i, &v) in y.iter().enumerate() {
        if heap.len() < k {
            heap.push(Cand(v, (r0 + i) as u32));
        } else if v > heap.peek().unwrap().0 {
            heap.pop();
            heap.push(Cand(v, (r0 + i) as u32));
        }
    }
}

/// Indices of the k largest values of y (descending), by partial selection (no full sort).
pub fn topk(y: &[f32], k: usize) -> Vec<u32> {
    let mut heap = std::collections::BinaryHeap::with_capacity(k + 1);
    topk_scan(&mut heap, y, 0, k);
    let mut v: Vec<Cand> = heap.into_vec();
    v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    v.into_iter().map(|c| c.1).collect()
}

/// Two-stage head. Screens all rows with `screen` (fused per-thread top-k on the freshly written logits),
/// then recomputes the top-k rows exactly with `q8`. y gets screened logits with the k entries replaced.
/// Returns the k indices sorted by rescored logit (descending), i.e. [0] is the argmax.
pub fn head_two_stage(screen: &Head, sp: &HeadPrep, q8: &Q8, qp: &crate::Q8Prep, k: usize, y: &mut [f32], pool: &Pool) -> Vec<u32> {
    let rows = screen.rows();
    assert_eq!(y.len(), rows);
    assert_eq!(q8.rows, rows);
    let k = k.clamp(1, rows);
    let s = simd_level();
    let yp = SyncPtr(y.as_mut_ptr());
    let n = pool.threads();
    let chunk = (rows / (n * 4)).clamp(64, 4096).next_multiple_of(8);
    let next = AtomicUsize::new(0);
    let all: Mutex<Vec<Cand>> = Mutex::new(Vec::with_capacity(n * k));
    pool.run(&|_tid| {
        let yp = yp;
        let mut heap = std::collections::BinaryHeap::with_capacity(k + 1);
        loop {
            let r0 = next.fetch_add(chunk, Relaxed);
            if r0 >= rows {
                break;
            }
            let r1 = (r0 + chunk).min(rows);
            unsafe {
                screen.rows_into(sp, yp.0, r0, r1, s, true);
                topk_scan(&mut heap, std::slice::from_raw_parts(yp.0.add(r0), r1 - r0), r0, k);
            }
        }
        all.lock().unwrap().extend(heap.into_vec());
    });
    let mut c = all.into_inner().unwrap();
    // global top-k among <= n*k candidates (Cand's Ord is reversed, so "smallest" = largest logit)
    if c.len() > k {
        c.select_nth_unstable(k - 1);
        c.truncate(k);
    }
    // rescore the k rows with q8
    let idx: Vec<u32> = c.iter().map(|c| c.1).collect();
    let nidx = idx.len();
    let nxt = AtomicUsize::new(0);
    let rescore = |_tid: usize| loop {
        let yp = yp;
        let i0 = nxt.fetch_add(16, Relaxed);
        if i0 >= nidx {
            break;
        }
        for &r in &idx[i0..(i0 + 16).min(nidx)] {
            let r = r as usize;
            unsafe { crate::kernels::q8_simd_rows(q8, &qp.xq, &qp.sx, yp.0, r, r + 1, s) };
        }
    };
    if nidx >= 128 {
        pool.run(&rescore);
    } else {
        rescore(0);
    }
    let mut out = idx;
    out.sort_by(|&a, &b| y[b as usize].total_cmp(&y[a as usize]).then(a.cmp(&b)));
    out
}
