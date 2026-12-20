//! Row kernels. Each format has
//!   * a scalar f32 reference (decode block -> t, sum t*x in f32 per group, alpha applied in f64),
//!   * a scalar int8-activation path (bit-identical integer math to the SIMD path),
//!   * an AVX2 path (+AVX-VNNI vpdpbusd when available, else vpmaddubsw+vpmaddwd) that decodes codes in
//!     registers and never materializes a dequantized row or block.
#![allow(clippy::missing_safety_doc)]

use crate::act::{TPrep, T5_SLOTS};
use crate::formats::*;
use std::arch::x86_64::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Simd {
    None,
    Avx2,
    Avx2Vnni,
}

pub fn simd_level() -> Simd {
    use std::sync::OnceLock;
    static L: OnceLock<Simd> = OnceLock::new();
    *L.get_or_init(|| {
        let base = is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("bmi2");
        if !base {
            Simd::None
        } else if is_x86_feature_detected!("avxvnni") && std::env::var_os("TRIT_NO_VNNI").is_none() {
            Simd::Avx2Vnni
        } else {
            Simd::Avx2
        }
    })
}

// ------------------------------------------------------------------------------------------ helpers
#[inline(always)]
unsafe fn dp<const V: bool>(acc: __m256i, a_u8: __m256i, b_i8: __m256i) -> __m256i {
    if V {
        _mm256_dpbusd_avx_epi32(acc, a_u8, b_i8)
    } else {
        // a <= 127 and |b| <= 127 in all our uses -> pair sums fit i16 without saturation
        _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(a_u8, b_i8), _mm256_set1_epi16(1)))
    }
}
#[inline(always)]
unsafe fn ld(p: *const i8, slot: usize) -> __m256i {
    _mm256_loadu_si256((p as *const __m256i).add(slot))
}
#[inline(always)]
unsafe fn hsum128(s: __m128) -> f32 {
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}
#[inline(always)]
unsafe fn hsum256(v: __m256) -> f32 {
    hsum128(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)))
}
/// 4 group accumulators -> [g0,g1,g2,g3 | g0,g1,g2,g3] partial sums (low/high 128-bit halves).
#[inline(always)]
unsafe fn reduce4(g0: __m256i, g1: __m256i, g2: __m256i, g3: __m256i) -> __m256i {
    _mm256_hadd_epi32(_mm256_hadd_epi32(g0, g1), _mm256_hadd_epi32(g2, g3))
}
/// alpha (4 fp16) * s_x (4 f32) for the 4 groups of a block
#[inline(always)]
unsafe fn block_d4(sc: *const u16, sx: *const f32) -> __m128 {
    _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(sc as *const __m128i)), _mm_loadu_ps(sx))
}

// ------------------------------------------------------------------------------------------ trit5
/// One base-3 digit, most significant remaining first: for r in [0, 3k), returns code floor(r/k) in {0,1,2}
/// and leaves r mod k. min_epu8(r, r-k) subtracts k iff r >= k (else r-k wraps above r);
/// cmpeq gives -1 where nothing was subtracted, so code = 2 + m1 + m2.
#[inline(always)]
unsafe fn t5_digit(r: &mut __m256i, k: __m256i, two: __m256i) -> __m256i {
    let r1 = _mm256_min_epu8(*r, _mm256_sub_epi8(*r, k));
    let m1 = _mm256_cmpeq_epi8(r1, *r);
    let r2 = _mm256_min_epu8(r1, _mm256_sub_epi8(r1, k));
    let m2 = _mm256_cmpeq_epi8(r2, r1);
    *r = r2;
    _mm256_add_epi8(_mm256_add_epi8(two, m1), m2)
}

#[inline(always)]
unsafe fn trit5_rows<const V: bool>(m: &Trit5, sc: &[u16], p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    let nb = m.cols / BLOCK;
    let ng = m.cols / GROUP;
    let ks = [_mm256_set1_epi8(81), _mm256_set1_epi8(27), _mm256_set1_epi8(9), _mm256_set1_epi8(3)];
    let two = _mm256_set1_epi8(2);
    let z = _mm256_setzero_si256();
    let perm = p.perm.as_ptr();
    let sx = p.q.sx.as_ptr();
    let sq = p.q.sumq.as_ptr();
    for row in r0..r1 {
        let base = m.data.as_ptr().add(row * nb * T5_BYTES);
        let scr = sc.as_ptr().add(row * ng);
        let mut accf = _mm256_setzero_ps();
        let mut corr = _mm_setzero_ps();
        for blk in 0..nb {
            let src = base.add(blk * T5_BYTES);
            let xb = perm.add(blk * T5_SLOTS * 32);
            // group 2 is touched by both vectors: two accumulators keep the vpdpbusd chains short
            let (mut g0, mut g1, mut g2, mut g2b, mut g3) = (z, z, z, z, z);
            let mut r = _mm256_loadu_si256(src as *const __m256i);
            for i in 0..5 {
                let c = if i < 4 { t5_digit(&mut r, ks[i], two) } else { r };
                g0 = dp::<V>(g0, c, ld(xb, i * 3));
                g1 = dp::<V>(g1, c, ld(xb, i * 3 + 1));
                g2 = dp::<V>(g2, c, ld(xb, i * 3 + 2));
            }
            let mut r = _mm256_loadu_si256(src.add(20) as *const __m256i);
            for i in 0..5 {
                let c = if i < 4 { t5_digit(&mut r, ks[i], two) } else { r };
                g2b = dp::<V>(g2b, c, ld(xb, 15 + i * 2));
                g3 = dp::<V>(g3, c, ld(xb, 15 + i * 2 + 1));
            }
            let h = reduce4(g0, g1, _mm256_add_epi32(g2, g2b), g3);
            let d4 = block_d4(scr.add(blk * 4), sx.add(blk * 4));
            accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(h), _mm256_set_m128(d4, d4), accf);
            corr = _mm_fmadd_ps(d4, _mm_loadu_ps(sq.add(blk * 4)), corr);
        }
        *y.add(row) = hsum256(accf) - hsum128(corr);
    }
}

#[target_feature(enable = "avx2,fma,f16c,bmi2,avxvnni")]
unsafe fn trit5_rows_vnni(m: &Trit5, sc: &[u16], p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    trit5_rows::<true>(m, sc, p, y, r0, r1)
}
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
unsafe fn trit5_rows_avx2(m: &Trit5, sc: &[u16], p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    trit5_rows::<false>(m, sc, p, y, r0, r1)
}

// ------------------------------------------------------------------------------------------ 2bit
#[inline(always)]
unsafe fn twobit_rows<const V: bool>(m: &TwoBit, sc: &[u16], p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    let nb = m.cols / BLOCK;
    let ng = m.cols / GROUP;
    let m3 = _mm256_set1_epi8(3);
    let z = _mm256_setzero_si256();
    let idx = _mm256_setr_epi32(0, 0, 2, 2, 1, 1, 3, 3);
    let perm = p.perm.as_ptr();
    let sx = p.q.sx.as_ptr();
    let sq = p.q.sumq.as_ptr();
    for row in r0..r1 {
        let base = m.data.as_ptr().add(row * nb * 64);
        let scr = sc.as_ptr().add(row * ng);
        let mut accf = _mm256_setzero_ps();
        let mut corr = _mm_setzero_ps();
        for blk in 0..nb {
            let mut acc = [z, z];
            for h in 0..2 {
                let v = _mm256_loadu_si256(base.add(blk * 64 + h * 32) as *const __m256i);
                let xb = perm.add(blk * 256 + h * 128);
                let mut a = dp::<V>(z, _mm256_and_si256(v, m3), ld(xb, 0));
                a = dp::<V>(a, _mm256_and_si256(_mm256_srli_epi16(v, 2), m3), ld(xb, 1));
                a = dp::<V>(a, _mm256_and_si256(_mm256_srli_epi16(v, 4), m3), ld(xb, 2));
                a = dp::<V>(a, _mm256_and_si256(_mm256_srli_epi16(v, 6), m3), ld(xb, 3));
                acc[h] = a;
            }
            // acc[0] lanes 0-3 = group 0, 4-7 = group 1; acc[1] = groups 2, 3
            let hh = _mm256_hadd_epi32(acc[0], acc[1]); // [g0,g0,g2,g2 | g1,g1,g3,g3]
            let d4 = block_d4(scr.add(blk * 4), sx.add(blk * 4));
            let dv = _mm256_permutevar8x32_ps(_mm256_set_m128(d4, d4), idx);
            accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hh), dv, accf);
            corr = _mm_fmadd_ps(d4, _mm_loadu_ps(sq.add(blk * 4)), corr);
        }
        *y.add(row) = hsum256(accf) - hsum128(corr);
    }
}

#[target_feature(enable = "avx2,fma,f16c,bmi2,avxvnni")]
unsafe fn twobit_rows_vnni(m: &TwoBit, sc: &[u16], p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    twobit_rows::<true>(m, sc, p, y, r0, r1)
}
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
unsafe fn twobit_rows_avx2(m: &TwoBit, sc: &[u16], p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    twobit_rows::<false>(m, sc, p, y, r0, r1)
}

// ------------------------------------------------------------------------------------------ bitmap
const fn bm_idx(h: usize) -> [u8; 32] {
    let mut a = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        let (l, p) = (i / 16, i % 16);
        a[i] = (4 * h + 2 * l + p / 8) as u8;
        i += 1;
    }
    a
}
const fn bm_sel() -> [u8; 32] {
    let mut a = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        a[i] = 0x80u8 >> (i % 8);
        i += 1;
    }
    a
}
static BM_IDX0: [u8; 32] = bm_idx(0);
static BM_IDX1: [u8; 32] = bm_idx(1);
static BM_SEL: [u8; 32] = bm_sel();

#[inline(always)]
unsafe fn bm_expand(v: __m256i, idx: __m256i, sel: __m256i) -> __m256i {
    _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(v, idx), sel), sel)
}

#[inline(always)]
unsafe fn bitmap_rows<const V: bool>(m: &Bitmap, sc: &[u16], p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    let nb = m.cols / BLOCK;
    let ng = m.cols / GROUP;
    let z = _mm256_setzero_si256();
    let one = _mm256_set1_epi8(1);
    let idx0 = _mm256_loadu_si256(BM_IDX0.as_ptr() as *const __m256i);
    let idx1 = _mm256_loadu_si256(BM_IDX1.as_ptr() as *const __m256i);
    let sel = _mm256_loadu_si256(BM_SEL.as_ptr() as *const __m256i);
    let xq = p.q.xq.as_ptr();
    let sx = p.q.sx.as_ptr();
    let sq = p.q.sumq.as_ptr();
    let signs = m.signs.as_ptr();
    let mut off = m.block_offset(r0 * nb);
    for row in r0..r1 {
        let bmr = m.bitmap.as_ptr().add(row * nb * 32);
        let scr = sc.as_ptr().add(row * ng);
        let mut accf = _mm256_setzero_ps();
        let mut corr = _mm_setzero_ps();
        for blk in 0..nb {
            let mut g = [z; 4];
            for (gi, acc) in g.iter_mut().enumerate() {
                let pb = bmr.add(blk * 32 + gi * 8);
                let p_le = (pb as *const u64).read_unaligned();
                let p_be = p_le.swap_bytes(); // weight i <-> bit 63-i
                let k = p_be.count_ones();
                let byte = off >> 3;
                let sh = (off & 7) as u32;
                let w = ((signs.add(byte) as *const u64).read_unaligned().swap_bytes() << sh)
                    | ((*signs.add(byte + 8) as u64) >> (8 - sh));
                // top k bits of the window (first sign at bit 63); k = 0 gives 0
                let src = (w >> 1) >> (63 - k);
                let n_le = _pdep_u64(src, p_be).swap_bytes();
                off += k as usize;
                let pv = _mm256_set1_epi64x(p_le as i64);
                let nv = _mm256_set1_epi64x(n_le as i64);
                let xg = xq.add(blk * BLOCK + gi * GROUP);
                for (h, ix) in [idx0, idx1].into_iter().enumerate() {
                    let pm = bm_expand(pv, ix, sel);
                    let nm = bm_expand(nv, ix, sel);
                    // code = 1 + t: absent 1, +1 -> 2, -1 -> 0
                    let c = _mm256_add_epi8(_mm256_add_epi8(_mm256_sub_epi8(one, pm), nm), nm);
                    *acc = dp::<V>(*acc, c, ld(xg, h));
                }
            }
            let hh = reduce4(g[0], g[1], g[2], g[3]);
            let d4 = block_d4(scr.add(blk * 4), sx.add(blk * 4));
            accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hh), _mm256_set_m128(d4, d4), accf);
            corr = _mm_fmadd_ps(d4, _mm_loadu_ps(sq.add(blk * 4)), corr);
        }
        *y.add(row) = hsum256(accf) - hsum128(corr);
    }
}

#[target_feature(enable = "avx2,fma,f16c,bmi2,avxvnni")]
unsafe fn bitmap_rows_vnni(m: &Bitmap, sc: &[u16], p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    bitmap_rows::<true>(m, sc, p, y, r0, r1)
}
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
unsafe fn bitmap_rows_avx2(m: &Bitmap, sc: &[u16], p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    bitmap_rows::<false>(m, sc, p, y, r0, r1)
}

// ------------------------------------------------------------------------------------------ trait
/// A packed ternary matrix with per-64-group fp16 scales.
pub trait Ternary: Sync {
    fn rows(&self) -> usize;
    fn cols(&self) -> usize;
    /// packed code bytes (incl. index overhead), excluding scales
    fn code_bytes(&self) -> usize;
    fn prepare(&self, x: &[f32]) -> TPrep;
    /// Scalar decode of rows r0..r1, calling f(row, block_in_row, codes).
    fn decode_rows(&self, r0: usize, r1: usize, f: &mut dyn FnMut(usize, usize, &[i8; BLOCK]));
    unsafe fn simd_rows(&self, sc: &[u16], p: &TPrep, y: *mut f32, r0: usize, r1: usize, s: Simd);
}

impl Ternary for Trit5 {
    fn rows(&self) -> usize {
        self.rows
    }
    fn cols(&self) -> usize {
        self.cols
    }
    fn code_bytes(&self) -> usize {
        self.nbytes()
    }
    fn prepare(&self, x: &[f32]) -> TPrep {
        crate::act::prep_trit5(x)
    }
    fn decode_rows(&self, r0: usize, r1: usize, f: &mut dyn FnMut(usize, usize, &[i8; BLOCK])) {
        let nb = self.cols / BLOCK;
        let mut t = [0i8; BLOCK];
        for r in r0..r1 {
            for b in 0..nb {
                self.decode_block(r * nb + b, &mut t);
                f(r, b, &t);
            }
        }
    }
    unsafe fn simd_rows(&self, sc: &[u16], p: &TPrep, y: *mut f32, r0: usize, r1: usize, s: Simd) {
        match s {
            Simd::Avx2Vnni => trit5_rows_vnni(self, sc, p, y, r0, r1),
            Simd::Avx2 => trit5_rows_avx2(self, sc, p, y, r0, r1),
            Simd::None => panic!("no AVX2"),
        }
    }
}

impl Ternary for TwoBit {
    fn rows(&self) -> usize {
        self.rows
    }
    fn cols(&self) -> usize {
        self.cols
    }
    fn code_bytes(&self) -> usize {
        self.nbytes()
    }
    fn prepare(&self, x: &[f32]) -> TPrep {
        crate::act::prep_2bit(x)
    }
    fn decode_rows(&self, r0: usize, r1: usize, f: &mut dyn FnMut(usize, usize, &[i8; BLOCK])) {
        let nb = self.cols / BLOCK;
        let mut t = [0i8; BLOCK];
        for r in r0..r1 {
            for b in 0..nb {
                self.decode_block(r * nb + b, &mut t);
                f(r, b, &t);
            }
        }
    }
    unsafe fn simd_rows(&self, sc: &[u16], p: &TPrep, y: *mut f32, r0: usize, r1: usize, s: Simd) {
        match s {
            Simd::Avx2Vnni => twobit_rows_vnni(self, sc, p, y, r0, r1),
            Simd::Avx2 => twobit_rows_avx2(self, sc, p, y, r0, r1),
            Simd::None => panic!("no AVX2"),
        }
    }
}

impl Ternary for Bitmap {
    fn rows(&self) -> usize {
        self.rows
    }
    fn cols(&self) -> usize {
        self.cols
    }
    fn code_bytes(&self) -> usize {
        self.nbytes()
    }
    fn prepare(&self, x: &[f32]) -> TPrep {
        crate::act::prep_bitmap(x)
    }
    fn decode_rows(&self, r0: usize, r1: usize, f: &mut dyn FnMut(usize, usize, &[i8; BLOCK])) {
        let nb = self.cols / BLOCK;
        let mut t = [0i8; BLOCK];
        let mut off = self.block_offset(r0 * nb);
        for r in r0..r1 {
            for b in 0..nb {
                self.decode_block(r * nb + b, &mut off, &mut t);
                f(r, b, &t);
            }
        }
    }
    unsafe fn simd_rows(&self, sc: &[u16], p: &TPrep, y: *mut f32, r0: usize, r1: usize, s: Simd) {
        match s {
            Simd::Avx2Vnni => bitmap_rows_vnni(self, sc, p, y, r0, r1),
            Simd::Avx2 => bitmap_rows_avx2(self, sc, p, y, r0, r1),
            Simd::None => panic!("no AVX2"),
        }
    }
}

/// Scalar reference with f32 activations: per group sum t*x in f32, alpha applied and summed in f64.
pub fn scalar_f32_rows<M: Ternary + ?Sized>(m: &M, sc: &[u16], x: &[f32], y: &mut [f32], r0: usize) {
    let ng = m.cols() / GROUP;
    let nb = m.cols() / BLOCK;
    let r1 = r0 + y.len();
    let mut acc = 0f64;
    m.decode_rows(r0, r1, &mut |r, b, t| {
        if b == 0 {
            acc = 0.0;
        }
        for g in 0..4 {
            let col = b * BLOCK + g * GROUP;
            let mut s = 0f32;
            for j in 0..GROUP {
                s += t[g * GROUP + j] as f32 * x[col + j];
            }
            acc += f16_to_f32(sc[r * ng + col / GROUP]) as f64 * s as f64;
        }
        if b == nb - 1 {
            y[r - r0] = acc as f32;
        }
    });
}

/// Scalar int8-activation path: same integer math as the SIMD kernels.
pub fn scalar_q8_rows<M: Ternary + ?Sized>(m: &M, sc: &[u16], p: &TPrep, y: &mut [f32], r0: usize) {
    let ng = m.cols() / GROUP;
    let nb = m.cols() / BLOCK;
    let r1 = r0 + y.len();
    let mut acc = 0f32;
    m.decode_rows(r0, r1, &mut |r, b, t| {
        if b == 0 {
            acc = 0.0;
        }
        for g in 0..4 {
            let col = b * BLOCK + g * GROUP;
            let mut s = 0i32;
            for j in 0..GROUP {
                s += t[g * GROUP + j] as i32 * p.q.xq[col + j] as i32;
            }
            acc += f16_to_f32(sc[r * ng + col / GROUP]) * p.q.sx[col / GROUP] * s as f32;
        }
        if b == nb - 1 {
            y[r - r0] = acc;
        }
    });
}

// ------------------------------------------------------------------------------------------ Q8 baseline
/// Q8_0 x Q8_0 like llama.cpp: x quantized to int8 per 32; |w| (u8) . sign(x, w) (s8) with vpdpbusd.
#[inline(always)]
unsafe fn q8_rows<const V: bool>(m: &Q8, xq: &[i8], sx: &[f32], y: *mut f32, r0: usize, r1: usize) {
    let nb = m.cols / BLOCK;
    let z = _mm256_setzero_si256();
    for row in r0..r1 {
        let w = m.w.as_ptr().add(row * m.cols);
        let d = m.d.as_ptr().add(row * m.cols / 32);
        let mut accf = _mm256_setzero_ps();
        for blk in 0..nb {
            let mut a = [z; 8];
            for (s, acc) in a.iter_mut().enumerate() {
                let wv = _mm256_loadu_si256(w.add(blk * 256 + s * 32) as *const __m256i);
                let xv = _mm256_loadu_si256(xq.as_ptr().add(blk * 256 + s * 32) as *const __m256i);
                *acc = dp::<V>(z, _mm256_sign_epi8(wv, wv), _mm256_sign_epi8(xv, wv));
            }
            let t0 = _mm256_hadd_epi32(a[0], a[1]);
            let t1 = _mm256_hadd_epi32(a[2], a[3]);
            let t2 = _mm256_hadd_epi32(a[4], a[5]);
            let t3 = _mm256_hadd_epi32(a[6], a[7]);
            let u0 = _mm256_hadd_epi32(t0, t1);
            let u1 = _mm256_hadd_epi32(t2, t3);
            let v = _mm256_add_epi32(_mm256_permute2x128_si256(u0, u1, 0x20), _mm256_permute2x128_si256(u0, u1, 0x31));
            let sv = _mm256_mul_ps(_mm256_loadu_ps(d.add(blk * 8)), _mm256_loadu_ps(sx.as_ptr().add(blk * 8)));
            accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), sv, accf);
        }
        *y.add(row) = hsum256(accf);
    }
}
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn q8_rows_vnni(m: &Q8, xq: &[i8], sx: &[f32], y: *mut f32, r0: usize, r1: usize) {
    q8_rows::<true>(m, xq, sx, y, r0, r1)
}
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8_rows_avx2(m: &Q8, xq: &[i8], sx: &[f32], y: *mut f32, r0: usize, r1: usize) {
    q8_rows::<false>(m, xq, sx, y, r0, r1)
}
pub unsafe fn q8_simd_rows(m: &Q8, xq: &[i8], sx: &[f32], y: *mut f32, r0: usize, r1: usize, s: Simd) {
    match s {
        Simd::Avx2Vnni => q8_rows_vnni(m, xq, sx, y, r0, r1),
        Simd::Avx2 => q8_rows_avx2(m, xq, sx, y, r0, r1),
        Simd::None => q8_scalar_rows(m, xq, sx, y, r0, r1),
    }
}
pub unsafe fn q8_scalar_rows(m: &Q8, xq: &[i8], sx: &[f32], y: *mut f32, r0: usize, r1: usize) {
    for row in r0..r1 {
        let mut acc = 0f32;
        for b in 0..m.cols / 32 {
            let mut s = 0i32;
            for j in 0..32 {
                s += m.w[row * m.cols + b * 32 + j] as i32 * xq[b * 32 + j] as i32;
            }
            acc += m.d[row * m.cols / 32 + b] * sx[b] * s as f32;
        }
        *y.add(row) = acc;
    }
}

// ------------------------------------------------------------------------------------------ f32 baseline
#[target_feature(enable = "avx2,fma")]
unsafe fn f32_rows_avx2(m: &F32Mat, x: &[f32], y: *mut f32, r0: usize, r1: usize) {
    for row in r0..r1 {
        let w = m.w.as_ptr().add(row * m.cols);
        let mut a = [_mm256_setzero_ps(); 4];
        let mut c = 0;
        while c < m.cols {
            for (u, acc) in a.iter_mut().enumerate() {
                *acc = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(c + 8 * u)), _mm256_loadu_ps(x.as_ptr().add(c + 8 * u)), *acc);
            }
            c += 32;
        }
        *y.add(row) = hsum256(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
    }
}
pub unsafe fn f32_simd_rows(m: &F32Mat, x: &[f32], y: *mut f32, r0: usize, r1: usize, s: Simd) {
    if s == Simd::None {
        f32_scalar_rows(m, x, y, r0, r1)
    } else {
        f32_rows_avx2(m, x, y, r0, r1)
    }
}
pub unsafe fn f32_scalar_rows(m: &F32Mat, x: &[f32], y: *mut f32, r0: usize, r1: usize) {
    for row in r0..r1 {
        let mut acc = 0f32;
        for c in 0..m.cols {
            acc += m.w[row * m.cols + c] * x[c];
        }
        *y.add(row) = acc;
    }
}
