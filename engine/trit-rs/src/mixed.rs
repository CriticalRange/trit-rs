//! `Mixed2`: the converter's adaptive grid (ternary `sym` groups + 4-level `u4` groups) in one 2-bit layout.
//!
//! Every 64-weight group g has a type bit t_g, an fp16 parameter theta_g and 2-bit level indices c in 0..3.
//! Both grids are affine in the code:  w = theta * (A[t] * c + B[t])
//!     sym {-a, 0, a}          : A = 1, B = -1   (codes 0..2)
//!     u4  s*{-3, -1, 1, 3}    : A = 2, B = -3   (codes 0..3)
//! so the int8-activation kernel is the `TwoBit` kernel with a per-group affine correction:
//!     y = sum_g theta_g * s_g * (A_g * S_g + B_g * sum(q_g)),   S_g = sum_j c_j q_j   (exact integer)
//! Codes use the `TwoBit` byte layout (byte i = weights 4i..4i+3, LSB first, row-major), so activations are
//! prepared with `act::prep_2bit`. Type bits: bit (r*G + g) of a little-endian bitmask; since G = cols/64 is a
//! multiple of 4, the 4 groups of a 256-block are one aligned nibble.
//! Storage: 2 + 16/64 + 1/64 = 2.266 bits/weight.
#![allow(clippy::missing_safety_doc)]

use crate::act::TPrep;
use crate::formats::{f16_to_f32, BLOCK, GROUP};
use crate::kernels::Simd;
use std::arch::x86_64::*;

#[derive(Clone)]
pub struct Mixed2 {
    pub rows: usize,
    pub cols: usize,
    /// 2-bit codes, rows*cols/4 bytes
    pub codes: Vec<u8>,
    /// fp16 theta per group (rows*cols/64)
    pub theta: Vec<u16>,
    /// type bitmask (rows*cols/64 bits)
    pub types: Vec<u8>,
    /// (A, B) per type
    pub aff: [(f32, f32); 2],
    /// per type-nibble: A for the 4 groups, B for the 4 groups
    lut_a: Vec<[f32; 4]>,
    lut_b: Vec<[f32; 4]>,
}

pub fn grid_affine(name: &str) -> Option<(f32, f32)> {
    match name {
        "sym" => Some((1.0, -1.0)),
        "u4" => Some((2.0, -3.0)),
        _ => None,
    }
}

impl Mixed2 {
    pub fn new(rows: usize, cols: usize, codes: Vec<u8>, theta: Vec<u16>, types: Vec<u8>, aff: [(f32, f32); 2]) -> Mixed2 {
        assert!(cols % BLOCK == 0, "cols must be a multiple of 256");
        assert_eq!(codes.len(), rows * cols / 4);
        let ng = rows * cols / GROUP;
        assert_eq!(theta.len(), ng);
        assert!(types.len() * 8 >= ng);
        let mut lut_a = vec![[0f32; 4]; 16];
        let mut lut_b = vec![[0f32; 4]; 16];
        for n in 0..16 {
            for g in 0..4 {
                let t = (n >> g) & 1;
                lut_a[n][g] = aff[t].0;
                lut_b[n][g] = aff[t].1;
            }
        }
        Mixed2 { rows, cols, codes, theta, types, aff, lut_a, lut_b }
    }
    pub fn nbytes(&self) -> usize {
        self.codes.len() + 2 * self.theta.len() + self.types.len()
    }
    #[inline]
    pub fn group_type(&self, gi: usize) -> usize {
        ((self.types[gi >> 3] >> (gi & 7)) & 1) as usize
    }
    #[inline]
    pub fn code(&self, r: usize, c: usize) -> u8 {
        let i = r * self.cols + c;
        (self.codes[i / 4] >> (2 * (i % 4))) & 3
    }
    pub fn dequant(&self, r: usize, c: usize) -> f32 {
        let gi = (r * self.cols + c) / GROUP;
        let (a, b) = self.aff[self.group_type(gi)];
        f16_to_f32(self.theta[gi]) * (a * self.code(r, c) as f32 + b)
    }
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        for (c, o) in out.iter_mut().enumerate() {
            *o = self.dequant(r, c);
        }
    }
    pub fn head_rows(&self, r: usize) -> Mixed2 {
        let ng = r * self.cols / GROUP;
        Mixed2::new(r, self.cols, self.codes[..r * self.cols / 4].to_vec(), self.theta[..ng].to_vec(), self.types[..ng.div_ceil(8)].to_vec(), self.aff)
    }

    pub unsafe fn rows_into(&self, p: &TPrep, y: *mut f32, r0: usize, r1: usize, s: Simd) {
        match s {
            Simd::Avx2Vnni => mixed2_rows_vnni(self, p, y, r0, r1),
            Simd::Avx2 => mixed2_rows_avx2(self, p, y, r0, r1),
            Simd::None => mixed2_scalar_rows(self, p, y, r0, r1),
        }
    }
}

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

#[inline(always)]
unsafe fn mixed2_rows<const V: bool>(m: &Mixed2, p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    let nb = m.cols / BLOCK;
    let ng = m.cols / GROUP;
    let m3 = _mm256_set1_epi8(3);
    let z = _mm256_setzero_si256();
    let idx = _mm256_setr_epi32(0, 0, 2, 2, 1, 1, 3, 3);
    let (perm, sx, sq) = (p.perm.as_ptr(), p.q.sx.as_ptr(), p.q.sumq.as_ptr());
    let (la, lb) = (m.lut_a.as_ptr() as *const f32, m.lut_b.as_ptr() as *const f32);
    for row in r0..r1 {
        let base = m.codes.as_ptr().add(row * nb * 64);
        let th = m.theta.as_ptr().add(row * ng);
        let tb = row * ng;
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
            // [g0,g0,g2,g2 | g1,g1,g3,g3]
            let hh = _mm256_hadd_epi32(acc[0], acc[1]);
            let gi = tb + blk * 4;
            let nib = ((*m.types.get_unchecked(gi >> 3) >> (gi & 7)) & 15) as usize;
            let d4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(th.add(blk * 4) as *const __m128i)), _mm_loadu_ps(sx.add(blk * 4)));
            let da = _mm_mul_ps(d4, _mm_loadu_ps(la.add(nib * 4)));
            let db = _mm_mul_ps(d4, _mm_loadu_ps(lb.add(nib * 4)));
            accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hh), _mm256_permutevar8x32_ps(_mm256_set_m128(da, da), idx), accf);
            corr = _mm_fmadd_ps(db, _mm_loadu_ps(sq.add(blk * 4)), corr);
        }
        let c = _mm_add_ps(corr, _mm_movehl_ps(corr, corr));
        *y.add(row) = hsum256(accf) + _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps(c, c, 1)));
    }
}
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn mixed2_rows_vnni(m: &Mixed2, p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    mixed2_rows::<true>(m, p, y, r0, r1)
}
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mixed2_rows_avx2(m: &Mixed2, p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    mixed2_rows::<false>(m, p, y, r0, r1)
}

/// Scalar int8-activation reference (same integer math).
pub unsafe fn mixed2_scalar_rows(m: &Mixed2, p: &TPrep, y: *mut f32, r0: usize, r1: usize) {
    let ng = m.cols / GROUP;
    for r in r0..r1 {
        let mut acc = 0f32;
        for g in 0..ng {
            let mut si = 0i32;
            for j in 0..GROUP {
                si += m.code(r, g * GROUP + j) as i32 * p.q.xq[g * GROUP + j] as i32;
            }
            let gi = r * ng + g;
            let (a, b) = m.aff[m.group_type(gi)];
            let d = f16_to_f32(m.theta[gi]) * p.q.sx[g];
            acc += d * (a * si as f32 + b * p.q.sumq[g]);
        }
        *y.add(r) = acc;
    }
}

/// f32 reference (dequantize, f64 accumulation) for tests.
pub fn mixed2_ref_f32(m: &Mixed2, x: &[f32], y: &mut [f32]) {
    let mut row = vec![0f32; m.cols];
    for r in 0..m.rows {
        m.dequant_row(r, &mut row);
        y[r] = row.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
    }
}
