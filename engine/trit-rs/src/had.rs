//! QuaRot-style online Hadamard on the ffn_down input (spec: converter/pipeline/had_down.py).
//!
//! The converter quantizes W' = W_down Hd with Hd = (H12 kron H512) diag(s) / sqrt(6144); the engine computes
//! the row vector u Hd (= (Hd^T u)^T) for the 6144-dim SwiGLU output u before the ffn_down matvec:
//! view u as (12, 512) row-major, apply H12^T along axis 0 (out[i'] = sum_i H12[i][i'] u[i]), a fast
//! Walsh-Hadamard transform (Sylvester H512) along axis 1, then multiply by s / sqrt(6144).
//! Cost: 144 FMAs per 8 columns for the H12 mix + 9 FWHT stages; ~24 KB working set, stays in L1.

use std::arch::x86_64::*;

pub const N: usize = 6144;
const R: usize = 12;
const C: usize = 512;

/// Paley-I Hadamard of order 12 (q = 11), same construction as had_down.paley12().
pub fn paley12() -> [[i8; 12]; 12] {
    let q = 11i32;
    let res: Vec<i32> = (1..q).map(|x| (x * x) % q).collect();
    let chi = |a: i32| {
        let a = a.rem_euclid(q);
        if a == 0 {
            0
        } else if res.contains(&a) {
            1
        } else {
            -1
        }
    };
    let mut h = [[0i8; 12]; 12];
    for j in 1..12 {
        h[0][j] = 1;
        h[j][0] = -1;
    }
    for i in 0..11 {
        for j in 0..11 {
            h[i + 1][j + 1] = chi(j as i32 - i as i32) as i8;
        }
    }
    for (i, row) in h.iter_mut().enumerate() {
        row[i] += 1;
    }
    h
}

pub struct HadDown {
    pub h12: [[i8; 12]; 12],
    /// s / sqrt(6144)
    ss: Vec<f32>,
    /// broadcast vectors of H12[i][i'] (index [i'][i]) for the AVX2 mix
    hb: Vec<[f32; 8]>,
}

impl HadDown {
    /// `signs`: the +-1 vector s (from the converter / model file).
    pub fn new(signs: &[i8]) -> HadDown {
        assert_eq!(signs.len(), N);
        assert!(signs.iter().all(|&v| v == 1 || v == -1));
        let h12 = paley12();
        let sc = 1.0 / (N as f64).sqrt();
        let ss = signs.iter().map(|&v| (v as f64 * sc) as f32).collect();
        let mut hb = Vec::with_capacity(R * R);
        for ip in 0..R {
            for i in 0..R {
                hb.push([h12[i][ip] as f32; 8]);
            }
        }
        HadDown { h12, ss, hb }
    }

    /// In-place u <- u Hd, best available path.
    pub fn transform(&self, u: &mut [f32]) {
        assert_eq!(u.len(), N);
        if crate::simd_level() != crate::Simd::None {
            unsafe { self.transform_avx2(u) }
        } else {
            self.transform_scalar(u)
        }
    }

    /// Scalar reference (f32 arithmetic, same operation order as the AVX2 path up to FWHT stage order).
    pub fn transform_scalar(&self, u: &mut [f32]) {
        assert_eq!(u.len(), N);
        let mut t = [0f32; R];
        for j in 0..C {
            for (ip, o) in t.iter_mut().enumerate() {
                *o = (0..R).map(|i| self.h12[i][ip] as f32 * u[i * C + j]).sum();
            }
            for (i, &v) in t.iter().enumerate() {
                u[i * C + j] = v;
            }
        }
        for row in u.chunks_exact_mut(C) {
            let mut h = 1;
            while h < C {
                for i in (0..C).step_by(2 * h) {
                    for j in i..i + h {
                        let (a, b) = (row[j], row[j + h]);
                        row[j] = a + b;
                        row[j + h] = a - b;
                    }
                }
                h *= 2;
            }
        }
        for (v, s) in u.iter_mut().zip(&self.ss) {
            *v *= s;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn transform_avx2(&self, u: &mut [f32]) {
        assert_eq!(u.len(), N);
        let p = u.as_mut_ptr();
        let hb = self.hb.as_ptr() as *const f32;
        // 1. H12^T mix along the 12-axis, 8 columns at a time
        for jc in (0..C).step_by(8) {
            let mut v = [_mm256_setzero_ps(); R];
            for (i, vi) in v.iter_mut().enumerate() {
                *vi = _mm256_loadu_ps(p.add(i * C + jc));
            }
            for ip in 0..R {
                let mut acc = _mm256_mul_ps(v[0], _mm256_loadu_ps(hb.add((ip * R) * 8)));
                for (i, vi) in v.iter().enumerate().skip(1) {
                    acc = _mm256_fmadd_ps(*vi, _mm256_loadu_ps(hb.add((ip * R + i) * 8)), acc);
                }
                _mm256_storeu_ps(p.add(ip * C + jc), acc);
            }
        }
        // 2. FWHT-512 per row: cross-vector stages h = 256..8
        for r in 0..R {
            let row = p.add(r * C);
            // radix-4 passes: stages (256,128), (64,32), (16,8) -> 3 passes over the row instead of 6
            let mut h = C / 2;
            while h >= 16 {
                let q = h / 2;
                for i in (0..C).step_by(2 * h) {
                    for j in (i..i + q).step_by(8) {
                        let a = _mm256_loadu_ps(row.add(j));
                        let b = _mm256_loadu_ps(row.add(j + q));
                        let c = _mm256_loadu_ps(row.add(j + h));
                        let d = _mm256_loadu_ps(row.add(j + h + q));
                        let (s0, s1, s2, s3) = (_mm256_add_ps(a, c), _mm256_sub_ps(a, c), _mm256_add_ps(b, d), _mm256_sub_ps(b, d));
                        _mm256_storeu_ps(row.add(j), _mm256_add_ps(s0, s2));
                        _mm256_storeu_ps(row.add(j + q), _mm256_sub_ps(s0, s2));
                        _mm256_storeu_ps(row.add(j + h), _mm256_add_ps(s1, s3));
                        _mm256_storeu_ps(row.add(j + h + q), _mm256_sub_ps(s1, s3));
                    }
                }
                h /= 4;
            }
            debug_assert_eq!(h, 4);
            // in-vector stages h = 4, 2, 1, fused with the s/sqrt(N) multiply
            let ss = self.ss.as_ptr().add(r * C);
            for j in (0..C).step_by(8) {
                let mut v = _mm256_loadu_ps(row.add(j));
                let sw = _mm256_permute2f128_ps(v, v, 1);
                v = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xF0);
                let sw = _mm256_permute_ps(v, 0b01_00_11_10);
                v = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0b1100_1100);
                let sw = _mm256_permute_ps(v, 0b10_11_00_01);
                v = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0b1010_1010);
                _mm256_storeu_ps(row.add(j), _mm256_mul_ps(v, _mm256_loadu_ps(ss.add(j))));
            }
        }
    }
}

/// General online Hadamard of the gemma4 `.trit` files (FORMAT.md "mixed2 with online Hadamard"):
/// x <- x Hn, Hn = B diag(s) / sqrt(n), B = P12 (x) Sylvester(n/12) ("paley12xsylvester") or Sylvester(n)
/// ("sylvester"). Row-vector view X (12, n/12): x B = vec(P12^T X S). Same math as `HadDown` (n = 6144).
#[derive(Clone)]
pub struct Had {
    pub n: usize,
    pub paley: bool,
    /// row length of the Sylvester part (n/12 or n)
    pub m: usize,
    pub signs: Vec<i8>,
    ss: Vec<f32>,
    h12: [[i8; 12]; 12],
}

impl Had {
    pub fn new(n: usize, kind: &str, signs: &[i8]) -> Result<Had, String> {
        if signs.len() != n || !signs.iter().all(|&v| v == 1 || v == -1) {
            return Err(format!("hadamard {n}: bad sign vector"));
        }
        let (paley, m) = match kind {
            "paley12xsylvester" if n % 12 == 0 => (true, n / 12),
            "sylvester" => (false, n),
            _ => return Err(format!("hadamard kind {kind} / n {n} not supported")),
        };
        if !m.is_power_of_two() {
            return Err(format!("hadamard {n} ({kind}): Sylvester part {m} is not a power of two"));
        }
        let sc = 1.0 / (n as f64).sqrt();
        let ss = signs.iter().map(|&v| (v as f64 * sc) as f32).collect();
        Ok(Had { n, paley, m, signs: signs.to_vec(), ss, h12: paley12() })
    }

    pub fn kind(&self) -> &'static str {
        if self.paley {
            "paley12xsylvester"
        } else {
            "sylvester"
        }
    }

    /// In place x <- x Hn (x.len() == n).
    pub fn transform(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.n);
        let m = self.m;
        if self.paley {
            let mut t = vec![0f32; self.n];
            for ip in 0..R {
                let o = &mut t[ip * m..(ip + 1) * m];
                for i in 0..R {
                    let src = &x[i * m..(i + 1) * m];
                    if self.h12[i][ip] > 0 {
                        o.iter_mut().zip(src).for_each(|(a, b)| *a += b);
                    } else {
                        o.iter_mut().zip(src).for_each(|(a, b)| *a -= b);
                    }
                }
            }
            x.copy_from_slice(&t);
        }
        for row in x.chunks_exact_mut(m) {
            fwht(row);
        }
        for (v, s) in x.iter_mut().zip(&self.ss) {
            *v *= s;
        }
    }
}

/// In-place unnormalized fast Walsh-Hadamard transform (Sylvester order), len a power of two.
pub fn fwht(row: &mut [f32]) {
    let n = row.len();
    let mut h = 1;
    while h < n {
        for blk in row.chunks_exact_mut(2 * h) {
            let (a, b) = blk.split_at_mut(h);
            for (x, y) in a.iter_mut().zip(b.iter_mut()) {
                let (p, q) = (*x, *y);
                *x = p + q;
                *y = p - q;
            }
        }
        h *= 2;
    }
}
