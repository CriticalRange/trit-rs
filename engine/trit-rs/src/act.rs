//! Activation preparation: int8 quantization of x and per-format permuted copies.
//!
//! x is quantized symmetrically per group of `gs` values: s_g = max|x|/127, q = round(x/s_g).
//! Ternary kernels use gs = 64 (= the weight scale group), so per row and group the kernel computes an exact
//! integer sum S_g = sum (t+1)*q and y = sum_g alpha_g*s_g*(S_g - sum q). The only approximation vs f32 is
//! the rounding of x to int8.
//!
//! The permuted copies put x in the order the packed codes come out of the in-register decoders, so the
//! weight decode never has to shuffle bytes. They are O(cols) and built once per input vector (q/k/v share
//! one, gate/up share one).

use crate::formats::{BLOCK, GROUP};

pub struct ActQ {
    pub xq: Vec<i8>,
    pub sx: Vec<f32>,
    /// sum of q over the group, as f32 (exact: |sum| <= 64*127)
    pub sumq: Vec<f32>,
}

pub fn quantize(x: &[f32], gs: usize) -> ActQ {
    assert!(x.len() % gs == 0);
    let ng = x.len() / gs;
    let mut xq = vec![0i8; x.len()];
    let mut sx = vec![0f32; ng];
    let mut sumq = vec![0f32; ng];
    for g in 0..ng {
        let xs = &x[g * gs..(g + 1) * gs];
        let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s = amax / 127.0;
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        let mut sum = 0i32;
        for (q, &v) in xq[g * gs..(g + 1) * gs].iter_mut().zip(xs) {
            let r = (v * inv).round().clamp(-127.0, 127.0) as i8;
            *q = r;
            sum += r as i32;
        }
        sx[g] = s;
        sumq[g] = sum as f32;
    }
    ActQ { xq, sx, sumq }
}

/// Prepared activation for the ternary kernels.
pub struct TPrep {
    pub cols: usize,
    pub q: ActQ,
    /// format-specific permuted int8 copy of q (empty for bitmap, which uses q.xq in natural order)
    pub perm: Vec<i8>,
}

/// trit5: per 256-block 25 vectors of 32 bytes.
/// Vector A = code bytes j = 0..31 of the block, vector B = bytes 20..51 (loaded at byte offset 20 so the
/// load never leaves the block; its first 12 lanes duplicate A and get x = 0).
/// Digits are extracted most-significant first (i = 0..4 -> digit k = 4-i, weight 5j+k).
/// A touches weight groups 0,1,2 -> slots i*3+g; B touches groups 2,3 -> slots 15 + i*2 + (g-2).
/// Each slot holds q[w] at lane p iff weight w of that lane lies in the slot's group, else 0, so one dpbusd
/// per slot yields per-group sums even though a dpbusd lane mixes 4 bytes = 20 weights.
pub const T5_SLOTS: usize = 25;

pub fn prep_trit5(x: &[f32]) -> TPrep {
    let q = quantize(x, GROUP);
    let nb = x.len() / BLOCK;
    let mut perm = vec![0i8; nb * T5_SLOTS * 32];
    for b in 0..nb {
        let xb = &q.xq[b * BLOCK..(b + 1) * BLOCK];
        let pb = &mut perm[b * T5_SLOTS * 32..(b + 1) * T5_SLOTS * 32];
        for i in 0..5 {
            let k = 4 - i;
            for p in 0..32 {
                // vector A
                let j = p;
                let w = 5 * j + k;
                if w < BLOCK {
                    let g = w / GROUP;
                    debug_assert!(g <= 2);
                    pb[(i * 3 + g) * 32 + p] = xb[w];
                }
                // vector B
                let j = 20 + p;
                let w = 5 * j + k;
                if j >= 32 && w < BLOCK {
                    let g = w / GROUP;
                    debug_assert!(g >= 2);
                    pb[(15 + i * 2 + (g - 2)) * 32 + p] = xb[w];
                }
            }
        }
    }
    TPrep { cols: x.len(), q, perm }
}

/// 2bit: per 128 weights (32 code bytes) four vectors; vector k lane i = weight 4i+k.
pub fn prep_2bit(x: &[f32]) -> TPrep {
    let q = quantize(x, GROUP);
    let mut perm = vec![0i8; x.len()];
    for c in 0..x.len() / 128 {
        for k in 0..4 {
            for i in 0..32 {
                perm[c * 128 + k * 32 + i] = q.xq[c * 128 + 4 * i + k];
            }
        }
    }
    TPrep { cols: x.len(), q, perm }
}

pub fn prep_bitmap(x: &[f32]) -> TPrep {
    TPrep { cols: x.len(), q: quantize(x, GROUP), perm: Vec::new() }
}
