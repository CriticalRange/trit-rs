//! Synthetic weights for benchmarks (kernel time does not depend on the values) and model shapes.

use crate::format::{G2Mat, U4_FLAG};

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn f32(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn normal(&mut self) -> f32 {
        let (a, b) = (self.f32().max(1e-7), self.f32());
        (-2.0 * a.ln()).sqrt() * (6.2831855 * b).cos()
    }
}

/// fp16 bits of a positive f32 (normal range only)
pub fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = (b >> 13) & 0x3ff;
    if e <= 0 {
        return s;
    }
    s | ((e as u16) << 10) | m as u16
}

/// Random G2 matrix: ternary codes with p0 ~ 0.45 zeros, `frac_u4` of the groups u4, alpha ~ 0.01.
pub fn g2(rows: usize, cols: usize, frac_u4: f64, seed: u64) -> G2Mat {
    let mut r = Rng::new(seed);
    let ng = rows * cols / 64;
    let mut codes = vec![0u8; rows * cols / 4];
    for b in codes.iter_mut() {
        let x = r.next();
        let mut v = 0u8;
        for k in 0..4 {
            let t = ((x >> (8 * k)) & 0xff) as u32;
            let c = if t < 115 { 1 } else if t < 185 { 0 } else { 2 };
            v |= c << (2 * k);
        }
        *b = v;
    }
    let mut scales = vec![0u16; ng];
    for (g, s) in scales.iter_mut().enumerate() {
        *s = f32_to_f16(0.005 + 0.01 * r.f32());
        if (r.next() % 1000) as f64 / 1000.0 < frac_u4 {
            *s |= U4_FLAG;
            for j in 0..16 {
                codes[g * 16 + j] = r.next() as u8;
            }
        }
    }
    G2Mat { rows, cols, codes, scales }
}

pub fn q4(rows: usize, cols: usize, seed: u64) -> trit::head::Q4 {
    let mut r = Rng::new(seed);
    let qs: Vec<u8> = (0..rows * cols / 2).map(|_| r.next() as u8).collect();
    let d: Vec<u16> = (0..rows * cols / 32).map(|_| f32_to_f16(0.002 + 0.002 * r.f32())).collect();
    trit::head::Q4::new(rows, cols, qs, d, None)
}
pub fn q8(rows: usize, cols: usize, seed: u64) -> trit::Q8 {
    let mut r = Rng::new(seed);
    let w: Vec<i8> = (0..rows * cols).map(|_| r.next() as i8).collect();
    let d: Vec<f32> = (0..rows * cols / 32).map(|_| 0.0002 + 0.0002 * r.f32()).collect();
    trit::Q8::new(rows, cols, w, d)
}
pub fn vec_normal(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.normal()).collect()
}

/// Qwen3-1.7B linear shapes per layer: (name, rows, cols)
pub const LAYER: [(&str, usize, usize); 7] = [
    ("q", 2048, 2048),
    ("k", 1024, 2048),
    ("v", 1024, 2048),
    ("o", 2048, 2048),
    ("gate", 6144, 2048),
    ("up", 6144, 2048),
    ("down", 2048, 6144),
];
pub const N_LAYERS: usize = 28;
pub const VOCAB: usize = 151936;
pub const D_MODEL: usize = 2048;
