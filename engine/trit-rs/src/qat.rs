//! Google QAT ("gemma" quant_method) matrices, FORMAT.md "QAT tensors": int2 / int4 / int8 weights (source byte
//! layout), one f32 scale per row, static int8 activation rounding before (`s_in`) and after (`s_out`) the product
//! as transformers' `apply_srq` (scale 0 = no rounding).

use crate::pool::{Pool, SyncPtr};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub struct QatMat {
    pub bits: u32,
    pub rows: usize,
    pub cols: usize,
    /// rows * cols * bits / 8 bytes, little-end first (weight j in the low bits)
    pub w: Vec<u8>,
    pub scale: Vec<f32>,
    pub s_in: f32,
    pub s_out: f32,
}

/// round(x / s) clamped to int8, times s (s = 0: unchanged)
#[inline]
pub fn srq(x: f32, s: f32) -> f32 {
    if s == 0.0 {
        x
    } else {
        (x / s).round_ties_even().clamp(-128.0, 127.0) * s
    }
}

impl QatMat {
    pub fn new(bits: u32, rows: usize, cols: usize, w: Vec<u8>, scale: Vec<f32>, s_in: f32, s_out: f32) -> Result<QatMat, String> {
        if !matches!(bits, 2 | 4 | 8) || cols % 64 != 0 || w.len() != rows * cols * bits as usize / 8 || scale.len() != rows {
            return Err(format!("qat matrix {rows}x{cols} at {bits} bits: unexpected sizes"));
        }
        Ok(QatMat { bits, rows, cols, w, scale, s_in, s_out })
    }
    pub fn nbytes(&self) -> usize {
        self.w.len() + 4 * self.scale.len()
    }
    /// integer weights of row r
    pub fn unpack_row(&self, r: usize, out: &mut [i8]) {
        let rb = self.cols * self.bits as usize / 8;
        let row = &self.w[r * rb..(r + 1) * rb];
        match self.bits {
            2 => {
                for (o, &b) in out.chunks_exact_mut(4).zip(row) {
                    for (i, v) in o.iter_mut().enumerate() {
                        *v = ((b >> (2 * i)) & 3) as i8 - 2;
                    }
                }
            }
            4 => {
                for (o, &b) in out.chunks_exact_mut(2).zip(row) {
                    o[0] = (b & 15) as i8 - 8;
                    o[1] = (b >> 4) as i8 - 8;
                }
            }
            _ => out.iter_mut().zip(row).for_each(|(o, &b)| *o = b as i8),
        }
    }
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        let mut w = vec![0i8; self.cols];
        self.unpack_row(r, &mut w);
        out.iter_mut().zip(&w).for_each(|(o, &v)| *o = v as f32 * self.scale[r]);
    }
    /// y (n x rows) = srq_out(srq_in(x) @ W^T); x is n x cols
    pub fn matmul(&self, pool: &Pool, x: &[f32], n: usize, y: &mut [f32]) {
        let (rows, cols) = (self.rows, self.cols);
        assert!(x.len() == n * cols && y.len() == n * rows);
        // integer activations (s_in != 0): the dot product is exact
        let q: Vec<i16> = if self.s_in == 0.0 { Vec::new() } else { x.iter().map(|&v| (v / self.s_in).round_ties_even().clamp(-128.0, 127.0) as i16).collect() };
        let yp = SyncPtr(y.as_mut_ptr());
        let next = AtomicUsize::new(0);
        pool.run(&|_| {
            let yp = yp;
            let mut w = vec![0i8; cols];
            loop {
                let r0 = next.fetch_add(64, Relaxed);
                if r0 >= rows {
                    break;
                }
                for r in r0..(r0 + 64).min(rows) {
                    self.unpack_row(r, &mut w);
                    for t in 0..n {
                        let v = if self.s_in != 0.0 {
                            let s: i32 = w.iter().zip(&q[t * cols..(t + 1) * cols]).map(|(&a, &b)| (a as i16 * b) as i32).sum();
                            self.scale[r] * self.s_in * s as f32
                        } else {
                            let mut acc = [0f32; 16];
                            for (a, b) in w.chunks_exact(16).zip(x[t * cols..(t + 1) * cols].chunks_exact(16)) {
                                for i in 0..16 {
                                    acc[i] += a[i] as f32 * b[i];
                                }
                            }
                            self.scale[r] * acc.iter().sum::<f32>()
                        };
                        unsafe { *yp.0.add(t * rows + r) = srq(v, self.s_out) };
                    }
                }
            }
        });
    }
}
