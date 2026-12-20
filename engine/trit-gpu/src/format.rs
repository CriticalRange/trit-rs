//! GPU weight format "G2" and host-side reference math.
//!
//! G2 = the packing.py "2bit" code layout (row-major, byte i of a row = weights 4i..4i+3, 2 bits each, LSB first)
//! plus one fp16 scale per 64-weight group whose **sign bit is the group type**:
//!   * type 0, ternary: value = alpha * (c - 1),  c in {0,1,2}   (c = t + 1, exactly the trit-rs `TwoBit` codes)
//!   * type 1, u4     : value = alpha * (2c - 3), c in {0,1,2,3} (quantizers.py grid "u4" = s*{-3,-1,1,3})
//! A negative alpha is folded into the codes at repack time (c -> 2-c resp. 3-c), so alpha >= 0 always and the
//! sign bit is free. One 64-group = 16 bytes = one 128-bit load, which is what both the decode (dp4a) and the
//! Tensor Core kernels consume. 2.25 bpw incl. scales for every group type (trit5 would be 1.875 for ternary
//! groups but cannot hold u4 groups and costs a base-3 decode per byte; see README.md for the trade-off).
//!
//! Activation format: int8 per 64-group (s = amax/127, round half away from zero, as `trit::act::quantize`),
//! "P16"-permuted: inside each 16-chunk xp[16c + 4m + j] = x[16c + 4j + m].

use trit::formats::{f16_to_f32, BLOCK, GROUP};

#[derive(Clone)]
pub struct G2Mat {
    pub rows: usize,
    pub cols: usize,
    /// rows * cols / 4 bytes
    pub codes: Vec<u8>,
    /// rows * cols / 64 fp16 bits, sign bit = u4 group
    pub scales: Vec<u16>,
}

pub const U4_FLAG: u16 = 0x8000;

impl G2Mat {
    fn check(rows: usize, cols: usize) {
        assert!(rows > 0 && cols % BLOCK == 0, "cols must be a multiple of 256");
    }

    /// From integer values per weight (ternary groups in {-1,0,1}, u4 groups in {-3,-1,1,3}), fp16 alpha per group
    /// (any sign) and per-group u4 flags.
    pub fn from_values(rows: usize, cols: usize, vals: &[i8], alpha: &[u16], u4: &[bool]) -> G2Mat {
        Self::check(rows, cols);
        let ng = rows * cols / GROUP;
        assert_eq!(vals.len(), rows * cols);
        assert_eq!(alpha.len(), ng);
        assert_eq!(u4.len(), ng);
        let mut codes = vec![0u8; rows * cols / 4];
        let mut scales = vec![0u16; ng];
        for g in 0..ng {
            let neg = alpha[g] & 0x8000 != 0;
            for j in 0..GROUP {
                let i = g * GROUP + j;
                let v = if neg { -(vals[i] as i32) } else { vals[i] as i32 };
                let c = if u4[g] {
                    assert!(matches!(v, -3 | -1 | 1 | 3), "u4 value {v} at {i}");
                    (v + 3) / 2
                } else {
                    assert!((-1..=1).contains(&v), "ternary value {v} at {i}");
                    v + 1
                } as u8;
                codes[i / 4] |= c << (2 * (i % 4));
            }
            scales[g] = (alpha[g] & 0x7fff) | if u4[g] { U4_FLAG } else { 0 };
        }
        G2Mat { rows, cols, codes, scales }
    }

    /// All-ternary matrix from any trit-rs packed container (trit5 / 2bit / bitmap) and its fp16 scales.
    pub fn from_ternary<M: trit::Ternary + ?Sized>(m: &M, scales: &[u16]) -> G2Mat {
        let (rows, cols) = (m.rows(), m.cols());
        let mut vals = vec![0i8; rows * cols];
        let nb = cols / BLOCK;
        m.decode_rows(0, rows, &mut |r, b, t| {
            let o = (r * nb + b) * BLOCK;
            vals[o..o + BLOCK].copy_from_slice(t);
        });
        G2Mat::from_values(rows, cols, &vals, scales, &vec![false; scales.len()])
    }

    /// Fast path for `TwoBit`: the code bytes are already G2 (only negative scales need a code flip).
    pub fn from_twobit(m: &trit::TwoBit, scales: &[u16]) -> G2Mat {
        if scales.iter().any(|s| s & 0x8000 != 0) {
            return Self::from_ternary(m, scales);
        }
        G2Mat { rows: m.rows, cols: m.cols, codes: m.data.clone(), scales: scales.to_vec() }
    }

    pub fn ng(&self) -> usize {
        self.cols / GROUP
    }
    pub fn nbytes(&self) -> usize {
        self.codes.len() + 2 * self.scales.len()
    }
    pub fn code(&self, r: usize, c: usize) -> u8 {
        let i = r * self.cols + c;
        (self.codes[i / 4] >> (2 * (i % 4))) & 3
    }
    pub fn is_u4(&self, r: usize, g: usize) -> bool {
        self.scales[r * self.ng() + g] & U4_FLAG != 0
    }
    pub fn alpha(&self, r: usize, g: usize) -> f32 {
        f16_to_f32(self.scales[r * self.ng() + g] & 0x7fff)
    }
    /// integer value of weight (r, c) (before alpha)
    pub fn value(&self, r: usize, c: usize) -> i32 {
        let k = self.code(r, c) as i32;
        if self.is_u4(r, c / GROUP) {
            2 * k - 3
        } else {
            k - 1
        }
    }
    pub fn u4_fraction(&self) -> f64 {
        self.scales.iter().filter(|&&s| s & U4_FLAG != 0).count() as f64 / self.scales.len() as f64
    }
}

/// int8 activation, natural order (what the kernels compute before the P16 permutation).
pub struct HostAct {
    pub xq: Vec<i8>,
    pub sx: Vec<f32>,
    pub sumq: Vec<i32>,
}
pub fn quantize_host(x: &[f32], gs: usize) -> HostAct {
    let q = trit::act::quantize(x, gs);
    HostAct { xq: q.xq, sx: q.sx, sumq: q.sumq.iter().map(|&v| v as i32).collect() }
}

/// Reference with int8 activations: per group exact integer dot, alpha*s applied and summed in f64.
/// (The GPU kernels do the same integer math but accumulate in f32.)
pub fn ref_matvec_q(m: &G2Mat, a: &HostAct) -> Vec<f64> {
    let ng = m.ng();
    (0..m.rows)
        .map(|r| {
            let mut acc = 0f64;
            for g in 0..ng {
                let mut s = 0i64;
                for j in 0..GROUP {
                    let c = g * GROUP + j;
                    s += m.value(r, c) as i64 * a.xq[c] as i64;
                }
                acc += m.alpha(r, g) as f64 * a.sx[g] as f64 * s as f64;
            }
            acc
        })
        .collect()
}

/// f64 reference with f32 activations (no activation quantization).
pub fn ref_matvec_f(m: &G2Mat, x: &[f32]) -> Vec<f64> {
    let ng = m.ng();
    (0..m.rows)
        .map(|r| {
            let mut acc = 0f64;
            for g in 0..ng {
                let mut s = 0f64;
                for j in 0..GROUP {
                    let c = g * GROUP + j;
                    s += m.value(r, c) as f64 * x[c] as f64;
                }
                acc += m.alpha(r, g) as f64 * s;
            }
            acc
        })
        .collect()
}

/// Deterministic test helper: turn a fraction `frac` of the groups of an all-ternary matrix into u4 groups with
/// pseudo-random 4-level codes (xorshift, seeded), keeping the scale. Mirrors the real model's ~25% u4 groups.
pub fn with_random_u4(m: &G2Mat, frac: f64, seed: u64) -> G2Mat {
    let mut st = seed | 1;
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let mut out = m.clone();
    let ng = m.rows * m.ng();
    for g in 0..ng {
        if (rnd() % 1_000_000) as f64 / 1e6 < frac {
            out.scales[g] |= U4_FLAG;
            for j in 0..GROUP {
                let i = g * GROUP + j;
                let c = (rnd() & 3) as u8;
                out.codes[i / 4] = (out.codes[i / 4] & !(3 << (2 * (i % 4)))) | (c << (2 * (i % 4)));
            }
        }
    }
    out
}

/// ||a - b|| / ||b||
pub fn rel_l2(a: &[f32], b: &[f64]) -> f64 {
    trit::data::rel_l2(a, b)
}
/// max |a - b| / rms(b)
pub fn max_rel(a: &[f32], b: &[f64]) -> f64 {
    trit::data::max_rel(a, b)
}
