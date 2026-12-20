//! Packed matrix containers. Byte layouts are exactly those of converter/pipeline/packing.py:
//! rows padded to a multiple of 256 columns, flattened row-major, 256-weight blocks never straddle rows.
//! (This crate requires cols % 256 == 0, true for every Qwen3-1.7B linear.)
//!
//! - trit5 : 52 bytes / block; byte j holds weights 5j..5j+4 as base-3 digits (weight 5j+k = digit k,
//!           least significant first), code = t+1; the 4 trailing pad trits of byte 51 are 0.
//! - 2bit  : byte i holds weights 4i..4i+3 at bits (0-1, 2-3, 4-5, 6-7), code = t+1.
//! - bitmap: presence bitmap (32 B/block, MSB-first: weight i <-> byte i/8 bit 7-i%8), a global sign bit
//!           stream (one bit per nonzero, row-major, MSB-first, 1 = negative) and a u32 sign-bit offset for
//!           the first block of every superblock of `sb` blocks.
//! Scales: fp16 alpha per 64-column group, (rows, cols/64), passed separately as raw u16 bits.

pub const BLOCK: usize = 256;
pub const GROUP: usize = 64;
pub const T5_BYTES: usize = 52;

#[derive(Clone)]
pub struct Trit5 {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
}
#[derive(Clone)]
pub struct TwoBit {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
}
#[derive(Clone)]
pub struct Bitmap {
    pub rows: usize,
    pub cols: usize,
    pub sb: usize,
    pub bitmap: Vec<u8>,
    /// sign stream; the container keeps >= 16 zero bytes of tail padding so 9-byte window reads are safe
    pub signs: Vec<u8>,
    pub sb_off: Vec<u32>,
}
/// Q8_0-like baseline: int8 weights, one f32 scale per 32 weights.
#[derive(Clone)]
pub struct Q8 {
    pub rows: usize,
    pub cols: usize,
    pub w: Vec<i8>,
    pub d: Vec<f32>,
}
#[derive(Clone)]
pub struct F32Mat {
    pub rows: usize,
    pub cols: usize,
    pub w: Vec<f32>,
}

fn check_shape(rows: usize, cols: usize) {
    assert!(rows > 0 && cols > 0 && cols % BLOCK == 0, "cols must be a multiple of 256 (got {cols})");
}

impl Trit5 {
    pub fn new(rows: usize, cols: usize, data: Vec<u8>) -> Self {
        check_shape(rows, cols);
        assert_eq!(data.len(), rows * cols / BLOCK * T5_BYTES);
        Trit5 { rows, cols, data }
    }
    pub fn nbytes(&self) -> usize {
        self.data.len()
    }
    pub fn head_rows(&self, r: usize) -> Self {
        Trit5::new(r, self.cols, self.data[..r * self.cols / BLOCK * T5_BYTES].to_vec())
    }
    /// Scalar decode of block `b` (global block index) to t in {-1,0,1}.
    pub fn decode_block(&self, b: usize, out: &mut [i8; BLOCK]) {
        let d = &self.data[b * T5_BYTES..(b + 1) * T5_BYTES];
        for j in 0..T5_BYTES {
            let mut v = d[j];
            for k in 0..5 {
                let w = 5 * j + k;
                if w < BLOCK {
                    out[w] = (v % 3) as i8 - 1;
                }
                v /= 3;
            }
        }
    }
}

impl TwoBit {
    pub fn new(rows: usize, cols: usize, data: Vec<u8>) -> Self {
        check_shape(rows, cols);
        assert_eq!(data.len(), rows * cols / 4);
        TwoBit { rows, cols, data }
    }
    pub fn nbytes(&self) -> usize {
        self.data.len()
    }
    pub fn head_rows(&self, r: usize) -> Self {
        TwoBit::new(r, self.cols, self.data[..r * self.cols / 4].to_vec())
    }
    pub fn decode_block(&self, b: usize, out: &mut [i8; BLOCK]) {
        let d = &self.data[b * 64..(b + 1) * 64];
        for i in 0..BLOCK {
            out[i] = ((d[i / 4] >> (2 * (i % 4))) & 3) as i8 - 1;
        }
    }
}

impl Bitmap {
    pub fn new(rows: usize, cols: usize, sb: usize, bitmap: Vec<u8>, mut signs: Vec<u8>, sb_off: Vec<u32>) -> Self {
        check_shape(rows, cols);
        let nb = rows * cols / BLOCK;
        assert_eq!(bitmap.len(), nb * 32);
        assert_eq!(sb_off.len(), nb.div_ceil(sb));
        signs.extend_from_slice(&[0u8; 16]);
        Bitmap { rows, cols, sb, bitmap, signs, sb_off }
    }
    /// Packed bytes as stored by packing.py (excluding our 16-byte read padding).
    pub fn nbytes(&self) -> usize {
        self.bitmap.len() + (self.signs.len() - 16) + 4 * self.sb_off.len()
    }
    /// Sign-bit offset of global block `b` from the superblock index (what a random-access reader does).
    #[inline]
    pub fn block_offset(&self, b: usize) -> usize {
        let s0 = b - b % self.sb;
        let mut off = self.sb_off[b / self.sb] as usize;
        for q in s0..b {
            let bm = &self.bitmap[q * 32..q * 32 + 32];
            for c in bm.chunks_exact(8) {
                off += u64::from_le_bytes(c.try_into().unwrap()).count_ones() as usize;
            }
        }
        off
    }
    pub fn head_rows(&self, r: usize) -> Self {
        let nb = r * self.cols / BLOCK;
        let end = if nb == self.rows * self.cols / BLOCK { self.signs.len() * 8 - 128 } else { self.block_offset(nb) };
        let mut signs = self.signs[..end.div_ceil(8)].to_vec();
        if end % 8 != 0 {
            let l = signs.len() - 1;
            signs[l] &= 0xFFu8 << (8 - end % 8);
        }
        Bitmap::new(r, self.cols, self.sb, self.bitmap[..nb * 32].to_vec(), signs, self.sb_off[..nb.div_ceil(self.sb)].to_vec())
    }
    /// Scalar decode of block `b` whose first sign bit is at `*off`; advances `*off`.
    pub fn decode_block(&self, b: usize, off: &mut usize, out: &mut [i8; BLOCK]) {
        let bm = &self.bitmap[b * 32..b * 32 + 32];
        for i in 0..BLOCK {
            if (bm[i / 8] >> (7 - i % 8)) & 1 == 1 {
                let s = (self.signs[*off / 8] >> (7 - *off % 8)) & 1;
                out[i] = 1 - 2 * s as i8;
                *off += 1;
            } else {
                out[i] = 0;
            }
        }
    }
}

impl Q8 {
    pub fn new(rows: usize, cols: usize, w: Vec<i8>, d: Vec<f32>) -> Self {
        check_shape(rows, cols);
        assert_eq!(w.len(), rows * cols);
        assert_eq!(d.len(), rows * cols / 32);
        Q8 { rows, cols, w, d }
    }
    pub fn nbytes(&self) -> usize {
        self.w.len() + 4 * self.d.len()
    }
    pub fn head_rows(&self, r: usize) -> Self {
        Q8::new(r, self.cols, self.w[..r * self.cols].to_vec(), self.d[..r * self.cols / 32].to_vec())
    }
}

impl F32Mat {
    pub fn new(rows: usize, cols: usize, w: Vec<f32>) -> Self {
        check_shape(rows, cols);
        assert_eq!(w.len(), rows * cols);
        F32Mat { rows, cols, w }
    }
    pub fn nbytes(&self) -> usize {
        4 * self.w.len()
    }
    pub fn head_rows(&self, r: usize) -> Self {
        F32Mat::new(r, self.cols, self.w[..r * self.cols].to_vec())
    }
}

/// IEEE fp16 bits -> f32 (scalar paths; SIMD paths use F16C).
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal: value = m * 2^-24
            let v = m as f32 * (1.0 / 16777216.0);
            return if s != 0 { -v } else { v };
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}
