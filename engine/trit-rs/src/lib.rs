//! trit: CPU matrix-vector kernels for Trit's packed ternary formats (layouts of converter/pipeline/packing.py).
//!
//! y = W x with W (rows, cols), W[r, c] = t[r, c] * alpha[r, c/64], alpha fp16.
//!
//! Paths: `Path::ScalarF32` (reference, f32 activations), `Path::ScalarQ8` (scalar, int8 activations),
//! `Path::Simd` (AVX2 [+AVX-VNNI], int8 activations per 64-group; the default).
//! Threads split output rows (dynamic chunks) on a persistent pool.
//!
//! Inference engine (on top of the kernels): `model` (Qwen3 weights, KV cache, generic forward, the
//! `Backend` trait), `cpu` (CpuBackend), `loader` (.trit files, see FORMAT.md, and llama.cpp GGUF),
//! `mixed` (the converter's adaptive ternary+u4 2-bit format), `generate` (sampling, speculative decoding),
//! `tokenizer` (llama-tokenize + byte-level detokenizer). Public kernel API above is unchanged.

pub mod act;
pub mod cpu;
pub mod data;
pub mod eg2;
pub mod eg2_media;
pub mod formats;
pub mod gemma4;
pub mod gemma_tools;
pub mod generate;
pub mod gguf;
pub mod grammar;
pub mod had;
pub mod head;
pub mod json;
pub mod kernels;
pub mod loader;
pub mod mixed;
pub mod model;
pub mod pool;
pub mod qat;
pub mod safetensors;
pub mod tokenizer;

pub use formats::{Bitmap, F32Mat, Trit5, TwoBit, Q8};
pub use kernels::{simd_level, Simd, Ternary};
pub use pool::Pool;

use act::TPrep;
use pool::{par_rows, SyncPtr};

/// CPU topology: (logical processors on performance cores, logical processors on efficiency cores).
/// Windows: GetLogicalProcessorInformationEx(RelationProcessorCore), cores with the highest EfficiencyClass are
/// P-cores. Non-hybrid CPUs (one class) and other platforms report (all logical, 0).
pub fn cpu_topology() -> (usize, usize) {
    let l = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    #[cfg(windows)]
    {
        extern "system" {
            fn GetLogicalProcessorInformationEx(rel: u32, buf: *mut u8, len: *mut u32) -> i32;
        }
        let mut len = 0u32;
        // SAFETY: standard two-call size query, then a buffer of the reported size.
        unsafe {
            GetLogicalProcessorInformationEx(0, std::ptr::null_mut(), &mut len);
            if len == 0 {
                return (l, 0);
            }
            let mut buf = vec![0u8; len as usize];
            if GetLogicalProcessorInformationEx(0, buf.as_mut_ptr(), &mut len) == 0 {
                return (l, 0);
            }
            // records: Relationship u32, Size u32, PROCESSOR_RELATIONSHIP { Flags u8, EfficiencyClass u8, Reserved[20],
            // GroupCount u16, GroupMask[] { Mask usize, Group u16, Reserved[3] u16 } }
            let mut cores: Vec<(u8, usize)> = Vec::new();
            let mut off = 0usize;
            while off + 8 <= len as usize {
                let size = u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()) as usize;
                if size == 0 {
                    break;
                }
                let rel = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
                if rel == 0 {
                    let eff = buf[off + 8 + 1];
                    let gc = u16::from_le_bytes(buf[off + 8 + 22..off + 8 + 24].try_into().unwrap()) as usize;
                    let mut bits = 0usize;
                    for g in 0..gc {
                        let o = off + 8 + 24 + g * 16;
                        bits += usize::from_le_bytes(buf[o..o + 8].try_into().unwrap()).count_ones() as usize;
                    }
                    cores.push((eff, bits));
                }
                off += size;
            }
            if let Some(&max_eff) = cores.iter().map(|(e, _)| e).max() {
                let p: usize = cores.iter().filter(|c| c.0 == max_eff).map(|c| c.1).sum();
                let tot: usize = cores.iter().map(|c| c.1).sum();
                if tot > 0 && p < tot {
                    return (p, tot - p);
                }
                if tot > 0 {
                    return (tot, 0);
                }
            }
        }
    }
    (l, 0)
}

/// Default CPU thread count: $TRIT_THREADS, else all logical CPUs minus a 2-thread reserve for the OS / token
/// printer (<= 4 CPUs: all). On hybrid CPUs the count is P-core threads + E-cores - 2 (i7-13620H, 6P(12 threads)
/// +4E = 16 logical: 14, the measured optimum of the decode benchmark; more threads than that made the
/// memory-bound decode slower because E-core stragglers and the busy console thread delay the pool).
pub fn default_threads() -> usize {
    if let Some(n) = std::env::var("TRIT_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
        return n.max(1);
    }
    let (p, e) = cpu_topology();
    let l = p + e;
    if l <= 4 {
        l
    } else {
        l - 2
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    ScalarF32,
    ScalarQ8,
    Simd,
}

impl Path {
    pub fn best() -> Path {
        if simd_level() == Simd::None {
            Path::ScalarQ8
        } else {
            Path::Simd
        }
    }
}

/// Ternary matvec on a prepared activation (`m.prepare(x)`); `x` is only used by `Path::ScalarF32`.
pub fn matvec_ternary_prepared<M: Ternary>(m: &M, scales: &[u16], x: &[f32], p: &TPrep, y: &mut [f32], pool: &Pool, path: Path) {
    assert_eq!(scales.len(), m.rows() * m.cols() / formats::GROUP);
    assert_eq!(x.len(), m.cols());
    assert_eq!(p.cols, m.cols());
    assert_eq!(y.len(), m.rows());
    let yp = SyncPtr(y.as_mut_ptr());
    let s = simd_level();
    par_rows(pool, m.rows(), &|r0, r1| {
        let yp = yp;
        // SAFETY: chunks are disjoint row ranges of y
        let ys = unsafe { std::slice::from_raw_parts_mut(yp.0.add(r0), r1 - r0) };
        match path {
            Path::ScalarF32 => kernels::scalar_f32_rows(m, scales, x, ys, r0),
            Path::ScalarQ8 => kernels::scalar_q8_rows(m, scales, p, ys, r0),
            Path::Simd => unsafe { m.simd_rows(scales, p, yp.0, r0, r1, s) },
        }
    });
}

pub fn matvec_ternary<M: Ternary>(m: &M, scales: &[u16], x: &[f32], y: &mut [f32], threads: usize, path: Path) {
    let p = m.prepare(x);
    matvec_ternary_prepared(m, scales, x, &p, y, &pool::pool(threads), path)
}

pub fn matvec_trit5(m: &Trit5, scales: &[u16], x: &[f32], y: &mut [f32], threads: usize) {
    matvec_ternary(m, scales, x, y, threads, Path::best())
}
pub fn matvec_bitmap(m: &Bitmap, scales: &[u16], x: &[f32], y: &mut [f32], threads: usize) {
    matvec_ternary(m, scales, x, y, threads, Path::best())
}
pub fn matvec_2bit(m: &TwoBit, scales: &[u16], x: &[f32], y: &mut [f32], threads: usize) {
    matvec_ternary(m, scales, x, y, threads, Path::best())
}

/// Prepared activation for the Q8 baseline: int8 per 32 (as llama.cpp's Q8_0 activation path).
pub struct Q8Prep {
    pub xq: Vec<i8>,
    pub sx: Vec<f32>,
}
pub fn prep_q8(x: &[f32]) -> Q8Prep {
    let q = act::quantize(x, 32);
    Q8Prep { xq: q.xq, sx: q.sx }
}

/// `simd = false` runs the scalar int8 path.
pub fn matvec_q8_prepared(m: &Q8, p: &Q8Prep, y: &mut [f32], pool: &Pool, simd: bool) {
    assert_eq!(p.xq.len(), m.cols);
    assert_eq!(y.len(), m.rows);
    let yp = SyncPtr(y.as_mut_ptr());
    let s = simd_level();
    par_rows(pool, m.rows, &|r0, r1| {
        let yp = yp;
        unsafe {
            if simd {
                kernels::q8_simd_rows(m, &p.xq, &p.sx, yp.0, r0, r1, s)
            } else {
                kernels::q8_scalar_rows(m, &p.xq, &p.sx, yp.0, r0, r1)
            }
        }
    });
}
pub fn matvec_q8(m: &Q8, x: &[f32], y: &mut [f32], threads: usize) {
    matvec_q8_prepared(m, &prep_q8(x), y, &pool::pool(threads), true)
}

pub fn matvec_f32_pool(m: &F32Mat, x: &[f32], y: &mut [f32], pool: &Pool, simd: bool) {
    assert_eq!(x.len(), m.cols);
    assert_eq!(y.len(), m.rows);
    let yp = SyncPtr(y.as_mut_ptr());
    let s = simd_level();
    par_rows(pool, m.rows, &|r0, r1| {
        let yp = yp;
        unsafe {
            if simd {
                kernels::f32_simd_rows(m, x, yp.0, r0, r1, s)
            } else {
                kernels::f32_scalar_rows(m, x, yp.0, r0, r1)
            }
        }
    });
}
pub fn matvec_f32(m: &F32Mat, x: &[f32], y: &mut [f32], threads: usize) {
    matvec_f32_pool(m, x, y, &pool::pool(threads), true)
}
