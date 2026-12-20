//! Model-independent device ops on f32 activations (kernels in cuda/g4.cu), usable by any trit model's GPU forward:
//! online Hadamard + padding (`prep`), RMSNorm (`norm`, `norm_add`), gated GELU (`gelu_mul`) and attention over an
//! arbitrary key span per query row (`span_attention`: causal, bidirectional, windowed or packed sequences).

use crate::cuda::*;
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

fn e<E: std::fmt::Debug>(x: E) -> String {
    format!("{x:?}")
}

/// src (n x c) -> dst (n x cp): optional online Hadamard, zero padding
#[allow(clippy::too_many_arguments)]
pub fn prep(g: &Cuda, src: &CudaSlice<f32>, dst: &mut CudaSlice<f32>, n: usize, c: usize, cp: usize, had: Option<(&trit::had::Had, &CudaSlice<f32>)>) -> Result<(), String> {
    let (m, r, flag) = match had {
        Some((h, _)) => (h.m, if h.paley { 12 } else { 1 }, 1i32),
        None => (c, 1, 0i32),
    };
    let (ci, cpi, mi, ri) = (c as i32, cp as i32, m as i32, r as i32);
    let null = 0u64;
    let mut b = g.stream.launch_builder(&g.k.prep);
    b.arg(src).arg(&ci).arg(&cpi).arg(&mi).arg(&ri).arg(&flag);
    match had {
        Some((_, ss)) => b.arg(ss),
        None => b.arg(&null),
    };
    b.arg(dst);
    unsafe { b.launch(LaunchConfig { grid_dim: (n as u32, r as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map(|_| ()).map_err(e)
}

pub fn norm(g: &Cuda, src: &CudaSlice<f32>, dst: &mut CudaSlice<f32>, w: &CudaSlice<f32>, n: usize, d: usize, eps: f32) -> Result<(), String> {
    let di = d as i32;
    let mut b = g.stream.launch_builder(&g.k.norm);
    b.arg(src).arg(dst).arg(w).arg(&di).arg(&eps);
    unsafe { b.launch(cfg(n, 256)) }.map(|_| ()).map_err(e)
}
#[allow(clippy::too_many_arguments)]
pub fn norm_add(g: &Cuda, x: &mut CudaSlice<f32>, o: &CudaSlice<f32>, w: &CudaSlice<f32>, n: usize, d: usize, eps: f32, scale: f32) -> Result<(), String> {
    let di = d as i32;
    let mut b = g.stream.launch_builder(&g.k.norm_add);
    b.arg(x).arg(o).arg(w).arg(&di).arg(&eps).arg(&scale);
    unsafe { b.launch(cfg(n, 256)) }.map(|_| ()).map_err(e)
}
/// out[t*w + i] = gelu_tanh(a[t*astride + a_off + i]) * b[t*bstride + b_off + i]
#[allow(clippy::too_many_arguments)]
pub fn gelu_mul(g: &Cuda, a: &CudaSlice<f32>, astride: usize, a_off: usize, bb: &CudaSlice<f32>, bstride: usize, b_off: usize, out: &mut CudaSlice<f32>, w: usize, n: usize) -> Result<(), String> {
    let (s0, o0, s1, o1, wi, total) = (astride as i32, a_off as i32, bstride as i32, b_off as i32, w as i32, (n * w) as i32);
    let mut b = g.stream.launch_builder(&g.k.gelu_mul);
    b.arg(a).arg(&s0).arg(&o0).arg(bb).arg(&s1).arg(&o1).arg(out).arg(&wi).arg(&total);
    unsafe { b.launch(cfg((n * w).div_ceil(256), 256)) }.map(|_| ()).map_err(e)
}

/// GQA attention into `out` (rows, nh * hd): query row t of `q` attends to key rows lo[t] .. hi[t] of the f32
/// `k` / `v` (rows, nkv * hd), any length. hd must be 64, 128, 256 or 512.
#[allow(clippy::too_many_arguments)]
pub fn span_attention(g: &Cuda, q: &CudaSlice<f32>, k: &CudaSlice<f32>, v: &CudaSlice<f32>, lo: &CudaSlice<i32>, hi: &CudaSlice<i32>, nh: usize, nkv: usize, hd: usize, scale: f32, rows: usize, out: &mut CudaSlice<f32>) -> Result<(), String> {
    if ![64, 128, 256, 512].contains(&hd) {
        return Err(format!("span attention: head size {hd} not supported"));
    }
    let (ri, nhi, nkvi, hdi) = (rows as i32, nh as i32, nkv as i32, hd as i32);
    if hd == 64 {
        let mut b = g.stream.launch_builder(&g.k.span_attn_t64);
        b.arg(q).arg(k).arg(v).arg(lo).arg(hi).arg(&ri).arg(&nhi).arg(&nkvi).arg(&scale).arg(out);
        return unsafe { b.launch(LaunchConfig { grid_dim: (rows.div_ceil(8) as u32, nh as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map(|_| ()).map_err(e);
    }
    let mut b = g.stream.launch_builder(&g.k.span_attn);
    b.arg(q).arg(k).arg(v).arg(lo).arg(hi).arg(&ri).arg(&nhi).arg(&nkvi).arg(&hdi).arg(&scale).arg(out);
    unsafe { b.launch(cfg((rows * nh).div_ceil(8), 256)) }.map(|_| ()).map_err(e)
}

/// f32 -> fp16.
pub fn to_fp16(g: &Cuda, src: &CudaSlice<f32>, dst: &mut CudaSlice<u16>, total: usize) -> Result<(), String> {
    let t = total as i32;
    let mut b = g.stream.launch_builder(&g.k.eg2_h16);
    b.arg(src).arg(dst).arg(&t);
    unsafe { b.launch(cfg(total.div_ceil(256), 256)) }.map(|_| ()).map_err(e)
}

/// Full (two-way) attention of one sequence on the Tensor Cores (sm_80+): 64-wide heads, one KV head per query head,
/// fp16 `k` / `v` (rows, nh * 64), f32 `q` / `out`, logits q.k unscaled. `po` / `pml` are scratch, grown on demand.
#[allow(clippy::too_many_arguments)]
pub fn full_attention_tc(g: &Cuda, q: &CudaSlice<f32>, k: &CudaSlice<u16>, v: &CudaSlice<u16>, nh: usize, rows: usize, out: &mut CudaSlice<f32>, po: &mut CudaSlice<f32>, pml: &mut CudaSlice<f32>) -> Result<(), String> {
    const HD: usize = 64;
    const R: usize = 32; // query rows per block (two m-tiles)
    const BK: usize = 32;
    let tiles = rows.div_ceil(R);
    let chunks = rows.div_ceil(512); // g4.cu FA_KC
    let smem = 2 * BK * (HD + 8) * 2 + 4 * R * (BK + 8) * 4 + R * (BK + 8) * 2 + 3 * R * 4;
    let direct = chunks == 1;
    if !direct {
        if po.len() < chunks * nh * tiles * R * HD {
            *po = g.zeros(chunks * nh * tiles * R * HD)?;
        }
        if pml.len() < chunks * nh * tiles * R * 2 {
            *pml = g.zeros(chunks * nh * tiles * R * 2)?;
        }
    }
    let (nhi, qpos0, window, scale, ri, zero, di) = (nh as i32, -1i32, 0i32, 1.0f32, rows as i32, 0i32, direct as i32);
    let mut b = g.stream.launch_builder(&g.k.fattn64);
    b.arg(q).arg(k).arg(v).arg(&nhi).arg(&nhi).arg(&qpos0).arg(&window).arg(&scale).arg(&ri).arg(&zero).arg(&zero).arg(&di).arg(&mut *out).arg(&mut *po).arg(&mut *pml);
    unsafe { b.launch(LaunchConfig { grid_dim: ((nh * tiles) as u32, chunks as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem as u32 }) }.map_err(e)?;
    if !direct {
        let (nch, hdi, rg) = (chunks as i32, HD as i32, (tiles * R) as i32);
        let mut b = g.stream.launch_builder(&g.k.fattn_comb);
        b.arg(&*po).arg(&*pml).arg(&nch).arg(&nhi).arg(&nhi).arg(&hdi).arg(&rg).arg(&zero).arg(&ri).arg(out);
        unsafe { b.launch(LaunchConfig { grid_dim: ((nh * tiles * R) as u32, 1, 1), block_dim: (64, 1, 1), shared_mem_bytes: (chunks * 4) as u32 }) }.map_err(e)?;
    }
    Ok(())
}
