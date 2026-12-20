//! Device-resident gemma4 forward (same math as `trit::gemma4::forward`): activations and the KV cache stay on the
//! GPU; the host only prepares the embeddings, the per-layer inputs (PLE rows read from the file) and rope tables.
//! The primitives (cuda/g4.cu) are architecture independent.
//!
//! Trailing KV-shared layers write nothing to the cache, so they run only for the tokens whose logits are asked for
//! (rows `from..n`), as llama.cpp does; a prompt chunk without logits stops after the last KV-writing layer.

use super::*;
use crate::cuda_ops::{gelu_mul, norm, norm_add, prep};
use trit::gemma4::G4;
use trit::model::LinKind;

/// One device matrix
enum Mat {
    Q(DLin),
    /// f32 linears (PLE projections in the usual files; body linears of debug exports)
    F32(CudaSlice<f32>),
    Qat(CuQat),
}
/// QAT int2/int4/int8 matrix (source bytes) with per-row scales and activation rounding scales
struct CuQat {
    bits: u32,
    cols: usize,
    w: CudaSlice<u8>,
    scale: CudaSlice<f32>,
    s_in: f32,
    s_out: f32,
}
struct Part {
    w: Mat,
    rows: usize,
}
/// A group of linears on a shared input: one fused matrix, or (formats that cannot be fused, e.g. a q4_0 up_proj next
/// to a mixed2 gate_proj) one part per linear, placed side by side in the output.
struct Gl {
    parts: Vec<Part>,
    cols: usize,
    rows: usize,
}
struct L {
    norms: [CudaSlice<f32>; 5],
    q_norm: CudaSlice<f32>,
    k_norm: Option<CudaSlice<f32>>,
    qkv: Gl,
    o: Gl,
    gu: Gl,
    down: Gl,
    ple_gate: Gl,
    ple_proj: Gl,
}
struct Sc {
    cap: usize,
    x: CudaSlice<f32>,
    a: CudaSlice<f32>,
    pre: CudaSlice<f32>,
    y: CudaSlice<f32>,
    q: CudaSlice<f32>,
    att: CudaSlice<f32>,
    ff: CudaSlice<f32>,
    pg: CudaSlice<f32>,
    ple: CudaSlice<f32>,
    /// int8 activations of a QAT linear
    xq: CudaSlice<i8>,
    /// output of one part of a split group
    part: CudaSlice<f32>,
    /// cos, sin of the sliding and the full rope
    rope: [CudaSlice<f32>; 4],
    logits: CudaSlice<f32>,
    /// raw PLE projection of a decode-sized batch (PLE_DEV x L*P)
    ctx: CudaSlice<f32>,
    /// partial results of split Tensor Core attention (grown on demand)
    fa_o: CudaSlice<f32>,
    fa_ml: CudaSlice<f32>,
    topk: CuTopk,
    /// [position of the token, its position in the sliding-window buffers]: read by the kernels of a CUDA graph
    posd: CudaSlice<i32>,
    acts: HashMap<(usize, usize), CuAct>,
}
pub(super) struct G4Dev {
    layers: Vec<L>,
    hads: Vec<CudaSlice<f32>>,
    out_norm: CudaSlice<f32>,
    q8: CuQ8,
    q4: Option<CuQ4>,
    qat_head: Option<CuQat>,
    /// per_layer_model_projection and per_layer_projection_norm, for decode-sized batches (PLE_DEV)
    ple_mp: Gl,
    ple_norm: CudaSlice<f32>,
    sc: Option<Sc>,
    /// widest split (unfused) group part, 0 = every group is fused
    part_rows: usize,
}
pub(super) struct G4Kv {
    /// counts replaced buffers: CUDA graphs hold their addresses
    gen: usize,
    /// positions the full-attention layers can hold
    cap: usize,
    /// sliding-window layers hold positions base..base + scap only: older keys are never attended to again
    base: usize,
    scap: usize,
    /// per layer (empty buffers for KV-shared layers), fp16
    k: Vec<CudaSlice<u16>>,
    v: Vec<CudaSlice<u16>>,
}

fn fusable(ws: &[&Linear]) -> bool {
    ws.iter().all(|w| !matches!(w.kind, LinKind::F32(_) | LinKind::Qat(_)) && std::mem::discriminant(&w.kind) == std::mem::discriminant(&ws[0].kind))
}

/// VRAM kept free beyond the KV cache: scratch buffers, logits of a prompt batch, driver overhead
const MARGIN: usize = 192 << 20;

/// positions a sliding-window layer keeps behind the window, so that a rollback this far needs no re-reading
const SLIDE_BACK: usize = 2048;
/// positions a sliding-window layer holds (more only for a prompt batch that does not fit)
const SLIDE_CAP: usize = 4096;
/// `base` moves in these steps: the chunks of the attention kernels then fall on the same keys as without it
const SLIDE_STEP: usize = 512;

fn slides(g: &G4, full: bool) -> bool {
    !full && g.window > 0
}

/// KV bytes per context position (fp16 keys and values) of the layers that write the cache: of the full-attention
/// ones, or of the sliding-window ones
fn kv_bytes_per_token(g: &G4, sliding: bool) -> usize {
    g.layers.iter().filter(|l| !l.reuse && slides(g, l.full) == sliding).map(|l| 4 * l.nkv * l.hd).sum()
}

/// TRIT_G4PROF=1: time the steps of every decode-sized forward (syncing between them, so the total is a bit higher
/// than without) and print the average per token every 100 tokens
static PROF4: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
fn g4_prof() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TRIT_G4PROF").is_some())
}

/// Decode tokens replay CUDA graphs for the parts of a layer that do not depend on the position; TRIT_G4GRAPH=0 turns it off
fn g4_graph() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TRIT_G4GRAPH").map_or(true, |v| v != "0"))
}

/// A decode token is one CUDA graph, attention included (the position is read from device memory); TRIT_G4DEV=0 keeps the
/// layer halves as graphs and launches the attention directly
fn g4_devpos() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TRIT_G4DEV").map_or(true, |v| v != "0"))
}

/// TRIT_G4EV=1: GPU time of the layers and of the head (CUDA events), against the wall time of the whole forward call
static EV4: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
fn g4_ev() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TRIT_G4EV").is_some())
}

/// TRIT_G4ENQ=1: CPU time to queue all layers of a decode token (no syncs); about the whole token time = launch-bound
static ENQ4: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
fn g4_enq() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TRIT_G4ENQ").is_some())
}

/// batches of at most this many tokens (decode, short speculative checks) compute the PLE projection on the device
const PLE_DEV: usize = 8;

/// keys per chunk of the Tensor Core attention (g4.cu FA_KC): fixed, so results do not depend on the batch
const FA_KC: usize = 512;
/// chunk of key position p in the CUDA-core attention (g4.cu at_chunk_start): 64 keys up to 1024, then 128
fn at_chunk(p: usize) -> usize {
    if p < 1024 { p / 64 } else { 16 + (p - 1024) / 128 }
}
/// tokens per block of qat_bmv (qat.cu)
const QAT_BMV_T: usize = 16;
/// keys per shared-memory tile (g4.cu FA_BK)
const FA_BK: usize = 32;

/// Causal GQA attention of `rows` queries at positions qpos0.. over the fp16 cache: Tensor Core kernel where it
/// applies (sm_80+, head size 128/256/512, its shared memory fits), else the CUDA-core streaming kernel.
#[allow(clippy::too_many_arguments)]
fn attend(g: &Cuda, q: &CudaSlice<f32>, k: &CudaSlice<u16>, v: &CudaSlice<u16>, nh: usize, nkv: usize, hd: usize, qpos0: usize, window: usize, rows: usize, out: &mut CudaSlice<f32>, fa_o: &mut CudaSlice<f32>, fa_ml: &mut CudaSlice<f32>) -> Result<(), String> {
    let gq = nh / nkv;
    let mt = if rows * gq <= 16 { 1 } else { 2 };
    let r = 16 * mt;
    // shared memory with separate key and value buffers (pipelined), else one buffer for both
    let smem = |bufs: usize| bufs * FA_BK * (hd + 8) * 2 + 4 * r * (FA_BK + 8) * 4 + r * (FA_BK + 8) * 2 + 3 * r * 4;
    let p2 = smem(2) <= g.smem_optin;
    let smem = smem(1 + p2 as usize);
    let di = match hd {
        128 => Some(0),
        256 => Some(1),
        512 => Some(2),
        _ => None,
    };
    let (nhi, nkvi, qp0, win, scale, nr) = (nh as i32, nkv as i32, qpos0 as i32, window as i32, 1.0f32, rows as i32);
    let tc = g.tensor_cores && smem <= g.smem_optin;
    let Some(di) = di.filter(|_| nh % nkv == 0) else {
        let (hdi, split) = (hd as i32, ATTN_SPLIT as i32);
        let mut b = g.stream.launch_builder(&g.k.attn_h);
        b.arg(q).arg(k).arg(v).arg(&nhi).arg(&nkvi).arg(&hdi).arg(&qp0).arg(&win).arg(&scale).arg(&nr).arg(&split).arg(out);
        return unsafe { b.launch(cfg((rows * nh * ATTN_SPLIT).div_ceil(8), 256)) }.map(|_| ()).map_err(e);
    };
    // without Tensor Cores: g4_attn_t, the same tiles (16 rows) and chunks, 256 threads, no shared memory
    let (f, r, threads, smem) = if tc { (&g.k.fattn[di + 3 * (mt - 1) + 6 * p2 as usize], r, 128 * mt, smem) } else { (&g.k.attn_t[di + 3 * (rows * gq <= 16) as usize], 16, 256, 0) };
    let ntiles = (rows * gq).div_ceil(r);
    let chunk = |p: usize| if tc { p / FA_KC } else { at_chunk(p) };
    // chunks seen by the tokens first..=last
    let span = |first: usize, last: usize| {
        let lo = if window > 0 { (qpos0 + first + 1).saturating_sub(window) } else { 0 };
        let c0 = chunk(lo & !(FA_BK - 1));
        (c0, chunk(qpos0 + last) + 1 - c0)
    };
    // one chunk: one launch writes the result; else enough tiles per launch to fill the GPU a few times over, and
    // their partials in the scratch
    let nch_all = span(0, rows - 1).1;
    let mut tg = if nch_all == 1 { ntiles } else { (8 * g.sms.max(1) as usize).div_ceil(nch_all * nkv).clamp(1, ntiles) };
    if !tc && nch_all > 1 {
        // (short chunks: also as many tiles as about 32 MB of partials allow, for fewer launches)
        tg = tg.max(((32usize << 20) / (nch_all * nkv * r * (hd + 2) * 4)).clamp(1, ntiles));
    }
    for t0 in (0..ntiles).step_by(tg) {
        let nt = tg.min(ntiles - t0);
        let (c0, nch) = span(t0 * r / gq, (rows - 1).min(((t0 + nt) * r - 1) / gq));
        let direct = nch == 1;
        if !direct {
            if fa_o.len() < nch * nkv * nt * r * hd {
                *fa_o = g.zeros(nch * nkv * nt * r * hd)?;
            }
            if fa_ml.len() < nch * nkv * nt * r * 2 {
                *fa_ml = g.zeros(nch * nkv * nt * r * 2)?;
            }
        }
        let (t0i, c0i, di) = (t0 as i32, c0 as i32, direct as i32);
        let mut b = g.stream.launch_builder(f);
        b.arg(q).arg(k).arg(v).arg(&nhi).arg(&nkvi).arg(&qp0).arg(&win).arg(&scale).arg(&nr).arg(&t0i).arg(&c0i).arg(&di).arg(&mut *out).arg(&mut *fa_o).arg(&mut *fa_ml);
        let lc = LaunchConfig { grid_dim: ((nkv * nt) as u32, nch as u32, 1), block_dim: (threads as u32, 1, 1), shared_mem_bytes: smem as u32 };
        unsafe { b.launch(lc) }.map_err(e)?;
        if !direct {
            let (nchi, hdi, rg, gr0) = (nch as i32, hd as i32, (nt * r) as i32, (t0 * r) as i32);
            let mut b = g.stream.launch_builder(&g.k.fattn_comb);
            b.arg(&*fa_o).arg(&*fa_ml).arg(&nchi).arg(&nkvi).arg(&nhi).arg(&hdi).arg(&rg).arg(&gr0).arg(&nr).arg(&mut *out);
            let lc = LaunchConfig { grid_dim: ((nkv * nt * r) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: (nch * 4) as u32 };
            unsafe { b.launch(lc) }.map_err(e)?;
        }
    }
    Ok(())
}

/// Whether `attend_dev` can run a layer: Tensor Cores, a head size the kernels have, one tile of rows
fn attend_dev_ok(g: &Cuda, nh: usize, nkv: usize, hd: usize) -> bool {
    let r = 16;
    let smem = |bufs: usize| bufs * FA_BK * (hd + 8) * 2 + 4 * r * (FA_BK + 8) * 4 + r * (FA_BK + 8) * 2 + 3 * r * 4;
    g.tensor_cores && [128, 256, 512].contains(&hd) && nkv > 0 && nh % nkv == 0 && nh / nkv <= r && smem(1) <= g.smem_optin
}

/// Decode attention of one query row whose position is in device memory (`pos[psel]`), for CUDA graphs: the launch
/// shape depends only on `nch_max`, the most key chunks any position can need.
#[allow(clippy::too_many_arguments)]
fn attend_dev(g: &Cuda, q: &CudaSlice<f32>, k: &CudaSlice<u16>, v: &CudaSlice<u16>, nh: usize, nkv: usize, hd: usize, pos: &CudaSlice<i32>, psel: usize, window: usize, ntok: usize, nch_max: usize, out: &mut CudaSlice<f32>, fa_o: &mut CudaSlice<f32>, fa_ml: &mut CudaSlice<f32>) -> Result<(), String> {
    let r = 16;
    let smem = |bufs: usize| bufs * FA_BK * (hd + 8) * 2 + 4 * r * (FA_BK + 8) * 4 + r * (FA_BK + 8) * 2 + 3 * r * 4;
    let p2 = smem(2) <= g.smem_optin;
    let smem = smem(1 + p2 as usize);
    let di = match hd {
        128 => 0,
        256 => 1,
        _ => 2,
    };
    let (nhi, nkvi, psi, win, scale, nt) = (nh as i32, nkv as i32, psel as i32, window as i32, 1.0f32, ntok as i32);
    // tiles of 16 query rows (token, head) per key-value head
    let ntiles = (ntok * (nh / nkv)).div_ceil(r);
    let mut b = g.stream.launch_builder(&g.k.fattn_dev[di + 3 * p2 as usize]);
    b.arg(q).arg(k).arg(v).arg(&nhi).arg(&nkvi).arg(pos).arg(&psi).arg(&win).arg(&scale).arg(&nt).arg(&mut *fa_o).arg(&mut *fa_ml);
    let lc = LaunchConfig { grid_dim: ((nkv * ntiles) as u32, nch_max as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: smem as u32 };
    unsafe { b.launch(lc) }.map_err(e)?;
    let (hdi, rg) = (hd as i32, (ntiles * r) as i32);
    let mut b = g.stream.launch_builder(&g.k.fattn_comb_dev);
    b.arg(&*fa_o).arg(&*fa_ml).arg(pos).arg(&psi).arg(&win).arg(&nt).arg(&nkvi).arg(&nhi).arg(&hdi).arg(&rg).arg(out);
    let lc = LaunchConfig { grid_dim: ((nkv * ntiles * r) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: (nch_max * 4) as u32 };
    unsafe { b.launch(lc) }.map(|_| ()).map_err(e)
}

impl CudaEngine {
    /// y (n x rows) = had(src) @ W^T; src is n x c, padded to the matrix width
    #[allow(clippy::too_many_arguments)]
    fn g4_lin(&self, w: &Gl, src: &CudaSlice<f32>, c: usize, had: Option<(&trit::had::Had, &CudaSlice<f32>)>, pre: &mut CudaSlice<f32>, part: &mut CudaSlice<f32>, acts: &mut HashMap<(usize, usize), CuAct>, xq: &mut CudaSlice<i8>, cap: usize, n: usize, y: &mut CudaSlice<f32>) -> Result<(), String> {
        let g = &self.g;
        let x: &CudaSlice<f32> = if had.is_some() || c != w.cols {
            prep(g, src, pre, n, c, w.cols, had)?;
            pre
        } else {
            src
        };
        let split = w.parts.len() > 1;
        let mut off = 0;
        // (scale, bits, cols, layout) of the activations now in `xq`: parts that share an input and a quantization reuse them
        let mut last_q: Option<(u32, u32, usize, i32)> = None;
        for p in &w.parts {
            // decode (one token) of a QAT part: the product goes straight to its rows of y, no scatter
            let direct = split && n == 1 && matches!(p.w, Mat::Qat(_));
            let y_ptr = g.device_ptr_u64(&*y);
            let out: &mut CudaSlice<f32> = if split { &mut *part } else { &mut *y };
            match &p.w {
                Mat::Q(m) => {
                    let (gs, perm) = m.act();
                    let a = match acts.entry((w.cols, gs)) {
                        std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                        std::collections::hash_map::Entry::Vacant(v) => v.insert(g.alloc_act(w.cols, gs, cap)?),
                    };
                    g.quantize(x, n, a, perm)?;
                    self.run_lin(m, a, n, out)?;
                }
                Mat::Qat(m) => {
                    // a prompt batch runs on the Tensor Cores, each weight read once per 16 tokens; a few tokens
                    // (decode) keep the dp4a matvec. Both sum the same integers.
                    let small = g.qat_small_batch(n, p.rows);
                    let mma = g.tensor_cores && n >= 4 && !small;
                    let (total, cols, bits, s_in) = ((n * m.cols) as i32, m.cols as i32, m.bits as i32, m.s_in);
                    let layout = if mma { 8 } else { bits }; // natural activation order for mma
                    debug_assert_eq!(cols as usize, w.cols);
                    let q_key = (s_in.to_bits(), m.bits, m.cols, layout); // (the layout differs between the Tensor Core and the dp4a kernels)
                    if last_q != Some(q_key) {
                        let mut b = g.stream.launch_builder(&g.k.qat_quant);
                        b.arg(x).arg(&total).arg(&s_in).arg(&layout).arg(&mut *xq);
                        unsafe { b.launch(cfg((n * m.cols).div_ceil(256), 256)) }.map_err(e)?;
                        last_q = Some(q_key);
                    }
                    let (rows, s_out) = (p.rows as i32, m.s_out);
                    let bi = match m.bits {
                        2 => 0,
                        4 => 1,
                        _ => 2,
                    };
                    let nt = n as i32;
                    // tokens per block 8, 16, 32 or 64: each block reads the weights once for its tokens
                    let nti = [8, 16, 32].iter().filter(|&&c| n > c).count();
                    // no Tensor Cores, several tokens: dp4a with each weight read once per 8 tokens (same integers)
                    let bmv = !mma && n > 1 && !small;
                    let kern = if small { g.qat_mvn_kernel(m.bits as usize, m.cols, n) } else if mma { &g.k.qat_mma[bi + 3 * nti] } else if bmv { &g.k.qat_bmv[bi] } else { g.qat_mv_best(m.bits as usize, m.cols) };
                    // 64+ tokens: the tiled GEMM (same integers), when its 64 x 64 tiles fill the GPU at least twice
                    let tiled = mma && n >= 64 && m.cols % 64 == 0 && p.rows.div_ceil(64) * n.div_ceil(64) >= 2 * g.sms.max(1) as usize;
                    let kern = if tiled { &g.k.qat_gemm[bi] } else { kern };
                    let mut b = g.stream.launch_builder(kern);
                    b.arg(&m.w).arg(&m.scale).arg(&rows).arg(&cols).arg(&*xq).arg(&s_in).arg(&s_out);
                    if mma || bmv || small {
                        b.arg(&nt);
                    }
                    // (as a device address: the output is y at this part's rows, or the part buffer)
                    let optr: u64 = if direct { y_ptr + (off * 4) as u64 } else { g.device_ptr_u64(&*out) };
                    b.arg(&optr);
                    let grid = if small { (p.rows.div_ceil(32), 1) } else if tiled { (p.rows.div_ceil(64), n.div_ceil(64)) } else if mma { (p.rows.div_ceil(32), n.div_ceil(8 << nti)) } else if bmv { (p.rows.div_ceil(32), n.div_ceil(QAT_BMV_T)) } else { (p.rows.div_ceil(32), n) };
                    let lc = LaunchConfig { grid_dim: (grid.0 as u32, grid.1 as u32, 1), block_dim: (if mma { 128 } else { 256 }, 1, 1), shared_mem_bytes: 0 };
                    unsafe { b.launch(lc) }.map_err(e)?;
                }
                Mat::F32(m) => {
                    let (r, ci, ni) = (p.rows as i32, w.cols as i32, n as i32);
                    let mut b = g.stream.launch_builder(&g.k.f32_mm);
                    b.arg(m).arg(&r).arg(&ci).arg(x).arg(&ni).arg(out);
                    let lc = LaunchConfig { grid_dim: (p.rows.div_ceil(8) as u32, n.div_ceil(8) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                    unsafe { b.launch(lc) }.map_err(e)?;
                }
            }
            if split && !direct {
                let (r, ds, o, total) = (p.rows as i32, w.rows as i32, off as i32, (n * p.rows) as i32);
                let mut b = g.stream.launch_builder(&g.k.scatter);
                b.arg(&*part).arg(&r).arg(&mut *y).arg(&ds).arg(&o).arg(&total);
                unsafe { b.launch(cfg((n * p.rows).div_ceil(256), 256)) }.map_err(e)?;
            }
            off += p.rows;
        }
        Ok(())
    }

    /// Run `body`, or replay its CUDA graph. The first run of a key goes straight to the GPU (it allocates what the
    /// kernels need), the second is captured and replayed, later ones replay.
    fn g4_seg(&self, graphs: &mut HashMap<(usize, usize, u8, usize, usize), cudarc::driver::CudaGraph>, warm: &mut std::collections::HashSet<(usize, usize, u8, usize, usize)>, on: bool, key: (usize, usize, u8, usize, usize), body: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
        if !on {
            return body();
        }
        if let Some(gr) = graphs.get(&key) {
            return gr.launch().map_err(e);
        }
        if warm.insert(key) {
            return body();
        }
        let gr = self.g.capture(body)?;
        gr.launch().map_err(e)?;
        graphs.insert(key, gr);
        Ok(())
    }

    fn g4_upload(&self, m: &Model, g4: &G4) -> Result<G4Dev, String> {
        let t = std::time::Instant::now();
        let g = &self.g;
        let qat = |m: &trit::qat::QatMat| -> Result<CuQat, String> { Ok(CuQat { bits: m.bits, cols: m.cols, w: g.upload(&m.w)?, scale: g.upload(&m.scale)?, s_in: m.s_in, s_out: m.s_out }) };
        let gl = |ws: &[&Linear]| -> Result<Gl, String> {
            let rows = ws.iter().map(|w| w.rows).sum();
            let parts = if fusable(ws) {
                vec![Part { w: Mat::Q(self.upload_lin(ws)?), rows }]
            } else {
                ws.iter()
                    .map(|&w| {
                        Ok(Part {
                            w: match &w.kind {
                                LinKind::F32(f) => Mat::F32(g.upload(&f.w)?),
                                LinKind::Qat(m) => Mat::Qat(qat(m)?),
                                _ => Mat::Q(self.upload_lin(&[w])?),
                            },
                            rows: w.rows,
                        })
                    })
                    .collect::<Result<_, String>>()?
            };
            Ok(Gl { parts, cols: ws[0].cols, rows })
        };
        let mut layers = Vec::new();
        for l in &g4.layers {
            let qkv: Vec<&Linear> = [Some(&l.q), l.k.as_ref(), l.v.as_ref()].into_iter().flatten().collect();
            layers.push(L {
                norms: [g.upload(&l.in_norm)?, g.upload(&l.post_attn_norm)?, g.upload(&l.pre_ff_norm)?, g.upload(&l.post_ff_norm)?, g.upload(&l.post_ple_norm)?],
                q_norm: g.upload(&l.q_norm)?,
                k_norm: l.k_norm.as_ref().map(|v| g.upload(v)).transpose()?,
                qkv: gl(&qkv)?,
                o: gl(&[&l.o])?,
                gu: gl(&[&l.gate, &l.up])?,
                down: gl(&[&l.down])?,
                ple_gate: gl(&[&l.ple_gate])?,
                ple_proj: gl(&[&l.ple_proj])?,
            });
        }
        let mut hads = Vec::new();
        for h in &g4.hads {
            let sc = 1.0 / (h.n as f64).sqrt();
            hads.push(g.upload(&h.signs.iter().map(|&v| (v as f64 * sc) as f32).collect::<Vec<f32>>())?);
        }
        let q8 = g.upload_q8(&m.head.q8)?;
        let q4 = m.head.screen.as_ref().map(|s| g.upload_q4(s)).transpose()?;
        let qat_head = g4.qat_head.as_ref().map(|h| qat(h)).transpose()?;
        let out_norm = g.upload(&m.output_norm)?;
        let (ple_mp, ple_norm) = (gl(&[&g4.ple_model_proj])?, g.upload(&g4.ple_norm)?);
        let free = g.mem_info().0;
        eprintln!(
            "[cuda] uploaded {} in {:.1}s (VRAM free {} MB: room for a context of about {} tokens)",
            m.name,
            t.elapsed().as_secs_f64(),
            free >> 20,
            free.saturating_sub(MARGIN + SLIDE_CAP * kv_bytes_per_token(g4, true)) / kv_bytes_per_token(g4, false).max(1)
        );
        let part_rows = layers
            .iter()
            .flat_map(|l| [&l.qkv, &l.o, &l.gu, &l.down, &l.ple_gate, &l.ple_proj])
            .filter(|g| g.parts.len() > 1)
            .flat_map(|g| g.parts.iter().map(|p| p.rows))
            .max()
            .unwrap_or(0);
        Ok(G4Dev { layers, hads, out_norm, q8, q4, qat_head, ple_mp, ple_norm, sc: None, part_rows })
    }

    fn g4_scratch(&self, dm: &G4Dev, g4: &G4, cap: usize) -> Result<Sc, String> {
        let g = &self.g;
        let mx = |f: &dyn Fn(&L) -> usize| dm.layers.iter().map(f).max().unwrap_or(0);
        let width = mx(&|l| l.qkv.cols.max(l.o.cols).max(l.gu.cols).max(l.down.cols)).max(g4.dp);
        let rows = mx(&|l| l.qkv.rows.max(l.gu.rows).max(l.o.rows).max(l.down.rows)).max(g4.dp);
        let ff = g4.layers.iter().map(|l| l.ff).max().unwrap_or(0);
        let qd = g4.nh * g4.layers.iter().map(|l| l.hd).max().unwrap_or(0);
        let f = |k: usize| g.zeros::<f32>(cap * k);
        Ok(Sc {
            cap,
            x: f(g4.dp)?,
            a: f(g4.dp)?,
            pre: f(width)?,
            y: f(rows)?,
            q: f(qd)?,
            att: f(qd)?,
            ff: f(ff)?,
            pg: f(g4.p)?,
            ple: f(g4.nl * g4.p)?,
            part: f(dm.part_rows)?,
            xq: g.zeros(cap * width.max(ff).max(g4.p))?,
            rope: [f(g4.rope_sliding.hd / 2)?, f(g4.rope_sliding.hd / 2)?, f(g4.rope_full.hd / 2)?, f(g4.rope_full.hd / 2)?],
            logits: g.zeros(g4.vocab)?,
            ctx: g.zeros(PLE_DEV * g4.nl * g4.p)?,
            fa_o: g.zeros(1)?,
            fa_ml: g.zeros(1)?,
            topk: g.alloc_topk(g4.vocab, cap)?,
            posd: g.zeros(2)?,
            acts: HashMap::new(),
        })
    }

    /// Make the device KV cache ready for positions pos0..total. Full-attention layers grow by doubling while VRAM
    /// allows, else just enough; sliding-window layers stop at SLIDE_CAP and drop their oldest keys instead. Each
    /// buffer is replaced on its own, so the transient cost is one layer, not a second cache.
    fn g4_grow_kv(&self, g4: &G4, ck: &mut G4Kv, pos0: usize, total: usize, reserve: usize) -> Result<(), String> {
        let g = &self.g;
        if pos0 == 0 {
            ck.base = 0;
        }
        let base = if g4.window > 0 && total - ck.base > SLIDE_CAP {
            ck.base.max(pos0.saturating_sub(g4.window + SLIDE_BACK) / SLIDE_STEP * SLIDE_STEP)
        } else {
            ck.base
        };
        let held = total - base;
        if total <= ck.cap && held <= ck.scap && base == ck.base {
            return Ok(());
        }
        let (per, sper) = (kv_bytes_per_token(g4, false), kv_bytes_per_token(g4, true));
        let scap = if held > ck.scap { held.next_power_of_two().min(SLIDE_CAP).max(held.next_multiple_of(256)) } else { ck.scap };
        let largest = g4.layers.iter().filter(|l| !l.reuse).map(|l| 2 * l.nkv * l.hd).max().unwrap_or(0);
        let free = g.mem_info().0;
        let more = (scap - ck.scap) * sper;
        let fits = |cap: usize| (cap - ck.cap) * per + more + cap.max(scap) * largest + MARGIN <= free;
        // a known final length is allocated once (growing in steps fragments VRAM); else double
        let cap = if total <= ck.cap {
            ck.cap
        } else {
            [reserve.max(total).next_multiple_of(256), if reserve > total { 0 } else { total.max(256).next_power_of_two() }, total.next_multiple_of(1024), total]
                .into_iter()
                .find(|&c| c >= total && fits(c))
                .ok_or_else(|| {
                    let room = ck.cap + free.saturating_sub(MARGIN + more + ck.cap * largest) / (per + largest).max(1);
                    format!(
                        "a context of {total} tokens does not fit in VRAM: the KV cache needs {} MB, {} MB are free and {} MB are already in it (about {room} tokens fit on this GPU). Use a shorter context or --backend cpu",
                        (total * per + scap * sper) >> 20,
                        free >> 20,
                        (ck.cap * per + ck.scap * sper) >> 20
                    )
                })?
        };
        let drop = base - ck.base;
        for (li, l) in g4.layers.iter().enumerate() {
            let w = if l.reuse { 0 } else { l.nkv * l.hd };
            let sliding = slides(g4, l.full);
            let (len, from, changed) = if sliding { (scap, drop, scap != ck.scap || drop > 0) } else { (cap, 0, cap != ck.cap) };
            // positions to carry over, counted from the start of the old buffer
            let end = if sliding { pos0 - ck.base } else { pos0 };
            for buf in [&mut ck.k, &mut ck.v] {
                if li < buf.len() && !changed {
                    continue;
                }
                let mut nb = g.zeros::<u16>(len * w)?;
                if li < buf.len() {
                    if end > from && w > 0 {
                        g.stream.memcpy_dtod(&buf[li].slice(from * w..end * w), &mut nb.slice_mut(0..(end - from) * w)).map_err(e)?;
                        g.sync()?;
                    }
                    buf[li] = nb;
                } else {
                    buf.push(nb);
                }
            }
        }
        (ck.cap, ck.scap, ck.base) = (cap, scap, base);
        ck.gen += 1;
        Ok(())
    }

    pub(super) fn forward_g4(&self, m: &Model, g4: &G4, kv: &mut KvCache, tokens: &[u32], from: usize, mode: HeadMode) -> Result<Logits, String> {
        let g = &self.g;
        let t_fwd = std::time::Instant::now();
        let n = tokens.len();
        assert!(n > 0 && from <= n);
        let (d, eps, nh, p, nl_all) = (g4.d, g4.eps, g4.nh, g4.p, g4.nl);
        let pos0 = kv.len;
        let total = pos0 + n;
        let mut st = self.st.lock().unwrap();
        let st = &mut *st;
        let mkey = g4.layers[0].q.id;
        if !st.g4.contains_key(&mkey) {
            let dm = self.g4_upload(m, g4)?;
            st.g4.insert(mkey, dm);
        }
        let dm = st.g4.get_mut(&mkey).unwrap();
        // KV cache: own buffers per non-shared layer
        let kkey = (&*kv as *const KvCache as usize, mkey);
        if pos0 > 0 && !st.g4kv.contains_key(&kkey) {
            return Err("device KV cache missing for a non-empty KvCache (was the cache moved?)".into());
        }
        let (graphs, warm) = (&mut st.g4graphs, &mut st.g4warm);
        let ckv = st.g4kv.entry(kkey).or_insert_with(|| G4Kv { gen: 0, cap: 0, base: 0, scap: 0, k: Vec::new(), v: Vec::new() });
        self.g4_grow_kv(g4, ckv, pos0, total, kv.reserve)?;

        if dm.sc.as_ref().map_or(true, |s| s.cap < n) {
            dm.sc = None;
            graphs.clear();
            warm.clear();
            dm.sc = Some(self.g4_scratch(dm, g4, n.max(16).next_multiple_of(16))?);
        }
        let G4Dev { layers, hads, out_norm, q8, q4, qat_head, ple_mp, ple_norm, sc, .. } = dm;
        let Sc { cap, x, a, pre, y, q, att, ff: ffb, pg, ple, part, xq, rope, logits, ctx: ctx_dev, fa_o, fa_ml, topk, posd, acts } = sc.as_mut().unwrap();
        let cap = *cap;

        // host side: embeddings, per-layer inputs (decode-sized batches: only the table rows, the projection runs
        // on the device, where its weights do not have to stream from host memory every token; prompt chunks: on
        // the host, overlapped with the previous chunk's device work), rope tables
        let xh = g4.embed(m, tokens);
        let ple_dev = n <= PLE_DEV;
        let ctx = if ple_dev {
            g4.ple_rows(tokens)
        } else {
            let mp = &g4.ple_model_proj;
            let xin = g4.prep(&xh, n, d, None, mp.cols);
            let mut ctx = vec![0f32; n * nl_all * p];
            self.cpu.matmul(&[mp], &xin, n, &mut [&mut ctx]);
            g4.ple_finish(&mut ctx, &g4.ple_rows(tokens));
            ctx
        };
        g.sync()?; // at most one prompt chunk queued ahead
        g.stream.memcpy_htod(&xh, &mut x.slice_mut(0..n * d)).map_err(e)?;
        g.stream.memcpy_htod(&ctx, &mut ple.slice_mut(0..ctx.len())).map_err(e)?;
        // decode tokens (and small verification batches; all rows wanted) replay graphs for what does not depend on the position
        let seg_on = n <= PLE_DEV && from == 0 && !g4_prof() && g4_graph();
        let nk = (n as u8) << 3; // the batch size is part of a graph's key
        let (sk, mk) = (g.device_ptr_u64(&*x) as usize, mkey);
        if ple_dev {
            self.g4_seg(graphs, warm, seg_on, (sk, usize::MAX, 2 | nk, mk, 0), || {
                self.g4_lin(ple_mp, x, d, None, pre, part, acts, xq, cap, n, ctx_dev)?;
                let (pi, ps, is) = (p as i32, g4.ple_proj_scale, g4.ple_input_scale);
                let mut b = g.stream.launch_builder(&g.k.ple_finish);
                b.arg(&*ctx_dev).arg(&mut *ple).arg(&*ple_norm).arg(&pi).arg(&ps).arg(&eps).arg(&is);
                unsafe { b.launch(cfg(n * nl_all, 256)) }.map(|_| ()).map_err(e)
            })?;
        }
        for (i, r) in [&g4.rope_sliding, &g4.rope_full].into_iter().enumerate() {
            let (c, s) = r.tables(pos0, n);
            g.stream.memcpy_htod(&c, &mut rope[2 * i].slice_mut(0..c.len())).map_err(e)?;
            g.stream.memcpy_htod(&s, &mut rope[2 * i + 1].slice_mut(0..s.len())).map_err(e)?;
        }
        g.stream.memcpy_htod(&[pos0 as i32, (pos0 - ckv.base) as i32], &mut posd.slice_mut(0..2)).map_err(e)?;

        let evon = g4_ev() && n <= PLE_DEV;
        let evf = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        let ev0 = if evon { Some(g.stream.record_event(evf).map_err(e)?) } else { None };
        let prof = g4_prof();
        let mut tp = std::time::Instant::now();
        macro_rules! lap {
            ($i:expr) => {
                if prof {
                    g.sync()?;
                    PROF4[$i].fetch_add(tp.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    tp = std::time::Instant::now();
                }
            };
        }
        let t_enq = std::time::Instant::now();
        let first_reuse = g4.layers.iter().rposition(|l| !l.reuse).map_or(0, |i| i + 1);
        // rows of the batch still being computed: tokens off..n
        // a decode token as one graph: every launch of every layer, attention reading the position from `posd`
        let whole = seg_on && g4_devpos() && g4.layers.iter().all(|l| attend_dev_ok(g, nh, l.nkv, l.hd));
        if whole {
            let nch_of = |gl: &trit::gemma4::G4Layer| if slides(g4, gl.full) { 4 } else { ckv.cap / FA_KC + 2 };
            let (mut need_o, mut need_ml) = (1usize, 1usize);
            for gl in &g4.layers {
                // partial results for the most tiles of 16 rows a verification batch can need
                let nc = nch_of(gl) * gl.nkv * (PLE_DEV * (nh / gl.nkv)).div_ceil(16) * 16;
                (need_o, need_ml) = (need_o.max(nc * gl.hd), need_ml.max(nc * 2));
            }
            // the partial-result buffers must exist, and stay where they are, before the graph is captured
            if fa_o.len() < need_o {
                *fa_o = g.zeros(need_o)?;
            }
            if fa_ml.len() < need_ml {
                *fa_ml = g.zeros(need_ml)?;
            }
            if graphs.len() > 64 {
                graphs.clear();
                warm.clear();
            }
            let key = (sk, g.device_ptr_u64(&*fa_o) as usize, 3u8 | nk, mk, ckv.gen);
            self.g4_seg(graphs, warm, true, key, || {
                for (li, (l, gl)) in layers.iter().zip(&g4.layers).enumerate() {
                    let hd = gl.hd;
                    let (qd, kvd, ff, half) = (nh * hd, gl.nkv * hd, gl.ff, hd / 2);
                    let had = |i: Option<usize>| i.map(|i| (&g4.hads[i], &hads[i]));
                    let ri = if gl.full { 2 } else { 0 };
                    let sl = slides(g4, gl.full);
                    let stride = l.qkv.rows as i32;
                    let (cs, sn) = (rope[ri].slice(0..half), rope[ri + 1].slice(0..half));
                    let (hdi, qdi, kvi) = (hd as i32, qd as i32, kvd as i32);
                    let head = |nheads: usize| LaunchConfig { grid_dim: (n as u32, nheads as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
                    let (zero, one, null) = (0i32, 1i32, 0u64);
                    norm(g, x, a, &l.norms[0], n, d, eps)?;
                    self.g4_lin(&l.qkv, a, d, had(gl.had_qkv), pre, part, acts, xq, cap, n, y)?;
                    let mut b = g.stream.launch_builder(&g.k.head_norm);
                    b.arg(&*y).arg(&stride).arg(&zero).arg(&mut *q).arg(&qdi).arg(&hdi).arg(&l.q_norm).arg(&eps).arg(&cs).arg(&sn).arg(&zero);
                    unsafe { b.launch(head(nh)) }.map_err(e)?;
                    if !gl.reuse {
                        let (koff, voff, psel) = (qd as i32, (qd + kvd) as i32, sl as i32);
                        let mut b = g.stream.launch_builder(&g.k.head_norm_pos);
                        b.arg(&*y).arg(&stride).arg(&koff).arg(&mut ckv.k[li]).arg(&kvi).arg(&hdi).arg(l.k_norm.as_ref().ok_or("k_norm missing")?).arg(&eps).arg(&cs).arg(&sn).arg(&one).arg(&*posd).arg(&psel);
                        unsafe { b.launch(head(gl.nkv)) }.map_err(e)?;
                        let mut b = g.stream.launch_builder(&g.k.head_norm_pos);
                        b.arg(&*y).arg(&stride).arg(&voff).arg(&mut ckv.v[li]).arg(&kvi).arg(&hdi).arg(&null).arg(&eps).arg(&null).arg(&null).arg(&one).arg(&*posd).arg(&psel);
                        unsafe { b.launch(head(gl.nkv)) }.map_err(e)?;
                    }
                    let src = gl.kv_src;
                    let window = if sl { g4.window } else { 0 };
                    let ssel = slides(g4, g4.layers[src].full) as usize;
                    attend_dev(g, q, &ckv.k[src], &ckv.v[src], nh, gl.nkv, hd, &*posd, ssel, window, n, nch_of(gl), att, fa_o, fa_ml)?;
                    self.g4_lin(&l.o, att, qd, had(gl.had_o), pre, part, acts, xq, cap, n, y)?;
                    norm_add(g, x, y, &l.norms[1], n, d, eps, 1.0)?;
                    norm(g, x, a, &l.norms[2], n, d, eps)?;
                    self.g4_lin(&l.gu, a, d, had(gl.had_gu), pre, part, acts, xq, cap, n, y)?;
                    gelu_mul(g, y, 2 * ff, 0, y, 2 * ff, ff, ffb, ff, n)?;
                    self.g4_lin(&l.down, ffb, ff, had(gl.had_down), pre, part, acts, xq, cap, n, y)?;
                    norm_add(g, x, y, &l.norms[3], n, d, eps, 1.0)?;
                    self.g4_lin(&l.ple_gate, x, d, None, pre, part, acts, xq, cap, n, y)?;
                    gelu_mul(g, y, p, 0, ple, nl_all * p, li * p, pg, p, n)?;
                    self.g4_lin(&l.ple_proj, pg, p, None, pre, part, acts, xq, cap, n, y)?;
                    norm_add(g, x, y, &l.norms[4], n, d, eps, gl.scalar)?;
                }
                Ok(())
            })?;
        }
        let (mut off, mut rows) = (0usize, n);
        for (li, (l, gl)) in layers.iter().zip(&g4.layers).enumerate() {
            if whole {
                break;
            }
            if li == first_reuse {
                if from == n {
                    break;
                }
                if from > 0 {
                    g.stream.memcpy_dtod(&x.slice(from * d..n * d), &mut a.slice_mut(0..(n - from) * d)).map_err(e)?;
                    std::mem::swap(x, a);
                    off = from;
                    rows = n - from;
                }
            }
            let hd = gl.hd;
            let (qd, kvd, ff, half) = (nh * hd, gl.nkv * hd, gl.ff, hd / 2);
            let had = |i: Option<usize>| i.map(|i| (&g4.hads[i], &hads[i]));
            let ri = if gl.full { 2 } else { 0 };
            let stride = l.qkv.rows as i32;
            let (cs, sn) = (rope[ri].slice(off * half..), rope[ri + 1].slice(off * half..));
            let (hdi, qdi, kvi) = (hd as i32, qd as i32, kvd as i32);
            let head = |nheads: usize| LaunchConfig { grid_dim: (rows as u32, nheads as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
            let (zero, one, null) = (0i32, 1i32, 0u64);
            // attention input: norm, q/k/v projection, query norm and rope
            self.g4_seg(graphs, warm, seg_on, (sk, li, nk, mk, 0), || {
                norm(g, x, a, &l.norms[0], rows, d, eps)?;
                self.g4_lin(&l.qkv, a, d, had(gl.had_qkv), pre, part, acts, xq, cap, rows, y)?;
                let mut b = g.stream.launch_builder(&g.k.head_norm);
                b.arg(&*y).arg(&stride).arg(&zero).arg(&mut *q).arg(&qdi).arg(&hdi).arg(&l.q_norm).arg(&eps).arg(&cs).arg(&sn).arg(&zero);
                unsafe { b.launch(head(nh)) }.map(|_| ()).map_err(e)
            })?;
            lap!(0);
            // keys and values into the cache, at this token's position
            if !gl.reuse {
                // (never cropped: every non-shared layer precedes first_reuse)
                let (koff, voff) = (qd as i32, (qd + kvd) as i32);
                {
                    let mut dst = ckv.k[li].slice_mut((pos0 - if slides(g4, gl.full) { ckv.base } else { 0 }) * kvd..);
                    let mut b = g.stream.launch_builder(&g.k.head_norm);
                    b.arg(&*y).arg(&stride).arg(&koff).arg(&mut dst).arg(&kvi).arg(&hdi).arg(l.k_norm.as_ref().ok_or("k_norm missing")?).arg(&eps).arg(&cs).arg(&sn).arg(&one);
                    unsafe { b.launch(head(gl.nkv)) }.map_err(e)?;
                }
                let mut dst = ckv.v[li].slice_mut((pos0 - if slides(g4, gl.full) { ckv.base } else { 0 }) * kvd..);
                let mut b = g.stream.launch_builder(&g.k.head_norm);
                b.arg(&*y).arg(&stride).arg(&voff).arg(&mut dst).arg(&kvi).arg(&hdi).arg(&null).arg(&eps).arg(&null).arg(&null).arg(&one);
                unsafe { b.launch(head(gl.nkv)) }.map_err(e)?;
            }
            lap!(1);
            {
                let src = gl.kv_src;
                let window = if gl.full { 0 } else { g4.window };
                // positions relative to what the source layer's buffer holds (keys are already roped)
                let base = if slides(g4, g4.layers[src].full) { ckv.base } else { 0 };
                attend(g, q, &ckv.k[src], &ckv.v[src], nh, gl.nkv, hd, pos0 + off - base, window, rows, att, fa_o, fa_ml)?;
            }
            lap!(2);
            // the rest of the layer: output projection, MLP, per-layer input
            self.g4_seg(graphs, warm, seg_on, (sk, li, 1 | nk, mk, 0), || {
                self.g4_lin(&l.o, att, qd, had(gl.had_o), pre, part, acts, xq, cap, rows, y)?;
                norm_add(g, x, y, &l.norms[1], rows, d, eps, 1.0)?;
                lap!(3);
                norm(g, x, a, &l.norms[2], rows, d, eps)?;
                self.g4_lin(&l.gu, a, d, had(gl.had_gu), pre, part, acts, xq, cap, rows, y)?;
                gelu_mul(g, y, 2 * ff, 0, y, 2 * ff, ff, ffb, ff, rows)?;
                self.g4_lin(&l.down, ffb, ff, had(gl.had_down), pre, part, acts, xq, cap, rows, y)?;
                norm_add(g, x, y, &l.norms[3], rows, d, eps, 1.0)?;
                lap!(4);
                self.g4_lin(&l.ple_gate, x, d, None, pre, part, acts, xq, cap, rows, y)?;
                gelu_mul(g, y, p, 0, ple, nl_all * p, off * nl_all * p + li * p, pg, p, rows)?;
                self.g4_lin(&l.ple_proj, pg, p, None, pre, part, acts, xq, cap, rows, y)?;
                norm_add(g, x, y, &l.norms[4], rows, d, eps, gl.scalar)?;
                lap!(5);
                Ok(())
            })?;
        }
        let ev1 = if evon { Some(g.stream.record_event(evf).map_err(e)?) } else { None };
        if g4_enq() && n <= PLE_DEV {
            ENQ4[0].fetch_add(t_enq.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            if ENQ4[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 == 100 {
                let t = ENQ4[0].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e8;
                ENQ4[1].store(0, std::sync::atomic::Ordering::Relaxed);
                eprintln!("[g4enq] CPU time to queue the layers of one token: {t:.2} ms");
            }
        }
        kv.len = total;
        kv.floor = if ckv.base > 0 { ckv.base + g4.window - 1 } else { 0 };
        let nl = n - from;
        if nl == 0 {
            // not synced: the host prepares the next chunk while this one runs (it waits there before launching)
            return Ok(Logits { vocab: g4.vocab, data: Vec::new(), argmax: Vec::new(), hidden: Vec::new() });
        }
        // x holds rows off..n; the head takes from..n
        norm(g, x, a, out_norm, n - off, d, eps)?;
        if from > off {
            g.stream.memcpy_dtod(&a.slice((from - off) * d..(n - off) * d), &mut x.slice_mut(0..nl * d)).map_err(e)?;
            std::mem::swap(x, a);
        }
        // the target's final hidden states, for the multi-token-prediction drafter
        let mut hidden = Vec::new();
        if self.want_hidden.load(std::sync::atomic::Ordering::Relaxed) {
            hidden = vec![0f32; nl * d];
            g.stream.memcpy_dtoh(&a.slice(0..nl * d), &mut hidden).map_err(e)?;
        }
        // logits buffer: grown to the number of rows asked for
        if logits.len() < nl * g4.vocab {
            *logits = g.zeros(nl * g4.vocab)?;
        }
        let mut data = vec![0f32; nl * g4.vocab];
        let ids = if let Some(h) = qat_head {
            // int2 head on the f32 hidden state (no activation rounding: the state goes in as three int8 digits)
            let (rows, cols, nt) = (g4.vocab as i32, h.cols as i32, nl as i32);
            assert!(xq.len() >= nl * (3 * h.cols + 16), "activation scratch too small for the head");
            let mut b = g.stream.launch_builder(&g.k.qat_head_q);
            b.arg(&*a).arg(&cols).arg(&nt).arg(&mut *xq);
            unsafe { b.launch(cfg(nl, 256)) }.map_err(e)?;
            let mut b = g.stream.launch_builder(&g.k.qat_head);
            b.arg(&h.w).arg(&h.scale).arg(&rows).arg(&cols).arg(&*xq).arg(&nt).arg(&mut *logits);
            let lc = LaunchConfig { grid_dim: (g4.vocab.div_ceil(32) as u32, nl as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(lc) }.map_err(e)?;
            self.g4_softcap(g4, logits, nl)?;
            g.stream.memcpy_dtoh(&logits.slice(0..nl * g4.vocab), &mut data).map_err(e)?;
            g.sync()?;
            trit::gemma4::argmax_rows(&data, g4.vocab)
        } else {
        let act = match acts.entry((g4.dp, 32)) {
            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => v.insert(g.alloc_act(g4.dp, 32, cap)?),
        };
        if g4.dp != d {
            prep(g, a, pre, nl, d, g4.dp, None)?;
            g.quantize(pre, nl, act, false)?;
        } else {
            g.quantize(a, nl, act, false)?;
        }
        let ids = self.run_head(q8, q4.as_ref(), act, nl, mode, logits, topk)?;
        self.g4_softcap(g4, logits, nl)?;
        g.stream.memcpy_dtoh(&logits.slice(0..nl * g4.vocab), &mut data).map_err(e)?;
        ids
        };
        if prof && n <= PLE_DEV {
            PROF4[6].fetch_add(t_fwd.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            if PROF4[7].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 == 100 {
                let v: Vec<f64> = PROF4.iter().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e8).collect();
                eprintln!(
                    "[g4prof] ms per token: qkv {:.2} | kv write {:.2} | attention {:.2} | o proj {:.2} | mlp {:.2} | per-layer input {:.2} | whole forward {:.2} (the rest, head and host work: {:.2})",
                    v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[6] - v[..6].iter().sum::<f64>()
                );
            }
        }
        if let (Some(e0), Some(e1)) = (&ev0, &ev1) {
            let e2 = g.stream.record_event(evf).map_err(e)?;
            let ns = |ms: f32| (ms as f64 * 1e6) as u64;
            EV4[0].fetch_add(ns(e0.elapsed_ms(e1).map_err(e)?), std::sync::atomic::Ordering::Relaxed);
            EV4[1].fetch_add(ns(e1.elapsed_ms(&e2).map_err(e)?), std::sync::atomic::Ordering::Relaxed);
            EV4[2].fetch_add(t_fwd.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            if EV4[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 == 100 {
                let v: Vec<f64> = EV4.iter().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e8).collect();
                eprintln!("[g4ev] per token: layers on the GPU {:.2} ms | head, logits copy {:.2} ms | whole forward call {:.2} ms (host work before the layers and waiting: {:.2})", v[0], v[1], v[2], v[2] - v[0] - v[1]);
            }
        }
        Ok(Logits { vocab: g4.vocab, data, argmax: ids, hidden })
    }

    /// softcap of the logits rows on the device (cheaper than a host pass over 262k values per token)
    fn g4_softcap(&self, g4: &G4, logits: &mut CudaSlice<f32>, nl: usize) -> Result<(), String> {
        let Some(cap) = g4.softcap else { return Ok(()) };
        let total = nl * g4.vocab;
        let ti = total as i32;
        let mut b = self.g.stream.launch_builder(&self.g.k.softcap);
        b.arg(&mut *logits).arg(&ti).arg(&cap);
        unsafe { b.launch(cfg(total.div_ceil(256), 256)) }.map(|_| ()).map_err(e)
    }
}


// ------------------------------------------------------------------------------------------------------------
// Multi-token-prediction drafter (Google's Gemma 4 "assistant" model, see cuda/mtp.cu): 4 layers that only compute
// queries and attend over the target's own cached keys and values, fed with the embedding of the newest token and the
// target's final hidden state (then the drafter's own projected state). One token per step, greedy.
struct MLayer {
    full: bool,
    hd: usize,
    q: CudaSlice<u16>,
    o: CudaSlice<u16>,
    gate: CudaSlice<u16>,
    up: CudaSlice<u16>,
    down: CudaSlice<u16>,
    in_norm: CudaSlice<f32>,
    post_attn: CudaSlice<f32>,
    pre_ff: CudaSlice<f32>,
    post_ff: CudaSlice<f32>,
    q_norm: CudaSlice<f32>,
    scalar: f32,
}
pub(super) struct Mtp {
    d: usize,
    bb: usize,
    nq: usize,
    ff: usize,
    ncent: usize,
    topk: usize,
    per: usize,
    eps: f32,
    pre: CudaSlice<u16>,
    post: CudaSlice<u16>,
    layers: Vec<MLayer>,
    final_norm: CudaSlice<f32>,
    embed: CudaSlice<u16>,
    centroids: CudaSlice<u16>,
    order: CudaSlice<i32>,
    // scratch
    din: CudaSlice<f32>,
    x: CudaSlice<f32>,
    a: CudaSlice<f32>,
    qb: CudaSlice<f32>,
    qn: CudaSlice<f32>,
    att: CudaSlice<f32>,
    yg: CudaSlice<f32>,
    yu: CudaSlice<f32>,
    ffo: CudaSlice<f32>,
    y1: CudaSlice<f32>,
    hproj: CudaSlice<f32>,
    clog: CudaSlice<f32>,
    sel: CudaSlice<i32>,
    cl: CudaSlice<f32>,
    ct: CudaSlice<i32>,
    tok: CudaSlice<i32>,
    conf: CudaSlice<f32>,
    rope: [CudaSlice<f32>; 4],
    fa_o: CudaSlice<f32>,
    fa_ml: CudaSlice<f32>,
}

impl CudaEngine {
    fn mtp_mv(&self, w: &CudaSlice<u16>, rows: usize, cols: usize, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>) -> Result<(), String> {
        let g = &self.g;
        let (r, c) = (rows as i32, cols as i32);
        let mut b = g.stream.launch_builder(&g.k.mtp_matvec);
        b.arg(w).arg(&r).arg(&c).arg(x).arg(y);
        unsafe { b.launch(cfg(rows.div_ceil(8), 256)) }.map(|_| ()).map_err(e)
    }

    /// Load the drafter from a directory holding its config.json and model.safetensors.
    pub(super) fn g4_load_mtp(&self, dir: &str) -> Result<(), String> {
        use trit::json::Json;
        let g = &self.g;
        let cfg_text = std::fs::read_to_string(format!("{dir}/config.json")).map_err(|er| format!("{dir}/config.json: {er}"))?;
        let j = Json::parse(&cfg_text)?;
        let tc = j.at("text_config");
        let (d, bb, nl) = (tc.at("hidden_size").usize(), j.at("backbone_hidden_size").usize(), tc.at("num_hidden_layers").usize());
        let (nq, ff) = (tc.at("num_attention_heads").usize(), tc.at("intermediate_size").usize());
        let (hd_s, hd_f) = (tc.at("head_dim").usize(), tc.at("global_head_dim").usize());
        let (ncent, topk, vocab) = (j.at("num_centroids").usize(), j.at("centroid_intermediate_top_k").usize(), tc.at("vocab_size").usize());
        let eps = tc.at("rms_norm_eps").f64() as f32;
        if d != 256 || ncent != 2048 || vocab % ncent != 0 || topk > 64 || tc.at("hidden_size_per_layer_input").usize() != 0 {
            return Err("this drafter's shape is not supported by the kernels (hidden 256, 2048 centroids)".into());
        }
        let types: Vec<bool> = tc.at("layer_types").arr().iter().map(|t| t.str() == "full_attention").collect();
        let st = trit::safetensors::StFile::open(&format!("{dir}/model.safetensors"))?;
        let bf = |n: &str| -> Result<CudaSlice<u16>, String> { g.upload(&st.bf16_bits(n)?) };
        let f32u = |n: &str| -> Result<CudaSlice<f32>, String> { g.upload(&st.f32s(n)?) };
        let mut layers = Vec::new();
        for (li, &full) in types.iter().enumerate().take(nl) {
            let p = format!("model.layers.{li}");
            layers.push(MLayer {
                full,
                hd: if full { hd_f } else { hd_s },
                q: bf(&format!("{p}.self_attn.q_proj.weight"))?,
                o: bf(&format!("{p}.self_attn.o_proj.weight"))?,
                gate: bf(&format!("{p}.mlp.gate_proj.weight"))?,
                up: bf(&format!("{p}.mlp.up_proj.weight"))?,
                down: bf(&format!("{p}.mlp.down_proj.weight"))?,
                in_norm: f32u(&format!("{p}.input_layernorm.weight"))?,
                post_attn: f32u(&format!("{p}.post_attention_layernorm.weight"))?,
                pre_ff: f32u(&format!("{p}.pre_feedforward_layernorm.weight"))?,
                post_ff: f32u(&format!("{p}.post_feedforward_layernorm.weight"))?,
                q_norm: f32u(&format!("{p}.self_attn.q_norm.weight"))?,
                scalar: st.f32s(&format!("{p}.layer_scalar"))?[0],
            });
        }
        let order: Vec<i32> = st.i64s("masked_embedding.token_ordering")?.iter().map(|&v| v as i32).collect();
        let hmax = hd_s.max(hd_f);
        let mtp = Mtp {
            d,
            bb,
            nq,
            ff,
            ncent,
            topk,
            per: vocab / ncent,
            eps,
            pre: bf("pre_projection.weight")?,
            post: bf("post_projection.weight")?,
            layers,
            final_norm: f32u("model.norm.weight")?,
            embed: bf("model.embed_tokens.weight")?,
            centroids: bf("masked_embedding.centroids.weight")?,
            order: g.upload(&order)?,
            din: g.zeros(2 * bb)?,
            x: g.zeros(d)?,
            a: g.zeros(d)?,
            qb: g.zeros(nq * hmax)?,
            qn: g.zeros(nq * hmax)?,
            att: g.zeros(nq * hmax)?,
            yg: g.zeros(ff)?,
            yu: g.zeros(ff)?,
            ffo: g.zeros(ff)?,
            y1: g.zeros(d)?,
            hproj: g.zeros(bb)?,
            clog: g.zeros(ncent)?,
            sel: g.zeros(64)?,
            cl: g.zeros(topk * (vocab / ncent))?,
            ct: g.zeros(topk * (vocab / ncent))?,
            tok: g.zeros(1)?,
            conf: g.zeros(1)?,
            rope: [g.zeros(hmax / 2)?, g.zeros(hmax / 2)?, g.zeros(hmax / 2)?, g.zeros(hmax / 2)?],
            fa_o: g.zeros(1)?,
            fa_ml: g.zeros(1)?,
        };
        g.sync()?;
        eprintln!("[mtp] drafter loaded from {dir}: {nl} layers, hidden {d}, {} candidates per step", topk * (vocab / ncent));
        self.st.lock().unwrap().mtp = Some(mtp);
        Ok(())
    }

    /// Draft `k` tokens after `last` (at position `ctx`); see `Backend::mtp_draft`.
    pub(super) fn g4_mtp_draft(&self, m: &Model, kv: &KvCache, last: u32, ctx: usize, hidden: &[f32], k: usize, min_conf: (f32, f32)) -> Option<Vec<(u32, f32)>> {
        let g4 = m.g4.as_deref()?;
        let mut st = self.st.lock().unwrap();
        let st = &mut *st;
        let kkey = (kv as *const KvCache as usize, g4.layers[0].q.id);
        let ckv = st.g4kv.get(&kkey)?;
        let mtp = st.mtp.as_mut()?;
        if ctx == 0 || hidden.len() < g4.d || mtp.bb != g4.d {
            return None;
        }
        match self.mtp_run(m, g4, ckv, mtp, last, ctx, &hidden[hidden.len() - g4.d..], k, min_conf) {
            Ok(v) => Some(v),
            Err(er) => {
                eprintln!("[mtp] drafting failed: {er}");
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_run(&self, m: &Model, g4: &G4, ckv: &G4Kv, mtp: &mut Mtp, last: u32, ctx: usize, h0: &[f32], k: usize, min_conf: (f32, f32)) -> Result<Vec<(u32, f32)>, String> {
        let g = &self.g;
        let Mtp { d, bb, nq, ff, ncent, topk, per, eps, pre, post, layers, final_norm, embed, centroids, order, din, x, a, qb, qn, att, yg, yu, ffo, y1, hproj, clog, sel, cl, ct, tok, conf, rope, fa_o, fa_ml } = mtp;
        let (d, bb, nq, ff, ncent, topk, per, eps) = (*d, *bb, *nq, *ff, *ncent, *topk, *per, *eps);
        // the target layers whose keys and values the drafter reads: the last sliding and the last full-attention ones
        let src_s = g4.layers.iter().find(|l| l.reuse && !l.full).ok_or("no sliding KV-shared layer")?.kv_src;
        let src_f = g4.layers.iter().find(|l| l.reuse && l.full).ok_or("no full-attention KV-shared layer")?.kv_src;
        let dump = std::env::var("TRIT_MTP_DUMP").ok();
        let (mut drafted, mut cur) = (Vec::new(), last);
        let mut emb0 = Vec::new();
        for step in 0..k {
            let emb = g4.embed(m, &[cur]);
            if step == 0 {
                emb0 = emb.clone();
            }
            g.stream.memcpy_htod(&emb, &mut din.slice_mut(0..bb)).map_err(e)?;
            if step == 0 {
                g.stream.memcpy_htod(h0, &mut din.slice_mut(bb..2 * bb)).map_err(e)?;
            } else {
                g.stream.memcpy_dtod(&*hproj, &mut din.slice_mut(bb..2 * bb)).map_err(e)?;
            }
            for (i, r) in [&g4.rope_sliding, &g4.rope_full].into_iter().enumerate() {
                let (c, s) = r.tables(ctx, 1);
                g.stream.memcpy_htod(&c, &mut rope[2 * i].slice_mut(0..c.len())).map_err(e)?;
                g.stream.memcpy_htod(&s, &mut rope[2 * i + 1].slice_mut(0..s.len())).map_err(e)?;
            }
            self.mtp_mv(pre, d, 2 * bb, din, x)?;
            for l in layers.iter() {
                let hd = l.hd;
                norm(g, x, a, &l.in_norm, 1, d, eps)?;
                self.mtp_mv(&l.q, nq * hd, d, a, qb)?;
                {
                    let ri = if l.full { 2 } else { 0 };
                    let (hdi, qdi, zero) = (hd as i32, (nq * hd) as i32, 0i32);
                    let mut b = g.stream.launch_builder(&g.k.head_norm);
                    b.arg(&*qb).arg(&qdi).arg(&zero).arg(&mut *qn).arg(&qdi).arg(&hdi).arg(&l.q_norm).arg(&eps).arg(&rope[ri]).arg(&rope[ri + 1]).arg(&zero);
                    unsafe { b.launch(LaunchConfig { grid_dim: (1, nq as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 }) }.map_err(e)?;
                }
                // keys 0..ctx of the target's cache: the query is the token at position ctx, whose own entry is not there
                let (src, window, sliding) = if l.full { (src_f, 0, false) } else { (src_s, g4.window, slides(g4, false)) };
                let qpos = ctx - 1 - if sliding { ckv.base } else { 0 };
                attend(g, qn, &ckv.k[src], &ckv.v[src], nq, 1, hd, qpos, window, 1, att, fa_o, fa_ml)?;
                self.mtp_mv(&l.o, d, nq * hd, att, y1)?;
                norm_add(g, x, y1, &l.post_attn, 1, d, eps, 1.0)?;
                norm(g, x, a, &l.pre_ff, 1, d, eps)?;
                self.mtp_mv(&l.gate, ff, d, a, yg)?;
                self.mtp_mv(&l.up, ff, d, a, yu)?;
                gelu_mul(g, yg, ff, 0, yu, ff, 0, ffo, ff, 1)?;
                self.mtp_mv(&l.down, d, ff, ffo, y1)?;
                norm_add(g, x, y1, &l.post_ff, 1, d, eps, l.scalar)?;
            }
            norm(g, x, a, final_norm, 1, d, eps)?;
            self.mtp_mv(post, bb, d, a, hproj)?;
            self.mtp_mv(centroids, ncent, d, a, clog)?;
            let (ki, pi, nc) = (topk as i32, per as i32, (topk * per) as i32);
            let mut b = g.stream.launch_builder(&g.k.mtp_topk);
            b.arg(&*clog).arg(&ki).arg(&mut *sel);
            unsafe { b.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 }) }.map_err(e)?;
            let mut b = g.stream.launch_builder(&g.k.mtp_cand);
            b.arg(&*embed).arg(&*order).arg(&*sel).arg(&*a).arg(&pi).arg(&nc).arg(&mut *cl).arg(&mut *ct);
            unsafe { b.launch(cfg((topk * per).div_ceil(8), 256)) }.map_err(e)?;
            let mut b = g.stream.launch_builder(&g.k.mtp_argmax);
            b.arg(&*cl).arg(&*ct).arg(&nc).arg(&mut *tok).arg(&mut *conf);
            unsafe { b.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 }) }.map_err(e)?;
            let (mut t, mut c) = ([0i32; 1], [0f32; 1]);
            g.stream.memcpy_dtoh(&*tok, &mut t).map_err(e)?;
            g.stream.memcpy_dtoh(&*conf, &mut c).map_err(e)?;
            g.sync()?;
            if c[0] < if step == 0 { min_conf.0 } else { min_conf.1 } {
                break; // not sure enough: the chain ends before this token
            }
            cur = t[0] as u32;
            drafted.push((cur, c[0]));
        }
        if let Some(path) = dump {
            // inputs of the first step and the keys / values it read, for the check against the Hugging Face model
            let rd = |buf: &CudaSlice<u16>, n: usize| -> Result<Vec<u8>, String> {
                let mut v = vec![0u16; n];
                g.stream.memcpy_dtoh(&buf.slice(0..n), &mut v).map_err(e)?;
                Ok(v.iter().flat_map(|x| x.to_le_bytes()).collect())
            };
            let (ks, vs, kf, vf) = (&ckv.k[src_s], &ckv.v[src_s], &ckv.k[src_f], &ckv.v[src_f]);
            let (hs, hf) = (g4.layers[src_s].hd, g4.layers[src_f].hd);
            std::fs::write(format!("{path}.ks.bin"), rd(ks, ctx * hs)?).map_err(|er| er.to_string())?;
            std::fs::write(format!("{path}.vs.bin"), rd(vs, ctx * hs)?).map_err(|er| er.to_string())?;
            std::fs::write(format!("{path}.kf.bin"), rd(kf, ctx * hf)?).map_err(|er| er.to_string())?;
            std::fs::write(format!("{path}.vf.bin"), rd(vf, ctx * hf)?).map_err(|er| er.to_string())?;
            let list = |v: &[f32]| v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(",");
            let json = format!("{{\"ctx\":{ctx},\"last\":{last},\"base\":{},\"hs\":{hs},\"hf\":{hf},\"emb\":[{}],\"hidden\":[{}],\"draft\":{:?}}}", ckv.base, list(&emb0), list(h0), drafted.iter().map(|d| d.0).collect::<Vec<_>>());
            std::fs::write(format!("{path}.json"), json).map_err(|er| er.to_string())?;
        }
        Ok(drafted)
    }
}
