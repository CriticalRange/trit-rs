//! Device-resident gemma4 forward (same math as `trit::gemma4::forward`): activations and the KV cache stay on the
//! GPU; the host only prepares the embeddings, the per-layer inputs (PLE rows read from the file) and rope tables.
//! The primitives (cuda/g4.cu) are architecture independent.
//!
//! Trailing KV-shared layers write nothing to the cache, so they run only for the tokens whose logits are asked for
//! (rows `from..n`), as llama.cpp does; a prompt chunk without logits stops after the last KV-writing layer.

use super::*;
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
    cap: usize,
    /// per layer (empty buffers for KV-shared layers), fp16
    k: Vec<CudaSlice<u16>>,
    v: Vec<CudaSlice<u16>>,
}

fn fusable(ws: &[&Linear]) -> bool {
    ws.iter().all(|w| !matches!(w.kind, LinKind::F32(_) | LinKind::Qat(_)) && std::mem::discriminant(&w.kind) == std::mem::discriminant(&ws[0].kind))
}

/// VRAM kept free beyond the KV cache: scratch buffers, logits of a prompt batch, driver overhead
const MARGIN: usize = 192 << 20;

/// KV bytes per context position (fp16 keys and values of every layer that writes the cache)
fn kv_bytes_per_token(g: &G4) -> usize {
    g.layers.iter().filter(|l| !l.reuse).map(|l| 4 * l.nkv * l.hd).sum()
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

/// src (n x c) -> dst (n x cp): optional online Hadamard, zero padding
#[allow(clippy::too_many_arguments)]
fn prep(g: &Cuda, src: &CudaSlice<f32>, dst: &mut CudaSlice<f32>, n: usize, c: usize, cp: usize, had: Option<(&trit::had::Had, &CudaSlice<f32>)>) -> Result<(), String> {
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

fn norm(g: &Cuda, src: &CudaSlice<f32>, dst: &mut CudaSlice<f32>, w: &CudaSlice<f32>, n: usize, d: usize, eps: f32) -> Result<(), String> {
    let di = d as i32;
    let mut b = g.stream.launch_builder(&g.k.norm);
    b.arg(src).arg(dst).arg(w).arg(&di).arg(&eps);
    unsafe { b.launch(cfg(n, 256)) }.map(|_| ()).map_err(e)
}
#[allow(clippy::too_many_arguments)]
fn norm_add(g: &Cuda, x: &mut CudaSlice<f32>, o: &CudaSlice<f32>, w: &CudaSlice<f32>, n: usize, d: usize, eps: f32, scale: f32) -> Result<(), String> {
    let di = d as i32;
    let mut b = g.stream.launch_builder(&g.k.norm_add);
    b.arg(x).arg(o).arg(w).arg(&di).arg(&eps).arg(&scale);
    unsafe { b.launch(cfg(n, 256)) }.map(|_| ()).map_err(e)
}
/// out[t*w + i] = gelu_tanh(a[t*astride + a_off + i]) * b[t*bstride + b_off + i]
#[allow(clippy::too_many_arguments)]
fn gelu_mul(g: &Cuda, a: &CudaSlice<f32>, astride: usize, a_off: usize, bb: &CudaSlice<f32>, bstride: usize, b_off: usize, out: &mut CudaSlice<f32>, w: usize, n: usize) -> Result<(), String> {
    let (s0, o0, s1, o1, wi, total) = (astride as i32, a_off as i32, bstride as i32, b_off as i32, w as i32, (n * w) as i32);
    let mut b = g.stream.launch_builder(&g.k.gelu_mul);
    b.arg(a).arg(&s0).arg(&o0).arg(bb).arg(&s1).arg(&o1).arg(out).arg(&wi).arg(&total);
    unsafe { b.launch(cfg((n * w).div_ceil(256), 256)) }.map(|_| ()).map_err(e)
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
        for p in &w.parts {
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
                    let mma = g.tensor_cores && n >= 4;
                    let (total, cols, bits, s_in) = ((n * m.cols) as i32, m.cols as i32, m.bits as i32, m.s_in);
                    let layout = if mma { 8 } else { bits }; // natural activation order for mma
                    debug_assert_eq!(cols as usize, w.cols);
                    let mut b = g.stream.launch_builder(&g.k.qat_quant);
                    b.arg(x).arg(&total).arg(&s_in).arg(&layout).arg(&mut *xq);
                    unsafe { b.launch(cfg((n * m.cols).div_ceil(256), 256)) }.map_err(e)?;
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
                    let bmv = !mma && n > 1;
                    let kern = if mma { &g.k.qat_mma[bi + 3 * nti] } else if bmv { &g.k.qat_bmv[bi] } else { &g.k.qat_mv[bi] };
                    // 64+ tokens: the tiled GEMM (same integers), when its 64 x 64 tiles fill the GPU at least twice
                    let tiled = mma && n >= 64 && m.cols % 64 == 0 && p.rows.div_ceil(64) * n.div_ceil(64) >= 2 * g.sms.max(1) as usize;
                    let kern = if tiled { &g.k.qat_gemm[bi] } else { kern };
                    let mut b = g.stream.launch_builder(kern);
                    b.arg(&m.w).arg(&m.scale).arg(&rows).arg(&cols).arg(&*xq).arg(&s_in).arg(&s_out);
                    if mma || bmv {
                        b.arg(&nt);
                    }
                    b.arg(out);
                    let grid = if tiled { (p.rows.div_ceil(64), n.div_ceil(64)) } else if mma { (p.rows.div_ceil(32), n.div_ceil(8 << nti)) } else if bmv { (p.rows.div_ceil(32), n.div_ceil(QAT_BMV_T)) } else { (p.rows.div_ceil(32), n) };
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
            if split {
                let (r, ds, o, total) = (p.rows as i32, w.rows as i32, off as i32, (n * p.rows) as i32);
                let mut b = g.stream.launch_builder(&g.k.scatter);
                b.arg(&*part).arg(&r).arg(&mut *y).arg(&ds).arg(&o).arg(&total);
                unsafe { b.launch(cfg((n * p.rows).div_ceil(256), 256)) }.map_err(e)?;
            }
            off += p.rows;
        }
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
            free.saturating_sub(MARGIN) / kv_bytes_per_token(g4).max(1)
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
            acts: HashMap::new(),
        })
    }

    /// Make the device KV cache hold `total` positions. Grows by doubling while VRAM allows, else just enough; each
    /// buffer is replaced on its own, so the transient cost is one layer, not a second cache.
    fn g4_grow_kv(&self, g4: &G4, ck: &mut G4Kv, pos0: usize, total: usize, reserve: usize) -> Result<(), String> {
        let g = &self.g;
        if total <= ck.cap {
            return Ok(());
        }
        let per = kv_bytes_per_token(g4);
        let largest = g4.layers.iter().filter(|l| !l.reuse).map(|l| 2 * l.nkv * l.hd).max().unwrap_or(0);
        let free = g.mem_info().0;
        let fits = |cap: usize| (cap - ck.cap) * per + cap * largest + MARGIN <= free;
        // a known final length is allocated once (growing in steps fragments VRAM); else double
        let cap = [reserve.max(total).next_multiple_of(256), if reserve > total { 0 } else { total.max(256).next_power_of_two() }, total.next_multiple_of(1024), total]
            .into_iter()
            .find(|&c| c >= total && fits(c))
            .ok_or_else(|| {
                let room = ck.cap + free.saturating_sub(MARGIN + ck.cap * largest) / (per + largest).max(1);
                format!(
                    "a context of {total} tokens does not fit in VRAM: the KV cache needs {} MB, {} MB are free and {} MB are already in it (about {room} tokens fit on this GPU). Use a shorter context or --backend cpu",
                    (total * per) >> 20,
                    free >> 20,
                    (ck.cap * per) >> 20
                )
            })?;
        for (li, l) in g4.layers.iter().enumerate() {
            let w = if l.reuse { 0 } else { l.nkv * l.hd };
            for buf in [&mut ck.k, &mut ck.v] {
                let mut nb = g.zeros::<u16>(cap * w)?;
                if li < buf.len() {
                    if pos0 > 0 && w > 0 {
                        g.stream.memcpy_dtod(&buf[li].slice(0..pos0 * w), &mut nb.slice_mut(0..pos0 * w)).map_err(e)?;
                        g.sync()?;
                    }
                    buf[li] = nb;
                } else {
                    buf.push(nb);
                }
            }
        }
        ck.cap = cap;
        Ok(())
    }

    pub(super) fn forward_g4(&self, m: &Model, g4: &G4, kv: &mut KvCache, tokens: &[u32], from: usize, mode: HeadMode) -> Result<Logits, String> {
        let g = &self.g;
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
        let ckv = st.g4kv.entry(kkey).or_insert_with(|| G4Kv { cap: 0, k: Vec::new(), v: Vec::new() });
        self.g4_grow_kv(g4, ckv, pos0, total, kv.reserve)?;

        if dm.sc.as_ref().map_or(true, |s| s.cap < n) {
            dm.sc = None;
            dm.sc = Some(self.g4_scratch(dm, g4, n.max(16).next_multiple_of(16))?);
        }
        let G4Dev { layers, hads, out_norm, q8, q4, qat_head, ple_mp, ple_norm, sc, .. } = dm;
        let Sc { cap, x, a, pre, y, q, att, ff: ffb, pg, ple, part, xq, rope, logits, ctx: ctx_dev, fa_o, fa_ml, topk, acts } = sc.as_mut().unwrap();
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
        if ple_dev {
            self.g4_lin(ple_mp, x, d, None, pre, part, acts, xq, cap, n, ctx_dev)?;
            let (pi, ps, is) = (p as i32, g4.ple_proj_scale, g4.ple_input_scale);
            let mut b = g.stream.launch_builder(&g.k.ple_finish);
            b.arg(&*ctx_dev).arg(&mut *ple).arg(&*ple_norm).arg(&pi).arg(&ps).arg(&eps).arg(&is);
            unsafe { b.launch(cfg(n * nl_all, 256)) }.map_err(e)?;
        }
        for (i, r) in [&g4.rope_sliding, &g4.rope_full].into_iter().enumerate() {
            let (c, s) = r.tables(pos0, n);
            g.stream.memcpy_htod(&c, &mut rope[2 * i].slice_mut(0..c.len())).map_err(e)?;
            g.stream.memcpy_htod(&s, &mut rope[2 * i + 1].slice_mut(0..s.len())).map_err(e)?;
        }

        let first_reuse = g4.layers.iter().rposition(|l| !l.reuse).map_or(0, |i| i + 1);
        // rows of the batch still being computed: tokens off..n
        let (mut off, mut rows) = (0usize, n);
        for (li, (l, gl)) in layers.iter().zip(&g4.layers).enumerate() {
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
            // attention
            norm(g, x, a, &l.norms[0], rows, d, eps)?;
            self.g4_lin(&l.qkv, a, d, had(gl.had_qkv), pre, part, acts, xq, cap, rows, y)?;
            {
                let stride = l.qkv.rows as i32;
                let (cs, sn) = (rope[ri].slice(off * half..), rope[ri + 1].slice(off * half..));
                let (hdi, qdi, kvi) = (hd as i32, qd as i32, kvd as i32);
                let head = |nheads: usize| LaunchConfig { grid_dim: (rows as u32, nheads as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
                let null = 0u64;
                let (zero, one) = (0i32, 1i32);
                let mut b = g.stream.launch_builder(&g.k.head_norm);
                b.arg(&*y).arg(&stride).arg(&zero).arg(&mut *q).arg(&qdi).arg(&hdi).arg(&l.q_norm).arg(&eps).arg(&cs).arg(&sn).arg(&zero);
                unsafe { b.launch(head(nh)) }.map_err(e)?;
                if !gl.reuse {
                    // (never cropped: every non-shared layer precedes first_reuse)
                    let (koff, voff) = (qd as i32, (qd + kvd) as i32);
                    {
                        let mut dst = ckv.k[li].slice_mut(pos0 * kvd..);
                        let mut b = g.stream.launch_builder(&g.k.head_norm);
                        b.arg(&*y).arg(&stride).arg(&koff).arg(&mut dst).arg(&kvi).arg(&hdi).arg(l.k_norm.as_ref().ok_or("k_norm missing")?).arg(&eps).arg(&cs).arg(&sn).arg(&one);
                        unsafe { b.launch(head(gl.nkv)) }.map_err(e)?;
                    }
                    let mut dst = ckv.v[li].slice_mut(pos0 * kvd..);
                    let mut b = g.stream.launch_builder(&g.k.head_norm);
                    b.arg(&*y).arg(&stride).arg(&voff).arg(&mut dst).arg(&kvi).arg(&hdi).arg(&null).arg(&eps).arg(&null).arg(&null).arg(&one);
                    unsafe { b.launch(head(gl.nkv)) }.map_err(e)?;
                }
            }
            {
                let src = gl.kv_src;
                let window = if gl.full { 0 } else { g4.window };
                attend(g, q, &ckv.k[src], &ckv.v[src], nh, gl.nkv, hd, pos0 + off, window, rows, att, fa_o, fa_ml)?;
            }
            self.g4_lin(&l.o, att, qd, had(gl.had_o), pre, part, acts, xq, cap, rows, y)?;
            norm_add(g, x, y, &l.norms[1], rows, d, eps, 1.0)?;
            // MLP
            norm(g, x, a, &l.norms[2], rows, d, eps)?;
            self.g4_lin(&l.gu, a, d, had(gl.had_gu), pre, part, acts, xq, cap, rows, y)?;
            gelu_mul(g, y, 2 * ff, 0, y, 2 * ff, ff, ffb, ff, rows)?;
            self.g4_lin(&l.down, ffb, ff, had(gl.had_down), pre, part, acts, xq, cap, rows, y)?;
            norm_add(g, x, y, &l.norms[3], rows, d, eps, 1.0)?;
            // per-layer input
            self.g4_lin(&l.ple_gate, x, d, None, pre, part, acts, xq, cap, rows, y)?;
            gelu_mul(g, y, p, 0, ple, nl_all * p, off * nl_all * p + li * p, pg, p, rows)?;
            self.g4_lin(&l.ple_proj, pg, p, None, pre, part, acts, xq, cap, rows, y)?;
            norm_add(g, x, y, &l.norms[4], rows, d, eps, gl.scalar)?;
        }
        kv.len = total;
        let nl = n - from;
        if nl == 0 {
            // not synced: the host prepares the next chunk while this one runs (it waits there before launching)
            return Ok(Logits { vocab: g4.vocab, data: Vec::new(), argmax: Vec::new() });
        }
        // x holds rows off..n; the head takes from..n
        norm(g, x, a, out_norm, n - off, d, eps)?;
        if from > off {
            g.stream.memcpy_dtod(&a.slice((from - off) * d..(n - off) * d), &mut x.slice_mut(0..nl * d)).map_err(e)?;
            std::mem::swap(x, a);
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
        Ok(Logits { vocab: g4.vocab, data, argmax: ids })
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
