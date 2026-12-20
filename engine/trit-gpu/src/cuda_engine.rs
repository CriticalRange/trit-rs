//! `trit::model::Backend` on CUDA. `forward_batch` keeps weights, activations and the KV cache on the device:
//! per layer  add+rmsnorm+quant | fused qkv product | q/k-norm + rope + KV write | attention (+quant) | o product |
//! add+rmsnorm+quant | fused gate/up product | SwiGLU+Hadamard+quant | down product, then the head.
//! Products: batch 1 = dp4a matvec, batch > 1 = Tensor Core mma (mixed2 / G2), Q4 mma, Q8 per-token dp4a.
//! Host traffic per call: embeddings + rope tables up, logits (n x vocab) + argmax down.
//!
//! Device KV caches are keyed by the address of the host `KvCache` (the host struct only tracks `len`; its
//! vectors stay empty). Device copies of the model are keyed by the id of the first layer's q linear.

use crate::backend::*;
use crate::cuda::*;
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use std::collections::HashMap;
use std::sync::Mutex;
use trit::model::{Backend, Config, Head, HeadMode, KvCache, Linear, Logits, Model};

#[path = "cuda_g4.rs"]
mod g4;
#[path = "cuda_eg2.rs"]
mod eg2;
pub use eg2::Eg2Cuda;
#[path = "cuda_eg2_media.rs"]
mod eg2_media;
pub use eg2_media::TowersCuda;

fn e<E: std::fmt::Debug>(x: E) -> String {
    format!("{x:?}")
}

/// Opt-in switch for the Qwen forward: `TRIT_ATTN=shared` uses `cuda_ops::span_attention` (no CUDA graph).
fn shared_attention() -> bool {
    std::env::var("TRIT_ATTN").is_ok_and(|v| v == "shared")
}

pub enum DLin {
    G2(CuG2),
    Q8(CuQ8),
    Q4(CuQ4),
}
impl DLin {
    fn rows(&self) -> usize {
        match self {
            DLin::G2(m) => m.rows,
            DLin::Q8(m) => m.rows,
            DLin::Q4(m) => m.rows,
        }
    }
    fn cols(&self) -> usize {
        match self {
            DLin::G2(m) => m.cols,
            DLin::Q8(m) => m.cols,
            DLin::Q4(m) => m.cols,
        }
    }
    /// activation group size and P16 permutation
    fn act(&self) -> (usize, bool) {
        match self {
            DLin::G2(_) => (64, true),
            _ => (32, false),
        }
    }
}

struct DLayer {
    attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    qkv: DLin,
    o: DLin,
    gu: DLin,
    down: DLin,
}
struct Scratch {
    cap: usize,
    x: CudaSlice<f32>,
    yqkv: CudaSlice<f32>,
    q: CudaSlice<f32>,
    yo: CudaSlice<f32>,
    ygu: CudaSlice<f32>,
    ydown: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    cs: CudaSlice<f32>,
    sn: CudaSlice<f32>,
    acts: HashMap<(usize, usize), CuAct>,
    topk: CuTopk,
    pos0: CudaSlice<i32>,
    /// f32 attention output of contexts too long for the score buffer of the `attention` kernel
    att: CudaSlice<f32>,
}
struct DModel {
    cfg: Config,
    layers: Vec<DLayer>,
    out_norm: CudaSlice<f32>,
    q8: CuQ8,
    q4: Option<CuQ4>,
    had: Option<CuHad>,
    sc: Option<Scratch>,
}
struct DKv {
    gen: u64,
    cap: usize,
    k: Vec<CudaSlice<f32>>,
    v: Vec<CudaSlice<f32>>,
}

#[derive(Default)]
struct State {
    models: HashMap<usize, DModel>,
    kvs: HashMap<(usize, usize), DKv>,
    lins: HashMap<Vec<usize>, DLin>,
    heads: HashMap<usize, (CuQ8, Option<CuQ4>)>,
    graphs: HashMap<(usize, usize, usize, usize, u8, u64, usize), cudarc::driver::CudaGraph>,
    gen: u64,
    g4: HashMap<usize, g4::G4Dev>,
    g4kv: HashMap<(usize, usize), g4::G4Kv>,
    /// the multi-token-prediction drafter, once loaded
    mtp: Option<g4::Mtp>,
    /// CUDA graphs of the position-independent parts of a decode token's layers (cuda_g4.rs), and the keys that ran once
    g4graphs: HashMap<(usize, usize, u8, usize, usize), cudarc::driver::CudaGraph>,
    g4warm: std::collections::HashSet<(usize, usize, u8, usize, usize)>,
}

pub struct CudaEngine {
    pub g: Cuda,
    st: Mutex<State>,
    /// host matmul for the f32 linears (gemma4's small per-layer-input projections) and the host-side pool
    cpu: trit::cpu::CpuBackend,
    /// return the final hidden states with the logits (for the multi-token-prediction drafter)
    want_hidden: std::sync::atomic::AtomicBool,
}
// SAFETY: all device work is serialized through the Mutex; cudarc binds the context per call.
unsafe impl Sync for CudaEngine {}
unsafe impl Send for CudaEngine {}

impl CudaEngine {
    pub fn new() -> Result<CudaEngine, String> {
        Self::with_threads(trit::default_threads())
    }

    pub fn with_threads(threads: usize) -> Result<CudaEngine, String> {
        Ok(CudaEngine { g: Cuda::new(crate::backend::gpu_ordinal())?, st: Mutex::new(State::default()), cpu: trit::cpu::CpuBackend::new(threads), want_hidden: std::sync::atomic::AtomicBool::new(false) })
    }

    fn upload_lin(&self, ws: &[&Linear]) -> Result<DLin, String> {
        Ok(match fuse(ws)? {
            HostLin::G2(m) => DLin::G2(self.g.upload_g2(&m)?),
            HostLin::Q8(m) => DLin::Q8(self.g.upload_q8(&m)?),
            HostLin::Q4(m) => DLin::Q4(self.g.upload_q4(&m)?),
        })
    }

    fn upload_model(&self, m: &Model) -> Result<DModel, String> {
        let t = std::time::Instant::now();
        let g = &self.g;
        let mut layers = Vec::new();
        for l in &m.layers {
            layers.push(DLayer {
                attn_norm: g.upload(&l.attn_norm)?,
                ffn_norm: g.upload(&l.ffn_norm)?,
                q_norm: g.upload(&l.q_norm)?,
                k_norm: g.upload(&l.k_norm)?,
                qkv: self.upload_lin(&[&l.q, &l.k, &l.v])?,
                o: self.upload_lin(&[&l.o])?,
                gu: self.upload_lin(&[&l.gate, &l.up])?,
                down: self.upload_lin(&[&l.down])?,
            });
        }
        let had = match &m.had {
            Some(h) => {
                if m.cfg.d_ff != 6144 {
                    return Err("had_down needs d_ff = 6144".into());
                }
                if !matches!(layers[0].down, DLin::G2(_)) {
                    return Err("had_down with non-mixed2 ffn_down is not supported on the GPU".into());
                }
                Some(g.upload_had(&had_signs(h))?)
            }
            None => None,
        };
        let q8 = g.upload_q8(&m.head.q8)?;
        let q4 = match &m.head.screen {
            Some(s) => Some(g.upload_q4(s)?),
            None => None,
        };
        eprintln!("[cuda] uploaded {} in {:.1}s (VRAM free {} MB)", m.name, t.elapsed().as_secs_f64(), g.mem_info().0 >> 20);
        Ok(DModel { cfg: m.cfg.clone(), layers, out_norm: g.upload(&m.output_norm)?, q8, q4, had, sc: None })
    }

    fn scratch(&self, dm: &DModel, cap: usize) -> Result<Scratch, String> {
        let c = &dm.cfg;
        let g = &self.g;
        let rq = dm.layers[0].qkv.rows();
        let mut acts = HashMap::new();
        let l0 = &dm.layers[0];
        for (cols, lin) in [(c.d_model, &l0.qkv), (c.q_dim(), &l0.o), (c.d_model, &l0.gu), (c.d_ff, &l0.down)] {
            let (gs, _) = lin.act();
            if let std::collections::hash_map::Entry::Vacant(v) = acts.entry((cols, gs)) {
                v.insert(g.alloc_act(cols, gs, cap)?);
            }
        }
        acts.entry((c.d_model, 32)).or_insert(g.alloc_act(c.d_model, 32, cap)?);
        Ok(Scratch {
            cap,
            x: g.zeros(cap * c.d_model)?,
            yqkv: g.zeros(cap * rq)?,
            q: g.zeros(cap * c.q_dim())?,
            yo: g.zeros(cap * c.d_model)?,
            ygu: g.zeros(cap * 2 * c.d_ff)?,
            ydown: g.zeros(cap * c.d_model)?,
            logits: g.zeros(cap * c.vocab)?,
            cs: g.zeros(cap * c.head_dim / 2)?,
            sn: g.zeros(cap * c.head_dim / 2)?,
            acts,
            topk: g.alloc_topk(c.vocab, cap)?,
            pos0: g.zeros(1)?,
            att: g.zeros(cap * c.q_dim())?,
        })
    }

    /// y (ntok x rows) = act @ W^T
    fn run_lin(&self, w: &DLin, a: &CuAct, ntok: usize, y: &mut CudaSlice<f32>) -> Result<(), String> {
        let g = &self.g;
        match w {
            DLin::G2(m) => {
                if ntok == 1 {
                    g.matvec(m, a, y, 1)
                } else {
                    g.matmul(m, a, y, BatchPath::Mma)
                }
            }
            DLin::Q4(m) => g.q4_matmul(m, a, y),
            DLin::Q8(m) => {
                let (r, c) = (m.rows as i32, m.cols as i32);
                for t in 0..ntok {
                    let xq = a.xq.slice(t * a.cols..);
                    let sx = a.sx.slice(t * a.cols / 32..);
                    let mut yv = y.slice_mut(t * m.rows..);
                    let mut b = g.stream.launch_builder(&g.k.q8_mv);
                    b.arg(&m.w).arg(&m.d).arg(&r).arg(&c).arg(&xq).arg(&sx).arg(&mut yv);
                    unsafe { b.launch(cfg(m.rows.div_ceil(2).div_ceil(8), 256)) }.map_err(e)?;
                }
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn norm_quant(&self, x: &mut CudaSlice<f32>, delta: Option<&CudaSlice<f32>>, w: &CudaSlice<f32>, d: usize, eps: f32, tok0: usize, n: usize, a: &mut CuAct) -> Result<(), String> {
        let g = &self.g;
        let null = 0u64;
        let (di, t0, gs, perm, tpad) = (d as i32, tok0 as i32, a.gs as i32, (a.gs == 64) as i32, a.tpad as i32);
        let mut b = g.stream.launch_builder(&g.k.add_rmsnorm_quant);
        b.arg(x);
        match delta {
            Some(dl) => b.arg(dl),
            None => b.arg(&null),
        };
        b.arg(w).arg(&di).arg(&eps).arg(&t0).arg(&null).arg(&mut a.xq).arg(&mut a.sx).arg(&mut a.sumq).arg(&mut a.meta).arg(&gs).arg(&perm).arg(&tpad);
        unsafe { b.launch(cfg(n, 256)) }.map_err(e)?;
        a.ntok = n;
        Ok(())
    }

    fn ensure_kv(&self, kvs: &mut HashMap<(usize, usize), DKv>, gen: &mut u64, key: (usize, usize), c: &Config, len: usize, need: usize) -> Result<(), String> {
        let g = &self.g;
        let kvd = c.kv_dim();
        if !kvs.contains_key(&key) {
            if len > 0 {
                return Err("device KV cache missing for a non-empty KvCache (was the cache moved?)".into());
            }
            let cap = need.max(256).next_power_of_two();
            let mut k = Vec::new();
            let mut v = Vec::new();
            for _ in 0..c.n_layer {
                k.push(g.zeros::<f32>(cap * kvd)?);
                v.push(g.zeros::<f32>(cap * kvd)?);
            }
            *gen += 1;
            kvs.insert(key, DKv { gen: *gen, cap, k, v });
        }
        let kv = kvs.get_mut(&key).unwrap();
        if need > kv.cap {
            let cap = need.next_power_of_two();
            for l in 0..c.n_layer {
                for buf in [&mut kv.k[l], &mut kv.v[l]] {
                    let mut nb = g.zeros::<f32>(cap * kvd)?;
                    if len > 0 {
                        g.stream.memcpy_dtod(&buf.slice(0..len * kvd), &mut nb.slice_mut(0..len * kvd)).map_err(e)?;
                    }
                    *buf = nb;
                }
            }
            kv.cap = cap;
            *gen += 1;
            kv.gen = *gen;
        }
        Ok(())
    }

    /// head over `nl` rows of the head activation; returns argmax; logits stay in sc.logits
    fn run_head(&self, q8: &CuQ8, q4: Option<&CuQ4>, a: &mut CuAct, nl: usize, mode: HeadMode, logits: &mut CudaSlice<f32>, topk: &mut CuTopk) -> Result<Vec<u32>, String> {
        let g = &self.g;
        let two = self.enqueue_head(q8, q4, a, nl, mode, logits, topk)?;
        let ids = g.download(if two { &topk.out_i } else { &topk.sel_i })?;
        Ok((0..nl).map(|t| ids[t * 64] as u32).collect())
    }
    /// head kernels only (no host sync); returns true if the argmax is in topk.out_i (two-stage), else sel_i
    #[allow(clippy::too_many_arguments)]
    fn enqueue_head(&self, q8: &CuQ8, q4: Option<&CuQ4>, a: &mut CuAct, nl: usize, mode: HeadMode, logits: &mut CudaSlice<f32>, topk: &mut CuTopk) -> Result<bool, String> {
        let g = &self.g;
        let vocab = q8.rows;
        a.ntok = nl;
        match (mode, q4) {
            (HeadMode::TwoStage(k), Some(q4)) => {
                assert!(k <= 64, "two-stage k > 64 not supported on the GPU");
                g.head_two_stage(q4, q8, a, logits, topk, k)?;
                Ok(true)
            }
            _ => {
                let (r, c) = (q8.rows as i32, q8.cols as i32);
                if nl > 1 {
                    let nt = nl as i32;
                    let mut b = g.stream.launch_builder(&g.k.q8_mm8);
                    b.arg(&q8.w).arg(&q8.d).arg(&r).arg(&c).arg(&a.xq).arg(&a.sx).arg(&nt).arg(&mut *logits);
                    let lc = LaunchConfig { grid_dim: (q8.rows.div_ceil(8) as u32, nl.div_ceil(8) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                    unsafe { b.launch(lc) }.map_err(e)?;
                }
                for t in 0..if nl > 1 { 0 } else { nl } {
                    let xq = a.xq.slice(t * a.cols..);
                    let sx = a.sx.slice(t * a.cols / 32..);
                    let mut yv = logits.slice_mut(t * vocab..);
                    let mut b = g.stream.launch_builder(&g.k.q8_mv);
                    b.arg(&q8.w).arg(&q8.d).arg(&r).arg(&c).arg(&xq).arg(&sx).arg(&mut yv);
                    unsafe { b.launch(cfg(q8.rows.div_ceil(2).div_ceil(8), 256)) }.map_err(e)?;
                }
                g.topk_fast(logits, vocab, nl, topk)?;
                Ok(false)
            }
        }
    }

    /// All kernels of one forward call (layers, final norm, head), no host sync. `pos0p` = device pointer of
    /// the position (CUDA-graph replay) or 0 to use `pos0`; `smem` = attention dynamic shared memory bytes.
    #[allow(clippy::too_many_arguments)]
    fn enqueue(&self, c: &Config, dm: &mut DModel, dkv: &mut DKv, n: usize, from: usize, mode: HeadMode, pos0: usize, pos0p: u64, smem: u32) -> Result<bool, String> {
        let g = &self.g;
        let (d, qd, kvd, hd, ff) = (c.d_model, c.q_dim(), c.kv_dim(), c.head_dim, c.d_ff);
        let DModel { layers, out_norm, q8, q4, had, sc, .. } = dm;
        let sc = sc.as_mut().unwrap();
        let rq = qd + 2 * kvd;
        let scale = 1.0 / (hd as f32).sqrt();
        let null = 0u64;
        for (li, l) in layers.iter().enumerate() {
            let ka = l.qkv.act();
            {
                let delta = if li == 0 { None } else { Some(&sc.ydown) };
                let a = sc.acts.get_mut(&(d, ka.0)).unwrap();
                self.norm_quant(&mut sc.x, delta, &l.attn_norm, d, c.eps, 0, n, a)?;
            }
            self.run_lin(&l.qkv, &sc.acts[&(d, ka.0)], n, &mut sc.yqkv)?;
            {
                let (ri, nh, nkv, hdi, p0) = (rq as i32, c.n_head as i32, c.n_kv as i32, hd as i32, pos0 as i32);
                let mut b = g.stream.launch_builder(&g.k.qk_rope_kv);
                b.arg(&sc.yqkv).arg(&ri).arg(&nh).arg(&nkv).arg(&hdi).arg(&c.eps).arg(&l.q_norm).arg(&l.k_norm).arg(&sc.cs).arg(&sc.sn);
                b.arg(&mut sc.q).arg(&mut dkv.k[li]).arg(&mut dkv.v[li]).arg(&p0).arg(&pos0p);
                let lc = LaunchConfig { grid_dim: (n as u32, (c.n_head + 2 * c.n_kv) as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
                unsafe { b.launch(lc) }.map_err(e)?;
            }
            let ko = l.o.act();
            if shared_attention() {
                // TRIT_ATTN=shared: the model-independent attention of cuda_ops, then quantize
                let lo = g.upload(&vec![0i32; n])?;
                let hi = g.upload(&(0..n).map(|t| (pos0 + t + 1) as i32).collect::<Vec<_>>())?;
                crate::cuda_ops::span_attention(g, &sc.q, &dkv.k[li], &dkv.v[li], &lo, &hi, c.n_head, c.n_kv, hd, scale, n, &mut sc.att)?;
                let a = sc.acts.get_mut(&(qd, ko.0)).unwrap();
                g.quantize(&sc.att, n, a, ko.1)?;
            } else if smem as usize + 2200 > 48 * 1024 {
                // long context: the streaming kernel (no score buffer), then quantize
                let (nh, nkv, hdi, p0, window, nr) = (c.n_head as i32, c.n_kv as i32, hd as i32, pos0 as i32, 0i32, n as i32);
                let ways = ATTN_SPLIT;
                let split = ways as i32;
                let mut b = g.stream.launch_builder(&g.k.attn);
                b.arg(&sc.q).arg(&dkv.k[li]).arg(&dkv.v[li]).arg(&nh).arg(&nkv).arg(&hdi).arg(&p0).arg(&window).arg(&scale).arg(&nr).arg(&split).arg(&mut sc.att);
                unsafe { b.launch(cfg((n * c.n_head * ways).div_ceil(8), 256)) }.map_err(e)?;
                let a = sc.acts.get_mut(&(qd, ko.0)).unwrap();
                g.quantize(&sc.att, n, a, ko.1)?;
            } else {
                let a = sc.acts.get_mut(&(qd, ko.0)).unwrap();
                let (nh, nkv, hdi, p0, gs, perm, tpad) = (c.n_head as i32, c.n_kv as i32, hd as i32, pos0 as i32, ko.0 as i32, ko.1 as i32, a.tpad as i32);
                let mut b = g.stream.launch_builder(&g.k.attention);
                b.arg(&sc.q).arg(&dkv.k[li]).arg(&dkv.v[li]).arg(&nh).arg(&nkv).arg(&hdi).arg(&p0).arg(&scale).arg(&null);
                b.arg(&mut a.xq).arg(&mut a.sx).arg(&mut a.sumq).arg(&mut a.meta).arg(&gs).arg(&perm).arg(&tpad).arg(&pos0p);
                let lc = LaunchConfig { grid_dim: (c.n_head as u32, n as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: smem };
                unsafe { b.launch(lc) }.map_err(e)?;
                a.ntok = n;
            }
            self.run_lin(&l.o, &sc.acts[&(qd, ko.0)], n, &mut sc.yo)?;
            let kg = l.gu.act();
            {
                let a = sc.acts.get_mut(&(d, kg.0)).unwrap();
                self.norm_quant(&mut sc.x, Some(&sc.yo), &l.ffn_norm, d, c.eps, 0, n, a)?;
            }
            self.run_lin(&l.gu, &sc.acts[&(d, kg.0)], n, &mut sc.ygu)?;
            let kd = l.down.act();
            {
                let a = sc.acts.get_mut(&(ff, kd.0)).unwrap();
                match had {
                    Some(h) => g.hadamard_ex(h, &sc.ygu, n, 2 * ff, ff, None, Some(a))?,
                    None => {
                        let (ffi, nt, gs, perm, tpad) = (ff as i32, n as i32, kd.0 as i32, kd.1 as i32, a.tpad as i32);
                        let mut b = g.stream.launch_builder(&g.k.swiglu_quant);
                        b.arg(&sc.ygu).arg(&ffi).arg(&nt).arg(&mut a.xq).arg(&mut a.sx).arg(&mut a.sumq).arg(&mut a.meta).arg(&gs).arg(&perm).arg(&tpad);
                        unsafe { b.launch(cfg((n * ff / kd.0).div_ceil(8), 256)) }.map_err(e)?;
                        a.ntok = n;
                    }
                }
            }
            self.run_lin(&l.down, &sc.acts[&(ff, kd.0)], n, &mut sc.ydown)?;
        }
        let nl = n - from;
        if nl == 0 {
            return Ok(false);
        }
        {
            let a = sc.acts.get_mut(&(d, 32)).unwrap();
            self.norm_quant(&mut sc.x, Some(&sc.ydown), out_norm, d, c.eps, from, nl, a)?;
        }
        let a = sc.acts.get_mut(&(d, 32)).unwrap();
        self.enqueue_head(q8, q4.as_ref(), a, nl, mode, &mut sc.logits, &mut sc.topk)
    }

    fn forward(&self, m: &Model, kv: &mut KvCache, tokens: &[u32], from: usize, mode: HeadMode) -> Result<Logits, String> {
        let g = &self.g;
        let c = &m.cfg;
        let n = tokens.len();
        assert!(n > 0 && from <= n);
        let (d, hd) = (c.d_model, c.head_dim);
        let pos0 = kv.len;
        let mut st = self.st.lock().unwrap();
        let st = &mut *st;
        let mkey = m.layers[0].q.id;
        if !st.models.contains_key(&mkey) {
            let dm = self.upload_model(m)?;
            st.models.insert(mkey, dm);
        }
        let kkey = (&*kv as *const KvCache as usize, mkey);
        self.ensure_kv(&mut st.kvs, &mut st.gen, kkey, c, pos0, pos0 + n)?;
        let dm = st.models.get_mut(&mkey).unwrap();
        if dm.sc.as_ref().map_or(true, |s| s.cap < n) {
            dm.sc = None;
            let cap = n.max(16).next_multiple_of(16);
            dm.sc = Some(self.scratch(dm, cap)?);
            st.graphs.clear();
        }
        let dkv = st.kvs.get_mut(&kkey).unwrap();
        {
            let sc = dm.sc.as_mut().unwrap();
            let mut xh = vec![0f32; n * d];
            for (t, &tok) in tokens.iter().enumerate() {
                m.embd.row(tok as usize, &mut xh[t * d..(t + 1) * d]);
            }
            g.stream.memcpy_htod(&xh, &mut sc.x.slice_mut(0..n * d)).map_err(e)?;
            let (cs, sn) = rope_tables(pos0, n, hd, c.rope_base);
            g.stream.memcpy_htod(&cs, &mut sc.cs.slice_mut(0..cs.len())).map_err(e)?;
            g.stream.memcpy_htod(&sn, &mut sc.sn.slice_mut(0..sn.len())).map_err(e)?;
            g.stream.memcpy_htod(&[pos0 as i32], &mut sc.pos0).map_err(e)?;
        }
        let use_graph = !shared_attention() && std::env::var("TRIT_CUDA_GRAPH").map_or(true, |v| v != "0") && dkv.cap * 4 + 2200 <= 48 * 1024;
        let mtag = match mode {
            HeadMode::Q8 => 0u8,
            HeadMode::TwoStage(k) => k as u8,
        };
        let two;
        if use_graph {
            let sccap = dm.sc.as_ref().unwrap().cap;
            let gkey = (mkey, kkey.0, n, from, mtag, dkv.gen, sccap);
            if !st.graphs.contains_key(&gkey) {
                let pp = g.device_ptr_u64(&dm.sc.as_ref().unwrap().pos0);
                let smem = (dkv.cap * 4) as u32;
                let mut res = Ok(false);
                let graph = g.capture(|| {
                    res = self.enqueue(c, dm, dkv, n, from, mode, pos0, pp, smem);
                    res.clone().map(|_| ())
                })?;
                st.graphs.insert(gkey, graph);
            }
            st.graphs[&gkey].launch().map_err(e)?;
            two = matches!((mode, &dm.q4), (HeadMode::TwoStage(_), Some(_)));
        } else {
            two = self.enqueue(c, dm, dkv, n, from, mode, pos0, 0, ((pos0 + n) * 4) as u32)?;
        }
        kv.len = pos0 + n;
        let nl = n - from;
        if nl == 0 {
            g.sync()?; // callers time prefill calls
            return Ok(Logits { vocab: c.vocab, data: Vec::new(), argmax: Vec::new(), hidden: Vec::new() });
        }
        let sc = dm.sc.as_ref().unwrap();
        let mut data = vec![0f32; nl * c.vocab];
        g.stream.memcpy_dtoh(&sc.logits.slice(0..nl * c.vocab), &mut data).map_err(e)?;
        let ids = g.download(if two { &sc.topk.out_i } else { &sc.topk.sel_i })?;
        Ok(Logits { vocab: c.vocab, data, argmax: (0..nl).map(|t| ids[t * 64] as u32).collect(), hidden: Vec::new() })
    }
}

impl Backend for CudaEngine {
    fn load_mtp(&self, dir: &str) -> Result<(), String> {
        self.g4_load_mtp(dir)
    }
    fn mtp_draft(&self, m: &Model, kv: &KvCache, last: u32, ctx: usize, hidden: &[f32], k: usize, min_conf: (f32, f32)) -> Option<Vec<(u32, f32)>> {
        self.g4_mtp_draft(m, kv, last, ctx, hidden, k, min_conf)
    }
    fn set_want_hidden(&self, on: bool) {
        self.want_hidden.store(on, std::sync::atomic::Ordering::Relaxed);
    }
    fn name(&self) -> String {
        format!("cuda ({}, cc {}.{}, Tensor Cores {})", self.g.name, self.g.cc.0, self.g.cc.1, self.g.tensor_cores)
    }

    fn cpu_pool(&self) -> Option<std::sync::Arc<trit::pool::Pool>> {
        self.cpu.cpu_pool()
    }

    fn matmul(&self, ws: &[&Linear], x: &[f32], n: usize, ys: &mut [&mut [f32]]) {
        if ws.iter().any(|w| matches!(w.kind, trit::model::LinKind::F32(_) | trit::model::LinKind::Qat(_))) {
            return self.cpu.matmul(ws, x, n, ys);
        }
        // a shared-input group with different formats (converter hi_kinds on only one of gate/up or q/k/v, e.g. up_proj
        // q4_0 + gate_proj mixed2) cannot be fused into one device matrix: run each linear on its own
        if ws.windows(2).any(|p| std::mem::discriminant(&p[0].kind) != std::mem::discriminant(&p[1].kind)) {
            for (w, y) in ws.iter().zip(ys.iter_mut()) {
                self.matmul(&[*w], x, n, &mut [&mut **y]);
            }
            return;
        }
        let g = &self.g;
        let mut st = self.st.lock().unwrap();
        let key: Vec<usize> = ws.iter().map(|w| w.id).collect();
        if !st.lins.contains_key(&key) {
            let l = self.upload_lin(ws).unwrap_or_else(|er| panic!("{er}"));
            st.lins.insert(key.clone(), l);
        }
        let w = &st.lins[&key];
        let cols = ws[0].cols;
        let (gs, perm) = w.act();
        let xd = g.upload(x).unwrap();
        let mut a = g.alloc_act(cols, gs, n).unwrap();
        g.quantize(&xd, n, &mut a, perm).unwrap();
        let rows = w.rows();
        let mut y = g.zeros::<f32>(n * rows).unwrap();
        self.run_lin(w, &a, n, &mut y).unwrap();
        let yh = g.download(&y).unwrap();
        let mut off = 0;
        for (wj, yj) in ws.iter().zip(ys.iter_mut()) {
            for t in 0..n {
                yj[t * wj.rows..(t + 1) * wj.rows].copy_from_slice(&yh[t * rows + off..t * rows + off + wj.rows]);
            }
            off += wj.rows;
        }
    }

    fn attention(&self, cfg: &Config, q: &[f32], n: usize, pos0: usize, k: &[f32], v: &[f32], out: &mut [f32]) {
        let g = &self.g;
        let (qd, hd) = (cfg.q_dim(), cfg.head_dim);
        let qdv = g.upload(q).unwrap();
        let kdv = g.upload(k).unwrap();
        let vdv = g.upload(v).unwrap();
        let mut o = g.zeros::<f32>(n * qd).unwrap();
        let null = 0u64;
        let (nh, nkv, hdi, p0, zero) = (cfg.n_head as i32, cfg.n_kv as i32, hd as i32, pos0 as i32, 0i32);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut b = g.stream.launch_builder(&g.k.attention);
        b.arg(&qdv).arg(&kdv).arg(&vdv).arg(&nh).arg(&nkv).arg(&hdi).arg(&p0).arg(&scale).arg(&mut o);
        b.arg(&null).arg(&null).arg(&null).arg(&null).arg(&zero).arg(&zero).arg(&zero).arg(&null);
        let lc = LaunchConfig { grid_dim: (cfg.n_head as u32, n as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: ((pos0 + n) * 4) as u32 };
        unsafe { b.launch(lc) }.unwrap();
        out.copy_from_slice(&g.download(&o).unwrap());
    }

    fn had_down(&self, h: &trit::had::HadDown, u: &mut [f32], n: usize) {
        let g = &self.g;
        let hh = g.upload_had(&had_signs(h)).unwrap();
        let ud = g.upload(u).unwrap();
        let mut o = g.zeros::<f32>(u.len()).unwrap();
        g.hadamard(&hh, &ud, n, Some(&mut o), None).unwrap();
        u.copy_from_slice(&g.download(&o).unwrap());
    }

    fn head(&self, head: &Head, x: &[f32], n: usize, mode: HeadMode, logits: &mut [f32]) -> Vec<u32> {
        let g = &self.g;
        let mut st = self.st.lock().unwrap();
        let key = std::sync::Arc::as_ptr(&head.q8) as usize;
        if !st.heads.contains_key(&key) {
            let q8 = g.upload_q8(&head.q8).unwrap();
            let q4 = head.screen.as_ref().map(|s| g.upload_q4(s).unwrap());
            st.heads.insert(key, (q8, q4));
        }
        let (q8, q4) = &st.heads[&key];
        let d = q8.cols;
        let xd = g.upload(x).unwrap();
        let mut a = g.alloc_act(d, 32, n).unwrap();
        g.quantize(&xd, n, &mut a, false).unwrap();
        let mut lg = g.zeros::<f32>(n * q8.rows).unwrap();
        let mut tk = g.alloc_topk(q8.rows, n).unwrap();
        let am = self.run_head(q8, q4.as_ref(), &mut a, n, mode, &mut lg, &mut tk).unwrap();
        logits.copy_from_slice(&g.download(&lg).unwrap()[..n * q8.rows]);
        am
    }

    fn forward_batch(&self, m: &Model, kv: &mut KvCache, tokens: &[u32], from: usize, mode: HeadMode) -> Logits {
        if let Some(g4) = m.g4.as_deref() {
            // device-resident forward (cuda_g4.rs), every format and context length
            return self.forward_g4(m, g4, kv, tokens, from, mode).unwrap_or_else(|er| panic!("cuda gemma4 forward: {er}"));
        }
        self.forward(m, kv, tokens, from, mode).unwrap_or_else(|er| panic!("cuda forward: {er}"))
    }
}
