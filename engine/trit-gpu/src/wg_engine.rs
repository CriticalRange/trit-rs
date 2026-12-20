//! `trit::model::Backend` on wgpu. Same device-resident forward as the CUDA engine, recorded as a plan of
//! compute dispatches that is built once per (model, KV cache, n, from) and replayed with one submission per
//! call (only the position-dependent parameters are rewritten). Products: batch 1 = matvec, batch > 1 =
//! weights read once for up to 16 tokens on shader cores (no Tensor Cores in WGSL).
//! Limits: head_dim 128, context <= 7680 (attention scores live in 30 KB of workgroup memory).

use crate::backend::*;
use crate::wg::*;
use std::collections::HashMap;
use std::sync::Mutex;
use trit::model::{Backend, Config, Head, HeadMode, KvCache, Linear, Logits, Model};

pub enum WLin {
    G2(WG2),
    Q8(WHead),
    Q4(WHead),
}
impl WLin {
    fn rows(&self) -> usize {
        match self {
            WLin::G2(m) => m.rows,
            WLin::Q8(m) | WLin::Q4(m) => m.rows,
        }
    }
    fn act(&self) -> (usize, bool) {
        match self {
            WLin::G2(_) => (64, true),
            _ => (32, false),
        }
    }
}
struct WLayer {
    attn_norm: WBuf,
    ffn_norm: WBuf,
    q_norm: WBuf,
    k_norm: WBuf,
    qkv: WLin,
    o: WLin,
    gu: WLin,
    down: WLin,
}
struct WScratch {
    cap: usize,
    x: WBuf,
    h: WBuf,
    yqkv: WBuf,
    q: WBuf,
    att: WBuf,
    yo: WBuf,
    ygu: WBuf,
    sw: WBuf,
    hdo: WBuf,
    ydown: WBuf,
    logits: WBuf,
    cs: WBuf,
    sn: WBuf,
    dummy: WBuf,
    acts: HashMap<(usize, usize), WAct>,
    topk: WTopk,
}
struct WModel {
    cfg: Config,
    layers: Vec<WLayer>,
    out_norm: WBuf,
    q8: WHead,
    q4: Option<WHead>,
    had: Option<WHad>,
    sc: Option<WScratch>,
}
struct WKv {
    cap: usize,
    k: Vec<WBuf>,
    v: Vec<WBuf>,
    gen: u64,
}
struct Plan {
    ops: Vec<Op>,
    /// (op index, kind): 0 = rope (p4 = pos0), 1 = attention (p2 = pos0)
    dynamic: Vec<(usize, u8, [u32; 8])>,
    /// argmax source: true = two-stage out_i, false = sel_i
    two_stage: bool,
}
#[derive(Default)]
struct State {
    models: HashMap<usize, WModel>,
    kvs: HashMap<(usize, usize), WKv>,
    plans: HashMap<(usize, usize, usize, usize, u64, u8), Plan>,
    lins: HashMap<Vec<usize>, WLin>,
    heads: HashMap<usize, (WHead, Option<WHead>)>,
    kv_gen: u64,
}

pub struct WgEngine {
    pub w: Wg,
    st: Mutex<State>,
}

fn f(v: f32) -> u32 {
    v.to_bits()
}

impl WgEngine {
    pub fn new() -> Result<WgEngine, String> {
        Ok(WgEngine { w: Wg::new(None)?, st: Mutex::new(State::default()) })
    }

    fn upload_lin(&self, ws: &[&Linear]) -> Result<WLin, String> {
        Ok(match fuse(ws)? {
            HostLin::G2(m) => WLin::G2(self.w.upload_g2(&m)?),
            HostLin::Q8(m) => WLin::Q8(self.w.upload_q8(&m)?),
            HostLin::Q4(m) => WLin::Q4(self.w.upload_q4(&m)?),
        })
    }
    fn upload_model(&self, m: &Model) -> Result<WModel, String> {
        let t = std::time::Instant::now();
        let w = &self.w;
        if m.cfg.head_dim != 128 {
            return Err("wgpu engine needs head_dim 128".into());
        }
        let mut layers = Vec::new();
        for l in &m.layers {
            layers.push(WLayer {
                attn_norm: w.upload_f32(&l.attn_norm)?,
                ffn_norm: w.upload_f32(&l.ffn_norm)?,
                q_norm: w.upload_f32(&l.q_norm)?,
                k_norm: w.upload_f32(&l.k_norm)?,
                qkv: self.upload_lin(&[&l.q, &l.k, &l.v])?,
                o: self.upload_lin(&[&l.o])?,
                gu: self.upload_lin(&[&l.gate, &l.up])?,
                down: self.upload_lin(&[&l.down])?,
            });
        }
        let had = match &m.had {
            Some(h) => {
                if m.cfg.d_ff != 6144 || !matches!(layers[0].down, WLin::G2(_)) {
                    return Err("had_down needs d_ff = 6144 and mixed2 ffn_down".into());
                }
                Some(w.upload_had(&had_signs(h))?)
            }
            None => None,
        };
        let q8 = w.upload_q8(&m.head.q8)?;
        let q4 = match &m.head.screen {
            Some(s) => Some(w.upload_q4(s)?),
            None => None,
        };
        eprintln!("[wgpu] uploaded {} to {} in {:.1}s", m.name, w.name(), t.elapsed().as_secs_f64());
        Ok(WModel { cfg: m.cfg.clone(), layers, out_norm: w.upload_f32(&m.output_norm)?, q8, q4, had, sc: None })
    }
    fn scratch(&self, dm: &WModel, cap: usize) -> Result<WScratch, String> {
        let c = &dm.cfg;
        let w = &self.w;
        let l0 = &dm.layers[0];
        let mut acts = HashMap::new();
        for (cols, lin) in [(c.d_model, &l0.qkv), (c.q_dim(), &l0.o), (c.d_model, &l0.gu), (c.d_ff, &l0.down)] {
            let gs = lin.act().0;
            if !acts.contains_key(&(cols, gs)) {
                acts.insert((cols, gs), w.alloc_act(cols, gs, cap)?);
            }
        }
        if !acts.contains_key(&(c.d_model, 32)) {
            acts.insert((c.d_model, 32), w.alloc_act(c.d_model, 32, cap)?);
        }
        let f4 = |n: usize| w.zeros(n * 4);
        Ok(WScratch {
            cap,
            x: f4(cap * c.d_model)?,
            h: f4(cap * c.d_model)?,
            yqkv: f4(cap * l0.qkv.rows())?,
            q: f4(cap * c.q_dim())?,
            att: f4(cap * c.q_dim())?,
            yo: f4(cap * c.d_model)?,
            ygu: f4(cap * 2 * c.d_ff)?,
            sw: f4(cap * c.d_ff)?,
            hdo: f4(cap * c.d_ff)?,
            ydown: f4(cap * c.d_model)?,
            logits: f4(cap * c.vocab)?,
            cs: f4(cap * c.head_dim / 2)?,
            sn: f4(cap * c.head_dim / 2)?,
            dummy: f4(16)?,
            acts,
            topk: w.alloc_topk(c.vocab, cap)?,
        })
    }

    /// ops for y (n x rows) = act @ W^T
    fn lin_ops(&self, lin: &WLin, a: &WAct, n: usize, y: &WBuf, ops: &mut Vec<Op>) {
        let w = &self.w;
        match lin {
            WLin::G2(m) => {
                if n == 1 {
                    ops.push(w.op_matvec(m, a, y));
                } else {
                    for t0 in (0..n).step_by(8) {
                        ops.push(w.op_matmul_at(m, a, t0, (n - t0).min(8), y));
                    }
                }
            }
            WLin::Q8(h) => {
                let (wb, d) = &h.parts[0];
                assert_eq!(h.parts.len(), 1);
                let groups = (h.rows.div_ceil(8) as u32, 1, 1);
                for t in 0..n {
                    ops.push(w.op_raw("q8_matvec", [h.rows as u32, h.cols as u32, (t * h.rows) as u32, groups.0, (t * h.cols / 4) as u32, (t * h.cols / 32) as u32, 0, 0], &[wb, d, &a.xq, &a.sx, y], groups));
                }
            }
            WLin::Q4(h) => self.q4_ops(h, a, n, y, ops),
        }
    }
    fn q4_ops(&self, h: &WHead, a: &WAct, n: usize, y: &WBuf, ops: &mut Vec<Op>) {
        for (i, (wb, d)) in h.parts.iter().enumerate() {
            let r0 = i * h.rows_per_part;
            let rows = (h.rows - r0).min(h.rows_per_part);
            if n == 1 {
                let gx = rows.div_ceil(32) as u32;
                ops.push(self.w.op_raw("q4_mv", [rows as u32, h.cols as u32, 1, gx, r0 as u32, h.rows as u32, 0, 0], &[wb, d, &a.xq, &a.sx, &a.sumq, y], (gx, 1, 1)));
                continue;
            }
            let gx = rows.div_ceil(32) as u32;
            for t0 in (0..n).step_by(8) {
                let nt = (n - t0).min(8);
                ops.push(self.w.op_raw("q4_batch4", [rows as u32, h.cols as u32, nt as u32, gx, r0 as u32, h.rows as u32, t0 as u32, 0], &[wb, d, &a.xq, &a.sx, &a.sumq, y], (gx, 1, 1)));
            }
        }
    }

    fn build_plan(&self, dm: &WModel, kv: &WKv, n: usize, from: usize, mode: HeadMode) -> Plan {
        let w = &self.w;
        let c = &dm.cfg;
        let sc = dm.sc.as_ref().unwrap();
        let (d, qd, ff) = (c.d_model, c.q_dim(), c.d_ff);
        let rq = dm.layers[0].qkv.rows();
        let mut ops = Vec::new();
        let mut dynamic = Vec::new();
        let quant = |x: &WBuf, a: &WAct, nt: usize, perm: bool| w.op_quant(x, nt, a, perm);
        for (li, l) in dm.layers.iter().enumerate() {
            let (gs, perm) = l.qkv.act();
            let delta = if li == 0 { &sc.dummy } else { &sc.ydown };
            ops.push(w.op_raw("add_rmsnorm", [d as u32, 0, (li > 0) as u32, f(c.eps), 0, 0, 0, 0], &[&sc.x, delta, &l.attn_norm, &sc.h], (n as u32, 1, 1)));
            ops.push(quant(&sc.h, &sc.acts[&(d, gs)], n, perm));
            self.lin_ops(&l.qkv, &sc.acts[&(d, gs)], n, &sc.yqkv, &mut ops);
            let pr = [rq as u32, c.n_head as u32, c.n_kv as u32, f(c.eps), 0, 0, 0, 0];
            dynamic.push((ops.len(), 0u8, pr));
            ops.push(w.op_raw("qk_rope_kv", pr, &[&sc.yqkv, &l.q_norm, &l.k_norm, &sc.cs, &sc.sn, &sc.q, &kv.k[li], &kv.v[li]], (n as u32, (c.n_head + 2 * c.n_kv) as u32, 1)));
            let pa = [c.n_head as u32, c.n_kv as u32, 0, f(1.0 / (c.head_dim as f32).sqrt()), 0, 0, 0, 0];
            dynamic.push((ops.len(), 1u8, pa));
            ops.push(w.op_raw("attention", pa, &[&sc.q, &kv.k[li], &kv.v[li], &sc.att], (c.n_head as u32, n as u32, 1)));
            let (gs, perm) = l.o.act();
            ops.push(quant(&sc.att, &sc.acts[&(qd, gs)], n, perm));
            self.lin_ops(&l.o, &sc.acts[&(qd, gs)], n, &sc.yo, &mut ops);
            let (gs, perm) = l.gu.act();
            ops.push(w.op_raw("add_rmsnorm", [d as u32, 0, 1, f(c.eps), 0, 0, 0, 0], &[&sc.x, &sc.yo, &l.ffn_norm, &sc.h], (n as u32, 1, 1)));
            ops.push(quant(&sc.h, &sc.acts[&(d, gs)], n, perm));
            self.lin_ops(&l.gu, &sc.acts[&(d, gs)], n, &sc.ygu, &mut ops);
            let tot = n * ff;
            let wgs = tot.div_ceil(256);
            let (gx, gy) = if wgs <= 65535 { (wgs, 1) } else { (65535, wgs.div_ceil(65535)) };
            ops.push(w.op_raw("swiglu", [ff as u32, tot as u32, 0, 0, 0, 0, 0, 0], &[&sc.ygu, &sc.sw], (gx as u32, gy as u32, 1)));
            let (gs, perm) = l.down.act();
            match &dm.had {
                Some(h) => {
                    ops.push(w.op_hadamard(h, &sc.sw, n, &sc.hdo));
                    ops.push(quant(&sc.hdo, &sc.acts[&(ff, gs)], n, perm));
                }
                None => ops.push(quant(&sc.sw, &sc.acts[&(ff, gs)], n, perm)),
            }
            self.lin_ops(&l.down, &sc.acts[&(ff, gs)], n, &sc.ydown, &mut ops);
        }
        let nl = n - from;
        let mut two_stage = false;
        if nl > 0 {
            let a = &sc.acts[&(d, 32)];
            ops.push(w.op_raw("add_rmsnorm", [d as u32, from as u32, 1, f(c.eps), 0, 0, 0, 0], &[&sc.x, &sc.ydown, &dm.out_norm, &sc.h], (nl as u32, 1, 1)));
            ops.push(quant(&sc.h, a, nl, false));
            match (mode, &dm.q4) {
                (HeadMode::TwoStage(k), Some(q4)) => {
                    assert!(k <= 64);
                    two_stage = true;
                    self.q4_ops(q4, a, nl, &sc.logits, &mut ops);
                    ops.extend(w.ops_topk(&sc.logits, c.vocab, nl, &sc.topk));
                    let q8 = &dm.q8;
                    let ws: Vec<&WBuf> = (0..4).map(|i| &q8.parts[i.min(q8.parts.len() - 1)].0).collect();
                    ops.push(w.op_raw(
                        "rescore_q8",
                        [q8.cols as u32, q8.rows as u32, q8.rows_per_part as u32, k as u32, 0, 0, 0, 0],
                        &[&sc.topk.sel_i, ws[0], ws[1], ws[2], ws[3], q8.d_all.as_ref().unwrap(), &a.xq, &a.sx, &sc.logits, &sc.topk.out_i, &sc.topk.out_v],
                        (nl as u32, 1, 1),
                    ));
                }
                _ => {
                    for t in 0..nl {
                        for (pi, (wb, dd)) in dm.q8.parts.iter().enumerate() {
                            let r0 = pi * dm.q8.rows_per_part;
                            let rows = (dm.q8.rows - r0).min(dm.q8.rows_per_part);
                            let groups = (rows.div_ceil(8) as u32, 1, 1);
                            ops.push(w.op_raw("q8_matvec", [rows as u32, d as u32, (t * c.vocab + r0) as u32, groups.0, (t * d / 4) as u32, (t * d / 32) as u32, 0, 0], &[wb, dd, &a.xq, &a.sx, &sc.logits], groups));
                        }
                    }
                    ops.extend(w.ops_topk(&sc.logits, c.vocab, nl, &sc.topk));
                }
            }
        }
        Plan { ops, dynamic, two_stage }
    }

    fn forward(&self, m: &Model, kv: &mut KvCache, tokens: &[u32], from: usize, mode: HeadMode) -> Result<Logits, String> {
        let w = &self.w;
        let c = &m.cfg;
        let n = tokens.len();
        let (d, hd, kvd) = (c.d_model, c.head_dim, c.kv_dim());
        let pos0 = kv.len;
        if pos0 + n > 7680 {
            return Err("context > 7680 not supported by the wgpu attention kernel".into());
        }
        let mut st = self.st.lock().unwrap();
        let st = &mut *st;
        let mkey = m.layers[0].q.id;
        if !st.models.contains_key(&mkey) {
            let dm = self.upload_model(m)?;
            st.models.insert(mkey, dm);
        }
        let dm = st.models.get_mut(&mkey).unwrap();
        if dm.sc.as_ref().map_or(true, |s| s.cap < n) {
            dm.sc = None;
            dm.sc = Some(self.scratch(dm, n.max(16).next_multiple_of(16))?);
            st.plans.retain(|k, _| k.0 != mkey);
        }
        // KV cache
        let kkey = (&*kv as *const KvCache as usize, mkey);
        let need = pos0 + n;
        let grow = match st.kvs.get(&kkey) {
            None => {
                if pos0 > 0 {
                    return Err("device KV cache missing for a non-empty KvCache".into());
                }
                true
            }
            Some(k) => k.cap < need,
        };
        if grow {
            let cap = need.max(256).next_power_of_two();
            st.kv_gen += 1;
            let mut nk = WKv { cap, k: Vec::new(), v: Vec::new(), gen: st.kv_gen };
            let mut enc = w.device.create_command_encoder(&Default::default());
            for l in 0..c.n_layer {
                let (kb, vb) = (w.zeros(cap * kvd * 4)?, w.zeros(cap * kvd * 4)?);
                if let Some(old) = st.kvs.get(&kkey) {
                    if pos0 > 0 {
                        enc.copy_buffer_to_buffer(&old.k[l].buf, 0, &kb.buf, 0, (pos0 * kvd * 4) as u64);
                        enc.copy_buffer_to_buffer(&old.v[l].buf, 0, &vb.buf, 0, (pos0 * kvd * 4) as u64);
                    }
                }
                nk.k.push(kb);
                nk.v.push(vb);
            }
            w.queue.submit([enc.finish()]);
            st.kvs.insert(kkey, nk);
        }
        let dkv = &st.kvs[&kkey];
        let dm = &st.models[&mkey];
        let sc = dm.sc.as_ref().unwrap();
        let mtag = match mode {
            HeadMode::Q8 => 0u8,
            HeadMode::TwoStage(k) => k as u8,
        };
        let pkey = (mkey, kkey.0, n, from, dkv.gen, mtag);
        if !st.plans.contains_key(&pkey) {
            let p = self.build_plan(dm, dkv, n, from, mode);
            st.plans.insert(pkey, p);
        }
        let plan = &st.plans[&pkey];
        // inputs
        let mut xh = vec![0f32; n * d];
        for (t, &tok) in tokens.iter().enumerate() {
            m.embd.row(tok as usize, &mut xh[t * d..(t + 1) * d]);
        }
        w.write_f32(&sc.x, &xh);
        let (cs, sn) = rope_tables(pos0, n, hd, c.rope_base);
        w.write_f32(&sc.cs, &cs);
        w.write_f32(&sc.sn, &sn);
        for (i, kind, mut p) in plan.dynamic.iter().copied() {
            if kind == 0 {
                p[4] = pos0 as u32;
            } else {
                p[2] = pos0 as u32;
            }
            w.set_params(&plan.ops[i], p);
        }
        w.run(&plan.ops);
        kv.len = pos0 + n;
        let nl = n - from;
        if nl == 0 {
            w.wait();
            return Ok(Logits { vocab: c.vocab, data: Vec::new(), argmax: Vec::new(), hidden: Vec::new() });
        }
        let lg = read_prefix(w, &sc.logits, nl * c.vocab);
        let src = if plan.two_stage { &sc.topk.out_i } else { &sc.topk.sel_i };
        let ids = read_prefix_u32(w, src, nl * 64);
        Ok(Logits { vocab: c.vocab, data: lg, argmax: (0..nl).map(|t| ids[t * 64]).collect(), hidden: Vec::new() })
    }
}

fn read_prefix(w: &Wg, b: &WBuf, n: usize) -> Vec<f32> {
    let st = w.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (n * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = w.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&b.buf, 0, &st, 0, (n * 4) as u64);
    w.queue.submit([enc.finish()]);
    let sl = st.slice(..);
    sl.map_async(wgpu::MapMode::Read, |_| {});
    w.wait();
    let v: Vec<f32> = sl.get_mapped_range().map(|r| bytemuck::cast_slice(&r).to_vec()).unwrap_or_default();
    st.unmap();
    v
}
fn read_prefix_u32(w: &Wg, b: &WBuf, n: usize) -> Vec<u32> {
    read_prefix(w, b, n).into_iter().map(|v| v.to_bits()).collect()
}

impl Backend for WgEngine {
    fn name(&self) -> String {
        format!("wgpu ({}, packed dot: {})", self.w.name(), self.w.dot)
    }
    fn matmul(&self, ws: &[&Linear], x: &[f32], n: usize, ys: &mut [&mut [f32]]) {
        // QAT linears (static int8 activation scales) have no WGSL kernel: host
        if ws.iter().any(|l| matches!(l.kind, trit::model::LinKind::Qat(_))) {
            return trit::cpu::CpuBackend::new(trit::default_threads()).matmul(ws, x, n, ys);
        }
        let w = &self.w;
        let mut st = self.st.lock().unwrap();
        let key: Vec<usize> = ws.iter().map(|l| l.id).collect();
        if !st.lins.contains_key(&key) {
            let l = self.upload_lin(ws).unwrap_or_else(|e| panic!("{e}"));
            st.lins.insert(key.clone(), l);
        }
        let lin = &st.lins[&key];
        let cols = ws[0].cols;
        let (gs, perm) = lin.act();
        let xd = w.upload_f32(x).unwrap();
        let a = w.alloc_act(cols, gs, n).unwrap();
        let rows = lin.rows();
        let y = w.zeros(n * rows * 4).unwrap();
        let mut ops = vec![w.op_quant(&xd, n, &a, perm)];
        self.lin_ops(lin, &a, n, &y, &mut ops);
        w.run(&ops);
        let yh = w.read_f32(&y);
        let mut off = 0;
        for (wj, yj) in ws.iter().zip(ys.iter_mut()) {
            for t in 0..n {
                yj[t * wj.rows..(t + 1) * wj.rows].copy_from_slice(&yh[t * rows + off..t * rows + off + wj.rows]);
            }
            off += wj.rows;
        }
    }
    fn attention(&self, cfg: &Config, q: &[f32], n: usize, pos0: usize, k: &[f32], v: &[f32], out: &mut [f32]) {
        let w = &self.w;
        let (qd, kd, vd) = (w.upload_f32(q).unwrap(), w.upload_f32(k).unwrap(), w.upload_f32(v).unwrap());
        let o = w.zeros(out.len() * 4).unwrap();
        let p = [cfg.n_head as u32, cfg.n_kv as u32, pos0 as u32, f(1.0 / (cfg.head_dim as f32).sqrt()), 0, 0, 0, 0];
        w.run(&[w.op_raw("attention", p, &[&qd, &kd, &vd, &o], (cfg.n_head as u32, n as u32, 1))]);
        out.copy_from_slice(&w.read_f32(&o));
    }
    fn had_down(&self, h: &trit::had::HadDown, u: &mut [f32], n: usize) {
        let w = &self.w;
        let hh = w.upload_had(&had_signs(h)).unwrap();
        let ud = w.upload_f32(u).unwrap();
        let o = w.zeros(u.len() * 4).unwrap();
        w.run(&[w.op_hadamard(&hh, &ud, n, &o)]);
        u.copy_from_slice(&w.read_f32(&o));
    }
    fn head(&self, head: &Head, x: &[f32], n: usize, mode: HeadMode, logits: &mut [f32]) -> Vec<u32> {
        let w = &self.w;
        let mut st = self.st.lock().unwrap();
        let key = std::sync::Arc::as_ptr(&head.q8) as usize;
        if !st.heads.contains_key(&key) {
            let q8 = w.upload_q8(&head.q8).unwrap();
            let q4 = head.screen.as_ref().map(|s| w.upload_q4(s).unwrap());
            st.heads.insert(key, (q8, q4));
        }
        let (q8, q4) = &st.heads[&key];
        let (vocab, d) = (q8.rows, q8.cols);
        let xd = w.upload_f32(x).unwrap();
        let a = w.alloc_act(d, 32, n).unwrap();
        let y = w.zeros(n * vocab * 4).unwrap();
        let t = w.alloc_topk(vocab, n).unwrap();
        let mut ops = vec![w.op_quant(&xd, n, &a, false)];
        let two = matches!((mode, q4), (HeadMode::TwoStage(_), Some(_)));
        if let (HeadMode::TwoStage(k), Some(q4)) = (mode, q4) {
            self.q4_ops(q4, &a, n, &y, &mut ops);
            ops.extend(w.ops_topk(&y, vocab, n, &t));
            let ws: Vec<&WBuf> = (0..4).map(|i| &q8.parts[i.min(q8.parts.len() - 1)].0).collect();
            ops.push(w.op_raw("rescore_q8", [d as u32, vocab as u32, q8.rows_per_part as u32, k as u32, 0, 0, 0, 0], &[&t.sel_i, ws[0], ws[1], ws[2], ws[3], q8.d_all.as_ref().unwrap(), &a.xq, &a.sx, &y, &t.out_i, &t.out_v], (n as u32, 1, 1)));
        } else {
            for tt in 0..n {
                for (pi, (wb, dd)) in q8.parts.iter().enumerate() {
                    let r0 = pi * q8.rows_per_part;
                    let rows = (vocab - r0).min(q8.rows_per_part);
                    let groups = (rows.div_ceil(8) as u32, 1, 1);
                    ops.push(w.op_raw("q8_matvec", [rows as u32, d as u32, (tt * vocab + r0) as u32, groups.0, (tt * d / 4) as u32, (tt * d / 32) as u32, 0, 0], &[wb, dd, &a.xq, &a.sx, &y], groups));
                }
            }
            ops.extend(w.ops_topk(&y, vocab, n, &t));
        }
        w.run(&ops);
        logits.copy_from_slice(&w.read_f32(&y)[..n * vocab]);
        let ids = w.read_u32(if two { &t.out_i } else { &t.sel_i });
        (0..n).map(|i| ids[i * 64]).collect()
    }
    fn forward_batch(&self, m: &Model, kv: &mut KvCache, tokens: &[u32], from: usize, mode: HeadMode) -> Logits {
        self.forward(m, kv, tokens, from, mode).unwrap_or_else(|e| panic!("wgpu forward: {e}"))
    }
}
