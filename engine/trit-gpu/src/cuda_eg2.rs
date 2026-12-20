//! Device-resident EmbeddingGemma 2 text forward (same math as `trit::eg2`): every activation stays on the GPU from
//! the token rows to the final projection; the host decodes the ternary table rows, builds the rope tables and pools.

use super::*;
use crate::cuda_ops::{gelu_mul, norm, norm_add, prep, span_attention};
use trit::eg2::{Eg2, Lin};

struct L {
    norms: Vec<CudaSlice<f32>>, // input, post_attn, pre_ff, post_ff, post_ple, q, k
    qkv: DLin,
    o: DLin,
    gu: DLin,
    down: DLin,
    ple_gate: DLin,
    ple_proj: DLin,
}

pub struct Eg2Cuda {
    ple: DLin,
    ple_norm: CudaSlice<f32>,
    layers: Vec<L>,
    norm: CudaSlice<f32>,
    proj: DLin,
    /// Hadamard signs / sqrt(n) per width
    hads: HashMap<usize, CudaSlice<f32>>,
}

/// One linear on a shared input: online Hadamard, int8 quantization, 4-bit product.
pub(super) struct Run<'a> {
    pub(super) en: &'a CudaEngine,
    hads: &'a HashMap<usize, CudaSlice<f32>>,
    pre: CudaSlice<f32>,
    acts: HashMap<usize, CuAct>,
    cap: usize,
    pub(super) n: usize,
}
impl<'a> Run<'a> {
    pub(super) fn new(en: &'a CudaEngine, hads: &'a HashMap<usize, CudaSlice<f32>>, n: usize, width: usize) -> Result<Run<'a>, String> {
        Ok(Run { en, hads, pre: en.g.zeros(n * width)?, acts: HashMap::new(), cap: n, n })
    }

    /// The Hadamard covers blocks of `had.n` values of each row (the whole row for the text model).
    pub(super) fn lin(&mut self, w: &DLin, had: &trit::had::Had, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>) -> Result<(), String> {
        let g = &self.en.g;
        let (c, b) = (w.cols(), had.n);
        prep(g, x, &mut self.pre, self.n * c / b, b, b, Some((had, &self.hads[&b])))?;
        let (gs, perm) = w.act();
        let a = match self.acts.entry(c) {
            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => v.insert(g.alloc_act(c, gs, self.cap)?),
        };
        g.quantize(&self.pre, self.n, a, perm)?;
        self.en.run_lin(w, a, self.n, y)
    }
}

impl CudaEngine {
    pub fn eg2_upload(&self, m: &Eg2) -> Result<Eg2Cuda, String> {
        let g = &self.g;
        let mut hads = HashMap::new();
        let mut up = |ls: &[&Lin]| -> Result<DLin, String> {
            let n = ls[0].had.n;
            if !hads.contains_key(&n) {
                let s = 1.0 / (n as f32).sqrt();
                hads.insert(n, g.upload(&ls[0].had.signs.iter().map(|&v| v as f32 * s).collect::<Vec<f32>>())?);
            }
            self.upload_lin(&ls.iter().map(|l| &l.w).collect::<Vec<_>>())
        };
        let mut layers = Vec::new();
        for l in &m.layers {
            layers.push(L {
                norms: l.norms.iter().map(|v| g.upload(v)).collect::<Result<_, _>>()?,
                qkv: up(&[&l.q, &l.k, &l.v])?,
                o: up(&[&l.o])?,
                gu: up(&[&l.gate, &l.up])?,
                down: up(&[&l.down])?,
                ple_gate: up(&[&l.ple_gate])?,
                ple_proj: up(&[&l.ple_proj])?,
            });
        }
        let (ple, proj) = (up(&[&m.ple])?, up(&[&m.proj])?);
        Ok(Eg2Cuda { ple, proj, layers, ple_norm: g.upload(&m.ple_norm)?, norm: g.upload(&m.norm)?, hads })
    }

    /// Same result as `Eg2::encode`: docs x dim, L2-normalised.
    pub fn eg2_encode(&self, dm: &Eg2Cuda, m: &Eg2, docs: &[Vec<u32>]) -> Result<Vec<f32>, String> {
        self.eg2_encode_soft(dm, m, docs, &[], [u32::MAX; 2])
    }

    /// Same result as `Eg2::encode_soft`.
    pub fn eg2_encode_soft(&self, dm: &Eg2Cuda, m: &Eg2, docs: &[Vec<u32>], soft: &[f32], special: [u32; 2]) -> Result<Vec<f32>, String> {
        let g = &self.g;
        let (d, p, nh, eps, nl) = (m.d, m.p, m.nh, m.eps, m.layers.len());
        let n: usize = docs.iter().map(|t| t.len()).sum();
        let qd = nh * m.layers.iter().map(|l| l.hd).max().unwrap_or(0);
        let kvd = m.layers.iter().map(|l| l.nkv * l.hd).max().unwrap_or(0);
        let ff = m.layers[0].gate.w.rows;
        let width = qd.max(ff).max(d);
        let zeros = |k: usize| g.zeros::<f32>(n * k);
        let mut run = Run::new(self, &dm.hads, n, width)?;
        let (mut x, mut a, mut y) = (zeros(d)?, zeros(d)?, zeros((qd + 2 * kvd).max(2 * ff).max(nl * p))?);
        let (mut q, mut k, mut v, mut att) = (zeros(qd)?, zeros(kvd)?, zeros(kvd)?, zeros(qd)?);
        let (mut gg, mut ple, mut pg) = (zeros(ff)?, zeros(nl * p)?, zeros(p)?);

        // host: token rows, attention bounds, rope tables (position within the sequence)
        let xh = m.input_rows(docs, soft, special);
        g.stream.memcpy_htod(&xh, &mut x).map_err(e)?;
        let bounds = |w: Option<usize>| -> (Vec<i32>, Vec<i32>) {
            let (mut lo, mut hi, mut at) = (Vec::with_capacity(n), Vec::with_capacity(n), 0);
            for doc in docs {
                let len = doc.len();
                for i in 0..len {
                    lo.push((at + w.map_or(0, |w| i.saturating_sub(w))) as i32);
                    hi.push((at + w.map_or(len, |w| (i + w + 1).min(len))) as i32);
                }
                at += len;
            }
            (lo, hi)
        };
        let mut spans = Vec::new();
        for w in [Some(m.window), None] {
            let (lo, hi) = bounds(w);
            spans.push((g.upload(&lo)?, g.upload(&hi)?));
        }
        let mut ropes = Vec::new();
        for (theta, full) in [(m.theta[0], false), (m.theta[1], true)] {
            let hd = m.layers.iter().find(|l| l.full == full).map_or(2, |l| l.hd);
            let (half, mut cs, mut sn) = (hd / 2, Vec::new(), Vec::new());
            for doc in docs {
                for pos in 0..doc.len() {
                    for i in 0..half {
                        let (s, c) = ((pos as f64 * theta.powf(-2.0 * i as f64 / hd as f64)) as f32).sin_cos();
                        cs.push(c);
                        sn.push(s);
                    }
                }
            }
            ropes.push((g.upload(&cs)?, g.upload(&sn)?));
        }

        // per-layer inputs
        run.lin(&dm.ple, &m.ple.had, &x, &mut y)?;
        {
            let (pi, scale, one) = (p as i32, (d as f32).powf(-0.5), 1.0f32);
            let mut b = g.stream.launch_builder(&g.k.ple_finish);
            b.arg(&y).arg(&mut ple).arg(&dm.ple_norm).arg(&pi).arg(&scale).arg(&eps).arg(&one);
            unsafe { b.launch(cfg(n * nl, 256)) }.map_err(e)?;
        }

        for (li, (l, ml)) in dm.layers.iter().zip(&m.layers).enumerate() {
            let hd = ml.hd;
            let (lqd, lkvd) = (nh * hd, ml.nkv * hd);
            norm(g, &x, &mut a, &l.norms[0], n, d, eps)?;
            run.lin(&l.qkv, &ml.q.had, &a, &mut y)?;
            {
                let (cs, sn) = &ropes[ml.full as usize];
                let (stride, hdi) = ((lqd + 2 * lkvd) as i32, hd as i32);
                let (null, zero) = (0u64, 0i32);
                for (off, dst, heads, norm, rot) in [
                    (0, &mut q, nh, Some(&l.norms[5]), true),
                    (lqd, &mut k, ml.nkv, Some(&l.norms[6]), true),
                    (lqd + lkvd, &mut v, ml.nkv, None, false),
                ] {
                    let (offi, ds) = (off as i32, (heads * hd) as i32);
                    let mut b = g.stream.launch_builder(&g.k.head_norm);
                    b.arg(&y).arg(&stride).arg(&offi).arg(dst).arg(&ds).arg(&hdi);
                    match norm {
                        Some(w) => b.arg(w),
                        None => b.arg(&null),
                    };
                    b.arg(&eps);
                    if rot {
                        b.arg(cs).arg(sn);
                    } else {
                        b.arg(&null).arg(&null);
                    }
                    b.arg(&zero);
                    unsafe { b.launch(LaunchConfig { grid_dim: (n as u32, heads as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 }) }.map_err(e)?;
                }
                let (lo, hi) = &spans[ml.full as usize];
                span_attention(g, &q, &k, &v, lo, hi, nh, ml.nkv, hd, 1.0, n, &mut att)?;
            }
            run.lin(&l.o, &ml.o.had, &att, &mut y)?;
            norm_add(g, &mut x, &y, &l.norms[1], n, d, eps, 1.0)?;
            norm(g, &x, &mut a, &l.norms[2], n, d, eps)?;
            run.lin(&l.gu, &ml.gate.had, &a, &mut y)?;
            gelu_mul(g, &y, 2 * ff, 0, &y, 2 * ff, ff, &mut gg, ff, n)?;
            run.lin(&l.down, &ml.down.had, &gg, &mut y)?;
            norm_add(g, &mut x, &y, &l.norms[3], n, d, eps, 1.0)?;
            run.lin(&l.ple_gate, &ml.ple_gate.had, &x, &mut y)?;
            gelu_mul(g, &y, p, 0, &ple, nl * p, li * p, &mut pg, p, n)?;
            run.lin(&l.ple_proj, &ml.ple_proj.had, &pg, &mut y)?;
            norm_add(g, &mut x, &y, &l.norms[4], n, d, eps, ml.scalar)?;
        }
        norm(g, &x, &mut a, &dm.norm, n, d, eps)?;
        run.lin(&dm.proj, &m.proj.had, &a, &mut y)?;
        let dim = m.dim();
        let mut h = vec![0f32; n * dim];
        g.stream.memcpy_dtoh(&y.slice(0..n * dim), &mut h).map_err(e)?;
        g.sync()?;
        Ok(trit::eg2::pool_normalize(&h, docs, dim))
    }
}
