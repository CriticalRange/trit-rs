//! Device-resident EmbeddingGemma 2 vision and audio towers (same math as `trit::eg2_media`).

use super::eg2::Run;
use super::*;
use crate::cuda_ops::{full_attention_tc, gelu_mul, norm, norm_add, span_attention, to_fp16};
use trit::eg2::Lin;
use trit::eg2_media::{CLin, Media, Towers};

struct VL {
    qkv: [DLin; 3],
    o: DLin,
    gu: DLin,
    down: DLin,
    n: Vec<CudaSlice<f32>>,
}
struct AL {
    /// per feed-forward: pre norm, two linears, post norm times the residual weight
    ffw: Vec<(CudaSlice<f32>, DLin, DLin, CudaSlice<f32>)>,
    qkv: [DLin; 3],
    post: DLin,
    start: DLin,
    end: DLin,
    conv: CudaSlice<f32>,
    n: Vec<CudaSlice<f32>>,
    rel: CudaSlice<f32>,
    q_scale: CudaSlice<f32>,
}
pub struct TowersCuda {
    patch: DLin,
    v: Vec<VL>,
    v_out: DLin,
    sub: Vec<(CudaSlice<f32>, CudaSlice<f32>)>,
    sub_proj: DLin,
    a: Vec<AL>,
    a_proj: DLin,
    a_out: DLin,
    k_scale: CudaSlice<f32>,
    /// ones: the "weight" of a norm without one
    ones: CudaSlice<f32>,
    hads: HashMap<usize, CudaSlice<f32>>,
}

type R<T> = Result<T, String>;

#[allow(clippy::too_many_arguments)]
fn op(g: &Cuda, a: &mut CudaSlice<f32>, b: Option<&CudaSlice<f32>>, total: usize, mode: i32, m: usize, lo: f32, hi: f32) -> R<()> {
    let (t, mi, null) = (total as i32, m as i32, 0u64);
    let mut l = g.stream.launch_builder(&g.k.eg2_op);
    l.arg(a);
    match b {
        Some(b) => l.arg(b),
        None => l.arg(&null),
    };
    l.arg(&t).arg(&mode).arg(&mi).arg(&lo).arg(&hi);
    unsafe { l.launch(cfg(total.div_ceil(256), 256)) }.map(|_| ()).map_err(e)
}

/// A linear with the tower's optional clamps; the input is copied before clamping.
fn clin(run: &mut Run, c: &CLin, w: &DLin, x: &CudaSlice<f32>, tmp: &mut CudaSlice<f32>, y: &mut CudaSlice<f32>) -> R<()> {
    let g = &run.en.g;
    let (ni, no) = (run.n * c.l.w.cols, run.n * c.l.w.rows);
    let Some([lo, hi, olo, ohi]) = c.clip else { return run.lin(w, &c.l.had, x, y) };
    g.stream.memcpy_dtod(&x.slice(0..ni), &mut tmp.slice_mut(0..ni)).map_err(e)?;
    op(g, tmp, None, ni, 2, 1, lo, hi)?;
    run.lin(w, &c.l.had, tmp, y)?;
    op(g, y, None, no, 2, 1, olo, ohi)
}

impl CudaEngine {
    pub fn eg2_upload_towers(&self, t: &Towers) -> R<TowersCuda> {
        let g = &self.g;
        let block = t.patch.had.n;
        let s = 1.0 / (block as f32).sqrt();
        let mut hads = HashMap::new();
        hads.insert(block, g.upload(&t.patch.had.signs.iter().map(|&v| v as f32 * s).collect::<Vec<f32>>())?);
        let up = |l: &Lin| self.upload_lin(&[&l.w]);
        let cu = |c: &CLin| self.upload_lin(&[&c.l.w]);
        let v = |x: &Vec<f32>| g.upload(x);
        let mut vl = Vec::new();
        for l in &t.v_layers {
            vl.push(VL {
                qkv: [up(&l.qkv[0])?, up(&l.qkv[1])?, up(&l.qkv[2])?],
                o: up(&l.o)?,
                gu: self.upload_lin(&[&l.gu[0].w, &l.gu[1].w])?,
                down: up(&l.down)?,
                n: l.norms.iter().map(v).collect::<R<_>>()?,
            });
        }
        let mut al = Vec::new();
        for l in &t.a_layers {
            let mut ffw = Vec::new();
            for f in &l.ffw {
                ffw.push((v(&f.pre)?, cu(&f.l1)?, cu(&f.l2)?, g.upload(&f.post.iter().map(|w| w * t.a_res).collect::<Vec<_>>())?));
            }
            al.push(AL {
                ffw,
                qkv: [cu(&l.qkv[0])?, cu(&l.qkv[1])?, cu(&l.qkv[2])?],
                post: cu(&l.post)?,
                start: cu(&l.start)?,
                end: cu(&l.end)?,
                conv: v(&l.conv)?,
                n: l.norms.iter().map(v).collect::<R<_>>()?,
                rel: v(&l.rel)?,
                q_scale: v(&l.q_scale)?,
            });
        }
        let k_scale = (1.0 + std::f32::consts::E).ln() / std::f32::consts::LN_2;
        Ok(TowersCuda {
            patch: up(&t.patch)?,
            v: vl,
            v_out: up(&t.v_out)?,
            sub: t.sub_conv.iter().map(|(w, n)| Ok((v(w)?, v(n)?))).collect::<R<_>>()?,
            sub_proj: up(&t.sub_proj)?,
            a: al,
            a_proj: up(&t.a_proj)?,
            a_out: up(&t.a_out)?,
            k_scale: g.upload(&[k_scale])?,
            ones: g.upload(&vec![1f32; 4096])?,
            hads,
        })
    }

    /// Same result as `Towers::soft`.
    pub fn eg2_soft(&self, dm: &TowersCuda, t: &Towers, m: &Media, ids: &[u32]) -> R<Vec<f32>> {
        match m {
            Media::Image(px, pos) => self.eg2_vision(dm, t, px, pos, ids.iter().filter(|&&i| i == t.image_id).count()),
            Media::Audio(mel) => self.eg2_audio(dm, t, mel),
        }
    }

    fn eg2_vision(&self, dm: &TowersCuda, t: &Towers, px: &[f32], pos: &[[u32; 2]], out_len: usize) -> R<Vec<f32>> {
        let g = &self.g;
        let (n, d, eps, nh, hd) = (pos.len(), t.patch.w.rows, t.eps, t.v_heads, t.v_hd);
        let ff = t.v_layers[0].gu[0].w.rows;
        let qd = nh * hd;
        let zeros = |k: usize| g.zeros::<f32>(n * k);
        let mut run = Run::new(self, &dm.hads, n, t.patch.w.cols.max(ff).max(qd))?;
        let (mut x, mut a, mut y) = (zeros(d)?, zeros(d)?, zeros(2 * ff)?);
        let (mut q, mut k, mut v, mut att, mut gg) = (zeros(qd)?, zeros(qd)?, zeros(qd)?, zeros(qd)?, zeros(ff)?);
        let mut ph = zeros(t.patch.w.cols)?;
        g.stream.memcpy_htod(&t.patch_input(px), &mut ph.slice_mut(0..px.len())).map_err(e)?;
        run.lin(&dm.patch, &t.patch.had, &ph, &mut x)?;
        let mut table = vec![0f32; n * d];
        t.add_positions(&mut table, pos);
        let table = g.upload(&table)?;
        op(g, &mut x, Some(&table), n * d, 1, 1, 0.0, 0.0)?;
        let (cs, sn) = t.rope2d(pos);
        let (cs, sn) = (g.upload(&cs)?, g.upload(&sn)?);
        let (mut kh, mut vh) = (g.zeros::<u16>(n * qd)?, g.zeros::<u16>(n * qd)?);
        let (mut po, mut pml) = (g.zeros::<f32>(1)?, g.zeros::<f32>(1)?);
        let lo = g.upload(&vec![0i32; n])?;
        let hi = g.upload(&vec![n as i32; n])?;
        for (l, ml) in dm.v.iter().zip(&t.v_layers) {
            norm(g, &x, &mut a, &l.n[0], n, d, eps)?;
            run.lin(&l.qkv[0], &ml.qkv[0].had, &a, &mut q)?;
            run.lin(&l.qkv[1], &ml.qkv[1].had, &a, &mut k)?;
            run.lin(&l.qkv[2], &ml.qkv[2].had, &a, &mut v)?;
            // per-head norms: the rows are (n * heads) vectors of hd
            for (src, w) in [(&mut q, &l.n[4]), (&mut k, &l.n[5]), (&mut v, &dm.ones)] {
                norm(g, src, &mut y, w, n * nh, hd, eps)?;
                g.stream.memcpy_dtod(&y.slice(0..n * qd), &mut src.slice_mut(0..n * qd)).map_err(e)?;
            }
            for src in [&mut q, &mut k] {
                let (nhi, hdi) = (nh as i32, hd as i32);
                let mut b = g.stream.launch_builder(&g.k.eg2_rope2d);
                b.arg(src).arg(&nhi).arg(&hdi).arg(&cs).arg(&sn);
                unsafe { b.launch(LaunchConfig { grid_dim: (n as u32, nh as u32, 1), block_dim: ((hd / 2) as u32, 1, 1), shared_mem_bytes: 0 }) }.map_err(e)?;
            }
            if g.tensor_cores && hd == 64 {
                to_fp16(g, &k, &mut kh, n * qd)?;
                to_fp16(g, &v, &mut vh, n * qd)?;
                full_attention_tc(g, &q, &kh, &vh, nh, n, &mut att, &mut po, &mut pml)?;
            } else {
                span_attention(g, &q, &k, &v, &lo, &hi, nh, nh, hd, 1.0, n, &mut att)?;
            }
            run.lin(&l.o, &ml.o.had, &att, &mut y)?;
            norm_add(g, &mut x, &y, &l.n[1], n, d, eps, 1.0)?;
            norm(g, &x, &mut a, &l.n[2], n, d, eps)?;
            run.lin(&l.gu, &ml.gu[0].had, &a, &mut y)?;
            gelu_mul(g, &y, 2 * ff, 0, &y, 2 * ff, ff, &mut gg, ff, n)?;
            run.lin(&l.down, &ml.down.had, &gg, &mut y)?;
            norm_add(g, &mut x, &y, &l.n[3], n, d, eps, 1.0)?;
        }
        let mut xh = vec![0f32; n * d];
        g.stream.memcpy_dtoh(&x.slice(0..n * d), &mut xh).map_err(e)?;
        g.sync()?;
        let s = g.upload(&t.pool_patches(&xh, pos, out_len))?;
        let mut sn_ = g.zeros::<f32>(out_len * d)?;
        norm(g, &s, &mut sn_, &dm.ones, out_len, d, eps)?;
        run.n = out_len;
        let mut out = g.zeros::<f32>(out_len * t.v_out.w.rows)?;
        run.lin(&dm.v_out, &t.v_out.had, &sn_, &mut out)?;
        let r = g.download(&out)?;
        Ok(r)
    }

    fn eg2_audio(&self, dm: &TowersCuda, t: &Towers, mel: &[f32]) -> R<Vec<f32>> {
        let g = &self.g;
        let eps = t.eps;
        // subsampling convolutions
        let (mut h, mut time, mut f, mut cin) = (g.upload(mel)?, mel.len() / 128, 128usize, 1usize);
        for (w, ln) in &dm.sub {
            let cout = ln.len();
            let (t2, f2) = ((time + 1) / 2, (f + 1) / 2);
            let mut out = g.zeros::<f32>(t2 * f2 * cout)?;
            let (ti, fi, ci, co, f2i) = (time as i32, f as i32, cin as i32, cout as i32, f2 as i32);
            let mut b = g.stream.launch_builder(&g.k.eg2_conv);
            b.arg(&h).arg(&mut out).arg(w).arg(ln).arg(&ti).arg(&fi).arg(&ci).arg(&co).arg(&f2i).arg(&eps);
            unsafe { b.launch(cfg(t2 * f2, 128)) }.map_err(e)?;
            (h, time, f, cin) = (out, t2, f2, cout);
        }
        let _ = (f, cin);
        let (n, d) = (time, t.sub_proj.w.rows);
        let l0 = &t.a_layers[0];
        let (hd, nh) = (l0.q_scale.len(), t.a_heads);
        let (qd, ff) = (nh * hd, l0.ffw[0].l1.l.w.rows);
        let zeros = |k: usize| g.zeros::<f32>(n * k);
        let mut run = Run::new(self, &dm.hads, n, ff.max(t.a_proj.w.rows))?;
        let (mut x, mut a, mut o, mut tmp) = (zeros(d)?, zeros(d)?, zeros(d)?, zeros(ff)?);
        let (mut hid, mut glu, mut conv) = (zeros(ff.max(2 * d))?, zeros(d)?, zeros(d)?);
        let (mut q, mut k, mut v, mut att) = (zeros(qd)?, zeros(qd)?, zeros(qd)?, zeros(qd)?);
        run.lin(&dm.sub_proj, &t.sub_proj.had, &h, &mut x)?;
        for (l, ml) in dm.a.iter().zip(&t.a_layers) {
            for (i, (f, mf)) in l.ffw.iter().zip(&ml.ffw).enumerate() {
                if i == 1 {
                    // attention block, then the light convolution, sit between the two feed-forwards
                    norm(g, &x, &mut a, &l.n[0], n, d, eps)?;
                    clin(&mut run, &ml.qkv[0], &l.qkv[0], &a, &mut tmp, &mut q)?;
                    clin(&mut run, &ml.qkv[1], &l.qkv[1], &a, &mut tmp, &mut k)?;
                    clin(&mut run, &ml.qkv[2], &l.qkv[2], &a, &mut tmp, &mut v)?;
                    op(g, &mut q, Some(&l.q_scale), n * qd, 3, hd, 0.0, 0.0)?;
                    op(g, &mut k, Some(&dm.k_scale), n * qd, 3, 1, 0.0, 0.0)?;
                    {
                        let (nhi, hdi, past, cap) = (nh as i32, hd as i32, t.a_past as i32, t.a_cap);
                        let mut b = g.stream.launch_builder(&g.k.eg2_aattn);
                        b.arg(&q).arg(&k).arg(&v).arg(&l.rel).arg(&nhi).arg(&hdi).arg(&past).arg(&cap).arg(&mut att);
                        unsafe { b.launch(LaunchConfig { grid_dim: (n as u32, nh as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 }) }.map_err(e)?;
                    }
                    clin(&mut run, &ml.post, &l.post, &att, &mut tmp, &mut o)?;
                    norm_add(g, &mut x, &o, &l.n[1], n, d, eps, 1.0)?;
                    norm(g, &x, &mut a, &l.n[3], n, d, eps)?;
                    clin(&mut run, &ml.start, &l.start, &a, &mut tmp, &mut hid)?;
                    {
                        let (di, total) = (d as i32, (n * d) as i32);
                        let mut b = g.stream.launch_builder(&g.k.eg2_glu);
                        b.arg(&hid).arg(&mut glu).arg(&di).arg(&total);
                        unsafe { b.launch(cfg((n * d).div_ceil(256), 256)) }.map_err(e)?;
                        let ks = (ml.conv.len() / d) as i32;
                        let mut b = g.stream.launch_builder(&g.k.eg2_dconv);
                        b.arg(&glu).arg(&mut conv).arg(&l.conv).arg(&di).arg(&ks).arg(&total);
                        unsafe { b.launch(cfg((n * d).div_ceil(256), 256)) }.map_err(e)?;
                    }
                    norm(g, &conv, &mut a, &l.n[4], n, d, eps)?;
                    op(g, &mut a, None, n * d, 0, 1, 0.0, 0.0)?;
                    clin(&mut run, &ml.end, &l.end, &a, &mut tmp, &mut o)?;
                    op(g, &mut x, Some(&o), n * d, 1, 1, 0.0, 0.0)?;
                }
                norm(g, &x, &mut a, &f.0, n, d, eps)?;
                clin(&mut run, &mf.l1, &f.1, &a, &mut tmp, &mut hid)?;
                op(g, &mut hid, None, n * ff, 0, 1, 0.0, 0.0)?;
                clin(&mut run, &mf.l2, &f.2, &hid, &mut tmp, &mut o)?;
                norm_add(g, &mut x, &o, &f.3, n, d, eps, 1.0)?;
            }
            norm(g, &x, &mut a, &l.n[2], n, d, eps)?;
            std::mem::swap(&mut x, &mut a);
        }
        let dp = t.a_proj.w.rows;
        let (mut p, mut pn) = (zeros(dp)?, zeros(dp)?);
        run.lin(&dm.a_proj, &t.a_proj.had, &x, &mut p)?;
        let bias = g.upload(&t.a_bias.repeat(n))?;
        op(g, &mut p, Some(&bias), n * dp, 1, 1, 0.0, 0.0)?;
        norm(g, &p, &mut pn, &dm.ones, n, dp, eps)?;
        let mut out = zeros(t.a_out.w.rows)?;
        run.lin(&dm.a_out, &t.a_out.had, &pn, &mut out)?;
        g.download(&out)
    }
}
