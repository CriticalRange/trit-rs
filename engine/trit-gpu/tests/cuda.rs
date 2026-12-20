//! CUDA kernels vs the trit-rs CPU kernels and the numpy references in engine/trit-rs/testdata.
//! cargo test --release --test cuda -- --nocapture --test-threads=1
//!
//! Tolerances (see README.md):
//!  * ternary matvec vs CPU int8 path (trit::kernels::scalar_q8_rows, identical integer math, f32 sums in a
//!    different order): rel_l2 < 1e-6
//!  * mixed ternary/u4 vs the exact-integer f64 reference (format::ref_matvec_q): rel_l2 < 1e-6
//!  * vs numpy float64 y_ref (f32 activations): rel_l2 < 2e-2 (difference = int8 rounding of x; CPU gets the same)
//!  * batched mma / dp4a vs the matvec of the same token: rel_l2 < 1e-6
//!  * heads vs CPU SIMD kernels: rel_l2 < 1e-6; two-stage: index set == top-64 of the GPU screen logits,
//!    rescored values == GPU Q8 logits (|d| <= 1e-6 rel), argmax == CPU two-stage argmax
//!  * Hadamard vs numpy float64: rel_l2 < 1e-6, max_rel < 1e-5
#![cfg(feature = "cuda")]
use trit::data::{testdata_dir, HeadData, TestMatrix};
use trit_gpu::cuda::*;
use trit_gpu::format::*;

fn gpu() -> Option<Cuda> {
    if !available() {
        eprintln!("no CUDA device: skipping");
        return None;
    }
    Some(Cuda::new(0).expect("CUDA init"))
}

/// P16 permutation inverse check of the GPU quantizer vs trit::act::quantize
fn check_quant(g: &Cuda, x: &[f32], gs: usize, perm: bool) {
    let xd = g.upload(x).unwrap();
    let mut a = g.alloc_act(x.len(), gs, 1).unwrap();
    g.quantize(&xd, 1, &mut a, perm).unwrap();
    let xq = g.download(&a.xq).unwrap();
    let sx = g.download(&a.sx).unwrap();
    let sq = g.download(&a.sumq).unwrap();
    let h = quantize_host(x, gs);
    for e in 0..x.len() {
        let d = if perm { (e & !15) | ((e & 3) << 2) | ((e >> 2) & 3) } else { e };
        assert_eq!(xq[d], h.xq[e], "xq[{e}]");
    }
    assert_eq!(sx, h.sx);
    assert_eq!(sq, h.sumq);
}

fn rel64(a: &[f32], b: &[f32]) -> f64 {
    rel_l2(a, &b.iter().map(|&v| v as f64).collect::<Vec<_>>())
}

#[test]
fn ternary_and_u4_matvec_and_batched() {
    let Some(g) = gpu() else { return };
    println!("device: {} cc {}.{} SMs {}", g.name, g.cc.0, g.cc.1, g.sms);
    for name in ["attn_q", "ffn_up", "ffn_down"] {
        let tm = TestMatrix::load(name);
        check_quant(&g, &tm.x, 64, true);
        check_quant(&g, &tm.x, 32, false);
        // CPU int8 reference (trit-rs scalar path, same quantization of x)
        let p = trit::Ternary::prepare(&tm.twobit, &tm.x);
        let mut ycpu = vec![0f32; tm.rows];
        trit::kernels::scalar_q8_rows(&tm.twobit, &tm.scales, &p, &mut ycpu, 0);
        let m = G2Mat::from_twobit(&tm.twobit, &tm.scales);
        let m5 = G2Mat::from_ternary(&tm.trit5, &tm.scales);
        assert_eq!(m.codes, m5.codes, "trit5 repack != 2bit");
        let dm = g.upload_g2(&m).unwrap();
        let xd = g.upload(&tm.x).unwrap();
        let mut a = g.alloc_act(tm.cols, 64, 1).unwrap();
        g.quantize(&xd, 1, &mut a, true).unwrap();
        let mut y = g.zeros::<f32>(tm.rows).unwrap();
        for rpw in [1, 2, 4] {
            g.matvec(&dm, &a, &mut y, rpw).unwrap();
            let yg = g.download(&y).unwrap();
            let e_cpu = rel64(&yg, &ycpu);
            let e_np = rel_l2(&yg, &tm.y_ref);
            let e_cpu_np = rel_l2(&ycpu, &tm.y_ref);
            println!("{name:<8} tern matvec R={rpw}: vs CPU int8 {e_cpu:.2e} | vs numpy f64 {e_np:.3e} (CPU vs numpy {e_cpu_np:.3e})");
            assert!(e_cpu < 1e-6 && e_np < 2e-2);
        }

        // mixed ternary / u4 (25% groups)
        let mu = with_random_u4(&m, 0.25, 0x5eed + tm.rows as u64);
        let h = quantize_host(&tm.x, 64);
        let yq = ref_matvec_q(&mu, &h);
        let yf = ref_matvec_f(&mu, &tm.x);
        let dmu = g.upload_g2(&mu).unwrap();
        g.matvec(&dmu, &a, &mut y, 2).unwrap();
        let yg = g.download(&y).unwrap();
        let (e_q, e_f) = (rel_l2(&yg, &yq), rel_l2(&yg, &yf));
        println!("{name:<8} u4-mixed ({:.1}% u4 groups) matvec: vs exact-int ref {e_q:.2e} | vs f64 dequant {e_f:.3e}", 100.0 * mu.u4_fraction());
        assert!(e_q < 1e-6 && e_f < 2e-2);

        // batched: tokens = x rotated by a few positions (distinct inputs), mma / dp4a / loop vs per-token matvec
        for ntok in [1usize, 2, 3, 4, 8, 9, 16, 17, 40] {
            let mut xs = Vec::with_capacity(ntok * tm.cols);
            for t in 0..ntok {
                xs.extend((0..tm.cols).map(|c| tm.x[(c + 97 * t) % tm.cols] * (1.0 + 0.1 * t as f32)));
            }
            let xsd = g.upload(&xs).unwrap();
            let mut ab = g.alloc_act(tm.cols, 64, ntok).unwrap();
            g.quantize(&xsd, ntok, &mut ab, true).unwrap();
            // per-token reference: matvec on each token
            let mut want = Vec::new();
            let mut a1 = g.alloc_act(tm.cols, 64, 1).unwrap();
            for t in 0..ntok {
                let xt = g.upload(&xs[t * tm.cols..(t + 1) * tm.cols]).unwrap();
                g.quantize(&xt, 1, &mut a1, true).unwrap();
                g.matvec(&dmu, &a1, &mut y, 2).unwrap();
                want.extend(g.download(&y).unwrap());
            }
            let mut yb = g.zeros::<f32>(ntok * tm.rows).unwrap();
            for path in [BatchPath::Mma, BatchPath::Dp4a, BatchPath::Loop] {
                g.matmul(&dmu, &ab, &mut yb, path).unwrap();
                let got = g.download(&yb).unwrap();
                let err = rel64(&got[..ntok * tm.rows], &want);
                if ntok == 16 || ntok == 40 || err >= 1e-6 {
                    println!("{name:<8} batched {path:?} ntok={ntok}: vs per-token matvec {err:.2e}");
                }
                assert!(err < 1e-6, "{name} {path:?} ntok={ntok}: {err}");
            }
        }
    }
}

#[test]
fn hadamard() {
    let Some(g) = gpu() else { return };
    let rd = |f: &str| std::fs::read(testdata_dir().join("had").join(f)).unwrap();
    let signs: Vec<i8> = rd("signs.bin").into_iter().map(|b| b as i8).collect();
    let u: Vec<f32> = rd("u.bin").chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let r: Vec<f64> = rd("ref.bin").chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let n = u.len() / 6144;
    let h = g.upload_had(&signs).unwrap();
    let ud = g.upload(&u).unwrap();
    let mut out = g.zeros::<f32>(u.len()).unwrap();
    let mut act = g.alloc_act(6144, 64, n).unwrap();
    g.hadamard(&h, &ud, n, Some(&mut out), Some(&mut act)).unwrap();
    let o = g.download(&out).unwrap();
    let xq = g.download(&act.xq).unwrap();
    let sx = g.download(&act.sx).unwrap();
    for k in 0..n {
        let (a, w) = (&o[k * 6144..(k + 1) * 6144], &r[k * 6144..(k + 1) * 6144]);
        let (e, m) = (rel_l2(a, w), max_rel(a, w));
        println!("hadamard u{k}: vs numpy rel_l2 {e:.2e} max_rel {m:.2e}");
        assert!(e < 1e-6 && m < 1e-5);
        // fused quantization == quantize(f32 output)
        let hq = quantize_host(a, 64);
        for e in 0..6144 {
            let d = (e & !15) | ((e & 3) << 2) | ((e >> 2) & 3);
            assert_eq!(xq[k * 6144 + d], hq.xq[e]);
        }
        assert_eq!(&sx[k * 96..(k + 1) * 96], &hq.sx[..]);
    }
}

#[test]
fn heads_and_two_stage() {
    let Some(g) = gpu() else { return };
    if !HeadData::available() {
        eprintln!("no head testdata; skipping");
        return;
    }
    let hd = HeadData::load();
    let pool = trit::Pool::new(8);
    let q8 = g.upload_q8(&hd.q8).unwrap();
    let q4 = g.upload_q4(&hd.q4).unwrap();
    let mut y = g.zeros::<f32>(hd.rows).unwrap();
    let mut a = g.alloc_act(hd.cols, 32, 1).unwrap();
    let mut t = g.alloc_topk(hd.rows, 4).unwrap();
    for i in 0..hd.n_x {
        let x = hd.x(i);
        let xd = g.upload(x).unwrap();
        g.quantize(&xd, 1, &mut a, false).unwrap();
        // CPU SIMD references
        let hq8 = trit::head::Head::Q8(&hd.q8);
        let hq4 = trit::head::Head::Q4(&hd.q4);
        let mut c8 = vec![0f32; hd.rows];
        let mut c4 = vec![0f32; hd.rows];
        trit::head::head_matvec(&hq8, &hq8.prepare(x), &mut c8, &pool, true);
        trit::head::head_matvec(&hq4, &hq4.prepare(x), &mut c4, &pool, true);
        g.q8_matvec(&q8, &a, &mut y).unwrap();
        let g8 = g.download(&y).unwrap();
        g.q4_matvec(&q4, &a, &mut y).unwrap();
        let g4 = g.download(&y).unwrap();
        let (e8, e4) = (rel64(&g8, &c8), rel64(&g4, &c4));
        let (n8, n4) = (rel_l2(&g8, hd.r("q8", i)), rel_l2(&g4, hd.r("q4", i)));
        println!("head x{i}: Q8 vs CPU {e8:.2e} vs numpy {n8:.3e} | Q4 vs CPU {e4:.2e} vs numpy {n4:.3e}");
        assert!(e8 < 1e-6 && e4 < 1e-6 && n8 < 5e-2 && n4 < 5e-2);

        // two-stage
        g.head_two_stage(&q4, &q8, &a, &mut y, &mut t, 64).unwrap();
        let idx = g.topk_result(&t, 0, 64).unwrap();
        let yt = g.download(&y).unwrap();
        let mut sorted = g4.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let kth = sorted[63];
        let set: std::collections::HashSet<u32> = idx.iter().copied().collect();
        assert_eq!(set.len(), 64);
        for &r in &idx {
            assert!(g4[r as usize] >= kth, "row {r} not in top-64");
            let (v, w) = (yt[r as usize], g8[r as usize]);
            assert!((v - w).abs() <= 1e-6 * w.abs().max(1.0), "rescored {r}: {v} vs {w}");
        }
        for r in 0..hd.rows {
            if !set.contains(&(r as u32)) {
                assert_eq!(yt[r], g4[r]);
            }
        }
        for w in idx.windows(2) {
            assert!(yt[w[0] as usize] >= yt[w[1] as usize]);
        }
        let cpu_idx = trit::head::head_two_stage(&hq4, &hq4.prepare(x), &hd.q8, &trit::prep_q8(x), 64, &mut c4, &pool);
        println!("two-stage x{i}: GPU argmax {} CPU argmax {} (Q8 full-head argmax {})", idx[0], cpu_idx[0],
            (0..hd.rows).max_by(|&a, &b| g8[a].total_cmp(&g8[b])).unwrap());
        assert_eq!(idx[0], cpu_idx[0]);
    }
    // batched (verify pass): all n_x tokens at once through the Tensor Core Q4 screen + per-token top-k/rescore
    let n = hd.n_x;
    let xd = g.upload(&hd.x[..n * hd.cols]).unwrap();
    let mut ab = g.alloc_act(hd.cols, 32, n).unwrap();
    g.quantize(&xd, n, &mut ab, false).unwrap();
    let mut yb = g.zeros::<f32>(n * hd.rows).unwrap();
    g.q4_matmul(&q4, &ab, &mut yb).unwrap();
    let screen_b = g.download(&yb).unwrap();
    g.head_two_stage(&q4, &q8, &ab, &mut yb, &mut t, 64).unwrap();
    let all = g.download(&t.out_i).unwrap();
    for i in 0..n {
        g.quantize(&g.upload(hd.x(i)).unwrap(), 1, &mut a, false).unwrap();
        g.q4_matvec(&q4, &a, &mut y).unwrap();
        let s1 = g.download(&y).unwrap();
        let err = rel64(&screen_b[i * hd.rows..(i + 1) * hd.rows], &s1);
        g.head_two_stage(&q4, &q8, &a, &mut y, &mut t, 64).unwrap();
        let single = g.topk_result(&t, 0, 64).unwrap();
        println!("batched head token {i}: Q4 mma screen vs matvec {err:.2e}; argmax batched {} single {}", all[i * 64], single[0]);
        assert!(err < 1e-6);
        assert_eq!(all[i * 64] as u32, single[0]);
    }
}

/// hi_kinds q4_0 linears (down_proj / o_proj of a gemma4 file) on the GPU: matvec and Tensor Core batched path
/// vs the CPU backend (same int8 activations, same integer math; f32 sums in a different order).
#[test]
fn q4_linear_matches_cpu() {
    use trit::head::Q4;
    use trit::model::{ActKind, Backend, LinKind, Linear};
    use trit_gpu::backend::{fuse, HostLin};
    let Some(g) = gpu() else { return };
    let mut s = 12345u64;
    let mut rnd = |n: u32| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) % n as u64) as u32
    };
    let (rows, cols) = (96usize, 1024usize);
    let u: Vec<u8> = (0..rows * cols).map(|_| rnd(16) as u8).collect();
    let d: Vec<u16> = (0..rows * cols / 32).map(|_| trit::loader::f32_to_f16(0.003 * (0.5 + rnd(1000) as f32 / 1000.0))).collect();
    let lin = Linear::new("hi_down", LinKind::Q4(Q4::new(rows, cols, Q4::pack(rows, cols, &u), d, None)));
    assert_eq!(lin.act_kind(), ActKind::Q4);
    let HostLin::Q4(hq) = fuse(&[&lin]).unwrap() else { panic!("fuse must keep q4_0") };
    let dq = g.upload_q4(&hq).unwrap();
    let cpu = trit::cpu::CpuBackend::new(4);
    for ntok in [1usize, 3, 8, 17] {
        let x: Vec<f32> = (0..ntok * cols).map(|_| (rnd(2000) as f32 - 1000.0) / 1000.0).collect();
        let mut want = vec![0f32; ntok * rows];
        cpu.matmul(&[&lin], &x, ntok, &mut [&mut want]);
        let xd = g.upload(&x).unwrap();
        let mut a = g.alloc_act(cols, 32, ntok).unwrap();
        g.quantize(&xd, ntok, &mut a, false).unwrap();
        let mut y = g.zeros::<f32>(ntok * rows).unwrap();
        g.q4_matmul(&dq, &a, &mut y).unwrap();
        let got = g.download(&y).unwrap();
        let err = rel64(&got[..ntok * rows], &want);
        println!("q4 linear ntok={ntok}: GPU vs CPU backend rel L2 {err:.2e}");
        assert!(err < 1e-5, "ntok={ntok}: {err}");
    }
}
