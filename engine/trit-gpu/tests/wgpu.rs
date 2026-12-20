//! wgpu kernels vs the trit-rs CPU kernels / numpy references.
//! cargo test --release --test wgpu -- --nocapture --test-threads=1
//! Adapter: $TRIT_WGPU_ADAPTER (substring, e.g. "intel", "nvidia", "dx12"), dot product: $TRIT_WGPU_DOT=i32 to force.
//! Tolerances as tests/cuda.rs: vs CPU int8 path rel_l2 < 1e-6 (quantization of x must match; WGSL division is
//! allowed to differ from IEEE, so a few int8 values may be off by one -> then < 1e-4 is accepted and reported),
//! vs numpy f64 < 2e-2, batched vs per-token < 1e-6, Hadamard vs numpy < 1e-6.
#![cfg(feature = "wgpu")]
use trit::data::{testdata_dir, HeadData, TestMatrix};
use trit_gpu::format::*;
use trit_gpu::wg::*;

fn gpu() -> Option<Wg> {
    match Wg::new(None) {
        Ok(w) => {
            println!("adapter: {} dot={}", w.name(), w.dot);
            Some(w)
        }
        Err(e) => {
            eprintln!("no wgpu adapter ({e}); skipping");
            None
        }
    }
}
fn rel64(a: &[f32], b: &[f32]) -> f64 {
    rel_l2(a, &b.iter().map(|&v| v as f64).collect::<Vec<_>>())
}

/// returns number of int8 mismatches vs trit::act::quantize
fn quant_mismatch(g: &Wg, x: &[f32], gs: usize, perm: bool) -> usize {
    let xd = g.upload_f32(x).unwrap();
    let a = g.alloc_act(x.len(), gs, 1).unwrap();
    g.run(&[g.op_quant(&xd, 1, &a, perm)]);
    let xq: Vec<i8> = g.read_bytes(&a.xq).into_iter().map(|b| b as i8).collect();
    let sx = g.read_f32(&a.sx);
    let h = quantize_host(x, gs);
    let mut bad = 0;
    for e in 0..x.len() {
        let d = if perm { (e & !15) | ((e & 3) << 2) | ((e >> 2) & 3) } else { e };
        if xq[d] != h.xq[e] {
            assert!((xq[d] as i32 - h.xq[e] as i32).abs() <= 1);
            bad += 1;
        }
    }
    for (a, b) in sx.iter().zip(&h.sx) {
        assert!((a - b).abs() <= 1e-6 * b.abs());
    }
    bad
}

#[test]
fn wgpu_kernels() {
    let Some(g) = gpu() else { return };
    for name in ["attn_q", "ffn_up", "ffn_down"] {
        let tm = TestMatrix::load(name);
        let bad = quant_mismatch(&g, &tm.x, 64, true) + quant_mismatch(&g, &tm.x, 32, false);
        let tol = if bad == 0 { 1e-6 } else { 1e-4 };
        let p = trit::Ternary::prepare(&tm.twobit, &tm.x);
        let mut ycpu = vec![0f32; tm.rows];
        trit::kernels::scalar_q8_rows(&tm.twobit, &tm.scales, &p, &mut ycpu, 0);
        let m = G2Mat::from_twobit(&tm.twobit, &tm.scales);
        let mu = with_random_u4(&m, 0.25, 0x5eed + tm.rows as u64);
        let yq = ref_matvec_q(&mu, &quantize_host(&tm.x, 64));
        let dm = g.upload_g2(&m).unwrap();
        let dmu = g.upload_g2(&mu).unwrap();
        let xd = g.upload_f32(&tm.x).unwrap();
        let a = g.alloc_act(tm.cols, 64, 16).unwrap();
        let y = g.zeros(16 * tm.rows * 4).unwrap();
        g.run(&[g.op_quant(&xd, 1, &a, true), g.op_matvec(&dm, &a, &y)]);
        let yg = g.read_f32(&y)[..tm.rows].to_vec();
        let (e_cpu, e_np) = (rel64(&yg, &ycpu), rel_l2(&yg, &tm.y_ref));
        g.run(&[g.op_matvec(&dmu, &a, &y)]);
        let yu = g.read_f32(&y)[..tm.rows].to_vec();
        let e_u4 = rel_l2(&yu, &yq);
        println!("{name:<8} quant mismatches {bad} | tern matvec vs CPU int8 {e_cpu:.2e} vs numpy {e_np:.3e} | u4-mixed vs exact-int {e_u4:.2e}");
        assert!(e_cpu < tol && e_np < 2e-2 && e_u4 < tol);
        // batched
        for ntok in [2usize, 5, 8] {
            let mut xs = Vec::new();
            for t in 0..ntok {
                xs.extend((0..tm.cols).map(|c| tm.x[(c + 97 * t) % tm.cols] * (1.0 + 0.1 * t as f32)));
            }
            let xsd = g.upload_f32(&xs).unwrap();
            g.run(&[g.op_quant(&xsd, ntok, &a, true), g.op_matmul(&dmu, &a, ntok, &y)]);
            let got = g.read_f32(&y);
            let mut want = Vec::new();
            let a1 = g.alloc_act(tm.cols, 64, 1).unwrap();
            let y1 = g.zeros(tm.rows * 4).unwrap();
            for t in 0..ntok {
                let xt = g.upload_f32(&xs[t * tm.cols..(t + 1) * tm.cols]).unwrap();
                g.run(&[g.op_quant(&xt, 1, &a1, true), g.op_matvec(&dmu, &a1, &y1)]);
                want.extend(g.read_f32(&y1));
            }
            let err = rel64(&got[..ntok * tm.rows], &want);
            println!("{name:<8} batched ntok={ntok}: vs per-token matvec {err:.2e}");
            assert!(err < 1e-6);
        }
    }
    // Hadamard
    let rd = |f: &str| std::fs::read(testdata_dir().join("had").join(f)).unwrap();
    let signs: Vec<i8> = rd("signs.bin").into_iter().map(|b| b as i8).collect();
    let u: Vec<f32> = rd("u.bin").chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let r: Vec<f64> = rd("ref.bin").chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let n = u.len() / 6144;
    let h = g.upload_had(&signs).unwrap();
    let ud = g.upload_f32(&u).unwrap();
    let out = g.zeros(u.len() * 4).unwrap();
    g.run(&[g.op_hadamard(&h, &ud, n, &out)]);
    let o = g.read_f32(&out);
    for k in 0..n {
        let (e, m) = (rel_l2(&o[k * 6144..(k + 1) * 6144], &r[k * 6144..(k + 1) * 6144]), max_rel(&o[k * 6144..(k + 1) * 6144], &r[k * 6144..(k + 1) * 6144]));
        println!("hadamard u{k}: rel_l2 {e:.2e} max_rel {m:.2e}");
        assert!(e < 1e-6 && m < 1e-5);
    }
}

#[test]
fn wgpu_heads() {
    let Some(g) = gpu() else { return };
    if !HeadData::available() {
        return;
    }
    let hd = HeadData::load();
    let pool = trit::Pool::new(8);
    let q4 = g.upload_q4(&hd.q4).unwrap();
    let q8 = g.upload_q8(&hd.q8).unwrap();
    println!("head parts: q4 {} q8 {}", q4.parts.len(), q8.parts.len());
    let n = hd.n_x;
    let a = g.alloc_act(hd.cols, 32, n).unwrap();
    let y = g.zeros(n * hd.rows * 4).unwrap();
    let t = g.alloc_topk(hd.rows, n).unwrap();
    let xd = g.upload_f32(&hd.x[..n * hd.cols]).unwrap();
    g.run(&[g.op_quant(&xd, n, &a, false)]);
    // single-token Q8/Q4 vs CPU (token 0..n via per-token ops)
    for i in 0..n {
        let hq8 = trit::head::Head::Q8(&hd.q8);
        let hq4 = trit::head::Head::Q4(&hd.q4);
        let mut c8 = vec![0f32; hd.rows];
        let mut c4 = vec![0f32; hd.rows];
        trit::head::head_matvec(&hq8, &hq8.prepare(hd.x(i)), &mut c8, &pool, true);
        trit::head::head_matvec(&hq4, &hq4.prepare(hd.x(i)), &mut c4, &pool, true);
        let a1 = g.alloc_act(hd.cols, 32, 1).unwrap();
        let y1 = g.zeros(hd.rows * 4).unwrap();
        let x1 = g.upload_f32(hd.x(i)).unwrap();
        let mut ops = vec![g.op_quant(&x1, 1, &a1, false)];
        ops.extend(g.ops_q8(&q8, &a1, &y1));
        g.run(&ops);
        let g8 = g.read_f32(&y1);
        g.run(&g.ops_q4(&q4, &a1, 1, &y1));
        let g4 = g.read_f32(&y1);
        let (e8, e4) = (rel64(&g8, &c8), rel64(&g4, &c4));
        println!("head x{i}: Q8 vs CPU {e8:.2e} | Q4 vs CPU {e4:.2e}");
        assert!(e8 < 1e-4 && e4 < 1e-4);
        // batched two-stage, token i
        if i == 0 {
            g.run(&g.ops_q4(&q4, &a, n, &y));
            let screen = g.read_f32(&y);
            g.run(&g.ops_head_two_stage(&q4, &q8, &a, n, &y, &t, 64));
            let yt = g.read_f32(&y);
            let oi = g.read_u32(&t.out_i);
            for tk in 0..n {
                let s = &screen[tk * hd.rows..(tk + 1) * hd.rows];
                let mut so = s.to_vec();
                so.sort_by(|a, b| b.total_cmp(a));
                let kth = so[63];
                let idx = &oi[tk * 64..tk * 64 + 64];
                let set: std::collections::HashSet<u32> = idx.iter().copied().collect();
                assert_eq!(set.len(), 64);
                for &r in idx {
                    assert!(s[r as usize] >= kth);
                }
                for w in idx.windows(2) {
                    assert!(yt[tk * hd.rows + w[0] as usize] >= yt[tk * hd.rows + w[1] as usize]);
                }
                let cpu = trit::head::head_two_stage(&hq4, &hq4.prepare(hd.x(tk)), &hd.q8, &trit::prep_q8(hd.x(tk)), 64, &mut c4, &pool);
                println!("two-stage token {tk}: GPU argmax {} CPU argmax {}", idx[0], cpu[0]);
                assert_eq!(idx[0], cpu[0]);
            }
        }
    }
}
