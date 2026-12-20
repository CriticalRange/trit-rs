//! cargo test --release -- --nocapture --test-threads=1
//!
//! Tolerances (relative L2 = ||y - ref|| / ||ref||, and max |err| / rms(ref)):
//!  * decoders: exact match with the numpy codes T.
//!  * ScalarF32 vs numpy float64 reference:            rel_l2 < 1e-6, max_rel < 1e-5   (f32 rounding only)
//!  * int8-activation paths (ScalarQ8, AVX2, AVX2+VNNI, any thread count) vs a float64 reference computed
//!    with the *same* int8 x:                           rel_l2 < 1e-6, max_rel < 1e-5   (integer sums exact)
//!  * int8-activation paths vs the f32-activation reference: rel_l2 < 2e-2 (x-quantization error, measured
//!    and printed).
//!  * baselines: f32 AVX2 vs (T*alpha) x: rel_l2 < 1e-6 (naive sequential scalar f32 sum: < 5e-6); Q8 vs (q8_w*d) x: rel_l2 < 2e-2 (x-quantization).

use trit::act::TPrep;
use trit::data::{max_rel, rel_l2, TestMatrix};
use trit::formats::{f16_to_f32, GROUP};
use trit::*;

const MATS: [&str; 3] = ["attn_q", "ffn_up", "ffn_down"];

/// float64 reference using the int8-quantized activation of `p`.
fn ref_xq(t: &TestMatrix, p: &TPrep) -> Vec<f64> {
    let ng = t.cols / GROUP;
    (0..t.rows)
        .map(|r| {
            (0..ng)
                .map(|g| {
                    let s: i64 = (0..GROUP)
                        .map(|j| t.codes[r * t.cols + g * GROUP + j] as i64 * p.q.xq[g * GROUP + j] as i64)
                        .sum();
                    f16_to_f32(t.scales[r * ng + g]) as f64 * p.q.sx[g] as f64 * s as f64
                })
                .sum()
        })
        .collect()
}

fn check(label: &str, y: &[f32], r: &[f64], tol_l2: f64, tol_max: f64) -> f64 {
    let (e, m) = (rel_l2(y, r), max_rel(y, r));
    println!("  {label:<44} rel_l2 {e:.3e}  max_rel {m:.3e}");
    assert!(e < tol_l2 && m < tol_max, "{label}: rel_l2 {e} max_rel {m}");
    e
}

fn run_format<M: Ternary>(t: &TestMatrix, m: &M, fmt: &str) {
    // 1. decoder exactness
    let mut bad = 0usize;
    let nb = t.cols / 256;
    m.decode_rows(0, t.rows, &mut |r, b, codes| {
        let want = &t.codes[r * t.cols + b * 256..r * t.cols + b * 256 + 256];
        bad += (codes.as_slice() != want) as usize;
    });
    assert_eq!(bad, 0, "{fmt}: {bad} blocks decode wrong");
    // decoding from a mid-matrix row exercises the bitmap superblock index
    for r0 in [1usize, 3, 37, t.rows - 1] {
        let mut ok = true;
        m.decode_rows(r0, r0 + 1, &mut |r, b, codes| {
            ok &= codes.as_slice() == &t.codes[r * t.cols + b * 256..r * t.cols + b * 256 + 256];
        });
        assert!(ok, "{fmt}: decode from row {r0}");
    }
    let _ = nb;

    let p = m.prepare(&t.x);
    let yq = ref_xq(t, &p);
    let mut y = vec![0f32; t.rows];
    println!(" {} / {fmt}", t.name);
    matvec_ternary_prepared(m, &t.scales, &t.x, &p, &mut y, &Pool::new(1), Path::ScalarF32);
    check("scalar f32-act vs numpy ref", &y, &t.y_ref, 1e-6, 1e-5);
    matvec_ternary_prepared(m, &t.scales, &t.x, &p, &mut y, &Pool::new(1), Path::ScalarQ8);
    check("scalar int8-act vs int8-x ref", &y, &yq, 1e-6, 1e-5);
    let mut levels = vec![];
    if simd_level() == Simd::Avx2Vnni {
        levels.push(Simd::Avx2Vnni);
    }
    if simd_level() != Simd::None {
        levels.push(Simd::Avx2);
    }
    for s in levels {
        // whole matrix, single thread
        let mut y2 = vec![0f32; t.rows];
        unsafe { m.simd_rows(&t.scales, &p, y2.as_mut_ptr(), 0, t.rows, s) };
        check(&format!("{s:?} 1 thread vs int8-x ref"), &y2, &yq, 1e-6, 1e-5);
        // odd row ranges (bitmap chunk-start offsets)
        let mut y3 = vec![0f32; t.rows];
        let cuts = [0usize, 1, 3, 37, 500, 1023, t.rows - 5, t.rows];
        for w in cuts.windows(2) {
            unsafe { m.simd_rows(&t.scales, &p, y3.as_mut_ptr(), w[0], w[1], s) };
        }
        assert_eq!(y2, y3, "{fmt} {s:?}: row-range split changes the result");
    }
    for th in [3usize, 16] {
        matvec_ternary_prepared(m, &t.scales, &t.x, &p, &mut y, &Pool::new(th), Path::best());
        check(&format!("{:?} {th} threads vs int8-x ref", Path::best()), &y, &yq, 1e-6, 1e-5);
    }
    let e = check("int8-act vs f32-act ref (x-quant error)", &y, &t.y_ref, 2e-2, 1e-1);
    // the x-quant error vs the int8-x reference error budget
    println!("  -> int8 activation error {:.3}% (rel L2)", 100.0 * e);
}

#[test]
fn ternary_formats_match_reference() {
    println!("SIMD level: {:?}", simd_level());
    for name in MATS {
        let t = TestMatrix::load(name);
        run_format(&t, &t.trit5, "trit5");
        run_format(&t, &t.bitmap, "bitmap");
        run_format(&t, &t.twobit, "2bit");
        // convenience API
        let mut y = vec![0f32; t.rows];
        matvec_trit5(&t.trit5, &t.scales, &t.x, &mut y, 4);
        assert!(rel_l2(&y, &t.y_ref) < 2e-2);
        matvec_bitmap(&t.bitmap, &t.scales, &t.x, &mut y, 4);
        assert!(rel_l2(&y, &t.y_ref) < 2e-2);
        matvec_2bit(&t.twobit, &t.scales, &t.x, &mut y, 4);
        assert!(rel_l2(&y, &t.y_ref) < 2e-2);
    }
}

#[test]
fn head_rows_slices() {
    let t = TestMatrix::load("attn_q");
    for r in [1024usize, 77] {
        let b = t.bitmap.head_rows(r);
        let mut ok = true;
        b.decode_rows(0, r, &mut |rr, bb, codes| {
            ok &= codes.as_slice() == &t.codes[rr * t.cols + bb * 256..rr * t.cols + bb * 256 + 256];
        });
        assert!(ok, "bitmap head_rows({r})");
    }
}

#[test]
fn baselines_match_reference() {
    for name in MATS {
        let t = TestMatrix::load(name);
        println!(" {name} / baselines");
        let mut y = vec![0f32; t.rows];
        matvec_f32_pool(&t.f32w, &t.x, &mut y, &Pool::new(1), false);
        check("f32 scalar (sequential sum) vs numpy ref", &y, &t.y_ref, 5e-6, 5e-5);
        matvec_f32(&t.f32w, &t.x, &mut y, 16);
        check("f32 AVX2 16 thr vs numpy ref", &y, &t.y_ref, 1e-6, 1e-5);
        let p = prep_q8(&t.x);
        let mut ys = vec![0f32; t.rows];
        matvec_q8_prepared(&t.q8, &p, &mut ys, &Pool::new(1), false);
        matvec_q8(&t.q8, &t.x, &mut y, 16);
        check("q8 SIMD vs q8 scalar (same int8 x)", &y, &ys.iter().map(|&v| v as f64).collect::<Vec<_>>(), 1e-6, 1e-5);
        check("q8 int8-act vs (q8_w*d) x f64 ref", &y, &t.y_q8_ref, 2e-2, 1e-1);
        check("q8 int8-act vs ternary f32 ref", &y, &t.y_ref, 2e-2, 1e-1);
    }
}
