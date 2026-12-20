//! Online Hadamard (ffn_down input) vs numpy float64 had_down.transform_T (testdata/had from
//! converter/had_export.py). Tolerance: rel_l2 < 1e-6 and max|err| / rms(ref) < 1e-5 (f32 arithmetic only);
//! AVX2 vs scalar f32 path: rel_l2 < 1e-6.
use trit::data::{max_rel, rel_l2, testdata_dir};
use trit::had::*;

fn rd(f: &str) -> Vec<u8> {
    std::fs::read(testdata_dir().join("had").join(f)).expect("run python converter/had_export.py")
}

#[test]
fn hadamard_matches_numpy() {
    let h12: Vec<i8> = rd("h12.bin").into_iter().map(|b| b as i8).collect();
    let p = paley12();
    assert_eq!(h12, p.iter().flatten().copied().collect::<Vec<_>>(), "Rust paley12 != had_down.paley12");
    let signs: Vec<i8> = rd("signs.bin").into_iter().map(|b| b as i8).collect();
    let hd = HadDown::new(&signs);
    let u: Vec<f32> = rd("u.bin").chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let r: Vec<f64> = rd("ref.bin").chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    for k in 0..u.len() / N {
        let x = &u[k * N..(k + 1) * N];
        let want = &r[k * N..(k + 1) * N];
        let mut a = x.to_vec();
        hd.transform(&mut a);
        let mut s = x.to_vec();
        hd.transform_scalar(&mut s);
        let (e, m) = (rel_l2(&a, want), max_rel(&a, want));
        let es = rel_l2(&s, want);
        let eas = rel_l2(&a, &s.iter().map(|&v| v as f64).collect::<Vec<_>>());
        let n0: f64 = x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
        let n1: f64 = a.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
        println!("u{k}: simd vs numpy rel_l2 {e:.2e} max_rel {m:.2e} | scalar vs numpy {es:.2e} | simd vs scalar {eas:.2e} | norm ratio {:.8}", n1 / n0);
        assert!(e < 1e-6 && m < 1e-5 && es < 1e-6 && eas < 1e-6);
    }
}
