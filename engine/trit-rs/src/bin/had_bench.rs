//! cargo run --release --bin had_bench : per-call time of the online Hadamard (6144) on the ffn_down input.
use std::time::Instant;
use trit::data::{testdata_dir, TestMatrix};
use trit::had::HadDown;
use trit::Ternary;

fn stats(mut f: impl FnMut(), n: usize) -> (f64, f64) {
    for _ in 0..50 {
        f();
    }
    let mut t: Vec<f64> = (0..n).map(|_| { let s = Instant::now(); f(); s.elapsed().as_secs_f64() }).collect();
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (t[0], t[n / 2])
}

fn main() {
    let signs: Vec<i8> = std::fs::read(testdata_dir().join("had").join("signs.bin")).expect("run converter/had_export.py")
        .into_iter().map(|b| b as i8).collect();
    let had = HadDown::new(&signs);
    let t = TestMatrix::load("ffn_down");
    let x = &t.x;
    let mut u = x.clone();
    let (a0, a1) = stats(|| { u.copy_from_slice(x); had.transform(&mut u) }, 5000);
    let (s0, s1) = stats(|| { u.copy_from_slice(x); had.transform_scalar(&mut u) }, 500);
    println!("online Hadamard 6144 (single thread): AVX2 min {:.2} us median {:.2} us | scalar min {:.2} us median {:.2} us",
        a0 * 1e6, a1 * 1e6, s0 * 1e6, s1 * 1e6);
    println!("per token (28 calls, median): {:.3} ms", 28.0 * a1 * 1e3);
    for (nm, m) in [("trit5", &t.trit5 as &dyn Ternary), ("bitmap", &t.bitmap), ("2bit", &t.twobit)] {
        let (_, p) = stats(|| { std::hint::black_box(m.prepare(x)); }, 2000);
        let (_, q) = stats(|| { u.copy_from_slice(x); had.transform(&mut u); std::hint::black_box(m.prepare(&u)); }, 2000);
        println!("  {nm:<6} down-input prep: quantize {:.2} us | transform + quantize {:.2} us (median)", p * 1e6, q * 1e6);
    }
}
