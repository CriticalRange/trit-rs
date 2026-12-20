//! Output-head kernels vs numpy (needs: python converter/head_eval.py && python converter/head_export.py).
//! cargo test --release --test head -- --nocapture
//! Tolerances: SIMD vs scalar int8 path (identical integer math): rel_l2 < 1e-6;
//! vs the numpy float64 logits of the same quantized head (difference = int8 quantization of x): rel_l2 < 5e-2
//! (measured 1.0-1.4% for q8/q4/tern, ~2.3% for asym q2);
//! two-stage: returned set == top-k of the screen logits, rescored entries == Q8 logits bit-exactly,
//! all other entries == screen logits.
use trit::data::{rel_l2, HeadData};
use trit::head::*;
use trit::*;

fn argmax(y: &[f32]) -> usize {
    (0..y.len()).max_by(|&a, &b| y[a].total_cmp(&y[b]).then(b.cmp(&a))).unwrap()
}
fn argmax64(y: &[f64]) -> usize {
    (0..y.len()).max_by(|&a, &b| y[a].total_cmp(&y[b]).then(b.cmp(&a))).unwrap()
}

#[test]
fn head_kernels_and_two_stage() {
    if !HeadData::available() {
        eprintln!("testdata/head missing: run converter/head_eval.py and converter/head_export.py; skipping");
        return;
    }
    let hd = HeadData::load();
    let pool = Pool::new(16);
    let p1 = Pool::new(1);
    let heads: Vec<(&str, Head)> = vec![
        ("q8", Head::Q8(&hd.q8)),
        ("q4", Head::Q4(&hd.q4)),
        ("q2", Head::Q2A(&hd.q2)),
        ("tern", Head::Tern(&hd.tern, &hd.tern_s)),
    ];
    let mut logits = std::collections::HashMap::new();
    for (name, h) in &heads {
        for i in 0..hd.n_x {
            let x = hd.x(i);
            let p = h.prepare(x);
            let mut y = vec![0f32; hd.rows];
            head_matvec(h, &p, &mut y, &pool, true);
            if i == 0 {
                let mut ys = vec![0f32; hd.rows];
                head_matvec(h, &p, &mut ys, &p1, false);
                let e = rel_l2(&y, &ys.iter().map(|&v| v as f64).collect::<Vec<_>>());
                println!("{name:<5} simd vs scalar int8 path: rel_l2 {e:.2e}");
                assert!(e < 1e-6);
            }
            let e = rel_l2(&y, hd.r(name, i));
            let same = argmax(&y) == argmax64(hd.r(name, i));
            println!("{name:<5} x{i}: vs numpy logits of the same head rel_l2 {e:.3e}  argmax same: {same}  argmax == f32-head argmax: {}",
                argmax(&y) == argmax64(hd.r("f32", i)));
            // int8 x per 32/64: the final hidden state has large outlier channels; for the asym q2 head the
            // min term m*sum(x) amplifies it (measured ~2.3%)
            assert!(e < 5e-2, "{name}: {e}");
            logits.insert((name.to_string(), i), y);
        }
    }
    let q8p: Vec<Q8Prep> = (0..hd.n_x).map(|i| prep_q8(hd.x(i))).collect();
    for (name, h) in &heads[1..] {
        for k in [16usize, 64, 256] {
            for i in 0..hd.n_x {
                let sp = h.prepare(hd.x(i));
                let mut y = vec![0f32; hd.rows];
                let idx = head_two_stage(h, &sp, &hd.q8, &q8p[i], k, &mut y, &pool);
                let ys = &logits[&(name.to_string(), i)];
                let yq = &logits[&("q8".to_string(), i)];
                let mut want = topk(ys, k);
                let mut got = idx.clone();
                // equal screen logits at the k-th place could be broken differently: compare by value
                want.sort();
                got.sort();
                let kth = ys[topk(ys, k)[k - 1] as usize];
                for &g in &got {
                    assert!(ys[g as usize] >= kth, "{name} k={k}: {g} not in top-k");
                }
                assert_eq!(got.len(), k);
                let set: std::collections::HashSet<u32> = got.iter().copied().collect();
                for r in 0..hd.rows {
                    let w = if set.contains(&(r as u32)) { yq[r] } else { ys[r] };
                    assert_eq!(y[r].to_bits(), w.to_bits(), "{name} k={k} row {r}");
                }
                assert_eq!(idx[0] as usize, argmax(&y));
                if i == 0 {
                    println!("two-stage {name}+q8 k={k:<3}: argmax {} (q8 head argmax {}, f32 head argmax {})",
                        idx[0], argmax(yq), argmax64(hd.r("f32", i)));
                }
            }
        }
    }
}
