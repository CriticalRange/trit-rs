//! cargo run --release --bin head_bench [-- --threads 8,12,16]
//! Needs testdata/head (converter/head_eval.py + converter/head_export.py) and the per-matrix testdata.
//!
//! 1. Per-token output-head time (151936 x 2048, real quantized Qwen3-1.7B heads) for each variant:
//!    single-stage Q8 / Q4 / Q2 / ternary, and two-stage screen (tern, q2, q4) + Q8 rescoring of the top-k.
//!    Time includes the activation prep, the screen, the fused top-k and the rescoring. Median over tokens,
//!    rotating over the 4 exported hidden states.
//! 2. Body time per format (28 layers x q,k,v,o,gate,up,down as separate buffers, matvecs + preps only).
//! 3. Projected tok/s = body + head (excludes attention/KV, norms, RoPE, SwiGLU: small at short context).

use std::time::Instant;
use trit::data::{HeadData, TestMatrix};
use trit::formats::GROUP;
use trit::head::*;
use trit::pool::pool;
use trit::*;

fn median(mut f: impl FnMut(usize), iters: usize) -> f64 {
    f(0);
    f(1);
    let mut ts: Vec<f64> = (0..iters)
        .map(|i| {
            let t = Instant::now();
            f(i);
            t.elapsed().as_secs_f64()
        })
        .collect();
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[ts.len() / 2]
}

fn python_procs() -> usize {
    std::process::Command::new("tasklist")
        .args(["/FI", "IMAGENAME eq python.exe", "/FO", "CSV", "/NH"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).lines().filter(|l| l.contains("python")).count())
        .unwrap_or(0)
}

struct Layer<M> {
    mats: Vec<(M, Vec<u16>)>, // q, k, v, o, gate, up, down
}

fn body_time<M: Ternary + Clone>(q: &M, kv: &M, up: &M, down: &M, sc: [&[u16]; 4], x2: &[f32], x6: &[f32], thr: &[usize], had: Option<&trit::had::HadDown>) -> (f64, usize, usize) {
    let layers: Vec<Layer<M>> = (0..28)
        .map(|_| Layer {
            mats: vec![
                (q.clone(), sc[0].to_vec()),
                (kv.clone(), sc[1].to_vec()),
                (kv.clone(), sc[1].to_vec()),
                (q.clone(), sc[0].to_vec()),
                (up.clone(), sc[2].to_vec()),
                (up.clone(), sc[2].to_vec()),
                (down.clone(), sc[3].to_vec()),
            ],
        })
        .collect();
    let bytes: usize = layers.iter().flat_map(|l| l.mats.iter()).map(|(m, s)| m.code_bytes() + 2 * s.len()).sum();
    let mut y = vec![0f32; 6144];
    let mut ubuf = x6.to_vec();
    let (mut best, mut bt) = (f64::INFINITY, 0);
    for &t in thr {
        let pl = pool(t);
        let tm = median(
            |_| {
                for l in &layers {
                    let pa = l.mats[0].0.prepare(x2);
                    let po = l.mats[3].0.prepare(x2);
                    let pf = l.mats[4].0.prepare(x2);
                    // ffn_down input: online Hadamard (u <- u Hd) before int8 quantization
                    let pd = match had {
                        Some(h) => {
                            ubuf.copy_from_slice(x6);
                            h.transform(&mut ubuf);
                            l.mats[6].0.prepare(&ubuf)
                        }
                        None => l.mats[6].0.prepare(x6),
                    };
                    for (j, (m, s)) in l.mats.iter().enumerate() {
                        let (p, x) = match j {
                            0..=2 => (&pa, x2),
                            3 => (&po, x2),
                            4 | 5 => (&pf, x2),
                            _ => (&pd, x6),
                        };
                        matvec_ternary_prepared(m, s, x, p, &mut y[..m.rows()], &pl, Path::Simd);
                    }
                }
            },
            15,
        );
        if tm < best {
            best = tm;
            bt = t;
        }
    }
    (best, bt, bytes)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut threads = vec![8usize, 10, 12, 14, 16];
    if let Some(i) = args.iter().position(|a| a == "--threads") {
        threads = args[i + 1].split(',').map(|s| s.parse().unwrap()).collect();
    }
    println!("trit-rs head_bench | SIMD {:?} | python.exe processes running: {}", simd_level(), python_procs());
    let hd = HeadData::load();
    let ks = [16usize, 64, 256];
    let mut y = vec![0f32; hd.rows];

    // ------------------------------------------------------------ heads
    println!("\n== output head 151936 x 2048, per token (prep + matvec [+ fused top-k + Q8 rescoring]) ==");
    println!("{:<22} {:>9} {:>4} {:>9} {:>7}", "variant", "MB read", "thr", "ms", "GB/s");
    let singles: Vec<(&str, Head)> = vec![
        ("q8 (9.0 bpw)", Head::Q8(&hd.q8)),
        ("q4_0 (4.5 bpw)", Head::Q4(&hd.q4)),
        ("q2 asym (2.5 bpw)", Head::Q2A(&hd.q2)),
        ("ternary (2.25 bpw)", Head::Tern(&hd.tern, &hd.tern_s)),
    ];
    let q8row = (hd.cols + 4 * hd.cols / 32) as f64;
    let mut head_res: Vec<(String, f64, f64)> = Vec::new();
    for (name, h) in &singles {
        let (mut best, mut bt) = (f64::INFINITY, 0);
        for &t in &threads {
            let pl = pool(t);
            let tm = median(
                |i| {
                    let p = h.prepare(hd.x(i % hd.n_x));
                    head_matvec(h, &p, &mut y, &pl, true);
                },
                25,
            );
            if tm < best {
                best = tm;
                bt = t;
            }
        }
        let mb = h.nbytes() as f64 / 1e6;
        println!("{:<22} {:>9.1} {:>4} {:>9.3} {:>7.1}", name, mb, bt, best * 1e3, mb / 1e3 / best);
        head_res.push((name.to_string(), mb, best));
    }
    for (name, h) in &singles[1..] {
        for &k in &ks {
            let (mut best, mut bt) = (f64::INFINITY, 0);
            for &t in &threads {
                let pl = pool(t);
                let tm = median(
                    |i| {
                        let x = hd.x(i % hd.n_x);
                        let sp = h.prepare(x);
                        let qp = prep_q8(x);
                        std::hint::black_box(head_two_stage(h, &sp, &hd.q8, &qp, k, &mut y, &pl));
                    },
                    25,
                );
                if tm < best {
                    best = tm;
                    bt = t;
                }
            }
            let mb = h.nbytes() as f64 / 1e6 + k as f64 * q8row / 1e6;
            let nm = format!("2stage {}+q8 k={k}", name.split(' ').next().unwrap());
            println!("{:<22} {:>9.1} {:>4} {:>9.3} {:>7.1}", nm, mb, bt, best * 1e3, mb / 1e3 / best);
            head_res.push((nm, mb, best));
        }
    }

    // ------------------------------------------------------------ body
    println!("\n== body: 28 layers (matvecs + activation preps), best of threads {threads:?} ==");
    let mats: Vec<TestMatrix> = ["attn_q", "ffn_up", "ffn_down"].iter().map(|n| TestMatrix::load(n)).collect();
    let skv = mats[0].scales[..1024 * 2048 / GROUP].to_vec();
    let sc = [&mats[0].scales[..], &skv[..], &mats[1].scales[..], &mats[2].scales[..]];
    let (x2, x6) = (&mats[0].x, &mats[2].x);
    // online Hadamard on the ffn_down input (converter/pipeline/had_down.py; signs from testdata/had)
    let signs: Vec<i8> = std::fs::read(trit::data::testdata_dir().join("had").join("signs.bin"))
        .expect("run python converter/had_export.py").into_iter().map(|b| b as i8).collect();
    let had = trit::had::HadDown::new(&signs);
    {
        println!("\n== online Hadamard u <- u Hd on the 6144-dim ffn_down input (single thread) ==");
        let mut u = x6.to_vec();
        let t_simd = median(|_| { u.copy_from_slice(x6); had.transform(&mut u) }, 2001);
        let t_sc = median(|_| { u.copy_from_slice(x6); had.transform_scalar(&mut u) }, 201);
        let t_copy = median(|_| { u.copy_from_slice(x6); std::hint::black_box(&u); }, 2001);
        println!("  AVX2 {:.2} us/call (incl. {:.2} us copy) | scalar {:.2} us/call | per token (28 calls): {:.3} ms",
            t_simd * 1e6, t_copy * 1e6, t_sc * 1e6, 28.0 * t_simd * 1e3);
        for (nm, m) in [("trit5", &mats[2].trit5 as &dyn Ternary), ("bitmap", &mats[2].bitmap), ("2bit", &mats[2].twobit)] {
            let tp = median(|_| { std::hint::black_box(m.prepare(x6)); }, 1001);
            let th = median(|_| { u.copy_from_slice(x6); had.transform(&mut u); std::hint::black_box(m.prepare(&u)); }, 1001);
            println!("  down-input prep {nm:<6}: int8 quantize+permute {:.2} us | transform + quantize+permute {:.2} us", tp * 1e6, th * 1e6);
        }
        // int8 activation error with / without the rotation (outlier spreading), real SwiGLU-like test vector
        let q_err = |v: &[f32]| {
            let q = trit::act::quantize(v, 64);
            let (mut num, mut den) = (0f64, 0f64);
            for (i, &x) in v.iter().enumerate() {
                let d = q.xq[i] as f64 * q.sx[i / 64] as f64;
                num += (d - x as f64).powi(2);
                den += (x as f64).powi(2);
            }
            (num / den).sqrt()
        };
        u.copy_from_slice(x6);
        had.transform(&mut u);
        println!("  int8 per-64 quantization error of the ffn_down test input: plain {:.3}% | rotated {:.3}%", 100.0 * q_err(x6), 100.0 * q_err(&u));
    }
    println!("\n== body with online Hadamard on ffn_down input, best of threads {threads:?} ==");
    let mut bodies = Vec::new();
    let mut bodies0 = Vec::new();
    for h in [None, Some(&had)] {
        let v = if h.is_some() { &mut bodies } else { &mut bodies0 };
        let r = body_time(&mats[0].trit5, &mats[0].trit5.head_rows(1024), &mats[1].trit5, &mats[2].trit5, sc, x2, x6, &threads, h);
        v.push(("trit5", r));
        let r = body_time(&mats[0].bitmap, &mats[0].bitmap.head_rows(1024), &mats[1].bitmap, &mats[2].bitmap, sc, x2, x6, &threads, h);
        v.push(("bitmap", r));
        let r = body_time(&mats[0].twobit, &mats[0].twobit.head_rows(1024), &mats[1].twobit, &mats[2].twobit, sc, x2, x6, &threads, h);
        v.push(("2bit", r));
    }
    for ((f, (t0, thr0, _)), (_, (t, thr, b))) in bodies0.iter().zip(&bodies) {
        println!("  {f:<7} without {:>7.2} ms ({thr0} thr) | with Hadamard {:>7.2} ms ({thr} thr, {:.0} MB, {:.1} GB/s) | delta {:+.3} ms",
            t0 * 1e3, t * 1e3, *b as f64 / 1e6, *b as f64 / t / 1e9, (t - t0) * 1e3);
    }

    // ------------------------------------------------------------ projection
    println!("\n== projected decode tok/s = body (with online Hadamard) + head (excl. attention/KV, norms, RoPE, SwiGLU) ==");
    print!("{:<22} {:>8}", "head \\ body", "head ms");
    for (f, _) in &bodies {
        print!(" {f:>8}");
    }
    println!();
    for (nm, _, ht) in &head_res {
        print!("{:<22} {:>8.3}", nm, ht * 1e3);
        for (_, (bt, _, _)) in &bodies {
            print!(" {:>8.1}", 1.0 / (bt + ht));
        }
        println!();
    }
    println!("\npython.exe processes running at end: {}", python_procs());
}
