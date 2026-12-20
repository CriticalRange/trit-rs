//! cargo run --release --bin bench            (full run, ~3-5 min)
//! cargo run --release --bin bench -- --quick  (fewer thread counts / iterations)
//! options: --threads 1,4,8,16   --f32-full (also simulate the full model in f32, needs ~6 GB RAM)
//!
//! Part A: per matrix x format x path x threads, median time. "cold" rotates over enough copies of the
//!         matrix (>= 384 MB) that every call streams from DRAM, like a real decode step; "hot" reuses one
//!         copy (L2/L3 resident for the small formats). GB/s = (packed code bytes + fp16 scale bytes) / time.
//! Part B: full-model decode simulation: 28 layers x (q,k,v,o,gate,up,down) as separate buffers in each
//!         format (built from the real blk.10 matrices; k/v = first 1024 rows of attn_q), plus the
//!         151936x2048 output head as Q8, one token = 196 matvecs + head + activation preps.
//!         Excludes attention/KV, norms, RoPE, SwiGLU (small at short context).

use std::time::Instant;
use trit::act::TPrep;
use trit::data::TestMatrix;
use trit::formats::GROUP;
use trit::pool::{pool, Pool};
use trit::*;

#[derive(Clone)]
enum Mat {
    T5(Trit5),
    Bm(Bitmap),
    B2(TwoBit),
    Q8(Q8),
    F32(F32Mat),
}

const FMTS: [&str; 5] = ["trit5", "bitmap", "2bit", "q8", "f32"];

impl Mat {
    fn from(t: &TestMatrix, fmt: &str) -> Mat {
        match fmt {
            "trit5" => Mat::T5(t.trit5.clone()),
            "bitmap" => Mat::Bm(t.bitmap.clone()),
            "2bit" => Mat::B2(t.twobit.clone()),
            "q8" => Mat::Q8(t.q8.clone()),
            "f32" => Mat::F32(t.f32w.clone()),
            _ => unreachable!(),
        }
    }
    fn head_rows(&self, r: usize) -> Mat {
        match self {
            Mat::T5(m) => Mat::T5(m.head_rows(r)),
            Mat::Bm(m) => Mat::Bm(m.head_rows(r)),
            Mat::B2(m) => Mat::B2(m.head_rows(r)),
            Mat::Q8(m) => Mat::Q8(m.head_rows(r)),
            Mat::F32(m) => Mat::F32(m.head_rows(r)),
        }
    }
    fn dims(&self) -> (usize, usize) {
        match self {
            Mat::T5(m) => (m.rows, m.cols),
            Mat::Bm(m) => (m.rows, m.cols),
            Mat::B2(m) => (m.rows, m.cols),
            Mat::Q8(m) => (m.rows, m.cols),
            Mat::F32(m) => (m.rows, m.cols),
        }
    }
    fn ternary(&self) -> bool {
        matches!(self, Mat::T5(_) | Mat::Bm(_) | Mat::B2(_))
    }
    /// bytes read per matvec: packed codes (+index) + scales
    fn bytes(&self) -> usize {
        let (r, c) = self.dims();
        let sc = if self.ternary() { r * c / GROUP * 2 } else { 0 };
        sc + match self {
            Mat::T5(m) => m.nbytes(),
            Mat::Bm(m) => m.nbytes(),
            Mat::B2(m) => m.nbytes(),
            Mat::Q8(m) => m.nbytes(),
            Mat::F32(m) => m.nbytes(),
        }
    }
}

enum Prep {
    T(TPrep),
    Q(Q8Prep),
    F,
}

fn prepare(m: &Mat, x: &[f32]) -> Prep {
    match m {
        Mat::T5(t) => Prep::T(t.prepare(x)),
        Mat::Bm(t) => Prep::T(t.prepare(x)),
        Mat::B2(t) => Prep::T(t.prepare(x)),
        Mat::Q8(_) => Prep::Q(prep_q8(x)),
        Mat::F32(_) => Prep::F,
    }
}

fn run(m: &Mat, sc: &[u16], x: &[f32], p: &Prep, y: &mut [f32], pool: &Pool, simd: bool) {
    let path = if simd { Path::Simd } else { Path::ScalarQ8 };
    match (m, p) {
        (Mat::T5(t), Prep::T(p)) => matvec_ternary_prepared(t, sc, x, p, y, pool, path),
        (Mat::Bm(t), Prep::T(p)) => matvec_ternary_prepared(t, sc, x, p, y, pool, path),
        (Mat::B2(t), Prep::T(p)) => matvec_ternary_prepared(t, sc, x, p, y, pool, path),
        (Mat::Q8(q), Prep::Q(p)) => matvec_q8_prepared(q, p, y, pool, simd),
        (Mat::F32(f), Prep::F) => matvec_f32_pool(f, x, y, pool, simd),
        _ => unreachable!(),
    }
}

/// median seconds of f(i) over >= min_iters iterations and >= min_s seconds (after 2 warmup calls)
fn time_it(min_iters: usize, min_s: f64, max_iters: usize, mut f: impl FnMut(usize)) -> f64 {
    f(0);
    f(1);
    let mut ts = Vec::new();
    let t_start = Instant::now();
    let mut i = 2;
    while (ts.len() < min_iters || t_start.elapsed().as_secs_f64() < min_s) && ts.len() < max_iters {
        let t0 = Instant::now();
        f(i);
        ts.push(t0.elapsed().as_secs_f64());
        i += 1;
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[ts.len() / 2]
}

fn python_procs() -> String {
    let out = std::process::Command::new("tasklist").args(["/FI", "IMAGENAME eq python.exe", "/FO", "CSV", "/NH"]).output();
    match out {
        Ok(o) => {
            let s = String::from_utf8_lossy(&o.stdout);
            let lines: Vec<&str> = s.lines().filter(|l| l.contains("python")).collect();
            let mem: Vec<String> = lines.iter().map(|l| l.rsplit("\",\"").next().unwrap_or("").trim_matches('"').to_string()).collect();
            format!("{} python.exe running (mem: {})", lines.len(), mem.join(", "))
        }
        Err(e) => format!("tasklist failed: {e}"),
    }
}

struct Rec {
    mat: String,
    fmt: &'static str,
    simd: bool,
    thr: usize,
    cold: f64,
    #[allow(dead_code)]
    hot: f64,
    bytes: usize,
    n: usize,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let quick = args.iter().any(|a| a == "--quick");
    let f32_full = args.iter().any(|a| a == "--f32-full");
    let max_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let mut threads: Vec<usize> =
        if quick { vec![1, 6, 10, 16] } else { vec![1, 2, 4, 6, 8, 10, 12, 14, 16] };
    if let Some(i) = args.iter().position(|a| a == "--threads") {
        threads = args[i + 1].split(',').map(|s| s.parse().unwrap()).collect();
    }
    threads.retain(|&t| t <= max_thr);
    let (min_s, cold_mb) = if quick { (0.12, 256usize) } else { (0.25, 384usize) };

    println!("trit-rs bench | SIMD {:?} | {} hw threads | {}", simd_level(), max_thr, python_procs());
    println!("int8 activations for all ternary + q8 paths (ternary: per-64 groups, q8: per-32 groups as llama.cpp Q8_0)");
    println!();

    let mats: Vec<TestMatrix> = ["attn_q", "ffn_up", "ffn_down"].iter().map(|n| TestMatrix::load(n)).collect();
    let mut recs: Vec<Rec> = Vec::new();

    println!("== A. per-matrix matvec (median; cold = streaming from DRAM over {cold_mb} MB of copies, hot = 1 copy) ==");
    println!("{:<9} {:<7} {:<6} {:>3} | {:>9} {:>7} {:>8} | {:>9} {:>7}", "matrix", "format", "path", "thr", "cold us", "GB/s", "Gw/s", "hot us", "GB/s");
    for t in &mats {
        for fmt in FMTS {
            let base = Mat::from(t, fmt);
            let bytes = base.bytes();
            let ncopy = (cold_mb * 1_000_000 / bytes).clamp(2, 400);
            let copies: Vec<Mat> = (0..ncopy).map(|_| base.clone()).collect();
            let scs: Vec<Vec<u16>> = (0..ncopy).map(|_| t.scales.clone()).collect();
            let p = prepare(&base, &t.x);
            let mut y = vec![0f32; t.rows];
            for simd in [false, true] {
                let thr_list: Vec<usize> = if simd { threads.clone() } else { vec![1] };
                for &thr in &thr_list {
                    let pl = pool(thr);
                    let (mi, ms, mx) = if simd { (15, min_s, 20000) } else { (3, 0.0, 3) };
                    let cold = time_it(mi, ms, mx, |i| {
                        let k = i % ncopy;
                        run(&copies[k], &scs[k], &t.x, &p, &mut y, &pl, simd)
                    });
                    let hot = time_it(mi, ms, mx, |_| run(&copies[0], &scs[0], &t.x, &p, &mut y, &pl, simd));
                    let r = Rec { mat: t.name.clone(), fmt, simd, thr, cold, hot, bytes, n: t.rows * t.cols };
                    println!(
                        "{:<9} {:<7} {:<6} {:>3} | {:>9.1} {:>7.1} {:>8.2} | {:>9.1} {:>7.1}",
                        r.mat,
                        fmt,
                        if simd { "simd" } else { "scalar" },
                        thr,
                        cold * 1e6,
                        bytes as f64 / cold / 1e9,
                        r.n as f64 / cold / 1e9,
                        hot * 1e6,
                        bytes as f64 / hot / 1e9
                    );
                    recs.push(r);
                }
            }
        }
    }

    // activation prep cost
    println!();
    println!("activation prep (quantize + permute, single thread):");
    let mut prep_us = std::collections::HashMap::new();
    for fmt in FMTS {
        let mut tot = 0.0;
        for (t, mult) in [(&mats[0], 3.0), (&mats[2], 1.0)] {
            let m = Mat::from(t, fmt).head_rows(16);
            let s = time_it(50, 0.05, 100000, |_| {
                std::hint::black_box(prepare(&m, &t.x));
            });
            print!("  {fmt}/{} {:.2} us", t.cols, s * 1e6);
            tot += mult * s;
        }
        println!();
        prep_us.insert(fmt, tot); // per layer: 3 preps of 2048 (attn in, o in, ffn in) + 1 of 6144
    }

    // ---------------------------------------------------------------- projection from part A
    println!();
    println!("best cold result per matrix/format (simd):");
    let best = |mat: &str, fmt: &str| -> &Rec {
        recs.iter().filter(|r| r.mat == mat && r.fmt == fmt && r.simd).min_by(|a, b| a.cold.partial_cmp(&b.cold).unwrap()).unwrap()
    };
    for t in &mats {
        for fmt in FMTS {
            let r = best(&t.name, fmt);
            let one = recs.iter().find(|q| q.mat == t.name && q.fmt == fmt && q.simd && q.thr == 1).unwrap();
            println!(
                "  {:<9} {:<7} 1 thr {:>8.1} us {:>6.1} GB/s | best {:>2} thr {:>7.1} us {:>6.1} GB/s {:>6.1} Gw/s",
                t.name, fmt, one.cold * 1e6, one.bytes as f64 / one.cold / 1e9, r.thr, r.cold * 1e6,
                r.bytes as f64 / r.cold / 1e9, r.n as f64 / r.cold / 1e9
            );
        }
    }

    // head: Q8 151936 x 2048 synthetic, measured cold (it is 350 MB, so one copy streams anyway)
    println!();
    let (vocab, d) = (151936usize, 2048usize);
    let mut s = 0x9E3779B97F4A7C15u64;
    let w: Vec<i8> = (0..vocab * d)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 32) % 255) as i32 as i8
        })
        .collect();
    let head = Q8::new(vocab, d, w.iter().map(|&v| if v == -128 { -127 } else { v }).collect(), vec![0.01; vocab * d / 32]);
    drop(w);
    let hp = prep_q8(&mats[0].x);
    let mut yh = vec![0f32; vocab];
    let mut head_t = f64::INFINITY;
    let mut head_thr = 1;
    for &thr in &threads {
        if thr < 4 && threads.len() > 2 {
            continue;
        }
        let pl = pool(thr);
        let tm = time_it(5, 0.3, 200, |_| matvec_q8_prepared(&head, &hp, &mut yh, &pl, true));
        println!("head Q8 151936x2048 ({:.0} MB) {thr:>2} thr: {:.2} ms  {:.1} GB/s", head.nbytes() as f64 / 1e6, tm * 1e3, head.nbytes() as f64 / tm / 1e9);
        if tm < head_t {
            head_t = tm;
            head_thr = thr;
        }
    }

    println!();
    println!("== projection from part A (best-thread cold medians; per layer q,o = attn_q; k,v = attn_q/2; gate,up = ffn_up; down = ffn_down) ==");
    println!("   excludes attention/KV, norms, RoPE, SwiGLU (small at short context); head = Q8 {:.2} ms ({head_thr} thr)", head_t * 1e3);
    let mut proj = std::collections::HashMap::new();
    for fmt in FMTS {
        let layer = 3.0 * best("attn_q", fmt).cold + 2.0 * best("ffn_up", fmt).cold + best("ffn_down", fmt).cold + prep_us[fmt];
        let body = 28.0 * layer;
        proj.insert(fmt, body);
        println!(
            "  {:<7} layers {:>7.2} ms  + head = {:>7.2} ms/token -> {:>6.1} tok/s  (layers only: {:>6.1} tok/s)",
            fmt, body * 1e3, (body + head_t) * 1e3, 1.0 / (body + head_t), 1.0 / body
        );
    }

    // ---------------------------------------------------------------- B. full-model simulation
    println!();
    println!("== B. full-model decode simulation (28 layers as separate buffers + Q8 head; median of tokens) ==");
    let x2 = &mats[0].x;
    let x6 = &mats[2].x;
    let sim_threads: Vec<usize> = threads.iter().copied().filter(|&t| t >= 6 || threads.len() <= 2).collect();
    let sim_fmts: Vec<&str> = FMTS.iter().copied().filter(|&f| f != "f32" || f32_full).collect();
    for fmt in sim_fmts {
        let q = Mat::from(&mats[0], fmt);
        let kv = q.head_rows(1024);
        let up = Mat::from(&mats[1], fmt);
        let down = Mat::from(&mats[2], fmt);
        let sq = mats[0].scales.clone();
        let skv = sq[..1024 * 2048 / GROUP].to_vec();
        let sup = mats[1].scales.clone();
        let sdown = mats[2].scales.clone();
        // per layer: (matrix, scales, which input: 0 = 2048-col, 1 = 6144-col)
        let mut layers: Vec<Vec<(Mat, Vec<u16>, usize)>> = Vec::new();
        for _ in 0..28 {
            layers.push(vec![
                (q.clone(), sq.clone(), 0),
                (kv.clone(), skv.clone(), 0),
                (kv.clone(), skv.clone(), 0),
                (q.clone(), sq.clone(), 0),
                (up.clone(), sup.clone(), 0),
                (up.clone(), sup.clone(), 0),
                (down.clone(), sdown.clone(), 1),
            ]);
        }
        drop((q, kv, up, down));
        let total_bytes: usize = layers.iter().flatten().map(|(m, _, _)| m.bytes()).sum();
        let mut ybuf = vec![0f32; 6144];
        for &thr in &sim_threads {
            let pl = pool(thr);
            let mut run_token = |with_head: bool| {
                for l in &layers {
                    // activation preps: attn in (q,k,v), o in, ffn in (gate, up), down in
                    let p_attn = prepare(&l[0].0, x2);
                    let p_o = prepare(&l[3].0, x2);
                    let p_ffn = prepare(&l[4].0, x2);
                    let p_down = prepare(&l[6].0, x6);
                    for (j, (m, sc, inp)) in l.iter().enumerate() {
                        let (p, x) = match j {
                            0..=2 => (&p_attn, x2),
                            3 => (&p_o, x2),
                            4 | 5 => (&p_ffn, x2),
                            _ => (&p_down, x6),
                        };
                        let _ = inp;
                        let rows = m.dims().0;
                        run(m, sc, x, p, &mut ybuf[..rows], &pl, true);
                    }
                }
                if with_head {
                    let hp = prep_q8(x2);
                    matvec_q8_prepared(&head, &hp, &mut yh, &pl, true);
                }
            };
            let t_body = time_it(8, 0.5, 200, |_| run_token(false));
            let t_full = time_it(8, 0.5, 200, |_| run_token(true));
            println!(
                "  {:<7} {:>2} thr: layers {:>7.2} ms ({:>5.1} GB/s over {:.0} MB) | +head {:>7.2} ms/token -> {:>6.1} tok/s (layers only {:>6.1})",
                fmt,
                thr,
                t_body * 1e3,
                total_bytes as f64 / t_body / 1e9,
                total_bytes as f64 / 1e6,
                t_full * 1e3,
                1.0 / t_full,
                1.0 / t_body
            );
        }
        drop(layers);
        let _ = proj.get(fmt);
    }
    println!();
    println!("contention check at end: {}", python_procs());
}
