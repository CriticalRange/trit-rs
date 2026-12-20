//! g4check: engine logits vs reference logits (engine/trit-rs/tools/g4_ref_logits.py output) for a gemma4 (or any) .trit.
//!
//!   g4check --model M.trit --ref DIR [--backend cpu|cuda|auto] [--vs-cpu] [--chunk 64] [--threads N]
//!
//! Prints per sequence: logits rel L2 vs the reference, worst row, top-1 agreement; then batched vs token-by-token
//! and KV-rollback consistency. --vs-cpu additionally compares the backend against the CPU engine.
use trit::model::{Backend, HeadMode, Logits, Session};

fn read_npy_i32(path: &str) -> (Vec<usize>, Vec<u32>) {
    let b = std::fs::read(path).expect("npy");
    let (hl, off) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize, 12) };
    let h = std::str::from_utf8(&b[off..off + hl]).unwrap();
    let sh = h.split("'shape': (").nth(1).unwrap().split(')').next().unwrap();
    let shape: Vec<usize> = sh.split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().unwrap()).collect();
    let data = &b[off + hl..];
    let v = if h.contains("<i4") { data.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32).collect() } else { data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect() };
    (shape, v)
}

fn argmax(r: &[f32]) -> usize {
    (0..r.len()).max_by(|&p, &q| r[p].total_cmp(&r[q]).then(q.cmp(&p))).unwrap()
}

/// (rel L2, worst row rel L2, max |d| / max |ref|, top-1 agreement count)
fn cmp(a: &[f32], b: &[f32], vocab: usize) -> (f64, f64, f64, usize) {
    let (mut num, mut den, mut worst, mut mx, mut sc, mut agree) = (0f64, 0f64, 0f64, 0f64, 0f64, 0usize);
    for (ra, rb) in a.chunks_exact(vocab).zip(b.chunks_exact(vocab)) {
        let (mut nn, mut dd) = (0f64, 0f64);
        for (x, y) in ra.iter().zip(rb) {
            nn += ((x - y) as f64).powi(2);
            dd += (*y as f64).powi(2);
            mx = mx.max((x - y).abs() as f64);
            sc = sc.max(y.abs() as f64);
        }
        num += nn;
        den += dd;
        worst = worst.max((nn / dd.max(1e-30)).sqrt());
        agree += (argmax(ra) == argmax(rb)) as usize;
    }
    ((num / den.max(1e-30)).sqrt(), worst, mx / sc.max(1e-30), agree)
}

fn run(be: &dyn Backend, m: &trit::model::Model, toks: &[u32], chunk: usize, mode: HeadMode) -> Logits {
    let mut s = Session::new(be, m, mode);
    s.chunk = chunk;
    s.sync(toks, toks.len())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let has = |k: &str| args.iter().any(|a| a == k);
    let m = trit::loader::load_any(&get("--model").expect("--model"), trit::loader::LinFmt::Q8, true).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("[model] {}", m.describe());
    let threads = get("--threads").map(|v| v.parse().unwrap()).unwrap_or_else(trit::default_threads);
    let be = trit_gpu::backend::make_backend_for(&get("--backend").unwrap_or("cpu".into()), threads, &m).unwrap_or_else(|e| panic!("{e}"));
    let cpu = trit::cpu::CpuBackend::new(threads);
    eprintln!("[backend] {}", be.name());
    let chunk: usize = get("--chunk").map(|v| v.parse().unwrap()).unwrap_or(64);
    let mode = if has("--q8") { HeadMode::Q8 } else { HeadMode::TwoStage(64) };
    let vocab = m.cfg.vocab;
    if let Some(dir) = get("--ref") {
        let (shape, ids) = read_npy_i32(&format!("{dir}/ids.npy"));
        let (nb, t) = (shape[0], shape[1]);
        let raw = std::fs::read(format!("{dir}/logits.bin")).expect("logits.bin");
        let rl: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(rl.len(), nb * t * vocab);
        for b in 0..nb {
            let toks = &ids[b * t..(b + 1) * t];
            let tm = std::time::Instant::now();
            let lg = run(be.as_ref(), &m, toks, chunk, mode);
            let dt = tm.elapsed().as_secs_f64();
            let r = &rl[b * t * vocab..(b + 1) * t * vocab];
            let (rel, worst, mx, ag) = cmp(&lg.data, r, vocab);
            println!("seq {b} ({t} tok, {:.1} tok/s): vs reference rel L2 {rel:.3e} worst row {worst:.3e} max|d|/max|ref| {mx:.3e} top-1 {ag}/{t}", t as f64 / dt);
            if has("--vs-cpu") {
                let lc = run(&cpu, &m, toks, chunk, mode);
                let (rel, worst, mx, ag) = cmp(&lg.data, &lc.data, vocab);
                let am = lg.argmax.iter().zip(&lc.argmax).filter(|(a, b)| a == b).count();
                println!("        vs CPU engine rel L2 {rel:.3e} worst row {worst:.3e} max|d|/max|ref| {mx:.3e} top-1 {ag}/{t}, engine argmax {am}/{t}");
            }
        }
        // batched vs sequential and KV rollback on sequence 0
        let toks = &ids[..t];
        let lb = run(be.as_ref(), &m, toks, chunk, mode);
        let ls = run(be.as_ref(), &m, toks, 1, mode);
        let (rel, worst, _, ag) = cmp(&ls.data, &lb.data, vocab);
        println!("batched (chunk {chunk}) vs token-by-token: rel L2 {rel:.3e} worst {worst:.3e} top-1 {ag}/{t}");
        let mut s = Session::new(be.as_ref(), &m, mode);
        s.chunk = chunk;
        let a = s.sync(toks, 1);
        let mut alt = toks[..t / 2].to_vec();
        alt.extend(toks[t / 2..].iter().map(|&x| (x + 17) % vocab as u32));
        s.sync(&alt, 1);
        let c = s.sync(toks, 1);
        let (rel, _, _, _) = cmp(&c.data, &a.data, vocab);
        println!("KV rollback (truncate to {} and re-sync): last-row rel diff {rel:.3e}", t / 2);
    }
}
