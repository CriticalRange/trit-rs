//! trit-eval: perplexity (llama-perplexity scoring), logits dumps for validation, and batch timing.
//!
//! trit-eval --model X.trit --ppl calib/test_ids.npy [--chunks 4] [--ctx 512] [--batch 64] [--head 2stage|q8]
//! trit-eval --model X.trit --dump-logits out.f32 --ids calib/test_ids.npy [--chunk 0] [--ctx 512]
//!           (writes ctx x vocab f32 logits of that chunk, row-major)
//! trit-eval --model X.trit --bench [--ctx-pos 256] [--reps 5]   (forward_batch time for n = 1..9 tokens)
//! common: [--threads 14] [--lin q8|q4|f32 for GGUF inputs]

use std::io::Write;
use std::time::Instant;
use trit::cpu::CpuBackend;
use trit::loader::{load_any, LinFmt};
use trit::model::{Backend, HeadMode, KvCache, Session};

fn read_npy_i32(path: &str) -> Vec<u32> {
    let b = std::fs::read(path).expect("npy");
    assert_eq!(&b[..6], b"\x93NUMPY");
    let (hl, off) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize, 12) };
    let h = std::str::from_utf8(&b[off..off + hl]).unwrap();
    let data = &b[off + hl..];
    if h.contains("<i4") {
        data.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32).collect()
    } else if h.contains("<i8") {
        data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect()
    } else {
        panic!("unsupported npy dtype: {h}")
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let has = |k: &str| args.iter().any(|a| a == k);
    let model_p = get("--model").expect("--model");
    let threads: usize = get("--threads").map(|v| v.parse().unwrap()).unwrap_or(14);
    let ctx: usize = get("--ctx").map(|v| v.parse().unwrap()).unwrap_or(512);
    let lin = match get("--lin").as_deref() {
        Some("q4") => LinFmt::Q4,
        Some("f32") => LinFmt::F32,
        _ => LinFmt::Q8,
    };
    let t = Instant::now();
    let m = load_any(&model_p, lin, !has("--no-screen")).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("[load] {:.1}s  {}", t.elapsed().as_secs_f64(), m.describe());
    let be = CpuBackend::new(threads);
    let mode = match get("--head").as_deref() {
        Some("q8") => HeadMode::Q8,
        _ => HeadMode::TwoStage(64),
    };
    eprintln!("[backend] {} head {:?}", be.name(), mode);

    if let Some(p) = get("--ppl") {
        let ids = read_npy_i32(&p);
        let chunks: usize = get("--chunks").map(|v| v.parse().unwrap()).unwrap_or(4);
        let batch: usize = get("--batch").map(|v| v.parse().unwrap()).unwrap_or(64);
        let first = ctx / 2;
        let (mut nll, mut cnt) = (0f64, 0usize);
        let t0 = Instant::now();
        let mut top1 = 0usize;
        for c in 0..chunks {
            let toks = &ids[c * ctx..(c + 1) * ctx];
            let mut s = Session::new(&be, &m, mode);
            s.chunk = batch;
            // logits for positions first..ctx-1 (predicting first+1..ctx)
            let lg = s.sync(toks, ctx - first);
            for i in 0..ctx - first - 1 {
                let row = lg.row(i);
                let tgt = toks[first + 1 + i] as usize;
                let mx = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
                let lse = mx + row.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
                nll -= row[tgt] as f64 - lse;
                cnt += 1;
                top1 += (lg.argmax[i] as usize == tgt) as usize;
            }
            eprintln!("  chunk {}/{}: ppl {:.4}  ({:.1}s)", c + 1, chunks, (nll / cnt as f64).exp(), t0.elapsed().as_secs_f64());
        }
        let secs = t0.elapsed().as_secs_f64();
        println!(
            "PPL {:.4} over {} chunks x {} scored tokens (ctx {}), top1 acc {:.4}, {:.1} tok/s prompt processing (batch {})",
            (nll / cnt as f64).exp(),
            chunks,
            ctx - first - 1,
            ctx,
            top1 as f64 / cnt as f64,
            (chunks * ctx) as f64 / secs,
            batch
        );
    }

    if let Some(out) = get("--dump-logits") {
        let ids = read_npy_i32(&get("--ids").unwrap_or("calib/test_ids.npy".into()));
        let c: usize = get("--chunk").map(|v| v.parse().unwrap()).unwrap_or(0);
        let toks = &ids[c * ctx..(c + 1) * ctx];
        let mut s = Session::new(&be, &m, mode);
        s.chunk = get("--batch").map(|v| v.parse().unwrap()).unwrap_or(64);
        let t0 = Instant::now();
        let lg = s.sync(toks, ctx);
        eprintln!("[dump] {} positions in {:.1}s", ctx, t0.elapsed().as_secs_f64());
        let mut f = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
        for v in &lg.data {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        let am: Vec<u8> = lg.argmax.iter().flat_map(|a| a.to_le_bytes()).collect();
        std::fs::write(format!("{out}.argmax"), am).unwrap();
    }

    if has("--bench") {
        let pos: usize = get("--ctx-pos").map(|v| v.parse().unwrap()).unwrap_or(256);
        let reps: usize = get("--reps").map(|v| v.parse().unwrap()).unwrap_or(5);
        let ids: Vec<u32> = (0..pos as u32 + 16).map(|i| 1000 + (i * 7919) % 50000).collect();
        let mut kv = KvCache::new(&m.cfg);
        be.forward_batch(&m, &mut kv, &ids[..pos], pos, mode);
        println!("forward_batch(n) at context {pos}, median of {reps} (ms):");
        let mut base = 0.0;
        for n in 1..=9 {
            for a in trit::model::PROF.iter() {
                a.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            let mut ts = Vec::new();
            for _ in 0..reps {
                kv.truncate(pos);
                let t = Instant::now();
                be.forward_batch(&m, &mut kv, &ids[pos..pos + n], 0, mode);
                ts.push(t.elapsed().as_secs_f64() * 1e3);
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = ts[reps / 2];
            if n == 1 {
                base = med;
            }
            println!("  n={n}: {med:8.2} ms  ({:.2} ms/token, {:.2}x single)", med / n as f64, med / base);
            if std::env::var_os("TRIT_PROFILE").is_some() {
                println!("        {}", trit::model::profile_report());
            }
        }
    }
}
