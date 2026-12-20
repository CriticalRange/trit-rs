//! trit-gpu: run / evaluate a .trit (or GGUF) model on a selectable backend (trit-run / trit-eval with
//! `--backend cpu|cuda|wgpu|auto`; auto = CUDA if an NVIDIA GPU works, else wgpu, else CPU).
//!
//!   trit-gpu --model models/full.trit --compare [--ids calib/test_ids.npy] [--chunk 0] [--ctx 512]
//!            (GPU vs CPU logits on one chunk: relative error, top-1 agreement)
//!   trit-gpu --model M --ppl calib/test_ids.npy [--chunks 4] [--ctx 512] [--batch 64] [--head 2stage|q8]
//!   trit-gpu --model M --bench [--ctx-pos 256] [--reps 7]       (forward_batch time for n = 1..16)
//!   trit-gpu --model M --prompt "..." [-n 128] [--draft D.gguf|lookup] [-k 4] [--draft-q4] [--ngram 3]
//!   common: [--backend auto] [--draft-backend <same>] [--threads 14]
use std::io::Write;
use std::time::Instant;
use trit::generate::{generate, generate_lookup, generate_speculative, SampleCfg};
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
    } else {
        data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect()
    }
}

/// Without --model: a .trit given as a plain argument (drag and drop), else the first .trit found in the current
/// folder, the folder of the program or one of its parents (also their `models` sub-folders).
fn find_model(args: &[String]) -> Option<String> {
    if let Some(a) = args.iter().skip(1).find(|a| a.to_ascii_lowercase().ends_with(".trit")) {
        return Some(a.clone());
    }
    let mut dirs = vec![std::path::PathBuf::from(".")];
    if let Ok(exe) = std::env::current_exe() {
        dirs.extend(exe.ancestors().skip(1).take(4).map(|p| p.to_path_buf()));
    }
    for d in dirs {
        for d in [d.clone(), d.join("models")] {
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            let mut found: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("trit"))).collect();
            found.sort();
            if let Some(p) = found.first() {
                return Some(p.to_string_lossy().into_owned());
            }
        }
    }
    None
}

/// Interactive chat (Gemma files): keeps the conversation, and the KV cache holds what was already read.
fn chat(be: &dyn Backend, m: &trit::model::Model, mode: HeadMode, batch: usize, n: usize, ctx: Option<usize>, sc: &SampleCfg, system: Option<String>) {
    let Some(json) = m.tokenizer_json.as_ref() else {
        eprintln!("Chat mode needs a Gemma .trit file (with a built-in tokenizer). Use --prompt \"...\" for this file.");
        std::process::exit(2);
    };
    let tok = tokenizers::Tokenizer::from_bytes(json).expect("embedded tokenizer.json");
    let detok = trit::tokenizer::Detok::for_model(m);
    let base: Vec<(String, String)> = system.into_iter().map(|s| ("system".to_string(), s)).collect();
    let mut history = base.clone();
    let mut session = Session::new(be, m, mode);
    session.chunk = batch;
    // one token now, so the GPU upload and its message happen before the first question
    session.sync(&[m.bos.unwrap_or(0)], 1);
    session.reset();
    println!("\nType your message and press Enter.   /new = new conversation   /exit = quit");
    loop {
        print!("\nYou: ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let line = line.trim();
        match line {
            "" => continue,
            "/exit" | "/quit" => break,
            "/new" => {
                history = base.clone();
                session.reset();
                println!("(new conversation)");
                continue;
            }
            _ => {}
        }
        history.push(("user".to_string(), line.to_string()));
        let mut ids = match trit::tokenizer::gemma_chat_messages(&tok, m.bos, &history) {
            Ok(i) => i,
            Err(e) => {
                println!("error: {e}");
                history.pop();
                continue;
            }
        };
        // --ctx: forget the oldest exchanges until the conversation leaves room for a reply
        let mut n = n;
        if let Some(ctx) = ctx {
            let room = n.min(ctx / 4).max(1);
            let mut forgot = false;
            while ids.len() + room > ctx && history.len() > base.len() + 1 {
                let end = (base.len() + 2).min(history.len() - 1);
                history.drain(base.len()..end);
                ids = trit::tokenizer::gemma_chat_messages(&tok, m.bos, &history).expect("chat template");
                forgot = true;
            }
            if ids.len() >= ctx {
                println!("That message does not fit in the context limit ({} of {ctx} tokens).", ids.len());
                history.pop();
                continue;
            }
            if forgot {
                println!("(context limit: the oldest messages were forgotten)");
            }
            n = n.min(ctx - ids.len());
        }
        session.kv.reserve = session.kv.reserve.max(ids.len() + n);
        print!("Gemma: ");
        std::io::stdout().flush().ok();
        let (mut utf8, mut answer) = (trit::tokenizer::Stream::default(), String::new());
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            trit::generate::generate_until(&mut session, &ids, n, sc, &mut |t| {
                if m.cfg.is_eos(t) {
                    return false;
                }
                let piece = utf8.push(detok.bytes(t));
                print!("{piece}");
                std::io::stdout().flush().ok();
                answer.push_str(&piece);
                true
            });
        }))
        .is_ok();
        println!();
        if ok {
            history.push(("model".to_string(), answer));
        } else {
            // usually: the conversation no longer fits in GPU memory
            println!("(that failed, most likely the conversation got too long - starting a new one)");
            history = base.clone();
            session.reset();
            session.kv.reserve = 0;
        }
    }
}

/// The backend's primitives driven by trit's generic forward (host elementwise ops), for debugging.
/// `--hybrid matmul,attention,had,head`: only those primitives on the device, the rest on the CPU.
struct Generic<'a>(&'a dyn Backend, &'a dyn Backend, String);
impl Generic<'_> {
    fn pick(&self, p: &str) -> &dyn Backend {
        if self.2.is_empty() || self.2.contains(p) { self.0 } else { self.1 }
    }
}
impl Backend for Generic<'_> {
    fn name(&self) -> String {
        format!("generic forward over {} (device ops: {})", self.0.name(), if self.2.is_empty() { "all" } else { &self.2 })
    }
    fn matmul(&self, ws: &[&trit::model::Linear], x: &[f32], n: usize, ys: &mut [&mut [f32]]) {
        self.pick("matmul").matmul(ws, x, n, ys)
    }
    fn attention(&self, cfg: &trit::model::Config, q: &[f32], n: usize, pos0: usize, k: &[f32], v: &[f32], out: &mut [f32]) {
        self.pick("attention").attention(cfg, q, n, pos0, k, v, out)
    }
    fn had_down(&self, h: &trit::had::HadDown, u: &mut [f32], n: usize) {
        self.pick("had").had_down(h, u, n)
    }
    fn head(&self, head: &trit::model::Head, x: &[f32], n: usize, mode: HeadMode, logits: &mut [f32]) -> Vec<u32> {
        self.pick("head").head(head, x, n, mode, logits)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let has = |k: &str| args.iter().any(|a| a == k);
    let Some(model_p) = get("--model").or_else(|| find_model(&args)) else {
        eprintln!("No model file found. Put a .trit file in this folder (or in models/), or pass --model FILE.trit");
        std::process::exit(2);
    };
    let threads: usize = get("--threads").map(|v| v.parse().unwrap()).unwrap_or_else(trit::default_threads);
    // --gpus 0 | 0,1 : CUDA device(s); the engine drives one device (the first listed), see backend::gpu_ordinal
    if let Some(g) = get("--gpus") {
        let first = g.split(',').next().unwrap_or("0").trim().to_string();
        if g.contains(',') {
            eprintln!("[gpus] multi-GPU split is not implemented (TODO in trit_gpu::backend::gpu_ordinal): using device {first}");
        }
        // SAFETY: set before any other thread is started
        unsafe { std::env::set_var("TRIT_GPU_DEVICE", &first) };
    }
    let ctx: usize = get("--ctx").map(|v| v.parse().unwrap()).unwrap_or(512);
    let bname = get("--backend").unwrap_or_else(|| std::env::var("TRIT_BACKEND").unwrap_or("auto".into()));
    let mode = match get("--head").as_deref() {
        Some("q8") => HeadMode::Q8,
        _ => HeadMode::TwoStage(64),
    };
    let t = Instant::now();
    let m = load_any(&model_p, LinFmt::Q8, true).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("[load] {:.1}s  {}", t.elapsed().as_secs_f64(), m.describe());
    let vram = trit_gpu::backend::vram_info();
    let auto_batch = vram.map(|(f, _)| trit_gpu::backend::auto_batch_for(&m, f)).unwrap_or(64);
    let be0 = trit_gpu::backend::make_backend_for(&bname, threads, &m).unwrap_or_else(|e| panic!("{e}"));
    let cpu0 = trit::cpu::CpuBackend::new(threads);
    let gen = Generic(be0.as_ref(), &cpu0, get("--hybrid").unwrap_or_default());
    let be: &dyn Backend = if has("--generic") || has("--hybrid") { &gen } else { be0.as_ref() };
    let (np, ne) = trit::cpu_topology();
    eprintln!(
        "[backend] {} head {:?} | cpu threads {} (P {} / E {} logical) | gpus {} | VRAM free {} MB | prompt batch {}",
        be.name(),
        mode,
        threads,
        np,
        ne,
        trit_gpu::backend::gpu_count(),
        vram.map(|v| v.0 >> 20).unwrap_or(0),
        get("--batch").and_then(|v| v.parse::<usize>().ok()).unwrap_or(auto_batch)
    );

    // nothing else asked for: interactive chat
    if !["--prompt", "--prompt-file", "--ppl", "--bench", "--compare"].iter().any(|k| has(k)) {
        let n: usize = get("-n").map(|v| v.parse().unwrap()).unwrap_or(1024);
        let batch = get("--batch").and_then(|v| v.parse().ok()).unwrap_or(auto_batch);
        let limit = get("--ctx").map(|v| v.parse().unwrap());
        return chat(be, &m, mode, batch, n, limit, &SampleCfg::from_args(&get), get("--system"));
    }

    if has("--compare") {
        let ids = read_npy_i32(&get("--ids").unwrap_or("calib/test_ids.npy".into()));
        let c: usize = get("--chunk").map(|v| v.parse().unwrap()).unwrap_or(0);
        let toks = &ids[c * ctx..(c + 1) * ctx];
        // --last N: compare only the logits of the last N tokens (long contexts)
        let last: usize = get("--last").map(|v| v.parse().unwrap()).unwrap_or(ctx).min(ctx);
        let cpu = trit::cpu::CpuBackend::new(threads);
        let run = |b: &dyn Backend| {
            let mut s = Session::new(b, &m, mode);
            s.chunk = 64;
            let t = Instant::now();
            let lg = s.sync(toks, last);
            (lg, t.elapsed().as_secs_f64())
        };
        let (lc, tc) = run(&cpu);
        let (lg, tg) = run(be);
        let (mut num, mut den, mut worst, mut agree, mut agree_q8) = (0f64, 0f64, 0f64, 0usize, 0usize);
        let mut dlp = 0f64;
        for i in 0..last {
            let (a, b) = (lg.row(i), lc.row(i));
            let (mut nn, mut dd) = (0f64, 0f64);
            for (x, y) in a.iter().zip(b) {
                nn += ((x - y) as f64).powi(2);
                dd += (*y as f64).powi(2);
            }
            num += nn;
            den += dd;
            worst = worst.max((nn / dd).sqrt());
            agree += (lg.argmax[i] == lc.argmax[i]) as usize;
            let am = |r: &[f32]| (0..r.len()).max_by(|&p, &q| r[p].total_cmp(&r[q])).unwrap();
            agree_q8 += (am(a) == am(b)) as usize;
            if i + 1 < last {
                let lse = |r: &[f32]| {
                    let mx = r.iter().fold(f32::NEG_INFINITY, |p, &q| p.max(q)) as f64;
                    mx + r.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln()
                };
                let tg_ = toks[ctx - last + i + 1] as usize;
                dlp += ((a[tg_] as f64 - lse(a)) - (b[tg_] as f64 - lse(b))).abs();
            }
        }
        println!(
            "compare chunk {c} ({ctx} tokens): logits rel_l2 {:.3e} (worst row {:.3e}) | top-1 (engine argmax) agreement {}/{} | logits-argmax agreement {}/{} | mean |d logprob(target)| {:.2e} | CPU {:.1}s GPU {:.1}s",
            (num / den).sqrt(),
            worst,
            agree,
            last,
            agree_q8,
            last,
            dlp / (last - 1) as f64,
            tc,
            tg
        );
    }

    if let Some(p) = get("--ppl") {
        let ids = read_npy_i32(&p);
        let chunks: usize = get("--chunks").map(|v| v.parse().unwrap()).unwrap_or(4);
        let batch: usize = get("--batch").map(|v| v.parse().unwrap()).unwrap_or(auto_batch);
        let first = ctx / 2;
        let (mut nll, mut cnt, mut top1) = (0f64, 0usize, 0usize);
        let t0 = Instant::now();
        for c in 0..chunks {
            let toks = &ids[c * ctx..(c + 1) * ctx];
            let mut s = Session::new(be, &m, mode);
            s.chunk = batch;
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

    if has("--bench") {
        let pos: usize = get("--ctx-pos").map(|v| v.parse().unwrap()).unwrap_or(256);
        let reps: usize = get("--reps").map(|v| v.parse().unwrap()).unwrap_or(7);
        let ids: Vec<u32> = (0..pos as u32 + 16).map(|i| 1000 + (i * 7919) % 50000).collect();
        let mut kv = KvCache::new(&m.cfg);
        be.forward_batch(&m, &mut kv, &ids[..pos], pos, mode);
        println!("forward_batch(n) at context {pos}, median of {reps} (ms), logits for all n tokens:");
        let mut base = 0.0;
        for n in [1usize, 2, 3, 4, 5, 6, 8, 9, 12, 16] {
            let mut ts = Vec::new();
            for _ in 0..reps + 2 {
                kv.truncate(pos);
                let t = Instant::now();
                be.forward_batch(&m, &mut kv, &ids[pos..pos + n], 0, mode);
                ts.push(t.elapsed().as_secs_f64() * 1e3);
            }
            ts.drain(..2);
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = ts[reps / 2];
            if n == 1 {
                base = med;
            }
            println!("  n={n:2}: {med:8.2} ms  ({:.2} ms/token, {:.2}x single)", med / n as f64, med / base);
        }
        // prompt processing
        let np: usize = get("--prompt-len").map(|v| v.parse().unwrap()).unwrap_or(512);
        let pids: Vec<u32> = (0..np as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
        let mut s = Session::new(be, &m, mode);
        s.chunk = get("--batch").map(|v| v.parse().unwrap()).unwrap_or(auto_batch);
        s.sync(&pids[..64], 0);
        s.reset();
        let t = Instant::now();
        s.sync(&pids, 1);
        let dt = t.elapsed().as_secs_f64();
        println!("prompt processing: {np} tokens in {dt:.3}s = {:.0} tok/s (batch {})", np as f64 / dt, s.chunk);
    }

    let prompt_file = get("--prompt-file").map(|p| std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p}: {e}")));
    if let Some(prompt) = get("--prompt").or(prompt_file) {
        let n: usize = get("-n").map(|v| v.parse().unwrap()).unwrap_or(128);
        let k: usize = get("-k").map(|v| v.parse().unwrap()).unwrap_or(4);
        let sc = SampleCfg::from_args(&get);
        let quiet = has("--quiet");
        // --chat: the model's chat template (Qwen3 ChatML via llama-tokenize, Gemma 4 via the embedded
        // tokenizer.json), --think keeps/enables thinking, --system "..." adds a system message
        let chat = has("--chat");
        let ids = trit::tokenizer::prompt_ids(&m, get("--tokenizer"), &prompt, chat, get("--system").as_deref(), has("--think")).unwrap_or_else(|e| panic!("{e}"));
        let shown_prompt = if chat { format!("> {prompt}\n\n") } else { prompt.clone() };
        let mut sc = sc;
        sc.penalize_prompt = !chat; // chat: the answer may reuse the question's words
        let lookup = get("--draft").as_deref() == Some("lookup");
        let draft = get("--draft").filter(|p| p != "lookup").map(|p| {
            let lin = if has("--draft-q4") { LinFmt::Q4 } else { LinFmt::Q8 };
            let dm = load_any(&p, lin, has("--draft-q4")).unwrap_or_else(|e| panic!("{e}"));
            eprintln!("[draft] {}", dm.describe());
            dm
        });
        let dbe = trit_gpu::backend::make_backend(&get("--draft-backend").unwrap_or(bname.clone()), threads).unwrap();
        let mut ts = Session::new(be, &m, mode);
        ts.chunk = get("--batch").map(|v| v.parse().unwrap()).unwrap_or(auto_batch);
        let ngram: usize = get("--ngram").map(|v| v.parse().unwrap()).unwrap_or(3);
        // warm-up (device upload, kernel JIT) outside the timed region
        // (the same session, so that a long context's device KV cache is allocated once, at its final size)
        ts.kv.reserve = ids.len() + n;
        {
            ts.sync(&ids, 1);
            ts.reset();
            if let Some(d) = &draft {
                let mut wd = Session::new(dbe.as_ref(), d, HeadMode::Q8);
                wd.sync(&ids, 1);
            }
        }
        // print the prompt only after loading/upload/warm-up messages, so they don't interleave with the text
        if !quiet {
            print!("{shown_prompt}");
            std::io::stdout().flush().ok();
        }
        // tokens are printed by a background thread so generation never waits for the console
        let mut printer = (!quiet).then(|| trit::tokenizer::Printer::new(trit::tokenizer::Detok::for_model(&m)));
        let mut on_tok = |t: u32| {
            if let Some(p) = &printer {
                p.send(t);
            }
        };
        let (_toks, st) = match &draft {
            None if lookup => generate_lookup(&mut ts, &ids, n, k, ngram, &sc, &mut on_tok),
            None => generate(&mut ts, &ids, n, &sc, &mut on_tok),
            Some(d) => {
                let dmode = if d.head.screen.is_some() { HeadMode::TwoStage(64) } else { HeadMode::Q8 };
                let mut ds = Session::new(dbe.as_ref(), d, dmode);
                generate_speculative(&mut ts, &mut ds, &ids, n, k, &sc, &mut on_tok)
            }
        };
        if let Some(p) = printer.as_mut() {
            p.finish();
        }
        println!();
        eprintln!(
            "[perf] prompt {} tok in {:.3}s = {:.1} tok/s | gen {} tok in {:.3}s = {:.2} tok/s",
            st.prompt_tokens,
            st.prompt_s,
            st.prompt_tps(),
            st.gen_tokens,
            st.gen_s,
            st.gen_tps()
        );
        if draft.is_some() || lookup {
            eprintln!(
                "[spec] k={} rounds {} drafted {} accepted {} ({:.1}%) | tokens/round {:.2} | draft {:.3}s verify {:.3}s",
                k,
                st.rounds,
                st.drafted,
                st.accepted,
                100.0 * st.accept_rate(),
                st.gen_tokens as f64 / st.rounds.max(1) as f64,
                st.draft_s,
                st.verify_s
            );
        }
    }
}
