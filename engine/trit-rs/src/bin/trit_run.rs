//! trit-run: generate text with a .trit (or GGUF) model, optionally with speculative decoding.
//!
//! trit-run --model models/full.trit --prompt "..." [-n 128] [--draft models/Qwen3-0.6B-Q8_0.gguf] [-k 4]
//!          [--temp 0] [--top-p 1] [--top-k 0] [--seed 1] [--threads 14] [--head 2stage|q8] [--draft-q4]
//!          [--draft-threads N] [--quiet] [--prompt-file F] [--lin q8|q4|f32 (GGUF target: linear format)]
//!          [--min-p 0] [--repeat-penalty 1] [--repeat-last-n 64] [--frequency-penalty 0]
//!          [--presence-penalty 0] [--no-repeat-ngram 0] [--chat [--think] [--system "..."]]

use std::io::Write;
use std::time::Instant;
use trit::cpu::CpuBackend;
use trit::generate::{generate, generate_speculative, SampleCfg};
use trit::loader::{load_any, LinFmt};
use trit::model::{HeadMode, Session};
use trit::tokenizer::{Detok, Printer};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let has = |k: &str| args.iter().any(|a| a == k);
    let Some(model_p) = get("--model") else {
        eprintln!("usage: trit-run --model X.trit --prompt \"...\" [-n 128] [--draft Y|lookup] [-k 4] [--ngram 3] [--temp 0] [--top-p 1] [--threads N] [--head 2stage|q8]");
        std::process::exit(2);
    };
    let n: usize = get("-n").map(|v| v.parse().unwrap()).unwrap_or(128);
    let k: usize = get("-k").map(|v| v.parse().unwrap()).unwrap_or(4);
    let threads: usize = get("--threads").map(|v| v.parse().unwrap()).unwrap_or_else(trit::default_threads);
    let sc = SampleCfg::from_args(&get);
    let quiet = has("--quiet");
    let prompt = match (get("--prompt"), get("--prompt-file")) {
        (Some(p), _) => p,
        (None, Some(f)) => std::fs::read_to_string(f).expect("prompt file"),
        _ => "The capital of France is".to_string(),
    };
    let t = Instant::now();
    let lin = match get("--lin").as_deref() {
        Some("q4") => LinFmt::Q4,
        Some("f32") => LinFmt::F32,
        _ => LinFmt::Q8,
    };
    let target = load_any(&model_p, lin, true).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("[load] {} in {:.1}s\n[model] {}", model_p, t.elapsed().as_secs_f64(), target.describe());
    let lookup = get("--draft").as_deref() == Some("lookup");
    let draft = get("--draft").filter(|p| p != "lookup").map(|p| {
        let t = Instant::now();
        let lin = if has("--draft-q4") { LinFmt::Q4 } else { LinFmt::Q8 };
        let m = load_any(&p, lin, has("--draft-q4")).unwrap_or_else(|e| panic!("{e}"));
        eprintln!("[load] draft {} in {:.1}s\n[draft] {}", p, t.elapsed().as_secs_f64(), m.describe());
        m
    });
    // --chat: the model's chat template (Qwen3 ChatML via llama-tokenize, Gemma 4 via the embedded tokenizer.json);
    // --think keeps/enables thinking; --system "..." adds a system message
    let chat = has("--chat");
    let ids = trit::tokenizer::prompt_ids(&target, get("--tokenizer"), &prompt, chat, get("--system").as_deref(), has("--think")).unwrap_or_else(|e| panic!("{e}"));
    let shown_prompt = if chat { format!("> {prompt}\n\n") } else { prompt.clone() };
    let mut sc = sc;
    sc.penalize_prompt = !chat; // chat: the answer may reuse the question's words
    let detok = Detok::for_model(&target);
    let be = CpuBackend::new(threads);
    let dbe = CpuBackend::new(get("--draft-threads").map(|v| v.parse().unwrap()).unwrap_or(threads));
    let mode = match get("--head").as_deref() {
        Some("q8") => HeadMode::Q8,
        _ => HeadMode::TwoStage(64),
    };
    eprintln!("[backend] {} | head {:?} | prompt {} tokens | temp {} top-p {}", trait_name(&be), mode, ids.len(), sc.temp, sc.top_p);
    let mut out = std::io::stdout();
    if !quiet {
        print!("{shown_prompt}");
        out.flush().ok();
    }
    // tokens are printed by a background thread so generation never waits for the console
    let mut printer = (!quiet).then(|| Printer::new(detok));
    let mut on_tok = |t: u32| {
        if let Some(p) = &printer {
            p.send(t);
        }
    };
    let mut ts = Session::new(&be, &target, mode);
    let ngram: usize = get("--ngram").map(|v| v.parse().unwrap()).unwrap_or(3);
    let (_toks, st) = match &draft {
        None if lookup => trit::generate::generate_lookup(&mut ts, &ids, n, k, ngram, &sc, &mut on_tok),
        None => generate(&mut ts, &ids, n, &sc, &mut on_tok),
        Some(d) => {
            let dmode = if d.head.screen.is_some() { HeadMode::TwoStage(64) } else { HeadMode::Q8 };
            let mut ds = Session::new(&dbe, d, dmode);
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
    if std::env::var_os("TRIT_PROFILE").is_some() {
        eprintln!("[profile] {}", trit::model::profile_report());
    }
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

fn trait_name(b: &dyn trit::model::Backend) -> String {
    b.name()
}
