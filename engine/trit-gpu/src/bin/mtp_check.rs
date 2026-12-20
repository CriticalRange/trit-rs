//! Check the multi-token-prediction drafter: run a prompt greedily, draft 4 tokens, then see what the model really says.
//!
//!   mtp_check <model.trit> <drafter dir> [dump prefix] [text]
//!
//! With a dump prefix the drafter's inputs and the keys / values it read are written for tools/mtp_reference.py.
use std::time::Instant;
use trit::generate::default_mode;
use trit::loader::{load_any, LinFmt};
use trit::model::Session;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: mtp_check <model.trit> <drafter dir> [dump prefix] [text]");
        std::process::exit(2);
    }
    let dump_all = std::env::var("MTP_DUMP_ALL").ok();
    if let Some(p) = args.get(3).filter(|p| !p.is_empty()) {
        // SAFETY: before any other thread starts
        unsafe { std::env::set_var("TRIT_MTP_DUMP", p) };
    }
    let text = args.get(4).map(String::as_str).unwrap_or("Write a short poem about the sea.");
    let m = load_any(&args[1], LinFmt::Q8, true).unwrap_or_else(|e| panic!("{e}"));
    let be = trit_gpu::backend::make_backend_for("auto", trit::default_threads(), &m).unwrap_or_else(|e| panic!("{e}"));
    be.set_want_hidden(true);
    be.load_mtp(&args[2]).unwrap_or_else(|e| panic!("{e}"));
    let mut s = Session::new(be.as_ref(), &m, default_mode(m.head.screen.is_some()));
    let mut seq = trit::tokenizer::prompt_ids(&m, None, text, true, None, false).unwrap_or_else(|e| panic!("{e}"));
    let mut hidden = Vec::new();
    let steps: usize = std::env::var("MTP_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let prompt_len = seq.len();
    let mut hs: Vec<Vec<f32>> = Vec::new(); // hs[i - (prompt_len - 1)] = final hidden state at position i
    for _ in 0..steps {
        let lg = s.sync(&seq, 1);
        hidden = lg.hidden.clone();
        hs.push(hidden.clone());
        seq.push(lg.argmax[0]);
    }
    if steps > 24 {
        // how often is each draft position right, over every position of a long greedy run
        let (mut hit, mut tot, mut chain) = ([0usize; 4], 0usize, 0usize);
        // hit rate of each draft position by the drafter's own probability: [<0.2, <0.4, <0.6, <0.8, >=0.8]
        let mut cal = [[(0usize, 0usize); 5]; 4];
        let t0 = Instant::now();
        let mut all_drafts: Vec<u32> = Vec::new();
        for ctx in prompt_len..seq.len() - 4 {
            let d = be.mtp_draft(&m, &s.kv, seq[ctx], ctx, &hs[ctx - prompt_len], 4, (0.0, 0.0)).expect("no drafts");
            all_drafts.extend(d.iter().map(|e| e.0));
            let mut ok = true;
            for j in 0..4 {
                let right = d[j].0 == seq[ctx + 1 + j];
                let bucket = ((d[j].1 * 5.0) as usize).min(4);
                cal[j][bucket].0 += right as usize;
                cal[j][bucket].1 += 1;
                hit[j] += right as usize;
                ok &= right;
                if ok {
                    chain += 1;
                }
            }
            tot += 1;
        }
        let secs = t0.elapsed().as_secs_f64();
        if let Some(prefix) = dump_all {
            // every position's inputs and drafts, plus the keys and values (the drafter's own dump at the last position)
            let g4 = m.g4.as_deref().unwrap();
            let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let toks: Vec<u8> = seq.iter().flat_map(|t| t.to_le_bytes()).collect();
            let embs: Vec<f32> = (prompt_len..seq.len() - 4).flat_map(|c| g4.embed(&m, &[seq[c]])).collect();
            let hid: Vec<f32> = (prompt_len..seq.len() - 4).flat_map(|c| hs[c - prompt_len].clone()).collect();
            std::fs::write(format!("{prefix}.tokens.bin"), toks).unwrap();
            std::fs::write(format!("{prefix}.embs.bin"), f32b(&embs)).unwrap();
            std::fs::write(format!("{prefix}.hids.bin"), f32b(&hid)).unwrap();
            std::fs::write(format!("{prefix}.drafts.bin"), all_drafts.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            std::fs::write(format!("{prefix}.info.json"), format!("{{\"prompt_len\":{prompt_len},\"total\":{}}}", seq.len())).unwrap();
            // keys and values of every position: draft once at the last position with the dump switched on
            unsafe { std::env::set_var("TRIT_MTP_DUMP", &prefix) };
            let c = seq.len() - 5;
            be.mtp_draft(&m, &s.kv, seq[c], c, &hs[c - prompt_len], 1, (0.0, 0.0));
        }
        for (j, row) in cal.iter().enumerate() {
            let cells: Vec<String> = row.iter().map(|&(h, n)| if n == 0 { "-".into() } else { format!("{:.0}% of {n}", 100.0 * h as f64 / n as f64) }).collect();
            println!("draft token {} right by the drafter's probability <0.2 | <0.4 | <0.6 | <0.8 | >=0.8: {}", j + 1, cells.join(" | "));
        }
        println!("{tot} positions; draft token 1..4 right: {:?}", hit.iter().map(|&h| format!("{:.0}%", 100.0 * h as f64 / tot as f64)).collect::<Vec<_>>());
        println!("tokens accepted per round of 4 drafts (in a row from the first): {:.2}; drafting {:.2} ms per round", chain as f64 / tot as f64, secs * 1e3 / tot as f64);
        return;
    }
    let (last, ctx) = (*seq.last().unwrap(), seq.len() - 1);
    // the draft chain, once warm and once timed
    be.mtp_draft(&m, &s.kv, last, ctx, &hidden, 4, (0.0, 0.0));
    let t = Instant::now();
    let drafts: Vec<u32> = be.mtp_draft(&m, &s.kv, last, ctx, &hidden, 4, (0.0, 0.0)).expect("no drafts").iter().map(|e| e.0).collect();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let mut actual = Vec::new();
    for _ in 0..4 {
        let lg = s.sync(&seq, 1);
        let t = lg.argmax[0];
        actual.push(t);
        seq.push(t);
    }
    println!("context {ctx} tokens, last token {last}");
    println!("drafted {drafts:?} in {ms:.2} ms");
    println!("model   {actual:?}");
    let hits = drafts.iter().zip(&actual).take_while(|(a, b)| a == b).count();
    println!("{hits} of 4 drafted tokens would be accepted");
}
