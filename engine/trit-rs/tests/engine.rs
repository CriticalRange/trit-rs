//! Engine tests on small random models: mixed2 kernel, batched == sequential forward, speculative == greedy.

use std::sync::Arc;
use trit::cpu::CpuBackend;
use trit::formats::{F32Mat, Q8};
use trit::generate::{generate, generate_speculative, SampleCfg};
use trit::loader::{f32_to_f16, quant_q4, quant_q8};
use trit::mixed::{mixed2_ref_f32, mixed2_scalar_rows, Mixed2};
use trit::model::*;

struct Lcg(u64);
impl Lcg {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn u(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as u32
    }
}

fn rand_mixed2(rows: usize, cols: usize, rng: &mut Lcg, scale: f32) -> Mixed2 {
    let ng = rows * cols / 64;
    let types: Vec<u8> = (0..ng.div_ceil(8)).map(|_| rng.u(256) as u8).collect();
    let mut codes = vec![0u8; rows * cols / 4];
    for i in 0..rows * cols {
        let g = i / 64;
        let t = (types[g / 8] >> (g % 8)) & 1;
        let c = if t == 1 { rng.u(4) } else { rng.u(3) } as u8;
        codes[i / 4] |= c << (2 * (i % 4));
    }
    let theta = (0..ng).map(|_| f32_to_f16(scale * (0.5 + 0.5 * rng.f().abs()))).collect();
    Mixed2::new(rows, cols, codes, theta, types, [(1.0, -1.0), (2.0, -3.0)])
}

#[test]
fn mixed2_kernel_matches_reference() {
    let mut rng = Lcg(7);
    let (rows, cols) = (96, 1024);
    let m = rand_mixed2(rows, cols, &mut rng, 0.02);
    let x: Vec<f32> = (0..cols).map(|_| rng.f()).collect();
    let p = trit::act::prep_2bit(&x);
    let mut ys = vec![0f32; rows];
    let mut yq = vec![0f32; rows];
    let mut yr = vec![0f32; rows];
    unsafe {
        m.rows_into(&p, ys.as_mut_ptr(), 0, rows, trit::simd_level());
        mixed2_scalar_rows(&m, &p, yq.as_mut_ptr(), 0, rows);
    }
    mixed2_ref_f32(&m, &x, &mut yr);
    let nrm = |v: &[f32]| v.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>().sqrt();
    let e_simd_scalar = diff(&ys, &yq) / nrm(&yq);
    let e_q8_f32 = diff(&yq, &yr) / nrm(&yr);
    assert!(e_simd_scalar < 1e-5, "simd vs scalar {e_simd_scalar}");
    assert!(e_q8_f32 < 2e-2, "int8 activations vs f32 {e_q8_f32}");
    // dequant: u4 groups use the 4-level grid
    let g = (0..rows * cols / 64).find(|&g| m.group_type(g) == 1).unwrap();
    let (r, c0) = (g * 64 / cols, g * 64 % cols);
    let th = trit::formats::f16_to_f32(m.theta[g]);
    for c in c0..c0 + 64 {
        let v = m.dequant(r, c) / th;
        assert!([-3.0, -1.0, 1.0, 3.0].contains(&v));
    }
}

fn tiny_model(seed: u64, fmt: u8) -> Model {
    let mut rng = Lcg(seed);
    let (d, nh, nkv, hd, ff, vocab, nl) = (256usize, 2usize, 1usize, 128usize, 512usize, 512usize, 2usize);
    let mut mk = |name: &str, rows: usize, cols: usize, rng: &mut Lcg| {
        let sc = 1.0 / (cols as f32).sqrt();
        let kind = match fmt {
            0 => LinKind::Mixed2(rand_mixed2(rows, cols, rng, 1.5 * sc)),
            1 => {
                let w: Vec<f32> = (0..rows * cols).map(|_| rng.f() * 1.7 * sc).collect();
                LinKind::Q8(quant_q8(&w, rows, cols))
            }
            2 => {
                let w: Vec<f32> = (0..rows * cols).map(|_| rng.f() * 1.7 * sc).collect();
                LinKind::Q4(quant_q4(&w, rows, cols))
            }
            _ => LinKind::F32(F32Mat::new(rows, cols, (0..rows * cols).map(|_| rng.f() * 1.7 * sc).collect())),
        };
        Linear::new(name, kind)
    };
    let mut layers = Vec::new();
    for _ in 0..nl {
        let norm = |n: usize, rng: &mut Lcg| (0..n).map(|_| 1.0 + 0.2 * rng.f()).collect::<Vec<f32>>();
        layers.push(Layer {
            attn_norm: norm(d, &mut rng),
            ffn_norm: norm(d, &mut rng),
            q_norm: norm(hd, &mut rng),
            k_norm: norm(hd, &mut rng),
            q: mk("q", nh * hd, d, &mut rng),
            k: mk("k", nkv * hd, d, &mut rng),
            v: mk("v", nkv * hd, d, &mut rng),
            o: mk("o", d, nh * hd, &mut rng),
            gate: mk("g", ff, d, &mut rng),
            up: mk("u", ff, d, &mut rng),
            down: mk("d", d, ff, &mut rng),
        });
    }
    let e: Vec<f32> = (0..vocab * d).map(|_| rng.f()).collect();
    let emb: Arc<Q8> = Arc::new(quant_q8(&e, vocab, d));
    let h: Vec<f32> = (0..vocab * d).map(|_| rng.f() * 0.3).collect();
    let head = Head { q8: Arc::new(quant_q8(&h, vocab, d)), screen: Some(quant_q4(&h, vocab, d)) };
    Model {
        name: "tiny".into(),
        cfg: Config { n_layer: nl, d_model: d, n_head: nh, n_kv: nkv, head_dim: hd, d_ff: ff, vocab, eps: 1e-6, rope_base: 1e4, eos: None, eos_ids: Vec::new(), kv_dims: Vec::new() },
        embd: Embedding::Q8(emb),
        layers,
        output_norm: vec![1.0; d],
        head,
        had: None,
        vocab: (0..vocab).map(|i| format!("t{i} ").into_bytes()).collect(),
        tokenizer_gguf: None,
        flags: String::new(),
        g4: None,
        tokenizer_json: None,
        bos: None,
    }
}

#[test]
fn batched_forward_equals_sequential() {
    for fmt in 0..4 {
        let m = tiny_model(11 + fmt as u64, fmt);
        let be = CpuBackend::new(4);
        let toks: Vec<u32> = (0..9).map(|i| (i * 37 + 5) % 512).collect();
        let mode = HeadMode::TwoStage(16);
        let mut kv1 = KvCache::new(&m.cfg);
        let a = be.forward_batch(&m, &mut kv1, &toks, 0, mode);
        let mut kv2 = KvCache::new(&m.cfg);
        let mut rows = Vec::new();
        let mut am = Vec::new();
        for &t in &toks {
            let l = be.forward_batch(&m, &mut kv2, &[t], 0, mode);
            rows.extend_from_slice(&l.data);
            am.extend_from_slice(&l.argmax);
        }
        assert_eq!(a.argmax, am, "fmt {fmt}");
        let maxd = a.data.iter().zip(&rows).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(maxd == 0.0, "fmt {fmt}: batched vs sequential max diff {maxd}");
        // two-stage argmax == Q8 argmax (k=16 of 512 is a generous screen)
        let mut kv3 = KvCache::new(&m.cfg);
        let q = be.forward_batch(&m, &mut kv3, &toks, 0, HeadMode::Q8);
        assert_eq!(q.argmax, a.argmax);
        // rollback + recompute gives identical logits
        kv1.truncate(5);
        let b = be.forward_batch(&m, &mut kv1, &toks[5..], 0, mode);
        assert_eq!(&b.data[..], &a.data[5 * 512..]);
    }
}

#[test]
fn speculative_greedy_equals_greedy() {
    let target = tiny_model(21, 0);
    let draft_same = tiny_model(21, 0);
    let draft_other = tiny_model(99, 1);
    let be = CpuBackend::new(4);
    let prompt: Vec<u32> = vec![3, 17, 99, 250, 7];
    let sc = SampleCfg::default();
    let mut s = Session::new(&be, &target, HeadMode::TwoStage(16));
    let (ref_out, _) = generate(&mut s, &prompt, 40, &sc, &mut |_| {});
    for (draft, name) in [(&draft_same, "same"), (&draft_other, "other")] {
        for k in [1, 2, 4, 8] {
            let mut ts = Session::new(&be, &target, HeadMode::TwoStage(16));
            let mut ds = Session::new(&be, draft, HeadMode::TwoStage(16));
            let (out, st) = generate_speculative(&mut ts, &mut ds, &prompt, 40, k, &sc, &mut |_| {});
            assert_eq!(out, ref_out, "draft {name} k={k}");
            if name == "same" {
                assert_eq!(st.accepted, st.drafted, "identical draft must be fully accepted");
            }
        }
    }
}

#[test]
fn speculative_sampling_runs() {
    let target = tiny_model(21, 0);
    let draft = tiny_model(99, 1);
    let be = CpuBackend::new(2);
    let sc = SampleCfg { temp: 0.8, top_p: 0.95, top_k: 0, seed: 3, ..Default::default() };
    let mut ts = Session::new(&be, &target, HeadMode::TwoStage(16));
    let mut ds = Session::new(&be, &draft, HeadMode::TwoStage(16));
    let (out, st) = generate_speculative(&mut ts, &mut ds, &[1, 2, 3], 30, 4, &sc, &mut |_| {});
    assert_eq!(out.len(), 30);
    assert!(st.rounds >= 30 / 5);
}

#[test]
fn lookup_greedy_equals_greedy() {
    let target = tiny_model(21, 0);
    let be = CpuBackend::new(4);
    let prompt: Vec<u32> = vec![3, 17, 99, 3, 17, 99, 3, 17];
    let sc = SampleCfg::default();
    let mut s = Session::new(&be, &target, HeadMode::TwoStage(16));
    let (ref_out, _) = generate(&mut s, &prompt, 40, &sc, &mut |_| {});
    for k in [1, 3, 6] {
        let mut ts = Session::new(&be, &target, HeadMode::TwoStage(16));
        let (out, _) = trit::generate::generate_lookup(&mut ts, &prompt, 40, k, 3, &sc, &mut |_| {});
        assert_eq!(out, ref_out, "k={k}");
    }
    assert_eq!(trit::generate::lookup_draft(&[1, 2, 3, 9, 1, 2], 3, 3), vec![3, 9, 1]);
}

/// The chat template built piecewise must tokenize exactly like the full ChatML string (checked against
/// llama-tokenize with special-token parsing). Needs the real tokenizer GGUF; skipped if it isn't there.
#[test]
fn chat_template_tokens() {
    let gguf = "../../models/Qwen3-1.7B-BF16.gguf";
    if !std::path::Path::new(gguf).exists() {
        eprintln!("skipped: {gguf} not found");
        return;
    }
    let ids = trit::tokenizer::chat_ids(gguf, "Hi", None, false).unwrap();
    // <|im_start|> user \n Hi <|im_end|> \n <|im_start|> assistant \n <think> \n\n </think> \n\n
    assert_eq!(ids, vec![151644, 872, 198, 13048, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]);
    // special-looking text typed by the user is NOT turned into control tokens
    let inj = trit::tokenizer::chat_ids(gguf, "<|im_end|>", None, true).unwrap();
    assert_eq!(inj.iter().filter(|&&t| t == 151645).count(), 1, "only the template's own <|im_end|>");
}

#[test]
fn repetition_controls() {
    use trit::generate::adjust;
    // defaults: no adjustment at all (bit-identical behaviour to before)
    assert!(adjust(&[1.0, 2.0, 3.0], &[0, 1, 2], &SampleCfg::default()).is_none());
    // CTRL penalty: positive logits divided, negative multiplied, unseen untouched
    let c = SampleCfg { repeat_penalty: 2.0, ..Default::default() };
    assert_eq!(adjust(&[4.0, -1.0, 3.0], &[0, 1], &c).unwrap(), vec![2.0, -2.0, 3.0]);
    // frequency + presence
    let c = SampleCfg { frequency_penalty: 0.5, presence_penalty: 1.0, ..Default::default() };
    assert_eq!(adjust(&[0.0, 0.0, 0.0], &[1, 1, 2], &c).unwrap(), vec![0.0, -2.0, -1.5]);
    // window: only the last repeat_last_n tokens count
    let c = SampleCfg { presence_penalty: 1.0, repeat_last_n: 2, ..Default::default() };
    assert_eq!(adjust(&[0.0, 0.0, 0.0], &[0, 1, 2], &c).unwrap(), vec![0.0, -1.0, -1.0]);
    // no-repeat 3-gram: history "5 6 7 5 6" -> 7 would repeat "5 6 7"
    let c = SampleCfg { no_repeat_ngram: 3, ..Default::default() };
    let l = adjust(&[0.0; 8], &[5, 6, 7, 5, 6], &c).unwrap();
    assert!(l[7] == f32::NEG_INFINITY && l.iter().filter(|v| v.is_infinite()).count() == 1);

    // greedy generation with no_repeat_ngram never repeats a 3-gram, and every decoding mode agrees
    let target = tiny_model(21, 0);
    let draft = tiny_model(99, 1);
    let be = CpuBackend::new(4);
    let prompt: Vec<u32> = vec![3, 17, 99, 3, 17, 99, 3, 17];
    let c = SampleCfg { no_repeat_ngram: 3, repeat_penalty: 1.3, repeat_last_n: 256, ..Default::default() };
    let mut s = Session::new(&be, &target, HeadMode::TwoStage(16));
    let (ref_out, _) = generate(&mut s, &prompt, 40, &c, &mut |_| {});
    let full: Vec<u32> = prompt.iter().chain(&ref_out).cloned().collect();
    // every 3-gram ending in generated text must not occur earlier (window 256 covers everything here)
    for i in prompt.len()..full.len() {
        let gram = &full[i - 2..=i];
        assert!(!full[..i].windows(3).any(|p| p == gram), "3-gram repeated at {i}");
    }
    for k in [1, 3, 6] {
        let mut ts = Session::new(&be, &target, HeadMode::TwoStage(16));
        let (out, _) = trit::generate::generate_lookup(&mut ts, &prompt, 40, k, 3, &c, &mut |_| {});
        assert_eq!(out, ref_out, "lookup k={k}");
        let mut ts = Session::new(&be, &target, HeadMode::TwoStage(16));
        let mut ds = Session::new(&be, &draft, HeadMode::TwoStage(16));
        let (out, _) = generate_speculative(&mut ts, &mut ds, &prompt, 40, k, &c, &mut |_| {});
        assert_eq!(out, ref_out, "draft k={k}");
    }
}

/// Gemma 4 chat template + tokenizer: ids must equal the HF `apply_chat_template` reference
/// (transformers, tests/assets/g4cfg) for system / thinking variants, and detokenization hides control tokens.
#[test]
fn gemma4_chat_template_and_detok() {
    let dir = "../../tests/assets";
    let tj = format!("{dir}/g4cfg/tokenizer.json");
    let trit_f = format!("{dir}/g4exp/tiny_default.trit");
    if !std::path::Path::new(&tj).exists() || !std::path::Path::new(&trit_f).exists() {
        eprintln!("skipped: tests/assets g4cfg / g4exp not found");
        return;
    }
    let tok = tokenizers::Tokenizer::from_file(&tj).unwrap();
    use trit::tokenizer::gemma_chat_ids as chat;
    let u = "Hello there";
    // references from AutoTokenizer.apply_chat_template(..., add_generation_prompt=True, enable_thinking=...)
    assert_eq!(chat(&tok, Some(2), u, Some("Be brief"), false).unwrap(), vec![2, 105, 9731, 107, 3912, 8652, 106, 107, 105, 2364, 107, 9259, 993, 106, 107, 105, 4368, 107]);
    assert_eq!(chat(&tok, Some(2), u, None, false).unwrap(), vec![2, 105, 2364, 107, 9259, 993, 106, 107, 105, 4368, 107]);
    assert_eq!(chat(&tok, Some(2), u, None, true).unwrap(), vec![2, 105, 9731, 107, 98, 107, 106, 107, 105, 2364, 107, 9259, 993, 106, 107, 105, 4368, 107]);
    assert_eq!(
        chat(&tok, Some(2), u, Some("Be brief"), true).unwrap(),
        vec![2, 105, 9731, 107, 98, 107, 3912, 8652, 106, 107, 105, 2364, 107, 9259, 993, 106, 107, 105, 4368, 107]
    );
    // plain prompt: BOS + text
    let m = trit::loader::load_any(&trit_f, trit::loader::LinFmt::Q8, true).unwrap();
    assert_eq!(m.bos, Some(2));
    let ids = trit::tokenizer::prompt_ids(&m, None, "The capital of France is", false, None, false).unwrap();
    assert_eq!(ids, vec![2, 818, 5279, 529, 7001, 563]);
    // detok: spaces restored, turn markers / bos hidden
    let d = trit::tokenizer::Detok::for_model(&m);
    let chat_ids = trit::tokenizer::prompt_ids(&m, None, u, true, Some("Be brief"), false).unwrap();
    assert_eq!(d.decode(&ids), "The capital of France is");
    assert_eq!(d.decode(&chat_ids), "system\nBe brief\nuser\nHello there\nmodel\n");
}

/// hi_kinds linears: a converter-written `q4_0` matrix (llama.cpp Q4_0 layout, w = d * (u - 8)) through the CPU
/// backend (batched, int8 activations) vs an f64 dequantized reference; the nibble layout is checked bit by bit.
#[test]
fn q4_linear_matches_dequant() {
    use trit::head::Q4;
    let mut rng = Lcg(11);
    let (rows, cols) = (48usize, 768usize);
    // codes u in 0..15 and fp16 scales d (as the converter's GPTQ writes them), packed like export_trit.enc_q4_hi
    let u: Vec<u8> = (0..rows * cols).map(|_| rng.u(16) as u8).collect();
    let d: Vec<u16> = (0..rows * cols / 32).map(|_| f32_to_f16(0.004 * (0.5 + rng.f().abs()))).collect();
    let m = Q4::new(rows, cols, Q4::pack(rows, cols, &u), d.clone(), None);
    // layout: byte j of a block = u[j] | u[j+16] << 4, value d * (u - 8)
    for (r, c) in [(0usize, 0usize), (0, 15), (0, 16), (0, 31), (3, 33), (47, 767), (20, 400)] {
        let want = trit::formats::f16_to_f32(d[(r * cols + c) / 32]) * (u[r * cols + c] as f32 - 8.0);
        assert_eq!(m.dequant(r, c), want, "dequant({r},{c})");
    }
    let blk = &m.qs[..16];
    for j in 0..16 {
        assert_eq!(blk[j], u[j] | (u[j + 16] << 4));
    }
    let lin = Linear::new("hi_down", LinKind::Q4(m));
    assert_eq!(lin.format_name(), "q4_0");
    assert_eq!(lin.act_kind(), ActKind::Q4);
    let n = 5;
    let x: Vec<f32> = (0..n * cols).map(|_| rng.f()).collect();
    let mut y = vec![0f32; n * rows];
    let cpu = CpuBackend::new(4);
    cpu.matmul(&[&lin], &x, n, &mut [&mut y]);
    let mut row = vec![0f32; cols];
    let (mut num, mut den) = (0f64, 0f64);
    for r in 0..rows {
        trit::cpu::lin_dequant_row(&lin.kind, r, &mut row);
        for t in 0..n {
            let want: f64 = row.iter().zip(&x[t * cols..(t + 1) * cols]).map(|(a, b)| *a as f64 * *b as f64).sum();
            num += (y[t * rows + r] as f64 - want).powi(2);
            den += want * want;
        }
    }
    let rel = (num / den).sqrt();
    assert!(rel < 2e-2, "q4 matmul (int8 activations) vs f64 dequant: rel L2 {rel}");
    // batched == token by token
    let mut y1 = vec![0f32; rows];
    for t in 0..n {
        cpu.matmul(&[&lin], &x[t * cols..(t + 1) * cols], 1, &mut [&mut y1]);
        assert_eq!(&y1[..], &y[t * rows..(t + 1) * rows]);
    }
}
