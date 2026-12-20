//! GPU benchmark: per-matrix decode matvec, head, verify-pass k-scaling and a measured full-model weight chain.
//!
//!   cargo run --release --bin gpu_bench -- [--backend cuda|wgpu|all] [--quick]
//!
//! Synthetic weights (25% u4 groups; kernel time is value-independent), several copies per shape so the
//! 2 MB L2 cannot serve repeated reads. Times are GPU times of back-to-back launches (launch gaps included).
use trit_gpu::synth::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let quick = args.iter().any(|a| a == "--quick");
    let which = get("--backend").unwrap_or_else(|| "all".into());
    println!("# trit-gpu benchmark (quick={quick})\n");
    println!("llama.cpp on this GPU (reference): Q4_K_M 1.7B = 128 tok/s; TQ2_0 = 50 tok/s; TQ1_0 = 51 tok/s\n");
    #[cfg(feature = "cuda")]
    if which == "all" || which == "cuda" {
        if trit_gpu::cuda::available() {
            if let Err(e) = cuda_bench::run(quick) {
                println!("CUDA bench failed: {e}");
            }
        } else {
            println!("CUDA: no usable device\n");
        }
    }
    #[cfg(feature = "wgpu")]
    if which == "all" || which == "wgpu" {
        if let Err(e) = trit_gpu::wg::bench::run(quick, get("--adapter").as_deref()) {
            println!("wgpu bench failed: {e}");
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda_bench {
    use super::*;
    use trit_gpu::cuda::*;

    fn gbs(bytes: usize, ms: f64) -> f64 {
        bytes as f64 / (ms * 1e-3) / 1e9
    }

    pub fn run(quick: bool) -> Result<(), String> {
        let g = Cuda::new(0)?;
        let (free, total) = g.mem_info();
        println!("## CUDA: {} (cc {}.{}, {} SMs, Tensor Cores: {}), VRAM free {} / {} MB\n", g.name, g.cc.0, g.cc.1, g.sms, g.tensor_cores, free >> 20, total >> 20);
        let reps = if quick { 5 } else { 20 };
        // warm up clocks (laptop GPU idles at low clocks)
        {
            let w = g.upload_g2(&g2(6144, 2048, 0.25, 1))?;
            let x = g.upload(&vec_normal(2048, 1))?;
            let mut a = g.alloc_act(2048, 64, 1)?;
            g.quantize(&x, 1, &mut a, true)?;
            let mut y = g.zeros::<f32>(6144)?;
            let t0 = std::time::Instant::now();
            while t0.elapsed().as_millis() < 1500 {
                g.matvec(&w, &a, &mut y, 2)?;
                g.sync()?;
            }
        }
        println!("Kernel times: CUDA-event GPU time per kernel, replayed from a CUDA graph (no CPU launch cost).\n");

        // ------------------------------------------------------------------ per-matrix decode matvec
        println!("### Decode matvec (batch 1, int8 x per 64, dp4a), G2 2.25 bpw incl. fp16 scales\n");
        println!("| shape (rows x cols) | MB | R=1 us | R=2 us | R=4 us | best GB/s |");
        println!("|---|---|---|---|---|---|");
        let shapes = [(2048usize, 2048usize), (1024, 2048), (6144, 2048), (2048, 6144)];
        let mut best_mv = std::collections::HashMap::new();
        for &(rows, cols) in &shapes {
            let per = rows * cols * 9 / 32; // bytes incl. scales
            let copies = (48usize << 20).div_ceil(per).max(2);
            let mats: Vec<CuG2> = (0..copies).map(|i| g.upload_g2(&g2(rows, cols, 0.25, 11 + i as u64)).unwrap()).collect();
            let x = g.upload(&vec_normal(cols, 5))?;
            let mut a = g.alloc_act(cols, 64, 1)?;
            g.quantize(&x, 1, &mut a, true)?;
            let mut y = g.zeros::<f32>(rows)?;
            let mut ts = Vec::new();
            for rpw in [1, 2, 4] {
                let mut i = 0;
                let t = g.time_graph_ms(copies * 4, reps, || {
                    i += 1;
                    g.matvec(&mats[i % copies], &a, &mut y, rpw)
                })?;
                ts.push(t);
            }
            let best = ts.iter().cloned().fold(f64::INFINITY, f64::min);
            best_mv.insert((rows, cols), best);
            println!("| {rows} x {cols} | {:.2} | {:.1} | {:.1} | {:.1} | {:.0} |", per as f64 / 1e6, ts[0] * 1e3, ts[1] * 1e3, ts[2] * 1e3, gbs(per, best));
        }

        // ------------------------------------------------------------------ head
        println!("\n### Output head 151936 x 2048\n");
        let q4h = trit_gpu::synth::q4(VOCAB, D_MODEL, 3);
        let q8h = trit_gpu::synth::q8(VOCAB, D_MODEL, 4);
        let q4 = g.upload_q4(&q4h)?;
        let q8 = g.upload_q8(&q8h)?;
        drop((q4h, q8h));
        let tern = g.upload_g2(&g2(VOCAB, D_MODEL, 0.0, 9))?;
        let xh = g.upload(&vec_normal(16 * D_MODEL, 6))?;
        let mut a32 = g.alloc_act(D_MODEL, 32, 16)?;
        let mut a64 = g.alloc_act(D_MODEL, 64, 16)?;
        g.quantize(&xh, 1, &mut a32, false)?;
        g.quantize(&xh, 1, &mut a64, true)?;
        let mut yh = g.zeros::<f32>(16 * VOCAB)?;
        let mut tk = g.alloc_topk(VOCAB, 16)?;
        let t_q4 = g.time_graph_ms(4, reps, || g.q4_matvec(&q4, &a32, &mut yh))?;
        let t_q8 = g.time_graph_ms(4, reps, || g.q8_matvec(&q8, &a32, &mut yh))?;
        let t_tn = g.time_graph_ms(4, reps, || g.matvec(&tern, &a64, &mut yh, 2))?;
        let t_topk = g.time_graph_ms(4, reps, || g.topk_fast(&yh, VOCAB, 1, &mut tk))?;
        let t_2s = g.time_graph_ms(4, reps, || g.head_two_stage(&q4, &q8, &a32, &mut yh, &mut tk, 64))?;
        let (b4, b8, bt) = (VOCAB * D_MODEL * 9 / 16, VOCAB * D_MODEL * 17 / 16, VOCAB * D_MODEL * 9 / 32);
        println!("| kernel | MB | us | GB/s |");
        println!("|---|---|---|---|");
        println!("| Q4_0 matvec (dp4a) | {:.1} | {:.0} | {:.0} |", b4 as f64 / 1e6, t_q4 * 1e3, gbs(b4, t_q4));
        println!("| Q8_0 matvec (dp4a, f32 d) | {:.1} | {:.0} | {:.0} |", b8 as f64 / 1e6, t_q8 * 1e3, gbs(b8, t_q8));
        println!("| ternary G2 head matvec | {:.1} | {:.0} | {:.0} |", bt as f64 / 1e6, t_tn * 1e3, gbs(bt, t_tn));
        println!("| top-64 select (chunk-max threshold, 2 kernels) | - | {:.1} | - |", t_topk * 1e3);
        println!("| two-stage: Q4 screen + top-64 + Q8 rescore | {:.1} | {:.0} | - |", b4 as f64 / 1e6, t_2s * 1e3);

        // ------------------------------------------------------------------ verify k-scaling per shape
        println!("\n### Verify pass k-scaling (time for k tokens; ratio = t(k) / t(decode matvec))\n");
        let ks = [1usize, 2, 4, 8, 16];
        println!("| shape | path | {} |", ks.iter().map(|k| format!("k={k}")).collect::<Vec<_>>().join(" | "));
        println!("|---|---|{}", "---|".repeat(ks.len()));
        for &(rows, cols) in &shapes {
            let per = rows * cols * 9 / 32;
            let copies = (48usize << 20).div_ceil(per).max(2);
            let mats: Vec<CuG2> = (0..copies).map(|i| g.upload_g2(&g2(rows, cols, 0.25, 21 + i as u64)).unwrap()).collect();
            let x = g.upload(&vec_normal(16 * cols, 7))?;
            let mut a = g.alloc_act(cols, 64, 16)?;
            let mut y = g.zeros::<f32>(16 * rows)?;
            let base = best_mv[&(rows, cols)];
            for path in [BatchPath::Mma, BatchPath::Dp4a, BatchPath::Loop] {
                let mut cells = Vec::new();
                for &k in &ks {
                    g.quantize(&x, k, &mut a, true)?;
                    let mut i = 0;
                    let t = g.time_graph_ms(copies * 2, reps, || {
                        i += 1;
                        g.matmul(&mats[i % copies], &a, &mut y, path)
                    })?;
                    cells.push(format!("{:.1} us ({:.2}x)", t * 1e3, t / base));
                }
                println!("| {rows} x {cols} | {path:?} | {} |", cells.join(" | "));
            }
        }
        // head k-scaling
        let mut cells = Vec::new();
        let mut cells2 = Vec::new();
        for &k in &ks {
            g.quantize(&xh, k, &mut a32, false)?;
            let t = g.time_graph_ms(4, reps, || g.q4_matmul(&q4, &a32, &mut yh))?;
            cells.push(format!("{:.0} us ({:.2}x)", t * 1e3, t / t_q4));
            let t2 = g.time_graph_ms(4, reps, || g.head_two_stage(&q4, &q8, &a32, &mut yh, &mut tk, 64))?;
            cells2.push(format!("{:.0} us ({:.2}x)", t2 * 1e3, t2 / t_2s));
        }
        println!("| head Q4 151936 x 2048 | Mma | {} |", cells.join(" | "));
        println!("| head two-stage (+top-64 + Q8 rescore per token) | Mma | {} |", cells2.join(" | "));
        drop(tern);

        // ------------------------------------------------------------------ full-model chain
        println!("\n### Full model weight chain (28 layers x q,k,v,o,gate,up,down + Hadamard + two-stage head)\n");
        println!("Measured on the GPU with all 196 distinct layer matrices resident (no L2 reuse), activation quantization,");
        println!("fused Hadamard+quant before ffn_down, 6 stand-in small kernels per layer for norm/rope/attention/swiglu/residual,");
        println!("then final norm, head and a blocking 64-index readback per step. Attention FLOPs at long context are not included.\n");
        let mut layers: Vec<Vec<CuG2>> = Vec::new();
        for l in 0..N_LAYERS {
            layers.push(LAYER.iter().enumerate().map(|(j, &(_, r, c))| g.upload_g2(&g2(r, c, 0.25, 1000 + (l * 7 + j) as u64)).unwrap()).collect());
        }
        let body_bytes: usize = LAYER.iter().map(|&(_, r, c)| r * c * 9 / 32).sum::<usize>() * N_LAYERS;
        let signs: Vec<i8> = (0..6144).map(|i| if (i * 7919) % 3 == 0 { -1 } else { 1 }).collect();
        let had = g.upload_had(&signs)?;
        let hx = g.upload(&vec_normal(16 * 6144, 8))?;
        let mut h2 = g.zeros::<f32>(16 * 6144)?;
        let mut acts: Vec<CuAct> = (0..4).map(|i| g.alloc_act(if i == 3 { 6144 } else { 2048 }, 64, 16).unwrap()).collect();
        let mut ybuf = g.zeros::<f32>(16 * 6144)?;
        let mut ybuf2 = g.zeros::<f32>(16 * 6144)?;
        println!("| k tokens | stream launches ms / pass | CUDA graph ms / pass | tok/s (graph; k=1 = decode) | ms per token | pass cost vs k=1 | body GB/s |");
        println!("|---|---|---|---|---|---|---|");
        let mut t1 = 0.0;
        let tkc = std::cell::RefCell::new(g.alloc_topk(VOCAB, 16)?);
        for &k in &ks {
            let mut step = || -> Result<(), String> {
                let n = k * D_MODEL;
                for l in 0..N_LAYERS {
                    let m = &layers[l];
                    g.small_op(&mut h2, &hx, n)?; // rmsnorm
                    g.quantize(&hx, k, &mut acts[0], true)?;
                    for j in 0..3 {
                        if k == 1 { g.matvec(&m[j], &acts[0], &mut ybuf, 2)? } else { g.matmul(&m[j], &acts[0], &mut ybuf, BatchPath::Mma)? }
                    }
                    g.small_op(&mut h2, &hx, n)?; // q/k norm + rope
                    g.small_op(&mut h2, &hx, n)?; // attention
                    g.quantize(&hx, k, &mut acts[1], true)?;
                    if k == 1 { g.matvec(&m[3], &acts[1], &mut ybuf, 2)? } else { g.matmul(&m[3], &acts[1], &mut ybuf, BatchPath::Mma)? }
                    g.small_op(&mut h2, &hx, n)?; // residual + rmsnorm
                    g.quantize(&hx, k, &mut acts[2], true)?;
                    for j in 4..6 {
                        if k == 1 { g.matvec(&m[j], &acts[2], &mut ybuf, 2)? } else { g.matmul(&m[j], &acts[2], &mut ybuf, BatchPath::Mma)? }
                    }
                    g.small_op(&mut ybuf2, &hx, k * 6144)?; // swiglu
                    g.hadamard(&had, &hx, k, None, Some(&mut acts[3]))?;
                    if k == 1 { g.matvec(&m[6], &acts[3], &mut ybuf2, 2)? } else { g.matmul(&m[6], &acts[3], &mut ybuf2, BatchPath::Mma)? }
                    g.small_op(&mut h2, &hx, n)?; // residual
                }
                g.small_op(&mut h2, &hx, k * D_MODEL)?; // final norm
                g.quantize(&hx, k, &mut a32, false)?;
                g.head_two_stage(&q4, &q8, &a32, &mut yh, &mut tkc.borrow_mut(), 64)?;
                Ok(())
            };
            let reps_c = if quick { 5 } else { 20 };
            let tw = std::time::Instant::now();
            while tw.elapsed().as_millis() < 1000 {
                step()?;
                g.sync()?;
            }
            let t0 = std::time::Instant::now();
            for _ in 0..reps_c {
                step()?;
                let _ = g.download(&tkc.borrow().out_i)?; // blocking readback (sampling / acceptance on the host)
            }
            let ms_s = t0.elapsed().as_secs_f64() * 1e3 / reps_c as f64;
            let graph = g.capture(|| step())?;
            let tw = std::time::Instant::now();
            while tw.elapsed().as_millis() < 500 {
                graph.launch().map_err(|e| format!("{e:?}"))?;
                g.sync()?;
            }
            let t0 = std::time::Instant::now();
            for _ in 0..reps_c {
                graph.launch().map_err(|e| format!("{e:?}"))?;
                let _ = g.download(&tkc.borrow().out_i)?;
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps_c as f64;
            if k == 1 {
                t1 = ms;
            }
            println!("| {k} | {ms_s:.2} | {ms:.2} | {:.0} | {:.2} | {:.2}x | {:.0} |", 1e3 / ms * k as f64, ms / k as f64, ms / t1, body_bytes as f64 / 1e6 / ms);
        }
        let head_ms = t_2s;
        let body_sum: f64 = LAYER.iter().map(|&(_, r, c)| best_mv[&(r, c)]).sum::<f64>() * N_LAYERS as f64;
        println!("\nSum of isolated kernel times (k=1): body matvecs {body_sum:.2} ms + two-stage head {head_ms:.2} ms = {:.2} ms -> {:.0} tok/s upper bound", body_sum + head_ms, 1e3 / (body_sum + head_ms));
        println!("Body weights {:.0} MB (G2 2.25 bpw), head Q4 {:.0} MB + Q8 rows on demand.\n", body_bytes as f64 / 1e6, b4 as f64 / 1e6);
        Ok(())
    }
}
