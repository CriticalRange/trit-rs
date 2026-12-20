//! wgpu benchmark section of gpu_bench: per-matrix matvec, head, batch k-scaling, full weight chain.
//! Times: wall clock per dispatch with many dispatches recorded into one submission (best of 3 submissions).
use super::*;
use crate::synth::*;

fn gbs(bytes: usize, ms: f64) -> f64 {
    bytes as f64 / (ms * 1e-3) / 1e9
}

pub fn run(quick: bool, adapter: Option<&str>) -> Result<(), String> {
    for a in list_adapters() {
        println!("- adapter: {a}");
    }
    let w = Wg::new(adapter)?;
    println!("\n## wgpu: {} (packed dot: {})\n", w.name(), w.dot);
    let reps: usize = if quick { 20 } else { 60 };
    println!("### Decode matvec (batch 1), G2 2.25 bpw\n");
    println!("| shape | MB | us | GB/s |");
    println!("|---|---|---|---|");
    let shapes = [(2048usize, 2048usize), (1024, 2048), (6144, 2048), (2048, 6144)];
    let mut base = std::collections::HashMap::new();
    for &(rows, cols) in &shapes {
        let per = rows * cols * 9 / 32;
        let copies = (48usize << 20).div_ceil(per).max(2);
        let mats: Vec<WG2> = (0..copies).map(|i| w.upload_g2(&g2(rows, cols, 0.25, 11 + i as u64)).unwrap()).collect();
        let x = w.upload_f32(&vec_normal(16 * cols, 5))?;
        let a = w.alloc_act(cols, 64, 16)?;
        w.run(&[w.op_quant(&x, 16, &a, true)]);
        let y = w.zeros(16 * rows * 4)?;
        let ops: Vec<Op> = mats.iter().map(|m| w.op_matvec(m, &a, &y)).collect();
        let t = w.time_ms(&ops, reps.div_ceil(copies).max(2), 3)? / copies as f64;
        base.insert((rows, cols), t);
        println!("| {rows} x {cols} | {:.2} | {:.1} | {:.0} |", per as f64 / 1e6, t * 1e3, gbs(per, t));
    }
    println!("\n### Batched product k-scaling (shader cores, weights read once per 8 tokens)\n");
    let ks = [1usize, 2, 4, 8, 16];
    println!("| shape | {} |", ks.iter().map(|k| format!("k={k}")).collect::<Vec<_>>().join(" | "));
    println!("|---|{}", "---|".repeat(ks.len()));
    for &(rows, cols) in &shapes {
        let per = rows * cols * 9 / 32;
        let copies = (48usize << 20).div_ceil(per).max(2);
        let mats: Vec<WG2> = (0..copies).map(|i| w.upload_g2(&g2(rows, cols, 0.25, 21 + i as u64)).unwrap()).collect();
        let x = w.upload_f32(&vec_normal(16 * cols, 7))?;
        let a = w.alloc_act(cols, 64, 16)?;
        w.run(&[w.op_quant(&x, 16, &a, true)]);
        let y = w.zeros(16 * rows * 4)?;
        let mut cells = Vec::new();
        for &k in &ks {
            let ops: Vec<Op> = mats.iter().flat_map(|m| (0..k).step_by(8).map(move |t0| (m, t0))).map(|(m, t0)| w.op_matmul_at(m, &a, t0, (k - t0).min(8), &y)).collect();
            let t = w.time_ms(&ops, (reps / 2).div_ceil(copies).max(2), 3)? / copies as f64;
            cells.push(format!("{:.0} us ({:.2}x)", t * 1e3, t / base[&(rows, cols)]));
        }
        println!("| {rows} x {cols} | {} |", cells.join(" | "));
    }
    println!("\n### Head 151936 x 2048\n");
    let q4h = q4(VOCAB, D_MODEL, 3);
    let q8h = q8(VOCAB, D_MODEL, 4);
    let hq4 = w.upload_q4(&q4h)?;
    let hq8 = w.upload_q8(&q8h)?;
    drop((q4h, q8h));
    let xh = w.upload_f32(&vec_normal(16 * D_MODEL, 6))?;
    let a32 = w.alloc_act(D_MODEL, 32, 16)?;
    w.run(&[w.op_quant(&xh, 16, &a32, false)]);
    let yh = w.zeros(16 * VOCAB * 4)?;
    let tk = w.alloc_topk(VOCAB, 16)?;
    let b4 = VOCAB * D_MODEL * 9 / 16;
    let t4 = w.time_ms(&w.ops_q4(&hq4, &a32, 1, &yh), 5, 3)?;
    let t8 = w.time_ms(&w.ops_q8(&hq8, &a32, &yh), 5, 3)?;
    let ttk = w.time_ms(&w.ops_topk(&yh, VOCAB, 1, &tk), 10, 3)?;
    let t2 = w.time_ms(&w.ops_head_two_stage(&hq4, &hq8, &a32, 1, &yh, &tk, 64), 5, 3)?;
    println!("| kernel | us | GB/s |\n|---|---|---|");
    println!("| Q4_0 matvec | {:.0} | {:.0} |", t4 * 1e3, gbs(b4, t4));
    println!("| Q8_0 matvec | {:.0} | {:.0} |", t8 * 1e3, gbs(VOCAB * D_MODEL * 17 / 16, t8));
    println!("| top-64 | {:.0} | - |", ttk * 1e3);
    println!("| two-stage (Q4 + top-64 + Q8 rescore) | {:.0} | - |", t2 * 1e3);
    let mut cells = Vec::new();
    for &k in &ks {
        let t = w.time_ms(&w.ops_head_two_stage(&hq4, &hq8, &a32, k, &yh, &tk, 64), 3, 3)?;
        cells.push(format!("{:.0} us ({:.2}x)", t * 1e3, t / t2));
    }
    println!("\nTwo-stage head k-scaling: {}\n", cells.join(" | "));
    let body: f64 = LAYER.iter().map(|&(_, r, c)| base[&(r, c)]).sum::<f64>() * N_LAYERS as f64;
    println!("Sum of isolated kernel times (k=1): body {:.2} ms + head {:.2} ms = {:.2} ms -> {:.0} tok/s upper bound (weights only)\n", body, t2, body + t2, 1e3 / (body + t2));
    Ok(())
}
