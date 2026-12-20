//! Decode matrix kernel benchmark for QAT (Gemma) matrices: GPU time and memory bandwidth per matrix shape, and a
//! check that the candidate kernels (qat_mvx*) give the same numbers as the production one (qat_mv*).
//!
//!   cargo run --release --bin qat_bench
//!
//! Many copies of each matrix, so the 2 MB L2 cannot serve repeated reads; times are from CUDA graphs of back-to-back
//! launches (CPU launch cost excluded).
use cudarc::driver::CudaSlice;
use trit_gpu::cuda::*;

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *seed >> 33
}

fn main() -> Result<(), String> {
    let g = Cuda::new(0)?;
    println!("# {} ({} SMs), VRAM free {} MB", g.name, g.sms, g.mem_info().0 >> 20);
    // (label, bits, rows, cols): the decode matrices of E4B (d 2560, ff 10240) and E2B (d 1536, ff 6144 / 12288)
    let shapes: &[(&str, usize, usize, usize)] = &[
        ("E4B gate/up  int4", 4, 10240, 2560),
        ("E4B down     int4", 4, 2560, 10240),
        ("E4B q        int4", 4, 2048, 2560),
        ("E4B q (512)  int4", 4, 4096, 2560),
        ("E4B o        int4", 4, 2560, 2048),
        ("E4B kv       int4", 4, 512, 2560),
        ("E2B gate/up  int4", 4, 6144, 1536),
        ("E2B gate/up  int2", 2, 12288, 1536),
        ("E2B down     int4", 4, 1536, 6144),
        ("E2B down     int2", 2, 1536, 12288),
        ("E2B q        int4", 4, 2048, 1536),
        ("E2B o        int4", 4, 1536, 2048),
    ];
    let which = std::env::args().nth(1).unwrap_or_else(|| "both".into());
    if which == "batch" {
        return batch(&g);
    }
    println!("{:<20} {:>9} {:>9} {:>9} {:>9}   {}", "matrix", "MB", "prod us", "GB/s", "cand us", "check");
    let mut seed = 7u64;
    for &(label, bits, rows, cols) in shapes {
        let bytes = rows * cols * bits / 8;
        let copies = ((96 << 20) / bytes).clamp(2, 64);
        let w: Vec<CudaSlice<u8>> = (0..copies).map(|_| g.upload(&(0..bytes).map(|_| lcg(&mut seed) as u8).collect::<Vec<u8>>())).collect::<Result<_, _>>()?;
        let sc = g.upload(&(0..rows).map(|i| 0.01 + (i % 7) as f32 * 0.001).collect::<Vec<f32>>())?;
        let xq = g.upload(&(0..cols).map(|_| lcg(&mut seed) as i8).collect::<Vec<i8>>())?;
        let mut y0 = g.zeros::<f32>(rows)?;
        let mut y1 = g.zeros::<f32>(rows)?;
        let (s_in, s_out) = (0.02f32, 0.0f32);
        let mut time = |variant: usize, y: &mut CudaSlice<f32>| -> Result<f64, String> {
            let mut i = 0;
            let t = g.time_graph_ms(copies, 20, || {
                i += 1;
                g.qat_matvec(variant, bits, &w[i % copies], &sc, rows, cols, &xq, s_in, s_out, y)
            })?;
            Ok(t * 1e3)
        };
        let t0 = if which == "cand" { 0.0 } else { time(0, &mut y0)? };
        let t1 = if which == "prod" { 0.0 } else { time(1, &mut y1)? };
        // same numbers? (one copy, both kernels)
        g.qat_matvec(0, bits, &w[0], &sc, rows, cols, &xq, s_in, s_out, &mut y0)?;
        g.qat_matvec(1, bits, &w[0], &sc, rows, cols, &xq, s_in, s_out, &mut y1)?;
        let (a, b) = (g.download(&y0)?, g.download(&y1)?);
        let same = a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits());
        println!("{:<20} {:>9.1} {:>9.1} {:>9.0} {:>9.1}   {}", label, bytes as f64 / 1e6, t0, bytes as f64 / (t0 * 1e-6) / 1e9, t1, if same { "identical" } else { "DIFFERENT" });
    }
    Ok(())
}

/// GPU time of the product for 1..8 tokens: what a speculative verification batch costs against one decode token
fn batch(g: &Cuda) -> Result<(), String> {
    let shapes: &[(&str, usize, usize, usize)] = &[("E2B gate int4 6144x1536", 4, 6144, 1536), ("E2B down int2 1536x12288", 2, 1536, 12288), ("E2B q int4 2048x1536", 4, 2048, 1536), ("E4B gate int4 10240x2560", 4, 10240, 2560)];
    let mut seed = 9u64;
    println!("{:<26} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}   (microseconds per call)", "matrix", "bits", "n=1", "n=2", "n=3", "n=4", "n=5", "n=6", "n=8");
    for &(label, bits, rows, cols) in shapes {
        let bytes = rows * cols * bits / 8;
        let copies = ((96 << 20) / bytes).clamp(2, 64);
        let w: Vec<CudaSlice<u8>> = (0..copies).map(|_| g.upload(&(0..bytes).map(|_| lcg(&mut seed) as u8).collect::<Vec<u8>>())).collect::<Result<_, _>>()?;
        let sc = g.upload(&vec![0.01f32; rows])?;
        let xq = g.upload(&(0..cols * 8).map(|_| lcg(&mut seed) as i8).collect::<Vec<i8>>())?;
        let mut y = g.zeros::<f32>(rows * 8)?;
        let mut line = format!("{:<26} {:>6}", label, bits);
        for n in [1usize, 2, 3, 4, 5, 6, 8] {
            let mut i = 0;
            let t = g.time_graph_ms(copies, 20, || {
                i += 1;
                g.qat_matmul_n(bits, &w[i % copies], &sc, rows, cols, &xq, 0.02, 0.0, n, &mut y)
            })?;
            line += &format!(" {:>8.1}", t * 1e3);
        }
        println!("{line}");
    }
    Ok(())
}
