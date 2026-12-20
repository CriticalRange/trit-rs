//! Engine glue shared by the device backends: weight conversion from trit-rs types to the GPU formats and
//! helpers. The `trit::model::Backend` implementations are `cuda_engine::CudaEngine` and `wg_engine::WgEngine`;
//! `make_backend` picks one (cuda | wgpu | cpu | auto).

use crate::format::{G2Mat, U4_FLAG};
use trit::mixed::Mixed2;
use trit::model::{Backend, LinKind, Linear};

/// mixed2 -> G2: same codes; type bit moved into the theta sign bit; negative theta folded into the codes.
pub fn g2_from_mixed(m: &Mixed2) -> Result<G2Mat, String> {
    if m.aff != [(1.0, -1.0), (2.0, -3.0)] {
        return Err(format!("mixed2 grids {:?} not supported (need sym + u4)", m.aff));
    }
    let ng = m.rows * m.cols / 64;
    let mut codes = m.codes.clone();
    let mut scales = vec![0u16; ng];
    for g in 0..ng {
        let t = m.group_type(g);
        let th = m.theta[g];
        if th & 0x8000 != 0 {
            let top = if t == 1 { 3u8 } else { 2u8 };
            for b in &mut codes[g * 16..g * 16 + 16] {
                let mut o = 0u8;
                for k in 0..4 {
                    let c = (*b >> (2 * k)) & 3;
                    o |= (top - c.min(top)) << (2 * k);
                }
                *b = o;
            }
        }
        scales[g] = (th & 0x7fff) | if t == 1 { U4_FLAG } else { 0 };
    }
    Ok(G2Mat { rows: m.rows, cols: m.cols, codes, scales })
}

pub fn concat_g2(ms: &[G2Mat]) -> G2Mat {
    let cols = ms[0].cols;
    let mut out = G2Mat { rows: 0, cols, codes: Vec::new(), scales: Vec::new() };
    for m in ms {
        assert_eq!(m.cols, cols);
        out.rows += m.rows;
        out.codes.extend_from_slice(&m.codes);
        out.scales.extend_from_slice(&m.scales);
    }
    out
}
pub fn concat_q8(ms: &[&trit::Q8]) -> trit::Q8 {
    let cols = ms[0].cols;
    let rows = ms.iter().map(|m| m.rows).sum();
    trit::Q8::new(rows, cols, ms.iter().flat_map(|m| m.w.iter().copied()).collect(), ms.iter().flat_map(|m| m.d.iter().copied()).collect())
}
pub fn concat_q4(ms: &[&trit::head::Q4]) -> trit::head::Q4 {
    let cols = ms[0].cols;
    let rows = ms.iter().map(|m| m.rows).sum();
    trit::head::Q4::new(rows, cols, ms.iter().flat_map(|m| m.qs.iter().copied()).collect(), ms.iter().flat_map(|m| m.d.iter().copied()).collect(), None)
}

/// Host-side weights of a fused group of linears (same input), in a GPU format.
pub enum HostLin {
    G2(G2Mat),
    Q8(trit::Q8),
    Q4(trit::head::Q4),
}
pub fn fuse(ws: &[&Linear]) -> Result<HostLin, String> {
    match &ws[0].kind {
        LinKind::Mixed2(_) => {
            let mut v = Vec::new();
            for w in ws {
                match &w.kind {
                    LinKind::Mixed2(m) => v.push(g2_from_mixed(m)?),
                    _ => return Err(format!("{}: mixed formats in a fused group", w.name)),
                }
            }
            Ok(HostLin::G2(if v.len() == 1 { v.pop().unwrap() } else { concat_g2(&v) }))
        }
        LinKind::Q8(_) => {
            let v: Result<Vec<&trit::Q8>, String> = ws.iter().map(|w| if let LinKind::Q8(m) = &w.kind { Ok(m) } else { Err(format!("{}: mixed formats", w.name)) }).collect();
            Ok(HostLin::Q8(concat_q8(&v?)))
        }
        LinKind::Q4(_) => {
            let v: Result<Vec<&trit::head::Q4>, String> = ws.iter().map(|w| if let LinKind::Q4(m) = &w.kind { Ok(m) } else { Err(format!("{}: mixed formats", w.name)) }).collect();
            let v = v?;
            if v.iter().any(|m| m.m.is_some()) {
                return Err("asymmetric Q4 not supported on the GPU".into());
            }
            Ok(HostLin::Q4(concat_q4(&v)))
        }
        LinKind::Qat(_) => Err(format!("{}: QAT linears are not fused", ws[0].name)),
        LinKind::F32(_) => Err(format!("{}: f32 linears are not supported by the GPU backends", ws[0].name)),
    }
}

/// The +-1 signs of a HadDown (its fields are private): transform(e_0) = s / sqrt(6144) since H12 row 0 and
/// H512 row 0 are all ones.
pub fn had_signs(h: &trit::had::HadDown) -> Vec<i8> {
    let mut u = vec![0f32; 6144];
    u[0] = 1.0;
    h.transform_scalar(&mut u);
    u.iter().map(|&v| if v < 0.0 { -1 } else { 1 }).collect()
}

/// cos/sin tables for positions pos0..pos0+n (n x hd/2 each), f64 angles as trit::model::rope_table.
pub fn rope_tables(pos0: usize, n: usize, hd: usize, base: f64) -> (Vec<f32>, Vec<f32>) {
    let h = hd / 2;
    let (mut c, mut s) = (vec![0f32; n * h], vec![0f32; n * h]);
    for t in 0..n {
        trit::model::rope_table(pos0 + t, hd, base, &mut c[t * h..(t + 1) * h], &mut s[t * h..(t + 1) * h]);
    }
    (c, s)
}

/// CUDA device used by the engine: $TRIT_GPU_DEVICE (set by `trit-gpu --gpus N`), default 0.
/// TODO(multi-GPU): the engine drives ONE device. Layer-split across GPUs would need per-device Cuda contexts,
/// a KV cache per device and a hidden-state hand-off between layer ranges; not done (the target model, Gemma E2B,
/// fits 4 GB). `--gpus a,b` currently just picks the first listed device.
pub fn gpu_ordinal() -> usize {
    std::env::var("TRIT_GPU_DEVICE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

/// (free, total) VRAM in bytes of the CUDA device, if one is usable.
pub fn vram_info() -> Option<(usize, usize)> {
    #[cfg(feature = "cuda")]
    {
        if !crate::cuda::available() {
            return None;
        }
        return std::panic::catch_unwind(|| cudarc::driver::CudaContext::new(gpu_ordinal()).ok().and_then(|c| c.mem_get_info().ok())).ok().flatten();
    }
    #[allow(unreachable_code)]
    None
}

/// Number of CUDA devices (0 if none / no driver).
pub fn gpu_count() -> usize {
    #[cfg(feature = "cuda")]
    {
        return std::panic::catch_unwind(|| cudarc::driver::CudaContext::device_count().map(|n| n as usize).unwrap_or(0)).unwrap_or(0);
    }
    #[allow(unreachable_code)]
    0
}

/// Prompt-processing chunk (tokens per forward) from the free VRAM: the per-token device scratch is small, but
/// on tight cards a smaller chunk keeps the activation buffers from competing with the weights.
pub fn auto_batch(free_vram_bytes: usize) -> usize {
    match free_vram_bytes >> 20 {
        0 => 64, // unknown
        // one token of prompt batch per 32 MB free (activations are ~0.5 MB per token, logits 1 MB at 262k vocab;
        // the rest is left to the KV cache), rounded down to a power of two
        m => 1 << (m / 32).clamp(8, 512).ilog2(),
    }
}

/// auto_batch for a model, from the free VRAM before its weights are uploaded. The gemma4 CUDA engine needs about
/// 0.35 MB of device scratch per prompt token and keeps an fp16 KV cache, and its kernels run much better on wider
/// batches, so it takes one token per 8 MB free (at least 64); other models: auto_batch.
pub fn auto_batch_for(m: &trit::model::Model, free_vram_bytes: usize) -> usize {
    let f = free_vram_bytes.saturating_sub(m.body_bytes());
    match f >> 20 {
        mb if mb > 0 && m.g4.is_some() => 1 << (mb / 8).clamp(64, 512).ilog2(),
        _ => auto_batch(f),
    }
}

/// Backend by name: "cuda" | "wgpu" | "cpu" | "auto" (CUDA if an NVIDIA device works, else wgpu, else CPU).
/// `threads` is used by the CPU backend only.
pub fn make_backend(which: &str, threads: usize) -> Result<Box<dyn Backend>, String> {
    let w = which.to_ascii_lowercase();
    if w == "cpu" {
        return Ok(Box::new(trit::cpu::CpuBackend::new(threads)));
    }
    #[cfg(feature = "cuda")]
    if w == "cuda" || (w == "auto" && crate::cuda::available()) {
        match crate::cuda_engine::CudaEngine::with_threads(threads) {
            Ok(e) => return Ok(Box::new(e)),
            Err(e) if w == "cuda" => return Err(e),
            Err(e) => eprintln!("[backend] CUDA unavailable ({e}), trying wgpu"),
        }
    }
    #[cfg(feature = "wgpu")]
    if w == "wgpu" || w == "auto" {
        match crate::wg_engine::WgEngine::new() {
            Ok(e) => return Ok(Box::new(e)),
            Err(e) if w == "wgpu" => return Err(e),
            Err(e) => eprintln!("[backend] wgpu unavailable ({e}), using CPU"),
        }
    }
    if w == "auto" {
        return Ok(Box::new(trit::cpu::CpuBackend::new(threads)));
    }
    Err(format!("backend {which:?} not available (built features or no device)"))
}

/// `make_backend` for a specific model: gemma4 models have no wgpu path yet, so "wgpu" falls back to the CPU
/// (with a notice) and "auto" means CUDA -> CPU for them.
pub fn make_backend_for(which: &str, threads: usize, m: &trit::model::Model) -> Result<Box<dyn Backend>, String> {
    let w = which.to_ascii_lowercase();
    if m.g4.is_some() {
        if w == "wgpu" {
            eprintln!("[backend] wgpu has no gemma4 forward yet: using the CPU (use --backend cuda on NVIDIA GPUs)");
            return Ok(Box::new(trit::cpu::CpuBackend::new(threads)));
        }
        if w == "auto" {
            #[cfg(feature = "cuda")]
            if crate::cuda::available() {
                match crate::cuda_engine::CudaEngine::with_threads(threads) {
                    Ok(e) => return Ok(Box::new(e)),
                    Err(e) => eprintln!(
                        "\n!!! WARNING: the NVIDIA GPU is NOT being used, running on the CPU (many times slower) !!!\n!!! reason: {e}\n"
                    ),
                }
            }
            if !crate::cuda::available() {
                eprintln!("[backend] no NVIDIA GPU found: running on the CPU (many times slower)");
            }
            return Ok(Box::new(trit::cpu::CpuBackend::new(threads)));
        }
    }
    make_backend(which, threads)
}
