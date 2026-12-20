//! CUDA backend: driver API (nvcuda.dll, ships with the NVIDIA driver) + NVRTC (nvrtc64_120_0.dll from the pip
//! package nvidia-cuda-nvrtc-cu12) via cudarc's dynamic loading. Kernels: src/cuda/kernels.cu, compiled at startup
//! for the device's compute capability. No CUDA toolkit needed.

use crate::format::G2Mat;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

pub type Res<T> = Result<T, String>;
fn e<E: std::fmt::Debug>(x: E) -> String {
    format!("{x:?}")
}

const SRC: &str = concat!(include_str!("kernels.cu"), include_str!("g4.cu"), include_str!("qat.cu"), include_str!("mtp.cu"));

/// Make nvrtc64_*.dll findable: $TRIT_NVRTC_DIR, then the pip package locations, then PATH as is.
fn setup_nvrtc_path() {
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    if let Some(d) = std::env::var_os("TRIT_NVRTC_DIR") {
        cands.push(d.into());
    }
    // a `nvrtc` folder next to the program or in one of its parent folders (made by setup.ps1)
    if let Ok(exe) = std::env::current_exe() {
        cands.extend(exe.ancestors().skip(1).take(4).map(|p| p.join("nvrtc")));
    }
    let mut roots = Vec::new();
    if let Some(a) = std::env::var_os("APPDATA") {
        roots.push(std::path::PathBuf::from(a).join("Python"));
    }
    if let Some(l) = std::env::var_os("LOCALAPPDATA") {
        roots.push(std::path::PathBuf::from(l).join("Programs").join("Python"));
    }
    for r in roots {
        if let Ok(rd) = std::fs::read_dir(&r) {
            for ent in rd.flatten() {
                for sub in [&["site-packages"][..], &["Lib", "site-packages"][..]] {
                    let mut p = ent.path();
                    for s in sub {
                        p = p.join(s);
                    }
                    cands.push(p.join("nvidia").join("cuda_nvrtc").join("bin"));
                }
            }
        }
    }
    for c in cands {
        if c.join("nvrtc64_120_0.dll").exists() || std::fs::read_dir(&c).map(|mut d| d.any(|f| f.map(|f| f.file_name().to_string_lossy().starts_with("nvrtc64_")).unwrap_or(false))).unwrap_or(false) {
            let path = std::env::var_os("PATH").unwrap_or_default();
            let mut v: Vec<std::path::PathBuf> = std::env::split_paths(&path).collect();
            if !v.contains(&c) {
                v.insert(0, c);
                // SAFETY: called once during backend construction before other threads read PATH
                unsafe { std::env::set_var("PATH", std::env::join_paths(v).unwrap()) };
            }
            return;
        }
    }
}

/// Is an NVIDIA CUDA device usable? (driver loads and reports >= 1 device). Never panics.
pub fn available() -> bool {
    std::panic::catch_unwind(|| CudaContext::device_count().map(|n| n > 0).unwrap_or(false)).unwrap_or(false)
}

pub struct Kernels {
    pub quant_act: CudaFunction,
    pub g2_mv: [CudaFunction; 3],
    /// [n8_m1, n16_m1, n8_m2, n16_m2]
    pub g2_mma: [CudaFunction; 4],
    pub g2_batch_dp4a: CudaFunction,
    pub q8_mv: CudaFunction,
    pub q4_mv: CudaFunction,
    pub q4_mma_n8: CudaFunction,
    pub q4_mma_n16: CudaFunction,
    pub small_op: CudaFunction,
    pub topk_round: CudaFunction,
    pub chunk_max: CudaFunction,
    pub topk_select: CudaFunction,
    pub rescore_q8: CudaFunction,
    pub hadamard: CudaFunction,
    pub add_rmsnorm_quant: CudaFunction,
    pub qk_rope_kv: CudaFunction,
    pub attention: CudaFunction,
    pub swiglu_quant: CudaFunction,
    pub q8_mm8: CudaFunction,
    pub prep: CudaFunction,
    pub norm: CudaFunction,
    pub norm_add: CudaFunction,
    pub head_norm: CudaFunction,
    pub attn: CudaFunction,
    /// g4_attn on the fp16 cache
    pub attn_h: CudaFunction,
    /// Tensor Core attention on the fp16 cache: [hd 128, 256, 512] x [1, 2 m-tiles] x [one buffer, two]
    pub fattn: [CudaFunction; 12],
    pub fattn_comb: CudaFunction,
    /// the same with the position in device memory (decode, CUDA graphs): [hd 128, 256, 512] x [one buffer, two], and its merge
    pub fattn_dev: [CudaFunction; 6],
    pub fattn_comb_dev: CudaFunction,
    /// multi-token-prediction drafter (mtp.cu)
    pub mtp_matvec: CudaFunction,
    pub mtp_topk: CudaFunction,
    pub mtp_cand: CudaFunction,
    pub mtp_argmax: CudaFunction,
    pub head_norm_pos: CudaFunction,
    /// attention without Tensor Cores (same blocks and chunks as fattn): hd 128, 256, 512 x [shared-memory tiles, direct (one tile of rows)]
    pub attn_t: [CudaFunction; 6],
    /// batched dp4a QAT product (no Tensor Cores): int2 / int4 / int8, 8 tokens per weight read
    pub qat_bmv: [CudaFunction; 3],
    pub ple_finish: CudaFunction,
    pub span_attn: CudaFunction,
    pub fattn64: CudaFunction,
    pub eg2_h16: CudaFunction,
    pub span_attn_t64: CudaFunction,
    pub eg2_op: CudaFunction,
    pub eg2_glu: CudaFunction,
    pub eg2_dconv: CudaFunction,
    pub eg2_rope2d: CudaFunction,
    pub eg2_aattn: CudaFunction,
    pub eg2_conv: CudaFunction,
    pub softcap: CudaFunction,
    pub gelu_mul: CudaFunction,
    pub f32_mm: CudaFunction,
    pub scatter: CudaFunction,
    pub qat_quant: CudaFunction,
    /// [int2, int4, int8]
    pub qat_mv: [CudaFunction; 3],
    /// candidate decode kernels (qat_mvx*), same arguments; grid rows / QAT_MV_X_ROWS
    pub qat_mv_x: [CudaFunction; 3],
    /// 2 to 8 tokens: [bits 2, 4, 8] x [T = 2, 4, 8] x [1, 2 groups per lane per step]
    pub qat_mvn: [CudaFunction; 18],
    /// batched Tensor Core: int2 / int4 / int8 for up to 8, 16, 32, 64 tokens per block
    pub qat_mma: [CudaFunction; 12],
    /// tiled Tensor Core GEMM for 64+ tokens: int2 / int4 / int8
    pub qat_gemm: [CudaFunction; 3],
    pub qat_head_q: CudaFunction,
    pub qat_head: CudaFunction,
}

/// warps that share the keys of one attention query. Fixed, so that a token's result does not depend on the size of
/// the batch it was computed in (float summation order), and decode, with few queries, still has parallel work
pub const ATTN_SPLIT: usize = 8;

/// rows per block of the candidate decode kernels (qat_mvx*)
pub const QAT_MV_X_ROWS: usize = 32;

pub struct Cuda {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub module: Arc<CudaModule>,
    pub k: Kernels,
    pub name: String,
    pub cc: (i32, i32),
    pub sms: i32,
    /// Tensor Core INT8 mma.sync available (sm_80+)
    pub tensor_cores: bool,
    /// m-tiles (16 rows) per block of the ternary mma kernel: 0 = auto (2 if rows >= 4096), else 1 or 2
    pub mma_mt: usize,
    /// largest dynamic shared memory a block may use (opt-in limit)
    pub smem_optin: usize,
}

/// Ternary/u4 G2 matrix on the device.
pub struct CuG2 {
    pub rows: usize,
    pub cols: usize,
    pub codes: CudaSlice<u8>,
    pub scales: CudaSlice<u16>,
}
impl CuG2 {
    pub fn nbytes(&self) -> usize {
        self.rows * self.cols / 4 + self.rows * self.cols / 64 * 2
    }
}
pub struct CuQ8 {
    pub rows: usize,
    pub cols: usize,
    pub w: CudaSlice<i8>,
    pub d: CudaSlice<f32>,
}
pub struct CuQ4 {
    pub rows: usize,
    pub cols: usize,
    pub qs: CudaSlice<u8>,
    pub d: CudaSlice<u16>,
}
/// Quantized activations for up to `cap_tok` tokens of `cols`.
pub struct CuAct {
    pub cols: usize,
    pub gs: usize,
    pub ntok: usize,
    pub xq: CudaSlice<i8>,
    pub sx: CudaSlice<f32>,
    pub sumq: CudaSlice<i32>,
    /// {s, s*sumq} per (group, token) at [g * tpad + tok] for the Tensor Core kernels
    pub meta: CudaSlice<f32>,
    pub tpad: usize,
}
pub struct CuHad {
    pub ss: CudaSlice<f32>,
}
/// Scratch for the two-stage head.
pub struct CuTopk {
    pub cap_tok: usize,
    pub cmax: CudaSlice<f32>,
    pub sel_i: CudaSlice<i32>,
    pub sel_v: CudaSlice<f32>,
    pub v1: CudaSlice<f32>,
    pub i1: CudaSlice<i32>,
    pub v2: CudaSlice<f32>,
    pub i2: CudaSlice<i32>,
    pub out_i: CudaSlice<i32>,
    pub out_v: CudaSlice<f32>,
}

/// Which kernel runs a batched (ntok > 1) ternary product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchPath {
    /// Tensor Core INT8 mma.sync (default on sm_80+)
    Mma,
    /// CUDA-core dp4a, one weight read for all tokens
    Dp4a,
    /// ntok separate matvecs (reference point for k-scaling)
    Loop,
}

pub fn cfg(blocks: usize, threads: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (blocks as u32, 1, 1), block_dim: (threads as u32, 1, 1), shared_mem_bytes: 0 }
}

impl Cuda {
    pub fn new(ordinal: usize) -> Res<Cuda> {
        setup_nvrtc_path();
        let ctx = std::panic::catch_unwind(|| CudaContext::new(ordinal)).map_err(|_| "CUDA driver not loadable".to_string())?.map_err(e)?;
        unsafe { ctx.disable_event_tracking() };
        // a non-default stream: the legacy default stream cannot be captured into CUDA graphs
        let stream = ctx.new_stream().map_err(e)?;
        let name = ctx.name().map_err(e)?;
        use cudarc::driver::sys::CUdevice_attribute as A;
        let mut cc = (
            ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).map_err(e)?,
            ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).map_err(e)?,
        );
        // for testing the code paths of older cards on a newer one: TRIT_CUDA_CC=7.5 (lower than the real card only)
        if let Some((a, b)) = std::env::var("TRIT_CUDA_CC").ok().and_then(|v| v.split_once('.').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))) {
            if (a, b) < cc {
                eprintln!("[cuda] TRIT_CUDA_CC: using the code paths of compute capability {a}.{b}");
                cc = (a, b);
            }
        }
        let sms = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).map_err(e)?;
        if cc.0 < 6 || (cc.0 == 6 && cc.1 < 1) {
            return Err(format!("compute capability {}.{} < 6.1 (no dp4a)", cc.0, cc.1));
        }
        let h = trit::had::paley12();
        let h12: Vec<String> = h.iter().flatten().map(|v| v.to_string()).collect();
        let src = SRC.replace("__constant__ signed char H12[144];", &format!("__constant__ signed char H12[144] = {{{}}};", h12.join(",")))
            .replace("-INFINITY", "__int_as_float(0xff800000)");
        let compile = |target: u32| {
            let arch: &'static str = Box::leak(format!("compute_{target}").into_boxed_str());
            let opts = cudarc::nvrtc::CompileOptions { arch: Some(arch), options: vec!["-default-device".into(), "-std=c++14".into()], ..Default::default() };
            std::panic::catch_unwind(|| cudarc::nvrtc::compile_ptx_with_opts(&src, opts))
        };
        let target = (cc.0 * 10 + cc.1) as u32;
        let not_loadable = |_| "NVRTC not loadable: run setup.bat, or set TRIT_NVRTC_DIR".to_string();
        // a card newer than the installed NVRTC knows: PTX for an older one also runs on it
        let ptx = match compile(target).map_err(not_loadable)? {
            Ok(p) => p,
            Err(first) => match [120u32, 90, 89].iter().filter(|&&t| t < target).find_map(|&t| compile(t).ok()?.ok()) {
                Some(p) => p,
                None => return Err(format!("NVRTC (compute capability {}.{}): {first:?}", cc.0, cc.1)),
            },
        };
        let module = ctx.load_module(ptx).map_err(|er| {
            format!("the GPU kernels do not load on compute capability {}.{}: {er:?}. Please report this with your GPU model and driver version", cc.0, cc.1)
        })?;
        let f = |n: &str| module.load_function(n).map_err(|er| format!("{n}: {er:?}"));
        let k = Kernels {
            quant_act: f("quant_act")?,
            g2_mv: [f("g2_matvec_r1")?, f("g2_matvec_r2")?, f("g2_matvec_r4")?],
            g2_mma: [f("g2_mma_n8_m1")?, f("g2_mma_n16_m1")?, f("g2_mma_n8_m2")?, f("g2_mma_n16_m2")?],
            g2_batch_dp4a: f("g2_batch_dp4a")?,
            q8_mv: f("q8_matvec_r2")?,
            q4_mv: f("q4_matvec_r2")?,
            q4_mma_n8: f("q4_mma_n8")?,
            q4_mma_n16: f("q4_mma_n16")?,
            small_op: f("small_op")?,
            topk_round: f("topk_round")?,
            chunk_max: f("chunk_max")?,
            topk_select: f("topk_select")?,
            rescore_q8: f("rescore_q8")?,
            hadamard: f("hadamard6144")?,
            add_rmsnorm_quant: f("add_rmsnorm_quant")?,
            qk_rope_kv: f("qk_rope_kv")?,
            attention: f("attention")?,
            swiglu_quant: f("swiglu_quant")?,
            q8_mm8: f("q8_mm8")?,
            prep: f("g4_prep")?,
            norm: f("g4_norm")?,
            norm_add: f("g4_norm_add")?,
            head_norm: f("g4_head_norm")?,
            attn: f("g4_attn")?,
            attn_h: f("g4_attn_h")?,
            fattn: [f("g4_fattn128_1")?, f("g4_fattn256_1")?, f("g4_fattn512_1")?, f("g4_fattn128_2")?, f("g4_fattn256_2")?, f("g4_fattn512_2")?, f("g4_fattn128_1p")?, f("g4_fattn256_1p")?, f("g4_fattn512_1p")?, f("g4_fattn128_2p")?, f("g4_fattn256_2p")?, f("g4_fattn512_2p")?],
            fattn_comb: f("g4_fattn_comb")?,
            fattn_dev: [f("g4_fattn128_dev")?, f("g4_fattn256_dev")?, f("g4_fattn512_dev")?, f("g4_fattn128_devp")?, f("g4_fattn256_devp")?, f("g4_fattn512_devp")?],
            fattn_comb_dev: f("g4_fattn_comb_dev")?,
            mtp_matvec: f("mtp_matvec")?,
            mtp_topk: f("mtp_topk")?,
            mtp_cand: f("mtp_cand")?,
            mtp_argmax: f("mtp_argmax")?,
            head_norm_pos: f("g4_head_norm_pos")?,
            attn_t: [f("g4_attn_t128")?, f("g4_attn_t256")?, f("g4_attn_t512")?, f("g4_attn_d128")?, f("g4_attn_d256")?, f("g4_attn_d512")?],
            qat_bmv: [f("qat_bmv2")?, f("qat_bmv4")?, f("qat_bmv8")?],
            ple_finish: f("g4_ple_finish")?,
            span_attn: f("span_attn")?,
            fattn64: f("g4_fattn64_2p")?,
            eg2_h16: f("eg2_h16")?,
            span_attn_t64: f("span_attn_t64")?,
            eg2_op: f("eg2_op")?,
            eg2_glu: f("eg2_glu")?,
            eg2_dconv: f("eg2_dconv")?,
            eg2_rope2d: f("eg2_rope2d")?,
            eg2_aattn: f("eg2_aattn")?,
            eg2_conv: f("eg2_conv")?,
            softcap: f("g4_softcap")?,
            gelu_mul: f("g4_gelu_mul")?,
            f32_mm: f("g4_f32_mm")?,
            scatter: f("g4_scatter")?,
            qat_quant: f("qat_quant")?,
            qat_mv: [f("qat_mv2")?, f("qat_mv4")?, f("qat_mv8")?],
            qat_mv_x: [f("qat_mvx2")?, f("qat_mvx4")?, f("qat_mvx8")?],
            qat_mvn: [f("qat_mvn2_2_1")?, f("qat_mvn2_2_2")?, f("qat_mvn2_4_1")?, f("qat_mvn2_4_2")?, f("qat_mvn2_8_1")?, f("qat_mvn2_8_2")?, f("qat_mvn4_2_1")?, f("qat_mvn4_2_2")?, f("qat_mvn4_4_1")?, f("qat_mvn4_4_2")?, f("qat_mvn4_8_1")?, f("qat_mvn4_8_2")?, f("qat_mvn8_2_1")?, f("qat_mvn8_2_2")?, f("qat_mvn8_4_1")?, f("qat_mvn8_4_2")?, f("qat_mvn8_8_1")?, f("qat_mvn8_8_2")?],
            qat_mma: [
                f("qat_mma2_n8")?,
                f("qat_mma4_n8")?,
                f("qat_mma8_n8")?,
                f("qat_mma2_n16")?,
                f("qat_mma4_n16")?,
                f("qat_mma8_n16")?,
                f("qat_mma2_n32")?,
                f("qat_mma4_n32")?,
                f("qat_mma8_n32")?,
                f("qat_mma2_n64")?,
                f("qat_mma4_n64")?,
                f("qat_mma8_n64")?,
            ],
            qat_gemm: [f("qat_gemm2")?, f("qat_gemm4")?, f("qat_gemm8")?],
            qat_head_q: f("qat_head_q")?,
            qat_head: f("qat_head")?,
        };
        let mut smem_optin = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN).map_err(e)? as usize;
        for f in k.fattn.iter().chain(&k.fattn_dev) {
            // (no static shared memory in these kernels: the whole opt-in limit is available dynamically)
            if f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_optin as i32).is_err() {
                smem_optin = 48 << 10;
            }
        }
        Ok(Cuda { ctx, stream, module, k, name, cc, sms, tensor_cores: cc.0 >= 8, mma_mt: 0, smem_optin })
    }

    pub fn sync(&self) -> Res<()> {
        self.stream.synchronize().map_err(e)
    }
    pub fn mem_info(&self) -> (usize, usize) {
        self.ctx.mem_get_info().unwrap_or((0, 0))
    }

    // ----------------------------------------------------------------------------------------- uploads
    pub fn upload<T: cudarc::driver::DeviceRepr>(&self, v: &[T]) -> Res<CudaSlice<T>> {
        self.stream.clone_htod(v).map_err(e)
    }
    pub fn zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(&self, n: usize) -> Res<CudaSlice<T>> {
        self.stream.alloc_zeros(n.max(1)).map_err(e)
    }
    pub fn download<T: cudarc::driver::DeviceRepr + Default + Clone>(&self, s: &CudaSlice<T>) -> Res<Vec<T>> {
        self.stream.clone_dtoh(s).map_err(e)
    }
    pub fn upload_g2(&self, m: &G2Mat) -> Res<CuG2> {
        Ok(CuG2 { rows: m.rows, cols: m.cols, codes: self.upload(&m.codes)?, scales: self.upload(&m.scales)? })
    }
    pub fn upload_q8(&self, m: &trit::Q8) -> Res<CuQ8> {
        Ok(CuQ8 { rows: m.rows, cols: m.cols, w: self.upload(&m.w)?, d: self.upload(&m.d)? })
    }
    pub fn upload_q4(&self, m: &trit::head::Q4) -> Res<CuQ4> {
        assert!(m.m.is_none(), "only symmetric Q4_0 is supported on the GPU");
        Ok(CuQ4 { rows: m.rows, cols: m.cols, qs: self.upload(&m.qs)?, d: self.upload(&m.d)? })
    }
    pub fn upload_had(&self, signs: &[i8]) -> Res<CuHad> {
        assert_eq!(signs.len(), 6144);
        let sc = 1.0 / (6144f64).sqrt();
        let ss: Vec<f32> = signs.iter().map(|&v| (v as f64 * sc) as f32).collect();
        Ok(CuHad { ss: self.upload(&ss)? })
    }
    pub fn alloc_act(&self, cols: usize, gs: usize, cap_tok: usize) -> Res<CuAct> {
        Ok(CuAct {
            cols,
            gs,
            ntok: 0,
            xq: self.zeros(cols * cap_tok)?,
            sx: self.zeros(cols / gs * cap_tok)?,
            sumq: self.zeros(cols / gs * cap_tok)?,
            meta: self.zeros(cols / gs * cap_tok.next_multiple_of(16) * 2)?,
            tpad: cap_tok.next_multiple_of(16),
        })
    }
    pub fn alloc_topk(&self, rows: usize, cap_tok: usize) -> Res<CuTopk> {
        let n1 = rows.div_ceil(1024) * 64 * cap_tok;
        let n2 = (rows.div_ceil(1024) * 64).div_ceil(1024) * 64 * cap_tok;
        assert!(rows.div_ceil(64) <= 4096, "topk_select handles <= 262144 rows");
        Ok(CuTopk {
            cap_tok,
            cmax: self.zeros(rows.div_ceil(64) * cap_tok)?,
            sel_i: self.zeros(64 * cap_tok)?,
            sel_v: self.zeros(64 * cap_tok)?,
            v1: self.zeros(n1)?,
            i1: self.zeros(n1)?,
            v2: self.zeros(n2)?,
            i2: self.zeros(n2)?,
            out_i: self.zeros(64 * cap_tok)?,
            out_v: self.zeros(64 * cap_tok)?,
        })
    }

    // ----------------------------------------------------------------------------------------- kernels
    /// Quantize ntok tokens of x (ntok x cols f32 on device). perm = P16 layout for the ternary kernels.
    pub fn quantize(&self, x: &CudaSlice<f32>, ntok: usize, a: &mut CuAct, perm: bool) -> Res<()> {
        let n = ntok * a.cols;
        assert!(x.len() >= n && a.xq.len() >= n);
        let ng = n / a.gs;
        let (n_i, gs_i, p_i, ngt, tpad) = (n as i32, a.gs as i32, perm as i32, (a.cols / a.gs) as i32, a.tpad as i32);
        let mut b = self.stream.launch_builder(&self.k.quant_act);
        b.arg(x).arg(&n_i).arg(&gs_i).arg(&p_i).arg(&mut a.xq).arg(&mut a.sx).arg(&mut a.sumq);
        b.arg(&mut a.meta).arg(&ngt).arg(&tpad);
        unsafe { b.launch(cfg(ng.div_ceil(8), 256)) }.map(|_| ()).map_err(e)?;
        a.ntok = ntok;
        Ok(())
    }

    /// y (rows) = W x for the first token of `a` (decode path, dp4a). rows_per_warp in {1,2,4}.
    pub fn matvec(&self, m: &CuG2, a: &CuAct, y: &mut CudaSlice<f32>, rows_per_warp: usize) -> Res<()> {
        assert_eq!(a.cols, m.cols);
        assert_eq!(a.gs, 64);
        let (ri, f) = match rows_per_warp {
            1 => (1, &self.k.g2_mv[0]),
            2 => (2, &self.k.g2_mv[1]),
            _ => (4, &self.k.g2_mv[2]),
        };
        let warps = m.rows.div_ceil(ri);
        let (r, c) = (m.rows as i32, m.cols as i32);
        let mut b = self.stream.launch_builder(f);
        b.arg(&m.codes).arg(&m.scales).arg(&r).arg(&c).arg(&a.xq).arg(&a.sx).arg(&a.sumq).arg(y);
        unsafe { b.launch(cfg(warps.div_ceil(8), 256)) }.map(|_| ()).map_err(e)
    }

    /// The decode kernel for a QAT matrix of `bits` and `cols`: qat_mvx4 (two 64-weight groups per lane per step, 94% of
    /// the memory bandwidth on E4B's matrices) for int4 with at least 32 groups per row, else qat_mv (the same integers,
    /// bit for bit; the wider kernel leaves lanes idle on narrow rows and was not faster on int2).
    pub fn qat_mv_best(&self, bits: usize, cols: usize) -> &CudaFunction {
        match bits {
            4 if cols / 64 >= 32 => &self.k.qat_mv_x[1],
            2 => &self.k.qat_mv[0],
            4 => &self.k.qat_mv[1],
            _ => &self.k.qat_mv[2],
        }
    }

    /// The product of a QAT matrix with `n` tokens, with the kernel the Gemma engine picks for that batch size (decode
    /// matvec, dp4a batch, Tensor Core tiles or the tiled GEMM): y (n x rows).
    #[allow(clippy::too_many_arguments)]
    pub fn qat_matmul_n(&self, bits: usize, w: &CudaSlice<u8>, scale: &CudaSlice<f32>, rows: usize, cols: usize, xq: &CudaSlice<i8>, s_in: f32, s_out: f32, n: usize, y: &mut CudaSlice<f32>) -> Res<()> {
        let bi = match bits {
            2 => 0,
            4 => 1,
            _ => 2,
        };
        let small = self.qat_small_batch(n, rows);
        let mma = self.tensor_cores && n >= 4 && !small;
        let bmv = !mma && n > 1 && !small;
        let nti = [8, 16, 32].iter().filter(|&&c| n > c).count();
        let tiled = mma && n >= 64 && cols % 64 == 0 && rows.div_ceil(64) * n.div_ceil(64) >= 2 * self.sms.max(1) as usize;
        let kern = if small { self.qat_mvn_kernel(bits, cols, n) } else if tiled { &self.k.qat_gemm[bi] } else if mma { &self.k.qat_mma[bi + 3 * nti] } else if bmv { &self.k.qat_bmv[bi] } else { self.qat_mv_best(bits, cols) };
        let (r, c, nt) = (rows as i32, cols as i32, n as i32);
        let mut b = self.stream.launch_builder(kern);
        b.arg(w).arg(scale).arg(&r).arg(&c).arg(xq).arg(&s_in).arg(&s_out);
        if mma || bmv || small {
            b.arg(&nt);
        }
        b.arg(y);
        let grid = if small { (rows.div_ceil(32), 1) } else if tiled { (rows.div_ceil(64), n.div_ceil(64)) } else if mma { (rows.div_ceil(32), n.div_ceil(8 << nti)) } else if bmv { (rows.div_ceil(32), n.div_ceil(16)) } else { (rows.div_ceil(32), n) };
        let lc = LaunchConfig { grid_dim: (grid.0 as u32, grid.1 as u32, 1), block_dim: (if mma { 128 } else { 256 }, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(lc) }.map(|_| ()).map_err(e)
    }

    /// Whether a QAT product of `n` tokens with a matrix of `rows` runs on qat_mvn (2 to 8 tokens): not where the Tensor Core
    /// kernel is faster, which is 4 or more tokens on a matrix of 4096 rows or more (it has too few blocks for fewer rows).
    pub fn qat_small_batch(&self, n: usize, rows: usize) -> bool {
        (2..=8).contains(&n) && !(self.tensor_cores && n >= 4 && rows >= 4096)
    }

    /// The kernel for a QAT matrix times 2 to 8 tokens (see qat_mvn in qat.cu).
    pub fn qat_mvn_kernel(&self, bits: usize, cols: usize, n: usize) -> &CudaFunction {
        let bi = match bits {
            2 => 0,
            4 => 1,
            _ => 2,
        };
        let ti = match n {
            0..=2 => 0,
            3..=4 => 1,
            _ => 2,
        };
        // two groups per lane per step when a row has enough of them for all 32 lanes (as qat_mv_best)
        let ui = (cols / 64 >= 32) as usize;
        &self.k.qat_mvn[(bi * 3 + ti) * 2 + ui]
    }

    /// Decode product of a QAT matrix (one token): y (rows) = scale * (W xq), the kernel the Gemma engine runs for every
    /// int2 / int4 / int8 linear. `w` and `xq` in the checkpoint's byte layout (see qat.cu); `variant` 0 = qat_mv.
    #[allow(clippy::too_many_arguments)]
    pub fn qat_matvec(&self, variant: usize, bits: usize, w: &CudaSlice<u8>, scale: &CudaSlice<f32>, rows: usize, cols: usize, xq: &CudaSlice<i8>, s_in: f32, s_out: f32, y: &mut CudaSlice<f32>) -> Res<()> {
        let bi = match bits {
            2 => 0,
            4 => 1,
            _ => 2,
        };
        let f = if variant == 0 { &self.k.qat_mv[bi] } else { self.qat_mv_best(bits, cols) };
        let (r, c) = (rows as i32, cols as i32);
        let mut b = self.stream.launch_builder(f);
        b.arg(w).arg(scale).arg(&r).arg(&c).arg(xq).arg(&s_in).arg(&s_out).arg(y);
        let grid = rows.div_ceil(QAT_MV_X_ROWS);
        unsafe { b.launch(LaunchConfig { grid_dim: (grid as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map(|_| ()).map_err(e)
    }

    /// Y (ntok x rows) = X W^T for all a.ntok tokens.
    pub fn matmul(&self, m: &CuG2, a: &CuAct, y: &mut CudaSlice<f32>, path: BatchPath) -> Res<()> {
        assert_eq!(a.cols, m.cols);
        let ntok = a.ntok;
        assert!(y.len() >= ntok * m.rows);
        let (r, c, nt) = (m.rows as i32, m.cols as i32, ntok as i32);
        let path = if path == BatchPath::Mma && !self.tensor_cores { BatchPath::Dp4a } else { path };
        match path {
            BatchPath::Mma => {
                let mt = match self.mma_mt {
                    0 => if m.rows >= 4096 { 2 } else { 1 },
                    x => x.clamp(1, 2),
                };
                let f = &self.k.g2_mma[(mt - 1) * 2 + (ntok > 8) as usize];
                let tpad = a.tpad as i32;
                let mut b = self.stream.launch_builder(f);
                b.arg(&m.codes).arg(&m.scales).arg(&r).arg(&c).arg(&a.xq).arg(&a.meta).arg(&tpad).arg(&nt).arg(y);
                let lc = LaunchConfig { grid_dim: (m.rows.div_ceil(16 * mt) as u32, ntok.div_ceil(16) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                unsafe { b.launch(lc) }.map(|_| ()).map_err(e)
            }
            BatchPath::Dp4a => {
                for t0 in (0..ntok).step_by(16) {
                    let n = (ntok - t0).min(16) as i32;
                    let xq = a.xq.slice(t0 * a.cols..);
                    let sx = a.sx.slice(t0 * a.cols / 64..);
                    let sq = a.sumq.slice(t0 * a.cols / 64..);
                    let mut yv = y.slice_mut(t0 * m.rows..);
                    let mut b = self.stream.launch_builder(&self.k.g2_batch_dp4a);
                    b.arg(&m.codes).arg(&m.scales).arg(&r).arg(&c).arg(&xq).arg(&sx).arg(&sq).arg(&n).arg(&mut yv);
                    unsafe { b.launch(cfg(m.rows.div_ceil(8), 256)) }.map(|_| ()).map_err(e)?;
                }
                Ok(())
            }
            BatchPath::Loop => {
                for t in 0..ntok {
                    let xq = a.xq.slice(t * a.cols..);
                    let sx = a.sx.slice(t * a.cols / 64..);
                    let sq = a.sumq.slice(t * a.cols / 64..);
                    let mut yv = y.slice_mut(t * m.rows..);
                    let mut b = self.stream.launch_builder(&self.k.g2_mv[1]);
                    b.arg(&m.codes).arg(&m.scales).arg(&r).arg(&c).arg(&xq).arg(&sx).arg(&sq).arg(&mut yv);
                    unsafe { b.launch(cfg(m.rows.div_ceil(2).div_ceil(8), 256)) }.map(|_| ()).map_err(e)?;
                }
                Ok(())
            }
        }
    }

    /// Q8 head matvec; `a` must be quantized with gs = 32, natural order.
    pub fn q8_matvec(&self, m: &CuQ8, a: &CuAct, y: &mut CudaSlice<f32>) -> Res<()> {
        assert!(a.gs == 32 && a.cols == m.cols);
        let (r, c) = (m.rows as i32, m.cols as i32);
        let mut b = self.stream.launch_builder(&self.k.q8_mv);
        b.arg(&m.w).arg(&m.d).arg(&r).arg(&c).arg(&a.xq).arg(&a.sx).arg(y);
        unsafe { b.launch(cfg(m.rows.div_ceil(2).div_ceil(8), 256)) }.map(|_| ()).map_err(e)
    }
    /// Q4_0 head matvec; `a` must be quantized with gs = 32, natural order.
    pub fn q4_matvec(&self, m: &CuQ4, a: &CuAct, y: &mut CudaSlice<f32>) -> Res<()> {
        assert!(a.gs == 32 && a.cols == m.cols);
        let (r, c) = (m.rows as i32, m.cols as i32);
        let mut b = self.stream.launch_builder(&self.k.q4_mv);
        b.arg(&m.qs).arg(&m.d).arg(&r).arg(&c).arg(&a.xq).arg(&a.sx).arg(&a.sumq).arg(y);
        unsafe { b.launch(cfg(m.rows.div_ceil(2).div_ceil(8), 256)) }.map(|_| ()).map_err(e)
    }

    /// Batched Q4_0 screen for a.ntok tokens (Tensor Cores; falls back to per-token matvec without them).
    /// y: ntok x rows.
    pub fn q4_matmul(&self, m: &CuQ4, a: &CuAct, y: &mut CudaSlice<f32>) -> Res<()> {
        assert!(a.gs == 32 && a.cols == m.cols);
        let ntok = a.ntok;
        if ntok == 1 {
            return self.q4_matvec(m, a, y);
        }
        let (r, c, nt) = (m.rows as i32, m.cols as i32, ntok as i32);
        if !self.tensor_cores {
            for t in 0..ntok {
                let xq = a.xq.slice(t * a.cols..);
                let sx = a.sx.slice(t * a.cols / 32..);
                let sq = a.sumq.slice(t * a.cols / 32..);
                let mut yv = y.slice_mut(t * m.rows..);
                let mut b = self.stream.launch_builder(&self.k.q4_mv);
                b.arg(&m.qs).arg(&m.d).arg(&r).arg(&c).arg(&xq).arg(&sx).arg(&sq).arg(&mut yv);
                unsafe { b.launch(cfg(m.rows.div_ceil(2).div_ceil(8), 256)) }.map(|_| ()).map_err(e)?;
            }
            return Ok(());
        }
        let f = if ntok <= 8 { &self.k.q4_mma_n8 } else { &self.k.q4_mma_n16 };
        let tpad = a.tpad as i32;
        let mut b = self.stream.launch_builder(f);
        b.arg(&m.qs).arg(&m.d).arg(&r).arg(&c).arg(&a.xq).arg(&a.meta).arg(&tpad).arg(&nt).arg(y);
        let lc = LaunchConfig { grid_dim: (m.rows.div_ceil(32) as u32, ntok.div_ceil(16) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(lc) }.map(|_| ()).map_err(e)
    }

    /// Two-stage head for a.ntok tokens: Q4 screen of all rows into y (ntok x rows), top-64 per token on the GPU,
    /// Q8 rescoring of those rows (written into y). Leaves per token the 64 indices sorted by rescored logit in
    /// t.out_i[tok*64..] (async; `topk_result` reads them). `a` = gs-32 natural-order activation.
    pub fn head_two_stage(&self, q4: &CuQ4, q8: &CuQ8, a: &CuAct, y: &mut CudaSlice<f32>, t: &mut CuTopk, k: usize) -> Res<()> {
        assert!(k >= 1 && k <= 64);
        assert!(a.ntok <= t.cap_tok);
        self.q4_matmul(q4, a, y)?;
        self.topk_fast(y, q4.rows, a.ntok, t)?;
        let (k_i, c, cs, rows) = (k as i32, q8.cols as i32, 64i32, q8.rows as i32);
        let mut b = self.stream.launch_builder(&self.k.rescore_q8);
        b.arg(&t.sel_i).arg(&k_i).arg(&q8.w).arg(&q8.d).arg(&c).arg(&a.xq).arg(&a.sx).arg(y).arg(&mut t.out_i).arg(&mut t.out_v).arg(&cs).arg(&rows);
        unsafe { b.launch(cfg(a.ntok, 256)) }.map(|_| ()).map_err(e)
    }
    /// Per token top-64 of y[tok*n..tok*n+n] (chunk-max threshold, 2 kernels) -> t.sel_i / t.sel_v [tok*64..].
    pub fn topk_fast(&self, y: &CudaSlice<f32>, n: usize, ntok: usize, t: &mut CuTopk) -> Res<()> {
        let nch = n.div_ceil(64);
        let (ni, nc) = (n as i32, nch as i32);
        let mut b = self.stream.launch_builder(&self.k.chunk_max);
        b.arg(y).arg(&ni).arg(&mut t.cmax).arg(&nc);
        let lc = LaunchConfig { grid_dim: (nch.div_ceil(8) as u32, ntok as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(lc) }.map(|_| ()).map_err(e)?;
        let mut b = self.stream.launch_builder(&self.k.topk_select);
        b.arg(y).arg(&ni).arg(&t.cmax).arg(&nc).arg(&mut t.sel_i).arg(&mut t.sel_v);
        unsafe { b.launch(cfg(ntok, 1024)) }.map(|_| ()).map_err(e)
    }
    /// (older multi-round bitonic variant, kept for comparison) Per token top-64 of y[tok*n..tok*n+n]. Returns true if the result (stride 64 per token) is in v1/i1,
    /// false if in v2/i2. 151936 rows: 149 blocks -> 9536 -> 640 -> 64 candidates.
    pub fn topk_dev(&self, y: &CudaSlice<f32>, n: usize, ntok: usize, t: &mut CuTopk) -> Res<bool> {
        let n1 = n.div_ceil(1024);
        let (ni, ins, outs) = (n as i32, n as i32, (n1 * 64) as i32);
        let null = 0u64;
        let lc = |nb: usize| LaunchConfig { grid_dim: (nb as u32, ntok as u32, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.k.topk_round);
        b.arg(y).arg(&null).arg(&ni).arg(&mut t.v1).arg(&mut t.i1).arg(&ins).arg(&outs);
        unsafe { b.launch(lc(n1)) }.map(|_| ()).map_err(e)?;
        let mut cur = n1 * 64;
        let mut in1 = true;
        while cur > 64 {
            let nb = cur.div_ceil(1024);
            let (ci, outs) = (cur as i32, (nb * 64) as i32);
            let mut b = self.stream.launch_builder(&self.k.topk_round);
            if in1 {
                b.arg(&t.v1).arg(&t.i1).arg(&ci).arg(&mut t.v2).arg(&mut t.i2);
            } else {
                b.arg(&t.v2).arg(&t.i2).arg(&ci).arg(&mut t.v1).arg(&mut t.i1);
            }
            b.arg(&ci).arg(&outs);
            unsafe { b.launch(lc(nb)) }.map(|_| ()).map_err(e)?;
            in1 = !in1;
            cur = nb * 64;
        }
        Ok(in1)
    }
    /// The k best indices of token `tok` after `head_two_stage` (sorted by rescored logit, [0] = argmax).
    pub fn topk_result(&self, t: &CuTopk, tok: usize, k: usize) -> Res<Vec<u32>> {
        let v = self.download(&t.out_i)?;
        Ok(v[tok * 64..tok * 64 + k].iter().map(|&i| i as u32).collect())
    }

    /// Online Hadamard for ntok tokens of u (ntok x 6144). Writes f32 to `out` and/or the quantized P16 activation.
    pub fn hadamard(&self, h: &CuHad, u: &CudaSlice<f32>, ntok: usize, out: Option<&mut CudaSlice<f32>>, act: Option<&mut CuAct>) -> Res<()> {
        self.hadamard_ex(h, u, ntok, 6144, 0, out, act)
    }
    /// Hadamard with input stride; `up_off` > 0: u rows are [gate | up] (fused product) and the input is
    /// silu(gate) * up (fused SwiGLU).
    pub fn hadamard_ex(&self, h: &CuHad, u: &CudaSlice<f32>, ntok: usize, in_stride: usize, up_off: usize, out: Option<&mut CudaSlice<f32>>, act: Option<&mut CuAct>) -> Res<()> {
        let (ins, upo) = (in_stride as i32, up_off as i32);
        let null = 0u64;
        let tpad = act.as_ref().map_or(16, |a| a.tpad) as i32;
        let mut b = self.stream.launch_builder(&self.k.hadamard);
        b.arg(u).arg(&h.ss);
        match out {
            Some(o) => b.arg(o),
            None => b.arg(&null),
        };
        match act {
            Some(a) => {
                assert!(a.cols == 6144 && a.gs == 64);
                a.ntok = ntok;
                b.arg(&mut a.xq).arg(&mut a.sx).arg(&mut a.sumq).arg(&mut a.meta).arg(&tpad);
            }
            None => {
                b.arg(&null).arg(&null).arg(&null).arg(&null).arg(&tpad);
            }
        }
        b.arg(&ins).arg(&upo);
        unsafe { b.launch(cfg(ntok, 512)) }.map(|_| ()).map_err(e)
    }

    /// One tiny elementwise launch (stand-in for norm/rope/attention/swiglu kernels in projections).
    pub fn small_op(&self, y: &mut CudaSlice<f32>, x: &CudaSlice<f32>, n: usize) -> Res<()> {
        let ni = n as i32;
        let mut b = self.stream.launch_builder(&self.k.small_op);
        b.arg(y).arg(x).arg(&ni);
        unsafe { b.launch(cfg(n.div_ceil(256), 256)) }.map(|_| ()).map_err(e)
    }

    /// Capture the launches made by `f` into a CUDA graph (replay with `graph.launch()`). Kernel arguments are
    /// frozen at capture time (buffers are reused in place on replay). Cuts the per-kernel CPU launch cost, which
    /// dominates small kernels under WDDM.
    pub fn capture(&self, f: impl FnOnce() -> Res<()>) -> Res<cudarc::driver::CudaGraph> {
        use cudarc::driver::sys;
        self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).map_err(e)?;
        let r = f();
        let g = self.stream.end_capture(sys::CUgraphInstantiate_flags(0)).map_err(e)?;
        r?;
        let g = g.ok_or("empty graph")?;
        g.upload().map_err(e)?;
        Ok(g)
    }
    /// GPU time (ms) per call of `f` when `n` calls are replayed from one CUDA graph.
    pub fn time_graph_ms(&self, n: usize, reps: usize, mut f: impl FnMut() -> Res<()>) -> Res<f64> {
        let gr = self.capture(|| {
            for _ in 0..n {
                f()?;
            }
            Ok(())
        })?;
        let t = self.time_ms(2, reps, || gr.launch().map_err(e))?;
        Ok(t / n as f64)
    }

    /// GPU time (ms) per call of `f`, measured with CUDA events over `iters` back-to-back calls after `warm` warmups.
    pub fn time_ms(&self, warm: usize, iters: usize, mut f: impl FnMut() -> Res<()>) -> Res<f64> {
        for _ in 0..warm {
            f()?;
        }
        // keep the GPU busy >= 250 ms so a laptop GPU is at boost clocks when the timed loop starts
        let t0 = std::time::Instant::now();
        while t0.elapsed().as_millis() < 250 {
            f()?;
            self.sync()?;
        }
        let fl = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        let t0 = self.stream.record_event(fl).map_err(e)?;
        for _ in 0..iters {
            f()?;
        }
        let t1 = self.stream.record_event(fl).map_err(e)?;
        Ok(t0.elapsed_ms(&t1).map_err(e)? as f64 / iters as f64)
    }

    pub fn device_ptr_u64<T>(&self, s: &CudaSlice<T>) -> u64 {
        let (p, _g) = s.device_ptr(&self.stream);
        p
    }
}
