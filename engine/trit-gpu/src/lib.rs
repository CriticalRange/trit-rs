//! trit-gpu: GPU backends for Trit's ternary (~1.95 bpw) Qwen3-1.7B.
//!
//! * `cuda` (default when an NVIDIA GPU + driver is present): CUDA C kernels compiled at runtime with NVRTC,
//!   driver API via cudarc. Decode: dp4a matvec. Verify/prompt batches: Tensor Core INT8 mma.sync m16n8k32.
//! * `wgpu` (fallback for any other GPU, DX12/Vulkan): WGSL compute shaders, dot4I8Packed when available.
//!
//! Selection: `backend::make_backend(cuda|wgpu|cpu|auto)` (auto: CUDA if usable, else wgpu, else CPU); `choose()`
//! resolves a request or `TRIT_GPU`.

pub mod format;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "wgpu")]
pub mod wg;
pub mod backend;
#[cfg(feature = "cuda")]
pub mod cuda_engine;
#[cfg(feature = "cuda")]
pub mod cuda_ops;
#[cfg(feature = "wgpu")]
pub mod wg_engine;
pub mod synth;

pub use format::G2Mat;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Cuda,
    Wgpu,
}

/// Resolve the backend kind: explicit request (e.g. a CLI flag) > $TRIT_GPU > auto (CUDA if an NVIDIA device
/// is usable, else wgpu).
pub fn choose(request: Option<&str>) -> Result<Kind, String> {
    let env = std::env::var("TRIT_GPU").ok();
    let want = request.map(|s| s.to_string()).or(env).unwrap_or_else(|| "auto".into()).to_ascii_lowercase();
    match want.as_str() {
        "cuda" => {
            #[cfg(feature = "cuda")]
            return Ok(Kind::Cuda);
            #[cfg(not(feature = "cuda"))]
            return Err("built without the cuda feature".into());
        }
        "wgpu" => {
            #[cfg(feature = "wgpu")]
            return Ok(Kind::Wgpu);
            #[cfg(not(feature = "wgpu"))]
            return Err("built without the wgpu feature".into());
        }
        "auto" | "" => {
            #[cfg(feature = "cuda")]
            if cuda::available() {
                return Ok(Kind::Cuda);
            }
            #[cfg(feature = "wgpu")]
            return Ok(Kind::Wgpu);
            #[allow(unreachable_code)]
            Err("no GPU backend available".into())
        }
        o => Err(format!("unknown TRIT_GPU value {o:?} (cuda|wgpu|auto)")),
    }
}
