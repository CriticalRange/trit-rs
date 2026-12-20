# trit-gpu

GPU backends for the Trit engine (`trit-rs`): `trit::model::Backend` implemented on

* **CUDA** (`cuda_engine::CudaEngine`, default when an NVIDIA GPU works): CUDA C kernels (`src/cuda/kernels.cu`)
  compiled at startup by NVRTC, driver API through cudarc. No CUDA toolkit needed: `nvcuda.dll` comes with the
  driver, `nvrtc64_120_0.dll` from `python -m pip install nvidia-cuda-nvrtc-cu12` (found automatically under the
  Python site-packages, or set `TRIT_NVRTC_DIR`).
* **wgpu** (`wg_engine::WgEngine`, fallback for any other GPU): WGSL compute shaders (`src/wg/shaders.wgsl`) on
  Vulkan / DX12. `TRIT_WGPU_ADAPTER=<substring>` (e.g. `intel`, `dx12`), `TRIT_WGPU_BACKEND=vulkan|dx12`,
  `TRIT_WGPU_DOT=i32` forces plain i32 math instead of `dot4I8Packed`.

Selection: `trit_gpu::backend::make_backend("cuda"|"wgpu"|"cpu"|"auto", threads)`; auto = CUDA if usable, else
wgpu, else CPU. The `trit-gpu` binary takes `--backend` (or `$TRIT_BACKEND`). (A `--backend` flag inside
`trit-run` itself is not possible without a dependency cycle trit-rs <-> trit-gpu, so the `trit-gpu` binary
carries the trit-run / trit-eval functionality with backend selection; trit-rs is unchanged.)

## Formats
* Weights "G2" = FORMAT.md `mixed2` codes unchanged (packing.py 2bit layout); the per-group type bit is moved
  into the sign bit of the fp16 theta (a negative theta is folded into the codes at upload). One 64-group =
  16 bytes = one 128-bit load. Head: Q4_0 screen + Q8_0 (f32 d) rescoring, as in trit-rs.
* Activations: int8 per 64 (mixed2) or per 32 (Q8/Q4), same rounding as `trit::act::quantize`; mixed2
  activations are stored "P16"-permuted (`xp[16c+4m+j] = x[16c+4j+m]`) so `(word >> 2m) & 0x03030303` lines up
  with dp4a / mma operands.

## Forward pass (both engines, `forward_batch` override, everything on the device)
per layer: add+RMSNorm+quant | fused q,k,v product | q/k-norm + RoPE + KV-cache write | causal GQA attention
(+quant) | o | add+RMSNorm+quant | fused gate,up | SwiGLU + online Hadamard (6144 = H12 x FWHT-512) + quant |
down; then final norm and the two-stage head (Q4 screen of all 151936 rows, top-64 on the GPU, Q8 rescoring).
Batch 1: dp4a matvec. Batch > 1 (prompt chunks, speculative verification): CUDA = Tensor Core INT8
`mma.sync.m16n8k32` on weights decoded in registers (also for the Q4 head screen); wgpu = shader cores, weights
read once per 8 tokens. CUDA replays each (n, from) shape from a CUDA graph (position read on the device).
The KV cache (f32) lives on the device, keyed by the host `KvCache` address (the host struct only tracks `len`).
Host traffic per call: embeddings + RoPE tables up, logits (n x vocab) + argmax down.
Q8_0 / Q4_0 linears (e.g. the Qwen3-0.6B GGUF draft) are supported too.

## Reproduce (from the project root)
```
cd trit-gpu
cargo test --release --test cuda -- --nocapture --test-threads=1     # CUDA kernels vs CPU / numpy
cargo test --release --test wgpu -- --nocapture --test-threads=1     # wgpu kernels (TRIT_WGPU_ADAPTER=intel ...)
cd ..
B=C:/Users/zeytu/Documents/tritrs/build/trit-gpu/release
$B/gpu_bench.exe [--backend cuda|wgpu] [--quick]                     # kernel benchmark (runs/gpu_bench.md)
$B/trit-gpu.exe --model models/full.trit --backend cuda --compare    # logits vs CPU engine, chunk 0
$B/trit-gpu.exe --model models/full.trit --backend cuda --ppl calib/test_ids.npy --chunks 4 [--head q8]
$B/trit-gpu.exe --model models/full.trit --backend cuda --bench      # forward_batch(n) + prompt tok/s
$B/trit-gpu.exe --model models/full.trit --backend cuda --prompt "..." -n 128 --quiet \
                [--draft lookup | --draft models/Qwen3-0.6B-Q8_0.gguf [--draft-q4]] -k 4
```
Debug: `--generic` (trit's generic forward over the GPU primitives), `--hybrid matmul,attention,had,head`
(only those primitives on the GPU), `TRIT_CUDA_GRAPH=0`.

## Notes / limits
* CUDA attention keeps scores in shared memory: context <= ~11.7k (graphs: KV capacity <= 8192); wgpu <= 7680.
* GPU vs CPU logits differ by ~2% rel (top-1 agreement ~98%): any 1e-7 perturbation (e.g. only the Hadamard on
  the GPU, `--hybrid had`) gives the same 2%, because int8 re-quantization of activations at every layer turns
  ulp differences into rounding flips. PPL agrees within 0.1%.

## Gemma 4 E2B: expected memory (estimates, not yet measured on the real file)
* VRAM (CUDA): ternary/mixed2 body + Q8 head + Q4 screen, ~1 GB (the 4 GB RTX 3050 has room for KV + scratch).
  The engine uploads lazily on first use and prints `[cuda] uploaded ... (VRAM free N MB)`.
* RAM: the Per-Layer-Embedding table (262144 x 35*256, q8_0, ~2.3 GB) is NOT loaded: rows are read from the
  `.trit` on demand, so it lives in the OS page cache (counts as system RAM, evictable). Plus the Q8 token
  embedding (~0.4 GB), the f32 PLE projections and the host copy of the weights: plan on ~4-6 GB RAM in total,
  ~3 GB of it reclaimable page cache. PLE rows are fetched per token, so a slow disk hurts decode: keep the file
  on an SSD.
* Check vs the HF reference on the real model:
  `python engine/trit-rs/tools/g4_ref_logits.py M.trit OUT --dtype bf16`, then
  `g4check.exe --model M.trit --ref OUT --backend cuda --vs-cpu`.

## Launcher / auto settings
`trit.ps1 "prompt" -model <short name | any .trit/.gguf path> [-threads N] [-gpus 0] [-batch N]`; the architecture
(Qwen3 or Gemma 4) is detected from the file, chat template and tokenizer come with it (Gemma 4: the tokenizer.json
embedded in the `.trit`, `<bos><|turn>user ... <turn|><|turn>model`, `-think` adds `<|think|>`, `-system` a system turn).
* CPU threads: `trit::default_threads()` = `$TRIT_THREADS`, else logical CPUs - 2 (P/E topology read through
  GetLogicalProcessorInformationEx; 6P+4E = 16 logical -> 14, the measured optimum).
* Prompt chunk: `auto_batch(free VRAM - model body)`: 64 (>= 2.5 GB headroom), 32, 16. Gemma 4 (`auto_batch_for`):
  one token per 8 MB free, 64..512 (256 on the 4 GB RTX 3050).
* Gemma 4 CUDA engine (cuda_g4.rs): fp16 KV cache; attention on the Tensor Cores (g4_fattn: fp16 mma, f32 softmax and
  accumulation, keys in absolute chunks of 512 merged by g4_fattn_comb, so results do not depend on the batch) where
  sm_80+ and the shared memory allow, else the CUDA-core g4_attn_h; QAT prompt products use a tiled int8 GEMM
  (qat_gemm) when its 64x64 tiles fill the GPU twice, else qat_mma (same integers); decode-sized batches (<= 8 tokens)
  run the PLE projection on the device; softcap on the device.
* `--gpus N`: CUDA ordinal (TRIT_GPU_DEVICE). TODO multi-GPU: layer-split needs one context + KV cache per device and
  a hidden-state hand-off; not implemented, `--gpus 0,1` uses the first device and says so.
* TODO CUDA streams: the gemma4 forward is host-driven on one stream (PLE rows are read on the CPU per token); an
  upload/compute overlap needs pinned staging buffers + a second stream and was not done.

## q4_0 body linears (gemma4 `hi_kinds`, Dec 20)
Gemma 4 files written with the converter's `hi_kinds` (e.g. `down_proj`) carry `q4_0` + Hadamard linears. CPU and CUDA run them with
the Q4 head kernels (`DLin::Q4`, dp4a matvec / Tensor Core mma; activations int8 per 32, natural order). Tests: `tests/cuda.rs::q4_linear_matches_cpu`
(GPU vs CPU backend rel L2 ~2e-7), `g4check` on `tests/assets/g4exp/tiny_hi.trit`. TODO wgpu: there is no wgpu gemma4 forward at all
(`make_backend_for` prints a notice and uses the CPU), so hi files also run on the CPU there; nothing fails silently.

## API server (`trit-serve`, Gemma 4 only)
```powershell
$env:TRIT_API_KEY = "choose-a-long-secret"     # or --api-key; with neither, a random key is printed once
.\serve.ps1 path\to\gemma.trit                  # from the project root; --ctx N, --max-tokens N, --batch N pass through
```
```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Authorization: Bearer $TRIT_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":128,"stream":false}'
```
OpenAI-compatible: `GET /v1/models`, `POST /v1/chat/completions` (`stream`, `temperature`, `top_p`, `top_k`, `seed`,
`max_tokens` / `max_completion_tokens`, `stop`, frequency / presence penalty; text content only; tool calling via `tools`, `tool_choice`, `tool_calls` and `role: "tool"`), and
`GET /health` (the only endpoint without a key). One generation at a time, up to 16 requests queued; the KV cache of
the previous request is reused for the shared prefix. Request bodies up to 4 MB.

It listens on 127.0.0.1 only. `-listen 0.0.0.0` (`--host`) exposes it to the network over **plain HTTP**: the key and
all text are readable by anyone on the path, so use a trusted LAN only, or put a TLS reverse proxy in front.
