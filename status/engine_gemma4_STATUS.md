# Engine gemma4 status (agent stopped on request; all files saved, trit-rs and trit-gpu both compile in release)

## Done (compiles, validated)
- engine/trit-rs/src/gemma4.rs: loader (v2 gemma4: mixed2 + online Hadamard, PLE table read from file per row, norms, Q8 embd, Q4 screen head, tokenizer.json bytes, bos/eos_ids) and full CPU forward (generic over Backend: matmul/head primitives, host elementwise/attention/Hadamard). loader.rs dispatches (2,"gemma4"). model.rs has g4/tokenizer_json/bos fields, KvCache per-layer dims, forward_generic -> gemma4::forward, cpu_pool().
- trit-gpu: CudaEngine::forward_batch routes gemma4 to forward_generic (host-driven, GPU matmul/head, lazy upload); F32 linears (PLE projections) fall back to an internal CpuBackend; CudaEngine::with_threads(threads); backend.rs make_backend_for (wgpu->CPU notice, auto = CUDA->CPU for gemma4). bin g4check.rs (engine vs reference logits). engine/trit-rs/tools/g4_ref_logits.py makes references.
- Validation (tiny model, tests/assets/g4exp/tiny_default.trit, ref tests/assets/g4ref):
  - CPU with TRIT_EXACT=1 vs trit_ref_gemma4 logits: rel L2 1.7e-5 / 2.1e-5, top-1 160/160 (math correct).
  - CPU int8 path: rel L2 0.23 vs ref (random tiny model, noise-dominated; batched==token-by-token exactly; KV rollback exact).
  - CUDA vs CPU engine: rel L2 0.029/0.033, top-1 147/160, 154/160; KV rollback exact.

## Session 2 (tokenizer, launcher, parallelism, regressions) -- paths now engine/trit-rs, engine/trit-gpu, build/, tests/assets
Done:
- engine/trit-rs/src/tokenizer.rs: `gemma_chat_ids` / `gemma_encode` (tokenizers crate on the embedded tokenizer.json),
  `prompt_ids(model, tok_override, prompt, chat, system, think)` (gemma4 -> embedded json + BOS; Qwen -> llama-tokenize),
  `Detok::for_model` (gemma: ▁->space, <0xNN> bytes, special added tokens hidden). find_exe also looks in tools/llama/bin.
  Wired into trit-run and trit-gpu (`--chat --system --think`). Ids match HF apply_chat_template for 4 variants (test).
  Known limit: user text containing literal `<|turn>` is parsed as the control token (tokenizers has no per-call disable).
- trit::cpu_topology() / default_threads(): P/E aware (Win32 GetLogicalProcessorInformationEx), this laptop: P 12 / E 4 -> 14.
- trit-gpu: `--threads` default auto, `--gpus`, `--batch` auto from free VRAM (backend::auto_batch), make_backend_for used,
  `[backend]` line prints threads/P/E/gpus/VRAM/batch.
- trit.ps1: `-model` = gptaq|oneshot|original or any path; `-threads -gpus -batch`; missing-file error.
- Docs: engine/trit-gpu/README.md (E2B memory estimates, launcher notes).
Not done: CUDA streams (PLE upload overlap) and multi-GPU split (documented TODO in README / backend.rs); no before/after
tok/s; real Gemma E2B .trit not available here (nothing downloaded), so chat quality on a real model is untested.
Verified (this session):
- `cargo test --release` in engine/trit-rs: all pass (incl. new gemma4_chat_template_and_detok, chat_template_tokens with
  real llama-tokenize, and the previously untested engine.rs edit); engine/trit-gpu: cuda 3/3, wgpu 2/2 pass.
- Qwen PPL: `build/trit-gpu/release/trit-gpu.exe --model models/full.trit --backend cuda --ppl calib/test_ids.npy --chunks 4` -> PPL 39.8069 (unchanged).
- g4check: CPU TRIT_EXACT=1 tiny_default vs ref rel L2 1.7e-5 / 2.1e-5, top-1 160/160; CUDA vs CPU 2.9e-2 / 3.3e-2, top-1 147/160, 154/160, rollback exact.
- trit.ps1 smoke: gptaq (Qwen, CUDA ~205 tok/s; its chat output is the known-broken "1000..."), original (gguf; "The capital of France is Paris."),
  tiny gemma4 .trit with -system -threads 8 -gpus 0 -batch 32 (runs, random-weight garbage as expected).
Commands: `cd engine/trit-rs; cargo test --release`; `cd engine/trit-gpu; cargo test --release`; PowerShell `.\trit.ps1 "Hi" -model tests\assets\g4exp\tiny_default.trit`.

## Original notes: Left list (items 1,2,5 above now done; 3 partly)

1. Tokenizer/chat for gemma4 (engine/trit-rs/src/tokenizer.rs): use `tokenizers` crate (already in Cargo.toml, currently unused) on Model.tokenizer_json: encode(text, special parse), BOS prepend (m.bos) for plain prompts; chat ids = `<bos><|turn>user\n{user}<turn|>\n<|turn>model\n` (system: `<|turn>system\n{sys}<turn|>\n` first; check template in tests/assets/g4exp/tiny_gemma4/chat_template.jinja; ids: bos 2, <|turn> 105, <turn|> 106, eos ids [1,106,50]); Detok for gemma vocab (▁->space, <0xNN> bytes, hide special). Wire into bin/trit_run.rs and engine/trit-gpu/src/bin/trit_gpu.rs (currently both call llama-tokenize chat_ids with tokenizer_gguf only; sampler/generate already use cfg.is_eos incl. eos_ids).
2. trit.ps1 (root): -model accepts any .trit path (+ gptaq/oneshot/original), default chat, -threads/-gpus, print settings; trit_gpu.rs --threads default is hard-coded 14: make auto (P-core aware; trit::default_threads is logical-2) + `--threads` override, print in [backend] line.
3. Parallelism extras (optional): CUDA streams to overlap PLE upload, batch sizes from free VRAM, multi-GPU detect + TODO doc; one before/after tok/s.
4. Docs: expected VRAM/RAM for E2B (~1 GB VRAM, PLE/embd in RAM), command to compare engine vs trit_ref_gemma4.py bf16 on the real .trit: `python engine/trit-rs/tools/g4_ref_logits.py M.trit OUT --dtype bf16` then `g4check --model M.trit --ref OUT --backend cuda --vs-cpu`.
5. Final regressions once: `cargo test --release` in trit-rs and trit-gpu; Qwen PPL `trit-gpu.exe --model models/full.trit --backend cuda --ppl calib/test_ids.npy --chunks 4` must stay 39.8069 (not re-run after the cuda_engine edits); one trit.ps1 smoke run per model type.
- engine/trit-rs/tests/engine.rs was edited by the previous agent (g4: None) - untested.

## Commands
- build: `cd trit-rs; cargo build --release`; `cd trit-gpu; cargo build --release` (Temp target-dirs in .cargo/config.toml, keep)
- check: `C:/Users/zeytu/Documents/tritrs/build/trit-gpu/release/g4check.exe --model tests/assets/g4exp/tiny_default.trit --ref tests/assets/g4ref --backend cuda --vs-cpu` (TRIT_EXACT=1 for f32 CPU)
- Note: build target dirs are absolute Temp paths; if the project moves, nothing in them depends on the project path.

## Session 3: PLE overlap + speed measurements (result: overlap REVERTED, no measurable gain)
- Finding: the PLE table is never uploaded to the GPU; rows are read from the .trit on the CPU per token and used in the
  host-driven gemma4 forward. So there is no PLE host->device copy for a second CUDA stream / pinned buffers to hide.
  The only overlap available was host-side: read PLE rows on a helper thread (std::thread::scope) while the
  ple_model_proj matmul runs. Implemented behind TRIT_NO_OVERLAP for A/B in gemma4.rs::forward.
- Measurement (tiny Gemma .trit, CUDA, `-n 200 --chat --temp 0.7`, seeds 1..8, alternating on/off in one session, gen tok/s):
  on  = 157.9 151.2 176.9 156.0 168.3 112.3 106.6 113.2 (median 153.6)
  off = 160.8 162.6 169.7 160.7 151.7  98.4 101.9 156.2 (median 158.4)
  Run-to-run noise (~+-30%, thermal / GPU clocks) swamps any difference; the tiny model's PLE rows are only 224 values,
  so it cannot show a gain anyway. Reverted (code back to the original sequential version). Re-evaluate on the real E2B
  .trit (8960-value rows) if decode is found PLE-IO-bound.
- Baseline speeds (unchanged code, 5 runs each, gen tok/s):
  Qwen models/gptaq_full_hq.trit CUDA: 185.1 185.9 186.3 182.9 172.8 (second set after revert-era builds: 183.9 183.1 185.6 177.6 179.8)
  tiny Gemma CUDA: 91.3 99.8 110.7 113.3 118.7 (warm-up drift; later runs 143-180); tiny Gemma CPU: 164 239 228 241 241.
  (tiny Gemma is launch/host-bound, so CPU beats CUDA for it; not representative of E2B.)
- Regressions after revert: cargo test --release trit-rs (3+8+1+1 pass) and trit-gpu (cuda 3, wgpu 2) pass; Qwen PPL
  39.8069 (4 chunks, models/full.trit); g4check TRIT_EXACT=1 CPU vs ref rel L2 1.727e-5 / 2.115e-5 top-1 160/160;
  CUDA vs CPU 2.903e-2 / 3.299e-2 top-1 147/160, 154/160; KV rollback exact.

## Session 4: q4_0 body linears (`hi_kinds`, e.g. 4-bit down_proj) -- design: status/hi_precision_DESIGN.md
Engine change: `gemma4.rs::load_lin` accepts `q4_0` linears with the `hi` marker (Q4 padded to 256 cols, Hadamard `had` as for mixed2); CPU and CUDA already
had Q4 kernels + `fuse`/`DLin::Q4`. `describe()` lists the q4_0 count. New tests: `trit-rs/tests/engine.rs::q4_linear_matches_dequant`,
`trit-gpu/tests/cuda.rs::q4_linear_matches_cpu`. New assets: `tests/assets/g4exp/tiny_hi.trit` (tiny model, 7 q4_0 down_proj) + `tests/assets/g4ref_hi`
(reference logits, 2x48 tokens; regenerate: `python engine/trit-rs/tools/g4_ref_logits.py tests/assets/g4exp/tiny_hi.trit tests/assets/g4ref_hi --len 48`).
Tool: `engine/trit-rs/tools/mixed2_to_hi.py IN.trit OUT.trit [--kinds down_proj]` = exact re-encoding (d = theta) of mixed2 matrices as q4_0.
Results (RTX 3050 4 GB, i7-class 14 threads):
- g4check tiny_hi, `TRIT_EXACT=1` CPU vs reference: rel L2 9.1e-6 / 1.8e-5, top-1 48/48 (both sequences); CUDA vs CPU engine rel L2 6.8e-3 / 3.7e-2 (top-1 48/48, 47/48); KV rollback exact.
  tiny_default regression: 1.727e-5 / 2.115e-5, top-1 160/160 (unchanged).
- Real E2B: `gemma-4-e2b-sens.trit` with all 35 down_proj re-encoded as q4_0 (3.93 GB) gives byte-identical 160-token greedy output to the original file (CUDA),
  same for "What is the capital of France?" on CPU and CUDA for gemma-4-e2b.trit, gemma-4-e2b-sens.trit and the hi variant: "The capital of France is **Paris**."
- Speed, CUDA, 160 tokens greedy, 3 runs each: sens 34.20/33.51/34.15 tok/s, hi variant 32.92/32.42/33.05 (-3.5%), gemma-4-e2b 33.0/35.1/35.1. CPU 80 tokens: sens 21.3/21.3, hi 19.7/18.1 (-8..15%; +145 MB to stream).
  Decode is host-bound (host-driven forward), so the extra 145 MB costs little on CUDA.
- cargo test --release: trit-rs 3+9+1+1 pass, trit-gpu cuda 4/4 + wgpu 2/2 pass; Qwen PPL (models/full.trit, 4 chunks) 39.8069 unchanged.

## Session 6: long-context speed (mobile QAT file, RTX 3050 4 GB)
- fp16 KV cache; Tensor Core attention g4_fattn (cuda/g4.cu, FA2-style, double-buffered K/V via cp.async when shared
  memory allows) + chunk merge g4_fattn_comb; batched vs token-by-token stays exact (0.000). Fallback g4_attn_h.
- QAT: 32/64-token qat_mma variants, smem int atomics for the warp reduction, tiled qat_gemm for wide products.
- Decode: PLE projection on the device for <= 8 tokens, softcap on the device. auto_batch_for (gemma4: 256 here).
- Tried and reverted: fp16 Tensor Core PLE projections for all batches (GPU-bound prefill got slower), 16-key
  attention tiles (full layers slower), unrolled qat_mma loop (slower), per-layer cuStreamQuery in decode (unclear).
- Numbers (before -> after): 30,032-token prompt via trit-serve 47.4 s -> 6.9 s; trit-gpu 30k prompt + 128 tokens:
  prompt 47.2 s -> 7.2 s, generation 21.3 -> 64-68 tok/s; short prompt 2921 -> ~4000-6700 tok/s, generation ~74 tok/s
  (unchanged); peak VRAM 1921 -> ~1510 MiB; q4_0 file 30k prompt 49.2 -> 13.7 s. g4check vs ref 0.1845/42 -> 0.1753/43.
- Note: prefill() returns before the last chunk finishes on the GPU, so the "gen tok/s" of a short answer after a long
  prompt includes that tail (bigger batch = bigger tail); measure decode with >= 100 tokens.

## Session 5: GPU-resident gemma4 forward; 5-trit packing
- engine/trit-gpu/src/cuda_g4.rs + cuda/g4.cu: activations and KV on the GPU, trailing KV-shared layers only for output
  rows, batched Q8 head (q8_mm8). TRIT_G4_HOST=1 = old host-driven path. Context limit ~11.7k (attention shared memory).
- E2B q4_0, RTX 3050: PPL bench (--head q8, 4 chunks) 93.8 -> 381.8 tok/s (PPL 128.90 -> 129.23); 698-token prompt
  121.9 -> 1580.8 tok/s, generation 25.6 -> 60.0 tok/s; vs CPU engine rel L2 1.30e-2 (old path 1.34e-2).
- mixed2 "pack t5" (FORMAT.md), default in export_trit.py; converter/pipeline/repack_t5.py converts existing files.
- Gemma files no longer store lm_head.weight.q4: built at load from the q8 head (loader.rs q4_from_q8); old files use
  their stored copy; repack_t5.py --strip-head-q4 removes it. Past ~11.7k tokens the CUDA path now moves the KV cache to
  the host and continues on the host-driven path.
- Long context: g4_attn is a streaming-softmax kernel (no score buffer, 8 warps share a query's keys); no context limit
  but VRAM (KV sized from KvCache::reserve = prompt + n). The host-driven route was removed from CudaEngine::forward_batch
  (TRIT_G4_HOST is gone); unfused / f32 groups run as parts + g4_scatter. Qwen uses g4_attn past ~11.7k tokens.

## Session 7: GPUs without Tensor Cores (cc < 8.0), tested with TRIT_CUDA_CC=7.5 / 6.1 on the RTX 3050
- qat_bmv (qat.cu): dp4a QAT product reading each weight once per 16 prompt tokens (same integers as qat_mv).
- g4_attn_t / g4_attn_d (g4.cu): CUDA-core attention on the fp16 cache, 16 rows per block, reduce-scattered dot products,
  K/V tiles converted to f32 once per block in 32 KB shared memory (prompt) or read per warp (decode), key chunks by
  absolute position (64 up to 1024, then 128; hd 512 tiles 16 keys past 1024), merged by g4_fattn_comb; batched ==
  token-by-token exactly. Old g4_attn_h stays for other head sizes.
- grammar.rs mask(): radix-select of the top 2048 logits, first-byte filter, stop at the first allowed token for greedy
  without penalties (mask_n). JSON mode 58 -> 68.5 tok/s (plain 72.5), same output.
- cc 7.5 (forced): 30k prompt via trit-serve 81.4 s -> 45.4 s; short generation ~70 tok/s (unchanged). Real older cards unmeasured.
