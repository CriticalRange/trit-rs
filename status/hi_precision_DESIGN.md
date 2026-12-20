# Higher-precision matrix kinds (`hi_kinds`): design + status (Dec 20, 2026)

## Why
Layer-swap test of the first real A100 run (gemma-4-e2b-sens, ALLOC=sens, KL 2.28, chat PPL ratio 10): restoring ALL down_proj to
the original removes 44% of the damage (KL 2.00 -> 1.13, chat PPL 8.2 -> 3.4); o_proj -> 1.71, up_proj -> 1.86, q/k/v negligible.
The `mixed2` format caps a weight at a 4-level (2-bit) grid, so down_proj (28% of the linear weights: 141.6 M params in layers 0-14
with in_features 6144, 377.5 M in layers 15-34 with 12288) cannot get more bits without a new representation.

## Decision: real 4-bit `q4_0` linears (GPTQ-calibrated), per matrix kind, default off
Same Hadamard-rotated weights Q = W Hn, same Hessian / act-order GPTQ / least-squares refine as the ternary path, but with a
16-level uniform grid `w = d * (u - 8)`, u in 0..15, ONE fp16 scale d per 32 weights (= llama.cpp Q4_0 values and byte layout:
byte j of a 32-block = u[j] | u[j+16] << 4). 4.5 bits/weight.

| option | bits/w (file) | down_proj file size (E2B) | quality | engine work | verdict |
|---|---|---|---|---|---|
| **q4_0 GPTQ, group 32** | 4.5 | 292 MB (now 147 MB) | out. error 30x below the 2-bit mix on a 1536x12288 synthetic (0.0014 vs 0.042, same Hessian) | none for kernels: the engine already has CPU (AVX2/VNNI) + CUDA (dp4a, Tensor Core mma) q4_0 kernels for the head screen, and `Linear` / `fuse` / `upload_lin` / `matmul` already dispatch `LinKind::Q4`. Only the gemma4 loader had to accept the type | **chosen** |
| 4-bit group 64, fp16 scale (4.25) | 4.25 | 276 MB | ~same | new kernel + act. group 64 | -0.25 bpw on 28% of the weights = -0.07 bpw overall (-16 MB): not worth a new kernel |
| 8-bit rows (`q8_0`, 8.5) | 8.5 | 552 MB | near lossless | none (Q8 exists) | 4-bit already leaves ~0.1-0.5% output error; costs +260 MB more. Possible later for o_proj/down of a few layers |
| 3-bit | 3.25 | | | new packing + kernels (no 3-bit kernel exists) | rejected |
| low-rank / sparse 8-bit residual on top of ternary (`quantizers.lowrank_patch`) | +0.1..0.3 | | adds little for noise-like error | second matmul + sparse gather per matrix in every kernel | rejected: highest complexity, unproven gain |

Activation path: unchanged. The online Hadamard of the input (shared by q/k/v and gate/up) is applied on the host before the
matmul as for mixed2 (`had_down` input for down_proj, `had_o` for o_proj); the q4_0 kernel then quantizes the rotated activations
to int8 per 32 (the head kernels' rule; mixed2 uses per 64). down_proj and o_proj each have a private input, so no fused group
mixes formats; `fuse` refuses mixed formats loudly if a future config marks only q or k as hi.

## What changed
Converter (`colab/convert/`, `converter/pipeline/quantizers.py` = same file):
- `quantizers.py`: grid `q4` (levels s*{-8..7}, 1 param, fp16 scale, 4 bits per code in `_grid_bits`), fitter `_fit_q4` (amax-clip
  search + importance-weighted LS). `gptq_fast.gptq_multi` unchanged: it is generic in the grid (`grid="q4"`, `group=32`).
- `trit_core.Cfg`: `hi_kinds=()` (e.g. `("down_proj",)` / `("down_proj","o_proj")`), `hi_bits=4`; recipe keys only when on (old
  progress.json / resumes still match); `QLinear.hi`; `mark_hi`; `quantize_group` uses grid q4 / group 32 for hi groups;
  `alloc_frac4` leaves hi matrices out, so `alloc_bpw` (sens) now means "the average of the OTHER matrices";
  `alloc_table` prints `q4_0 (16 levels, hi_kinds)` and 4.5 bpw for them; `save_codes` stores the real group.
- Notebook settings cell: `HI_KINDS = ("down_proj",)`, `HI_BITS = 4` with the size/quality comment.
Exporter (`converter/pipeline/export_trit.py`, copied to `colab/convert/pipeline/`): npz with grids == ["q4"] -> tensor type `q4_0`
with `"hi": {"bits":4,"grid":"q4","group":32}` + the usual `had` info; header `flags.hi_linears`; `--verify` checks the decoded file
bit-exactly against W_eff / an independent decode of the npz codes and the Hadamard metadata (a corrupted code fails: tested).
`trit_ref_gemma4.load` un-rotates hi tensors like mixed2. Old files: no format/version change, nothing to migrate.
Engine: `trit-rs/src/gemma4.rs::load_lin` accepts `q4_0` linears that carry the `hi` marker (otherwise a loud error; any other type
still errors "unsupported linear type"); `describe()` reports the q4_0 count. Old engines refuse hi files loudly ("unsupported
linear type q4_0"). wgpu has no gemma4 path (prints a notice, falls back to the CPU) so there is nothing silent to fail.
Tools: `engine/trit-rs/tools/mixed2_to_hi.py` (exact re-encoding of mixed2 down_proj as q4_0, d = theta; lets any existing real file
exercise/speed-test the path), `g4_ref_logits.py` path fix.

## Size / bpw (E2B, 1.836 G linear params, down_proj 519.1 M)
- file storage of the linears: 2.266 bpw (520 MB) -> 2.90 bpw (665 MB): +0.63 bpw, +145 MB; .trit 3.79 GB -> ~3.93 GB (+3.8%).
  With `o_proj` too (+8.2% of weights): ~+40 MB more (~3.97 GB).
- converter "theory" bpw (what the log prints): non-hi at ALLOC_BPW (2.1) and down at 4.5 -> ~2.8.
- the file size never depended on frac4 (2 bits/code either way): raising `alloc_bpw` for the other matrices (e.g. 2.2, max 2.27)
  is free in size.
- GPTQ time: grid q4 on a 1536x12288 matrix: 6.8 s vs 4.7 s for the adaptive grid (RTX 3050, 8192 synthetic tokens); down_proj was
  already swept today, so the whole run grows by a few minutes at most (A100 unmeasured). Peak VRAM +~0.1 GB (K = 16 level tables).

## Verified (tiny models / real files, this machine)  see status/colab_trit_STATUS.md and engine_gemma4_STATUS.md for the output
Not verified: the quality gain on the real model (needs the next Colab run); expected from the swap test: KL 2.28 -> roughly 1.3-1.5,
chat PPL ratio 10 -> ~4-5 (restoring down_proj to the ORIGINAL gave 1.13 / 3.4 on the test set; 4-bit is slightly worse than original).

## Update Dec 20: q8_0 implemented (hi_bits=8), hi on any kind (shared-input groups split), scale modes / dynamic scales / per-kind damp+alpha, PROBE
See status/hi_quality_DIAGNOSIS.md. q8_0 linears use the engine's existing Q8 kernels (CPU SIMD rows; CUDA per-token q8 matvec, so prefill of q8 matrices is slower than q4).
