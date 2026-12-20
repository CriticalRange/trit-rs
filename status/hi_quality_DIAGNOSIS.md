# Why does the real 4-bit down_proj look so bad? Diagnosis + new knobs + PROBE (Dec 20, 2026)

## Question
hi4 run (gemma-4-E2B-it, A100, 257 calib seqs): down_proj q4_0 "out_err" 0.0224 (layers 0-14) / 0.0337 (15-34) vs 0.0014 for a
synthetic 4-bit 1536x12288 matrix, and the layer swap test "only down_proj quantized (everything else original)" = KL 0.857.
A healthy 4-bit weight quantization should cost KL <= ~0.05.

## Findings (with evidence)
1. **out_err is not the 4-bit error under GPTAQ** (the main reason for the "15-25x"). out_err = ||(W - Q) X~||^2 / ||W X~||^2 measures
   the distance to the ORIGINAL W. With GPTAQ (alpha 1) the GPTQ target is Wt = W + W (C - H) H^-1: a deliberate shift that
   compensates the upstream (quantized-stream) error. So out_err of a 4-bit matrix mostly measures the upstream error.
   Synthetic check (scratch `diag_gptaq.py`, real gptq_fast code, 2048 in, upstream deviation 25%): out_err 0.059 while the pure
   quantization error q_err = ||(Wt - Q) X~||^2 / ||W X~||^2 is 0.0011 (alpha 0: out_err 0.0014 = q_err). out_err shrinks to
   0.005 at alpha 0.25 - so out_err across runs/settings with different upstream errors is not comparable.
   -> NEW: every matrix record now has `q_err` (log line `q.err`, alloc table column) next to out_err.
2. **The swap test's "only X quantized" numbers are confounded the same way.** The codes contain the GPTAQ compensation for a
   degraded input; feeding them the ORIGINAL input (everything else original) makes the compensation itself an error. This also
   explains why giving o_proj 100% 4-level groups did not change its isolated KL (0.176 -> 0.178): that KL is dominated by
   the compensation, not by the quantization. And single-layer restores with NEGATIVE gain (layer 14: KL +0.14 when restored)
   show the downstream layers really do rely on the upstream error they were calibrated for.
   "restored" numbers (one kind/layer back to bf16 inside the quantized model) remain meaningful.
3. **The q4 fitter / encode / decode are fine.** `diag_fit.py`: `_fit_q4` is within 0.5-2.6% (weighted MSE) of a brute-force fp16 scale
   search over positive scales on Gaussian / Laplace / t3 / outlier groups. q4_0 symmetric grid convention d*(u-8) correct (export
   --verify, reference reload exact). One real limitation: the scale was always positive, so the extra level (-8) was always on the
   negative side. llama.cpp's d = max_signed/-8 puts it on the side of the largest |w|; that beats the positive-only optimum on
   heavy tails. -> NEW `hi_scale="mse2"` (same search on +X and -X, better wins; within 0.3% of the both-signs brute force).
4. **Real weights + real Hessians (Qwen3-1.7B BF16 from models/, Hessians calib/orig = 65k tokens = 10.7x tokens per down input -
   same ratio as the Gemma run; held-out Hessians from 16k OTHER tokens; scratch `qwen_q4.py`, layer 9):**

   | candidate (q4 unless noted) | down 2048x6144 held-out | o 2048x2048 | up 6144x2048 |
   |---|---|---|---|
   | current hi path (mse, act-order static, damp .01, refine, fp64) | 0.00450 (fit 0.00317) | 0.00324 | 0.00368 |
   | scale mse2 | x0.883 | x0.887 | x0.883 |
   | scale max (llama.cpp) | x0.917 | x0.905 | x0.925 |
   | dynamic scales (no act-order) | x0.929 | x0.970 | x0.952 |
   | dynamic + mse2 | **x0.817** | **x0.852** | **x0.833** |
   | damp 0.001 / 0.003 / 0.03 / 0.1 | 1.008 / 1.004 / 0.982 / 0.969 | 1.026/1.016/0.987/0.992 | 1.008/1.003/0.992/0.986 |
   | refine off | x1.030 | x1.035 | x1.029 |
   | fp32 factorization | x1.000 | x1.000 | x1.000 |
   | no Hadamard | x1.298 | x1.282 | x1.134 |
   | RTN (no GPTQ) | x1.893 | x2.559 | x2.336 |
   | group 64 (4.25 bpw) | x1.185 | x1.192 | |
   | q8 (8.5 bpw) | x0.004 | x0.004 | |
   | old 2-bit mix frac4 0.5 | x19.0 | x19.9 | |

   Real 4-bit error is ~0.003-0.0045, i.e. 2-3x the synthetic 0.0014 (real spectra are harder), not 15-25x. Held-out / in-sample
   = 1.2-1.44: at ~10x tokens per input GPTQ overfits by ~40%; more damping helps only slightly (0.1: -3%). fp32 == fp64. Hadamard
   helps (+30% without). q8 is near lossless.
5. **No token dominance in Qwen**: top 1% tokens carry 2-4.5% of trace(H) of down_proj inputs, first token <0.1% (`collect_ho.py`).
   Gemma (BOS at position 0 of every calibration sequence) is NOT measured: the PROBE prints the same statistics on the real
   Gemma Hessians (`top1pct_tok_share`, `first_tok_share`, `top_eig_share`, `frac_eig_below_damp`).
6. KV-shared layers (ff 12288, ~10x tokens): same tokens/in-feature regime as the Qwen test above -> expect ~1.4x held-out optimism;
   not a separate failure mode. Calibration domain mismatch (d): the probe's held-out split is from the same calibration mix;
   eval-time chat answers are not covered - unmeasured.

## What this means for the KL
The 4-bit quantizer itself is healthy; the remaining big unknown is the **GPTAQ compensation**: in the full quantized model,
restoring all down_proj to bf16 improves KL 1.457 -> 0.991, i.e. the quantized down_proj (= its own 4-bit error + its GPTAQ shift)
hurts. With a healthy 4-bit error, the likely culprit is the shift not generalizing from calibration tokens to held-out answers
(alpha 1 = full least-squares compensation, ~10x tokens per input). The probe measures exactly that: `ho_asym` (held-out
||W X - Q X~||^2 / ||W X||^2) for alpha 0 / 0.25 / 0.5 / 1, plus reference rows "bf16 W" (what the upstream error alone costs at this
matrix) and "bf16 GPTAQ target" (does the shift help on held-out tokens at all).

## New knobs (all default = old behaviour; recipe keys only when set)
`trit_core.Cfg`: `hi_bits` 4 | 8 (q8_0), `hi_scale` mse | mse2 | max, `hi_act_order` (False = dynamic scales), `damp_kinds`,
`alpha_kinds` (per matrix kind), `probe_layers`, `probe_kinds`, `probe_set` quick | full, `probe_holdout`, `reuse_from`.
hi on only one of a shared-input pair (up without gate, o alone, q without k/v): `gptq_specs` sweeps matrices with equal settings
together and splits the rest (rows are independent given H: exact).  Engine: CUDA backend runs mixed-format groups per matrix
(it panicked "mixed formats in a fused group" before); CPU already handled it.  `gptq_fast.gptq_uniform`: scale-only GPTQ for
uniform grids (q4/q8; same codes as gptq_multi for mse/act-order - tested 100.00% equal), dynamic scales, negative scales.
Exporter: q8 codes -> `q8_0` + `hi {bits 8}`; header `flags.hi_linears.type` = "q4_0" | "q8_0" | list. Old files unchanged.

## Tests (this machine)  -> see status/colab_trit_STATUS.md
## Not verified
Quality on the real Gemma model (needs the probe + a full A100 run); probe runtime on an A100 (estimate 6-10 min); whether the
Qwen ranking (dynamic+mse2 -17%) carries over to Gemma.
