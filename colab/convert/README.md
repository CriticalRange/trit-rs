# Trit one-step Colab converter

Chat model (Gemma 4, Qwen3) -> one `.trit` file (ternary, ~1.95 bit), in one notebook.

## Use
1. Upload `colab/convert/trit_convert.ipynb` to Colab (File -> Upload notebook). Runtime: A100 (best), L4 or G4.
2. Edit the single settings cell (`MODEL_ID`, `NAME`, `N_SEQ`, `ALLOC`, `HI_KINDS`, `HI_BITS`, `SWEEP`, `PLE`, `OVERRIDES`, `SMOKE`), then Runtime -> Run all.
   `PLE` defaults to `q4_0` (Gemma 4 Per-Layer-Embedding table): the `.trit` is ~1.2 GB smaller (2.61 GB vs 3.79 GB for E2B), decode speed is the same
   (34-35 tok/s on an RTX 3050) and a 6-prompt greedy A/B against `q8_0` showed no consistent quality change. The Colab chat metrics do not include
   PLE quantization, so this was judged only by running the exported files locally. Use `PLE = "q8_0"` to get the previous behaviour.
3. Result: `MyDrive/trit/<NAME>/<NAME>.trit` + `eval.json`, `manifest.json`, `run.log`, `codes/`. Download it, run `trit.ps1 -model <file>`.
If the runtime dies, Run all again: calibration answers and finished layers resume from Drive.

## Pipeline (`trit_run.run`)
hardware plan (auto dtype/batches/offload) -> load -> smoke test (unquantized==original, 3 layers quantized, time estimate)
-> calibration (`trit_calib`: template feature detection, wikitext chunks with BOS, original-model answers for multi-turn /
system / thinking / tools prompts, special-token coverage check) -> GPTAQ conversion (`trit_core`, `gptq_fast`)
-> evaluation (`trit_eval`: wikitext PPL, per-domain KL, stops-by-itself, quiz, PASS/WARN gates, side-by-side)
-> `.trit` export with `--verify` (`pipeline/export_trit.py`).
Gate thresholds are heuristics (`trit_eval.GATES`); WARN never aborts. PRIMARY gates are chat based (chat PPL ratio, mean KL,
quiz drop, stop drop); the wikitext PPL ratio is informational only, and a warning is printed when the original's wikitext PPL
is > 30 (unreliable baseline).

## Diagnosis and allocation (new)
- `ALLOC="sens"` (`Cfg.alloc`, `alloc_bpw` default 2.1): per-matrix fraction of 4-level groups (o/v/down/up high, q/k/gate low,
  wide KV-shared down/up boosted), solved so the average theory bpw hits the target; per-kind table printed after conversion.
  `alloc_layer_scale={layer: mult}` biases single layers (the sweep prints a suggestion). `"flat"` = old behaviour (frac4 0.25, 1.954 bpw).
  The `.trit` needs no format/engine change: the mixed2 type bitmask is per 64-group, frac4 is free per tensor.
- `SWEEP=True` (`Cfg.sweep`, `sweep_n`, `sweep_tokens`, `sweep_stride`): after evaluation, teacher-forced on held-out answers, restore
  each layer to original weights (others ternary) and the inverse, per matrix kind, and top-k restores; ranked table in
  `eval.json["sweep"]` / `sweep.json`. Needs both weight sets on the GPU (~2x linear bytes).
- Calibration: weighted domain picker (multilingual x4, code x2, multi-turn x2; ~37 Turkish prompts), `wiki_frac` 0.3, chat sequences up to
  `chat_seq_len` 1024 with `chat_max_new` 600 (truncated answers are reported), wikitext calibrated with the same detokenization as the eval,
  tokens per Hessian / in_features logged (want >= 8x). These defaults changed; old values via OVERRIDES (wiki_frac=0.5, chat_max_new=400, chat_seq_len=0).

## Real 4-bit matrices: `HI_KINDS` (new, default `("down_proj",)` in the notebook; `Cfg.hi_kinds=()` = off)
- The layer swap test of the first run showed down_proj causes ~44% of the damage and cannot get more than the 2-bit grid of `mixed2`.
  `HI_KINDS=("down_proj",)` (`Cfg.hi_kinds`, `hi_bits=4`) quantizes those matrices to a GPTQ-calibrated 16-level grid
  (Hadamard-rotated, same Hessians/act-order/refine, group 32, fp16 scale, 4.5 bpw) and stores them as `q4_0` tensors in the `.trit`
  (engine: existing q4_0 CPU/CUDA kernels). Allowed kinds: q/k/v/o/gate/up/down_proj; `("down_proj","o_proj")` also fixes o_proj
  (second biggest culprit in the swap test).
- Cost (E2B): down_proj 519 M params 147 -> 292 MB, `.trit` 3.79 -> ~3.93 GB (+0.63 bpw storage on the linears); GPTQ time ~ +a few %.
  With `ALLOC="sens"`, `alloc_bpw` (2.1) applies to the other matrices; the file size is independent of it.
- Old files / defaults: nothing changes when `hi_kinds=()`; the recipe key only exists when on, so old resumes still match;
  a resume with a different `hi_kinds` is refused (change NAME). Old engines refuse hi files ("unsupported linear type q4_0").
- The per-matrix table prints `q4_0 (16 levels, hi_kinds)` and 4.5 bpw for these matrices. Design: `status/hi_precision_DESIGN.md`.

## hi quality knobs + PROBE (new; diagnosis: `status/hi_quality_DIAGNOSIS.md`)
- `out_err` of a matrix under GPTAQ includes the deliberate compensation shift (W -> Wt), so for 4-bit matrices it mostly shows
  the upstream error. The log now prints `q.err` (pure quantization error vs the GPTQ target) next to it.
- `HI_BITS = 8` -> `q8_0` linears (8.5 bpw, near lossless). `HI_SCALE = "mse2"` (free-sign scale, as llama.cpp) / `"max"`.
  `HI_ACT_ORDER = False` (dynamic scales). `DAMP_KINDS = {"down_proj": 0.03}`, `ALPHA_KINDS = {"down_proj": 0.5}` (per-kind GPTQ
  damp / GPTAQ alpha). Any kind may be hi alone (e.g. up_proj without gate_proj): the shared-Hessian group is split exactly.
- `PROBE = True`: loads the model + calibration (cached; `REUSE_FROM` = an earlier run's Drive folder copies its cache and gives the
  probe its codes as quantized upstream layers) and, for `PROBE_KINDS` in `PROBE_LAYERS`, runs every candidate on the real
  Hessians of 4/5 of the calibration batches, scored on the held-out 1/5: `ho_asym` = held-out ||W X - Q X~||^2/||W X||^2 (pick by
  this), plus fit/held-out out_err, q_err, saturation, time; reference rows bf16 W / bf16 GPTAQ target; activation statistics.
  Writes `MyDrive/trit/<NAME>/probe.json` + `probe.log`; ends with a PROBE SUMMARY (geometric mean over layers vs the current
  path) and RECOMMENDED overrides (gains < 3% treated as noise). `probe_set="full"` adds diagnostics (no Hadamard, RTN, refine off,
  fp32/fp64, group 64/128, top-16 inputs exact).
  Order: probe (NAME e.g. "gemma-4-e2b-probe", REUSE_FROM = the hi4 folder) -> set the winners -> PROBE = False, new NAME -> full run.

## Limits
Gemma 4 and Qwen3 only. Qwen3 gets conversion + evaluation, but `.trit` export from a HF checkpoint is TODO.
Multi-GPU path is untested. Not yet run on a real model.

## Tests
`python colab/convert/test_tiny.py WORKDIR [--only gemma|qwen|notebook|bench|gates|data|sens|hi|hi2]` (tiny random models, ~5 min;
`hi2` = the new knobs + probe, ~80 s).
Rebuild the notebook after editing any module: `python colab/convert/build_notebook.py`.
