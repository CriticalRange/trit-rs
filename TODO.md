# Trit — TODO

Ternary (~1.95-bit) LLM converter + Rust/CUDA engine. Detailed agent notes: `status/engine_gemma4_STATUS.md`,
`status/colab_trit_STATUS.md`. Results so far: see "Where we stand" at the bottom.

## 1. Housekeeping (project just moved to Documents\tritrs)
- [x] Clear layout (engine/, converter/, colab/, models/, data/, calib/, runs/, tools/, tests/, status/), all paths fixed.
- [x] Rust build output in `build/` (Temp target-dir workaround removed; `trit.ps1` points at `build/trit-gpu/release`).
- [x] Tiny-model test assets in `tests/assets/` (`g4cfg`, `g4exp`, `g4ref`).
- [x] README.md + CLAUDE.md (essential-only testing policy).
- [x] Old Qwen3-8B Colab script + its data grouped in `colab/qwen3_8b/`.
- [x] Checks after the move (done by the engine run): `cargo test --release` trit-rs + trit-gpu pass, Qwen PPL 39.8069,
      `trit.ps1` smoke on original/gptaq/tiny gemma4.
- Python is only for conversion (Colab) and local reference tests; `C:\Users\zeytu\trit-venv` covers those. No in-project venv.

## 2. Engine: Gemma 4 support + one `trit` command (status/engine_gemma4_STATUS.md)
Done: gemma4 .trit v2 loader, CPU forward (exact-mode vs reference: rel L2 1.7e-5, top-1 160/160), CUDA routing
(vs CPU: rel L2 ~0.03, top-1 147–154/160).
- [x] Gemma 4 tokenizer + chat template (Rust `tokenizers` crate on the embedded tokenizer.json; BOS; `<|turn>`/`<turn|>`;
      system; detok with special tokens hidden); wire into `trit-run` and `trit-gpu`.
- [x] `trit.ps1 -model <any .trit>` (+ gptaq/oneshot/original short names), auto arch, chat default, `-threads`/`-gpus`.
- [x] Auto parallelism: P/E-core-aware thread count (14 here), batch size from free VRAM, `--gpus` detection.
- [ ] CUDA streams (PLE upload / rescoring overlap) and multi-GPU split (documented TODO in `engine/trit-gpu/README.md`).
- [x] Docs: expected VRAM/RAM for E2B (~1 GB VRAM; PLE table + Q8 embedding in RAM); real-model check command
      (`engine/trit-rs/tools/g4_ref_logits.py` + `g4check`).
- [x] Final regressions: `cargo test --release` (trit-rs, trit-gpu); Qwen PPL `models/full.trit` 4 chunks must stay 39.8069;
      one `trit.ps1` smoke run per model type — all passed.
- [ ] Later: wgpu gemma4 path; Gemma's official MTP draft (0.1 GB) for speculative decoding.

## 3. One-step Colab converter `colab/convert/` (status/colab_trit_STATUS.md)
Done (untested): `trit_data.py` (prompt bank ~130, held-out, quiz 30), `trit_core.py` (auto hardware plan, layer-resident
weights, streams, Drive mirroring, prefetch), `gptq_fast.py` (fast act-order GPTQ, row chunks, fp32 factorization).
- [ ] `trit_calib.py`: chat-template feature detection, MUST-INCLUDE special-token check, batched generation by the original
      model (multi-turn, system, thinking, tools), wiki chunks with BOS, cached incrementally.
- [ ] `trit_eval.py`: wikitext PPL (fix/diagnose the 146 for the original), per-domain KL, stops-by-itself rate, auto-scored
      quiz, PASS/WARN gates, side-by-side answers.
- [ ] Smoke test (adapted), in-Colab `.trit` export (`--verify`, PLE q8_0 default) to Drive.
- [ ] `build_notebook.py`, README, `trit_convert.ipynb` (ONE settings cell: MODEL_ID, NAME, N_SEQ, PLE, overrides).
- [ ] Minimal tests: tiny Gemma 4 end-to-end vs old pipeline + export + reference reload; tiny Qwen3; one GPTQ timing.
- [ ] Qwen3 HF → .trit export (engine expects the rotated layout) — currently TODO.
- [ ] Next real run: A100 or G4, google/gemma-4-E2B-it, then download the `.trit` and run with `trit.ps1`.

## 4. Quality (the main open problem)
- [ ] Wikipedia-only calibration broke Qwen chat → re-convert Qwen3-1.7B with chat-format calibration (auto calibration).
- Decided 2026-12-20: no distillation of any kind (training runs cost too much time). Improve by one-shot conversion / bit allocation only.
- [x] Real 4-bit `down_proj` (`hi_kinds`, q4_0 + Hadamard, GPTQ): converter + exporter + engine (CPU/CUDA) done and tested on tiny models and on exact re-encodes of the real files
      (status/hi_precision_DESIGN.md). [x] hi4 A100 run: KL 2.28 -> 1.63, quiz 70 -> 83%.
- [x] Diagnosis of the hi4 numbers (status/hi_quality_DIAGNOSIS.md): out_err/swap-test 'only' numbers are confounded by GPTAQ; q4 quantizer healthy on real Qwen weights.
      New knobs hi_bits 8 / hi_scale / hi_act_order / damp_kinds / alpha_kinds, hi on o/up, PROBE. [ ] Run PROBE on the A100 (REUSE_FROM hi4), then the full run with the winners.
- [ ] More bits where it hurts: Gemma layers 8–11 have the highest error (asym.err 0.11–0.15); mixed precision per layer by
      measured perplexity impact; QTEA-style 8-bit sparse outlier residual (+~0.125 bpw).
- [ ] QTEA error decay (one-line GPTQ change) A/B on top of GPTAQ. (ResComp: already equivalent to our closed-form GPTAQ.)
- [ ] GPTQ-calibrated 4-bit head screen for Gemma (did this for Qwen: 40.21 → 39.83 PPL).
- [ ] Better evaluation: per-domain KL + quiz instead of Wikipedia PPL only (PPL misled us twice).
- [ ] Bigger models: Qwen3-8B / 14B (streaming conversion; ternary loses much less at larger sizes).

## 5. Ideas / later
- Activation groups of 32 in the kernels (~1% PPL), DRY sampler, stop strings, bitmap/trit5 packing for smaller files,
  ternary or 2-bit head screen for greedy-only mode, verified kernel in Anthropic's Rattle (needs WSL/Linux).

## Where we stand (Dec 19, 2026)
| Model | Perplexity (wikitext, 40×512) | bpw | Speed (RTX 3050 4 GB) | Notes |
|---|---|---|---|---|
| Qwen3-1.7B original | 15.3 | 16 | — | |
| Qwen3-1.7B Q4_K_M (llama.cpp) | 16.6 | ~4.9 | 128 tok/s | |
| Trit Qwen3-1.7B, one-shot GPTQ (`full_hq.trit`) | 39.8 | 1.95 | ~200 tok/s CUDA, 58 CPU | knows Paris; chat broken |
| Trit Qwen3-1.7B, GPTAQ (`gptaq_full_hq.trit`) | 31.2 | 1.95 | ~200 tok/s CUDA | best PPL; chat broken |
| Trit Gemma 4 E2B (Colab L4, 36.5 min) | 232 vs orig 146* | 1.95 | engine support in progress | chats properly; facts/math degrade |
\* eval bug suspected (instruct model on raw wiki / BOS); ratio 1.59× vs Qwen's 2.04×.
