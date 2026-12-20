# colab_trit status (code now in colab/convert/; was colab_trit/)

## Done and TESTED (tiny random models, RTX 3050 + CPU; real model NOT run)
Files in colab/convert/: trit_core.py (fixed: Mirror Windows race, Cfg fields wiki_max_chars/wiki_detok/smoke_max_err, convert(layers=) now
quantizes only those layers), trit_calib.py, trit_eval.py, trit_run.py (smoke_test, export_trit, run), build_notebook.py ->
trit_convert.ipynb (6 code cells, ONE settings cell), README.md, test_tiny.py.

Command (full suite, ~150 s):
  $env:PYTHONIOENCODING="utf-8"; C:\Users\zeytu\trit-venv\Scripts\python.exe colab\convert\test_tiny.py runs\_ct\w
  (--only gemma|qwen|notebook|bench; add CUDA_VISIBLE_DEVICES=-1 for CPU). tests/assets/g4cfg supplies the Gemma tokenizer.
Result: 20/20 checks PASS (log runs/_ct/full.log): tiny Gemma 4 e2e incl. export --verify, resume, reference reload of the .trit
(max|diff| 2e-4 at logit scale 1.6), q8_0 export, PLE/stats-on-CPU path; tiny Qwen3 (own BPE + ChatML template; export
reports "not implemented"); notebook cells run as script; GPTQ bench 1536x6144: old fp64 12.2 s, new fp64 5.4 s (x2.2, codes
100% equal), new fp32 2.7 s (x4.5, 99.83% codes equal), peak 1.2-1.7 GB.

## Caveat: new vs old pipeline
Same calibration ids: layers 0-3 codes bit-identical on GPU (CPU: layer 0 identical, layer 1 3.7e-4 differ); later layers
diverge (layer 6: 30% codes) because the random tiny model quantizes chaotically (out.err 0.6-0.7) so float noise snowballs.
Per-layer out/asym errors agree within 0.25%. Judged noise, not a bug, but not proven on a real model.

## Not done / open
- Real-model run (needs Colab GPU); gate thresholds (trit_eval.GATES) and smoke_max_err (0.5) are guesses.
- The "wikitext PPL 146 for the original" cannot be diagnosed without the real model; eval prints first token ids, BOS,
  and PPL with/without wikitext detokenization to help.
- Qwen3 HF -> .trit export; multi-GPU path untested; fp16 (T4) path untested.
- Old status "known issues" (streams stubs, KV sharing, act_order) were exercised by the tests and worked.

## Update: quality diagnostics + sensitivity allocation (tiny-model tested, real model NOT run)
Real Gemma-4-E2B-it run: wikitext ratio 1.95 passed but chat PPL ratio 73, KL 4.26, quiz 97%->23%. Added: chat-based primary gates
(wikitext informational, baseline warning >30); SWEEP layer swap test (trit_run.sweep); ALLOC="sens" per-matrix frac4 (trit_core.alloc_frac4,
gptq_fast takes a per-matrix list; export/engine unchanged: per-group type bitmask); calibration: multilingual/code/multi-turn bank with domain
weights, wiki_frac 0.3, chat_seq_len 1024, chat_max_new 600, wiki detok matches eval, tokens-per-Hessian log, truncated-answer report.
Tests: test_tiny.py all checks PASS (52 [PASS] lines in the log, 0 FAIL; the notebook run adds its own gate lines) (log runs/_ct/full2.log), new: gates, data/alloc, sens (+sweep, export --verify, reference reload, stride).
Unverified: sweep ranking / sens benefit on a real model (tiny random models carry no signal), sweep runtime on A100, VRAM for both weight sets.

## Update: hi_kinds = real 4-bit (q4_0) matrices, default in the notebook: down_proj (tiny-model tested, real model NOT run)
See status/hi_precision_DESIGN.md. Cfg.hi_kinds / hi_bits, grid `q4` in quantizers.py (+ same file in converter/pipeline), export `q4_0` + `hi` + `--verify`, notebook HI_KINDS/HI_BITS.
Test: `python colab/convert/test_tiny.py runs/_ct/w --only hi` (9 checks: recipe unchanged when off, codes grid q4/group 32 for down_proj only, alloc table 4.5 bpw and sens
excluding hi, layer-0 out.err 0.005 vs 0.047 for the 2-bit up_proj, .trit types + flags, reference reload == pipeline logits (2.3e-4 at logit scale 1.6), corrupted q4_0 fails --verify).
Unverified: quality on the real model; A100 run time (expected ~ same, GPTQ q4 1536x12288: 6.8 s vs 4.7 s on an RTX 3050).

## Update: hi diagnosis, new hi knobs, PROBE (tiny-model + real-Qwen tested; real Gemma NOT run)  -> status/hi_quality_DIAGNOSIS.md
Finding: under GPTAQ `out_err` includes the compensation shift, so the hi4 run's down_proj 0.022/0.034 is mostly upstream error (new
`q_err` = pure quantization error is now logged); the swap test's "only X quantized" KL is confounded the same way. On real Qwen3-1.7B
weights + real Hessians the q4 path gives 0.003-0.0045 held-out error (healthy); dynamic scales + free-sign scale (mse2): -15..18%.
New Cfg: hi_bits 8 (q8_0), hi_scale mse|mse2|max, hi_act_order, damp_kinds, alpha_kinds, probe_* , reuse_from. New file trit_probe.py
(+ trit_run.probe_run, notebook PROBE). gptq_fast.gptq_uniform. Exporter q8_0 hi. Engine: CUDA mixed-format group split, describe q8.
Tests (Dec 20): `python colab/convert/test_tiny.py runs/_ct/w` -> all PASS (log runs/_ct/full3.log; `--only hi2` = 12 new checks);
cargo test --release trit-rs + trit-gpu pass; g4check CPU exact on the new tiny files (q4 o/up/down + mixed2 gate; q8 down) rel L2 5.3e-3
= same as a no-hi control file (f32-embedding head requantized to q8 by the engine), top-1 47-48/48; CUDA vs CPU 1.7e-2 / 2.3e-3;
Qwen PPL 39.8069; real files answer "Paris" (greedy output unchanged); real sens file with up_proj re-encoded q4_0 (gate mixed2) runs
on CUDA (new split path) and CPU, "Paris". Speed sens-ple-q4 CUDA, Moon prompt 62 tok: before 35.54/34.76/34.47, after 35.46/35.22/33.86 tok/s.
