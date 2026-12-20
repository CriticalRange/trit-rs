# Ternary converter pipeline — module contract

Goal: convert Qwen3-1.7B (BF16 GGUF) to ~1.6–2.2 bits/weight with as little quality loss as possible.
Pipeline: rotate (Hadamard) -> collect Hessians -> per-matrix GPTQ-ternary with adaptive grid -> low-rank error patch -> write GGUF -> evaluate.

Quality is evaluated by "fake quantization": the final *effective* weights (alpha*T + patch) are written back as BF16,
repacked to Q8_0 by llama-quantize (near-lossless for these values) and scored with llama-perplexity.
Bit cost is computed analytically by the quantizer, not from file size.

## Shared conventions
- Root: the folder containing `converter/`, `models/`, `data/`, `tools/llama/bin/`. All paths relative to root; run python from root.
- Python: `python` (3.14, numpy 2.5, scipy, torch 2.14 CPU-only, `gguf` package). Do NOT use `python -I` (it hides numpy).
  Do not install or download anything.
- Weights dict: `dict[str, np.ndarray]` float32, keys = GGUF tensor names
  (`token_embd.weight`, `output_norm.weight`, `blk.{i}.attn_norm.weight`, `blk.{i}.attn_q.weight`, `attn_k`, `attn_v`,
  `attn_output`, `attn_q_norm`, `attn_k_norm`, `ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_down`; `output.weight` may be absent = tied).
  2D arrays use the numpy layout GGUFReader gives: shape (out_features, in_features), i.e. y = x @ W.T.
- Groups for quantization are contiguous chunks of `group` columns along the input dimension of each row.
- Model facts (verify from metadata): 28 layers, d_model 2048, 16 query heads, 8 kv heads, head_dim 128, ffn 6144,
  vocab 151936, tied embeddings, RMSNorm eps 1e-6, NEOX-style RoPE, rope base 1e6, per-head q_norm/k_norm (RMSNorm over head_dim).

## Modules (one owner each)
- `converter/pipeline/gguf_io.py`  — `load(path) -> (meta, weights)`, `save(path, meta, weights)`;
  save writes 2D tensors as BF16 and 1D as F32, preserves all metadata/tokenizer, supports adding `output.weight`.
- `converter/pipeline/rotate.py`   — `rotate(weights, cfg, seed=0) -> weights` function-preserving residual-stream
  randomized Hadamard rotation (norm weights fused into following linears and set to 1; untie output head).
- `converter/pipeline/calib.py`    — torch CPU Qwen3 forward from a weights dict; `collect_hessians(weights, cfg, tokens, out_dir)`
  saves per layer `H_attn_in` (input of q/k/v), `H_o_in`, `H_ffn_in` (input of gate/up), `H_down_in` as float32 .npy,
  H = X^T X / n_tokens (in_features x in_features). Must work on original AND rotated weights.
- `converter/pipeline/quantizers.py` — per-matrix quantizers returning `{"W": effective_weights, "bpw": bits_per_weight, ...}`.
- `converter/pipeline/convert.py`  — orchestrator (written after the three above exist).
- `converter/pipeline/arch/`       — architecture adapters (`base.py` interface; `qwen3.py`: GGUF names, MATS / Hessian
  keys, norms, rotation support, header config; `gemma4.py`: HF names, per-layer structure incl. KV sharing, double-wide
  MLP, PLE, RoPE per layer type, header config). `convert.py` / `export_trit.py` pick the adapter from GGUF
  `general.architecture` or HF `config.json` `model_type`.
- `converter/pipeline/export_trit.py` — `.trit` writer (qwen3 from GGUF, gemma4 from Colab codes + HF safetensors);
  `trit_ref_gemma4.py` reference reader; `test_export_gemma4.py` tiny-model end-to-end check (trit-venv python).

Reference numbers: BF16 PPL 15.29 and Q8_0 PPL 15.28 with
`tools/llama/bin/llama-perplexity.exe -m <model> -f data/wikitext-2-raw/wiki.test.raw -c 512 --chunks 40 -ngl 99`.
Calibration text (never the test set): `data/wikitext-2-raw/wiki.train.raw`.
