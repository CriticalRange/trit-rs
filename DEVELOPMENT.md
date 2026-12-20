# Trit

Converts LLMs to ternary weights (−1, 0, +1 with per-group scales; ~1.95 bits/weight) and runs them with its own engine
(CPU, CUDA, wgpu). Status and open work: `TODO.md`.

## Run a model
```powershell
.\trit.ps1 "What is the capital of France?"                      # best Trit Qwen3-1.7B (GPTAQ), CUDA, chat mode
.\trit.ps1 "Your prompt" -model oneshot | -model original        # older Trit model | original Qwen3-1.7B (8-bit)
.\trit.ps1 "Your prompt" -completion                             # raw text continuation instead of chat
.\trit.ps1 "Your prompt" -backend cpu|cuda|wgpu|auto  -temp 0.7  -lookup
.\trit.ps1 "Your prompt" -model path\to\any.trit -system "..." -think   # any .trit (Qwen3 or Gemma 4), auto-detected
.\qwen8b.ps1 "Your question"                                     # Qwen3-8B (llama.cpp Q4_K_M / Q2_K) for comparison
```

## Convert a model
- Qwen3 (local): `converter/pipeline/convert.py` (one-shot GPTQ) or `converter/pipeline/seqgptq.py` (GPTAQ), then
  `converter/pipeline/export_trit.py` → `models/<name>.trit`.
- Gemma 4 (Colab): `colab/gemma4_v1/trit_gemma4.ipynb` (working); `colab/convert/` (one-step notebook, in progress).

## Layout
| Folder | Contents |
|---|---|
| `engine/trit-rs` | CPU engine, `.trit` loader, tokenizer, sampler, speculative decoding; format spec `FORMAT.md` |
| `engine/trit-gpu` | CUDA + wgpu backends and the `trit-gpu` CLI |
| `converter/` | quantizers, GPTQ/GPTAQ, rotation/Hadamards, architecture adapters, exporters, helper scripts |
| `colab/` | Colab work: `gemma4_v1` (working Gemma 4 notebook), `convert` (one-step notebook, in progress), `qwen3_8b` (older Qwen3-8B script + data) |
| `models/`, `calib/`, `data/` | models (original + `.trit`), calibration data/Hessians, evaluation text |
| `runs/` | run logs and results (`trit_runs.jsonl`) |
| `tools/` | llama.cpp binaries, Microsoft BitNet reference clone |
| `tests/assets/` | tiny-model test assets |
| `build/` | Rust build output (`trit-gpu.exe` etc.) |
| `status/` | hand-off notes from paused agents |
