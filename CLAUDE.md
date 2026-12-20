# Trit (tritrs)

Ternary (~1.95-bit) LLM converter + Rust/CUDA inference engine. Open work: `TODO.md`; agent hand-off notes: `status/`.

## Testing policy (user's explicit rule — applies to every session and every subagent)
- Test only the ESSENTIALS: one check that the new thing works, plus the cheapest regression that proves nothing broke.
  Run each check once. No sweeps, no repeated benchmarks, no exploratory measurements, no "extra confidence" runs.
- Prefer delivering working code over polishing; report as soon as it works.
- Standard regressions (run once, only when the touched area needs it):
  - Rust: `cargo test --release` in `engine/trit-rs` (and `engine/trit-gpu` if touched).
  - Qwen engine: `build/trit-gpu/release/trit-gpu.exe --model models/full.trit --backend cuda --ppl calib/test_ids.npy --chunks 4` → must stay 39.8069.
  - Python quantizers: `converter/pipeline/test_quantizers.py --unit`.
  - Gemma 4 export: `converter/pipeline/test_export_gemma4.py tests/assets/g4exp tests/assets/g4cfg` (venv python).
- Real-model validation for Colab work happens in Colab (smoke test + quality gates), not locally.

## Layout
- `engine/trit-rs` (CPU engine, `.trit` loader, tokenizer, sampler; format spec `engine/trit-rs/FORMAT.md`),
  `engine/trit-gpu` (CUDA + wgpu backends, `trit-gpu` CLI). Build output: `build/trit-rs`, `build/trit-gpu`
  (set in each crate's `.cargo/config.toml`).
- `converter/pipeline` (quantizers, GPTQ/GPTAQ `seqgptq.py`, rotation/Hadamards, `convert.py`, `export_trit.py`, arch
  adapters in `arch/`), `converter/*.py` (head, speculative, calibration helpers).
- `colab/gemma4_v1` (known-good Gemma 4 notebook), `colab/convert` (one-step notebook, in progress).
- Data: `models/`, `calib/`, `data/`; logs/results: `runs/`; tools: `tools/llama` (llama.cpp bins), `tools/BitNet`;
  test assets: `tests/assets`.
- Launchers: `trit.ps1` (run a model), `qwen8b.ps1` (Qwen3-8B via llama.cpp).

## Environment
- Python with CUDA torch: `C:\Users\zeytu\trit-venv\Scripts\python.exe` (system `python` has CPU torch). Never `python -I`.
  Set `PYTHONIOENCODING=utf-8` (console codepage is cp1254).
- Run Python scripts from the project root (paths like `models/…`, `calib/…` are relative to it).
- GPU: RTX 3050 Laptop 4 GB (shared; keep VRAM use modest). CPU: i7-13620H (6P+4E). RAM 32 GB.
