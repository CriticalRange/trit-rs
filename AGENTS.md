# Setting this project up (notes for AI coding assistants)

Windows only (tested on Windows 11 with an NVIDIA RTX 3050 Laptop 4 GB). Run everything from the project root in PowerShell.

## Before you start
- **The model is not in this repository.** Ask the user whether they already have `gemma-4-e2b-qat-mobile.trit`
  (about 2 GB). If not, offer to make it: `python converter/convert.py e2b` downloads 2.5 GB from Google's
  Hugging Face page and writes it to `models/` (non-interactive; needs Python and NumPy). Ask before downloading.
  Do not substitute another model.
- **Ask the user before installing anything** (Rust, Microsoft C++ Build Tools: several GB). `setup.ps1` prints the exact
  `winget` commands when they are missing and stops.
- `setup.ps1` downloads NVIDIA's runtime compiler (NVRTC, about 80 MB) from pypi.org into `nvrtc/`. Tell the user.

## Setup (non-interactive)
Use the `.ps1`, not `setup.bat` or `chat.bat`: the `.bat` files wait for a key press.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

Then put the `.trit` file into `models\`.

## Check that it works
One question, no interaction:

```powershell
.\build\release\trit-gpu.exe --model models\gemma-4-e2b-qat-mobile.trit --chat --prompt "What is 23 times 47? Answer with just the number." -n 16
```

Expected: the answer `1081`. The `[backend]` line should start with `cuda`; if it says `cpu`, the GPU is not being used
(update the NVIDIA driver, delete `nvrtc\`, run setup again).

## For the user
- Chat: they double-click `chat.bat` themselves (running `trit-gpu.exe` with only a model opens an interactive chat that
  reads from the keyboard; do not start it and wait on it).
- API server: see "API server" in `README.md`. It runs until stopped; stop any server you start for testing. Keep the
  default `127.0.0.1` unless the user asks for network access (plain HTTP, unencrypted).
