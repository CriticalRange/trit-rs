"""Engine vs PyTorch: embedding agreement, retrieval quality and speed on the text set (after export.py).

    python converter/eg2/bench.py
"""
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "converter/eg2")
from eval import OUT, load

docs = [[int(v) for v in l.split()] for l in open(f"{OUT}/engine_tokens.txt")]
ref = torch.load(f"{OUT}/ref.pt")["text"]
orig = torch.cat(ref).numpy()
sim = np.fromfile(f"{OUT}/engine_ref.f32", np.float32).reshape(len(docs), 768)


def report(name, e):
    Q, D = e[:len(e) // 2], e[len(e) // 2:]
    S = Q @ D.T
    rank = 1 + (S > S.diagonal()[:, None]).sum(1)
    print(f"{name:14s} R@1 {np.mean(rank == 1):.4f}  MRR {np.mean(1 / rank):.4f}  cos vs original {np.mean((e * orig).sum(1)):.4f}"
          f"  cos vs pytorch-4bit {np.mean((e * sim).sum(1)):.4f}")


def torch_speed(device, dtype, batch):
    _, model = load(device)
    lm = model.language_model.to(dtype)
    n = sum(map(len, docs))

    def run(c):
        m = max(map(len, c))
        ids = torch.tensor([d + [0] * (m - len(d)) for d in c], device=device)
        mask = torch.tensor([[1] * len(d) + [0] * (m - len(d)) for d in c], device=device)
        with torch.inference_mode():
            return lm(input_ids=ids, attention_mask=mask).last_hidden_state.float().cpu()

    run(docs[:batch])
    t = time.perf_counter()
    for i in range(0, len(docs), batch):
        run(docs[i:i + batch])
    s = time.perf_counter() - t
    print(f"pytorch original {device} {str(dtype).split('.')[-1]} batch {batch}: {s:.3f} s, {n / s:.0f} tok/s", flush=True)


report("original", orig)
report("pytorch 4bit", sim)
for batch in (1, 16):
    for name, exe in [("cpu", "build/trit-rs/release/eg2.exe"), ("cuda", "build/trit-gpu/release/eg2-gpu.exe")]:
        print(f"engine {name} batch {batch}: ", end="", flush=True)
        subprocess.run([os.path.abspath(exe), "models/embeddinggemma-2-text.trit", f"{OUT}/engine_tokens.txt", f"{OUT}/engine_{name}.f32", str(batch)], check=True)
    torch_speed("cpu", torch.float32, batch)
    torch_speed("cuda", torch.bfloat16, batch)
for name in ("cpu", "cuda"):
    report(f"engine {name}", np.fromfile(f"{OUT}/engine_{name}.f32", np.float32).reshape(len(docs), 768))
