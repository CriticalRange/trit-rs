"""Engine vs PyTorch for images and audio (after export_media.py): agreement and retrieval.

    python converter/eg2/bench_media.py FILE.f32 [items]    # FILE = engine output, items as passed to the engine
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "converter/eg2")
from eval import OUT

ref = torch.load(f"{OUT}/ref.pt")
names = ("doc_image", "shape_image", "audio")
orig = np.concatenate([ref[n][1].numpy() for n in names])
q4 = np.fromfile(f"{OUT}/media_ref.f32", np.float32).reshape(-1, 768)
e = np.fromfile(sys.argv[1], np.float32).reshape(-1, 768)
if len(sys.argv) > 2:
    k = int(sys.argv[2])
    pick = np.r_[0:k, len(orig) - k:len(orig)]
    print(f"cos vs pytorch-4bit: images {np.sum(e[:k] * q4[pick[:k]], 1).mean():.4f}  audio {np.sum(e[k:] * q4[pick[k:]], 1).mean():.4f}")
    sys.exit()
at = 0
for n in names:
    Q = ref[n][0].numpy()
    m = len(Q)
    for label, x in (("original", orig), ("pytorch 4bit", q4), ("engine", e)):
        S = Q @ x[at:at + m].T
        rank = 1 + (S > S.diagonal()[:, None]).sum(1)
        print(f"{n:12s} {label:13s} R@1 {np.mean(rank == 1):.4f}  MRR {np.mean(1 / rank):.4f}  cos vs original "
              f"{np.sum(x[at:at + m] * orig[at:at + m], 1).mean():.4f}  cos vs pytorch-4bit {np.sum(x[at:at + m] * q4[at:at + m], 1).mean():.4f}")
    at += m
