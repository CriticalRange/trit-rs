"""Ternary (1.58-bit) converter for GGUF models.

Copies a BF16 GGUF and rewrites every transformer-block weight matrix in place
as  W' = alpha * T,  T in {-1, 0, +1}, with alpha shared per group.
Embeddings, the output head and norms are left untouched (BitNet keeps those
at higher precision too).

Methods:
  absmean   BitNet b1.58 recipe: alpha = mean|w|, T = clamp(round(w/alpha))
  twn       Ternary Weight Networks: threshold d = r*mean|w|, T = sign(w)*(|w|>d),
            alpha = mean|w| over kept weights (L2-optimal for that threshold)
  twn-opt   like twn, but r is searched per group to minimise ||w - alpha*T||^2

Usage: python ternarize.py SRC.gguf DST.gguf METHOD GROUP  (GROUP=0 -> per tensor)
"""
import re, shutil, sys
import numpy as np
from gguf import GGUFReader

def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)

def f32_to_bf16(f):
    u = f.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # round-to-nearest-even

def ternarize(w, method, group):
    rows, cols = w.shape
    g = cols if group == 0 else group
    if group == 0:
        x = w.reshape(1, -1)
    else:
        x = w.reshape(-1, g)
    a = np.abs(x)
    if method == "absmean":
        s = np.maximum(a.mean(1, keepdims=True), 1e-8)
        t = np.clip(np.round(x / s), -1, 1)
        alpha = s
    elif method in ("twn", "twn-opt"):
        ratios = [0.7] if method == "twn" else [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
        m = a.mean(1, keepdims=True)
        best_err = None
        for r in ratios:
            mask = a > r * m
            cnt = np.maximum(mask.sum(1, keepdims=True), 1)
            al = (a * mask).sum(1, keepdims=True) / cnt
            tt = np.sign(x) * mask
            err = ((x - al * tt) ** 2).sum(1, keepdims=True)
            if best_err is None:
                best_err, t, alpha = err, tt, al
            else:
                better = err < best_err
                best_err = np.where(better, err, best_err)
                t = np.where(better, tt, t)
                alpha = np.where(better, al, alpha)
    else:
        raise ValueError(method)
    return (alpha * t).reshape(rows, cols)

def main():
    src, dst, method, group = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    shutil.copyfile(src, dst)
    r = GGUFReader(dst, "r+")
    tot_err = tot_norm = 0.0
    n = 0
    for t in r.tensors:
        if not re.match(r"blk\.\d+\..*\.weight$", t.name) or len(t.shape) != 2 or "norm" in t.name:
            continue
        if t.tensor_type.name != "BF16":
            raise SystemExit(f"{t.name}: expected BF16, got {t.tensor_type.name}")
        raw = t.data.view(np.uint16)  # reader exposes BF16 as raw bytes; reinterpret in place
        w = bf16_to_f32(np.asarray(raw))
        wq = ternarize(w, method, group)
        raw[...] = f32_to_bf16(wq)
        tot_err += float(((w - wq) ** 2).sum()); tot_norm += float((w ** 2).sum()); n += 1
    r.data.flush()
    print(f"{method} group={group}: {n} tensors ternarized, relative weight error {tot_err / tot_norm:.4f}")

if __name__ == "__main__":
    main()
