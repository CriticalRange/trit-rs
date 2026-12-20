"""Output-head quantization study for Qwen3-1.7B (tied head W = token_embd.weight, 151936 x 2048).

Needs calib/head/{train_h,test_h,test_tgt}.npy from converter/head_hidden.py. Only the head changes; the body is
the exact BF16 model, so PPL differences are purely the head's.

python converter/head_eval.py [--threads 6] [--only q8,q4_0,...]
Prints a table (variant, head bpw, MB read per token, PPL on 8 test chunks, delta vs f32, top-1 agreement with
the f32 head, mean KL(f32 || variant)) and writes calib/head/results.json. Saves codes/scales of the variants the
Rust kernels use to calib/head/q_<name>.npz (consumed by converter/head_export.py).

Variants (groups along the 2048 input dim of each row; scales/mins stored fp16):
  q8_0      per-32 sym int8, d = amax/127                      8.5 bpw
  q6        per-32 sym, q in [-31,31]                           6.5 bpw
  q4_0      per-32 sym like llama.cpp Q4_0 (d = signed max / -8, q in [-8,7])   4.5 bpw
  q4_1      per-32 asym, d = (max-min)/15, min                  5.0 bpw
  q4_0_gptq / q4_1_gptq   same grids, GPTQ with H = h^T h / n from the calibration hidden states
  q2_64 / q2_64_gptq      per-64 asym 2-bit: min + d*{0,1,2,3}    2.5 bpw
  tern_twn / tern_gptq    per-64 ternary {-a,0,a} (TWN r=0.8 / quantizers.gptq grid="sym")   2.25 bpw (2bit pack)
Two-stage "screen then rescore": logits from a low-bit screen head, top-k by screened logit recomputed exactly
with q8_0 rows, other logits keep their screened values.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "pipeline"))
HD = os.path.join(ROOT, "calib", "head")
NW = 151936 * 2048


def load_head():
    from gguf import GGUFReader
    r = GGUFReader(os.path.join(ROOT, "models", "Qwen3-1.7B-BF16.gguf"))
    for t in r.tensors:
        if t.name == "token_embd.weight":
            w = (np.asarray(t.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            return torch.from_numpy(w.reshape(151936, 2048).copy())
    raise KeyError


def f16(x):
    return x.half().float()


# ------------------------------------------------------------------ grids: fit(X (n, g)) -> (codes int, d, m) with
# dequant = d*codes + m  (sym grids: m = 0 and codes signed)
def fit_sym(X, qmax):
    d = f16(X.abs().amax(1, keepdim=True) / qmax)
    inv = torch.where(d > 0, 1 / d, torch.zeros_like(d))
    return torch.clamp(torch.round(X * inv), -qmax, qmax), d, torch.zeros_like(d)


def fit_q4_0(X):
    idx = X.abs().argmax(1, keepdim=True)
    mx = X.gather(1, idx)
    d = f16(mx / -8)
    inv = torch.where(d != 0, 1 / d, torch.zeros_like(d))
    return torch.clamp(torch.round(X * inv), -8, 7), d, torch.zeros_like(d)


def fit_asym(X, nlev):
    mn, mx = X.amin(1, keepdim=True), X.amax(1, keepdim=True)
    d = f16((mx - mn) / (nlev - 1))
    m = f16(mn)
    inv = torch.where(d > 0, 1 / d, torch.zeros_like(d))
    return torch.clamp(torch.round((X - m) * inv), 0, nlev - 1), d, m


FITS = {"q8_0": (32, lambda X: fit_sym(X, 127)), "q6": (32, lambda X: fit_sym(X, 31)), "q4_0": (32, fit_q4_0),
        "q4_1": (32, lambda X: fit_asym(X, 16)), "q2_64": (64, lambda X: fit_asym(X, 4))}
BPW = {"q8_0": 8.5, "q6": 6.5, "q4_0": 4.5, "q4_1": 5.0, "q2_64": 2.5, "tern": 2.25, "f32": 32.0}


def rtn(W, name, chunk=16384):
    g, fit = FITS[name]
    out = torch.empty_like(W)
    C, D, M = [], [], []
    for r0 in range(0, W.shape[0], chunk):
        X = W[r0:r0 + chunk].reshape(-1, g)
        c, d, m = fit(X)
        out[r0:r0 + chunk] = (c * d + m).reshape(-1, W.shape[1])
        C.append(c.to(torch.int8).reshape(-1, W.shape[1])); D.append(d.reshape(-1, W.shape[1] // g)); M.append(m.reshape(-1, W.shape[1] // g))
    return out, (torch.cat(C), torch.cat(D), torch.cat(M))


def gptq_int(W, H, name, damp=0.01, block=128):
    """Plain GPTQ (no act-order) for the uniform grids above; group params fitted on the current
    error-compensated weights at the first column of each group."""
    g, fit = FITS[name]
    rows, cols = W.shape
    Hd = H.double().clone()
    Hd += damp * Hd.diagonal().mean() * torch.eye(cols, dtype=torch.float64)
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)), upper=True).float()
    Wt = W.T.contiguous()
    Qt = torch.empty_like(Wt)
    Ct = torch.empty(cols, rows, dtype=torch.int8)
    D = torch.empty(rows, cols // g)
    M = torch.empty(rows, cols // g)
    for i1 in range(0, cols, block):
        i2 = min(cols, i1 + block)
        W1 = Wt[i1:i2].clone()
        E1 = torch.zeros_like(W1)
        for i in range(i2 - i1):
            col = i1 + i
            if col % g == 0:
                _, d, m = fit(W1[i:i + g].T.contiguous())
                d, m = d[:, 0], m[:, 0]
                inv = torch.where(d != 0, 1 / d, torch.zeros_like(d))
                lo, hi = (0, FITS_LEV[name] - 1) if name in FITS_LEV else (QMIN[name], QMAX[name])
                D[:, col // g], M[:, col // g] = d, m
            w = W1[i]
            c = torch.clamp(torch.round((w - m) * inv), lo, hi)
            q = c * d + m
            Qt[col], Ct[col] = q, c.to(torch.int8)
            e = (w - q) / U[col, col]
            W1[i:].addr_(U[col, col:i2], e, alpha=-1.0)
            E1[i] = e
        if i2 < cols:
            Wt[i2:].addmm_(U[i1:i2, i2:].T, E1, alpha=-1.0)
    return Qt.T.contiguous(), (Ct.T.contiguous(), D, M)


FITS_LEV = {"q4_1": 16, "q2_64": 4}
QMIN = {"q8_0": -127, "q6": -31, "q4_0": -8}
QMAX = {"q8_0": 127, "q6": 31, "q4_0": 7}


def tern_twn(W):
    import packing
    T, al = packing.ternarize_twn(W.numpy(), group=64, r=0.8)
    a = f16(torch.from_numpy(al))
    Wq = (torch.from_numpy(T).float().reshape(W.shape[0], -1, 64) * a[..., None]).reshape(W.shape)
    return Wq, (torch.from_numpy(T), a, None)


def tern_gptq(W, H):
    import quantizers
    r = quantizers.gptq(W.numpy(), H.numpy(), group=64, grid="sym", refine=False)
    T = torch.from_numpy(r["codes"].astype(np.int8)) - 1  # level index 0,1,2 -> -1,0,1
    a = torch.from_numpy(r["theta"][..., 0].astype(np.float32))
    Wq = (T.float().reshape(W.shape[0], -1, 64) * a[..., None]).reshape(W.shape)
    assert torch.allclose(Wq, torch.from_numpy(r["W"]), atol=1e-6), "unexpected quantizers.gptq code layout"
    return Wq, (T, a, None)


# ------------------------------------------------------------------ evaluation
class Evaluator:
    def __init__(self, W):
        self.h = torch.from_numpy(np.load(os.path.join(HD, "test_h.npy")))  # (C, 255, 2048)
        self.tgt = torch.from_numpy(np.load(os.path.join(HD, "test_tgt.npy")))
        self.W = W
        self.ref = []  # per chunk (logZ, argmax) of f32 head
        for c in range(self.h.shape[0]):
            L = (self.h[c] @ W.T).double()
            self.ref.append((torch.logsumexp(L, -1), L.argmax(-1)))

    def score(self, logits_fn):
        nll, n, agree, kl = 0.0, 0, 0, 0.0
        for c in range(self.h.shape[0]):
            L = logits_fn(self.h[c]).double()
            lse = torch.logsumexp(L, -1)
            nll -= float((L.gather(1, self.tgt[c][:, None])[:, 0] - lse).sum())
            agree += int((L.argmax(-1) == self.ref[c][1]).sum())
            Lr = (self.h[c] @ self.W.T).double()
            pr = torch.log_softmax(Lr, -1)
            kl += float((pr.exp() * (pr - (L - lse[:, None]))).sum())
            n += L.shape[0]
        return {"ppl": float(np.exp(nll / n)), "top1": agree / n, "kl": kl / n}


def two_stage(Ws, Wq8, k):
    def f(h):
        s = h @ Ws.T
        idx = s.topk(k, dim=-1).indices  # (n, k)
        ex = torch.einsum("nd,nkd->nk", h, Wq8[idx])
        return s.scatter(1, idx, ex)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    W = load_head()
    Xc = torch.from_numpy(np.load(os.path.join(HD, "train_h.npy")))
    H = (Xc.double().T @ Xc.double() / Xc.shape[0]).float()
    del Xc
    ev = Evaluator(W)
    only = set(a.only.split(",")) if a.only else None
    res, heads = [], {}

    def report(name, bpw, r, extra_mb=0.0):
        mb = bpw * NW / 8 / 1e6 + extra_mb
        r.update(name=name, bpw=bpw, mb_per_token=mb)
        res.append(r)
        base = res[0]["ppl"]
        print(f"{name:<26} {bpw:>5.2f} bpw {mb:>7.1f} MB  ppl {r['ppl']:.4f}  d {r['ppl'] - base:+.4f}  "
              f"top1 {100 * r['top1']:6.2f}%  KL {r['kl']:.5f}   [{time.time() - t0:.0f}s]", flush=True)

    report("f32", 32.0, ev.score(lambda h: h @ W.T))
    variants = ["q8_0", "q6", "q4_0", "q4_1", "q2_64", "q4_0_gptq", "q4_1_gptq", "q2_64_gptq", "tern_twn", "tern_gptq"]
    save = {"q8_0", "q4_0_gptq", "q2_64_gptq", "tern_gptq", "q4_0", "q2_64"}
    for v in variants:
        if only and v not in only and not (v == "q8_0"):
            continue
        if v.endswith("_gptq") and v != "tern_gptq":
            Wq, codes = gptq_int(W, H, v[:-5])
        elif v == "tern_twn":
            Wq, codes = tern_twn(W)
        elif v == "tern_gptq":
            Wq, codes = tern_gptq(W, H)
        else:
            Wq, codes = rtn(W, v)
        base = v.replace("_gptq", "").replace("_twn", "")
        report(v, BPW[base], ev.score(lambda h, Wq=Wq: h @ Wq.T))
        if v in save:
            c, d, m = codes
            np.savez(os.path.join(HD, f"q_{v}.npz"), codes=c.numpy().astype(np.int8), d=d.numpy().astype(np.float16),
                     m=(m.numpy().astype(np.float16) if m is not None else np.zeros(0, np.float16)))
        if v in ("q8_0", "q4_0_gptq", "q2_64_gptq", "tern_gptq", "q2_64"):
            heads[v] = Wq
        else:
            del Wq
    q8 = heads["q8_0"]
    row_q8 = 2048 * 8.5 / 8 / 1e6
    for sname in ("tern_gptq", "q2_64_gptq", "q2_64", "q4_0_gptq"):
        if sname not in heads:
            continue
        for k in (16, 64, 256):
            r = ev.score(two_stage(heads[sname], q8, k))
            report(f"2stage {sname}+q8 k={k}", BPW[sname.replace('_gptq', '').replace('_twn', '')], r, extra_mb=k * row_q8)
    json.dump(res, open(os.path.join(HD, "results.json"), "w"), indent=1)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
