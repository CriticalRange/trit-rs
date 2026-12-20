"""Two-stage head ("screen then rescore") variants with per-token tail corrections.

python converter/head_twostage.py [--threads 6]
Uses calib/head/q_*.npz saved by converter/head_eval.py. For screen S and exact (q8_0) rows, per token:
  none   : top-k logits exact, the rest keep the screened value
  var    : tail -= var(exact - screened over the k rescored rows) / 2   (screen noise n inflates
           E[exp(s + n)] by exp(var/2); this removes that bias in the softmax tail mass)
  affine : tail = a*s + b fitted by least squares on the k rescored rows
Reports PPL (8 test chunks), delta vs f32, top-1 agreement with the f32 head, KL(f32 || variant).
"""
import argparse, json, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "pipeline"))
import head_eval as he  # noqa: E402

HD = he.HD


def deq(name):
    z = np.load(os.path.join(HD, f"q_{name}.npz"))
    c = torch.from_numpy(z["codes"]).float()
    d = torch.from_numpy(z["d"].astype(np.float32))
    g = c.shape[1] // d.shape[1]
    W = c.reshape(c.shape[0], -1, g) * d[..., None]
    if z["m"].size:
        W = W + torch.from_numpy(z["m"].astype(np.float32))[..., None]
    return W.reshape(c.shape[0], -1)


def make(Ws, Wq8, k, mode):
    def f(h):
        s = h @ Ws.T
        idx = s.topk(k, dim=-1).indices
        ex = torch.einsum("nd,nkd->nk", h, Wq8[idx])
        sk = s.gather(1, idx)
        if mode == "var":
            s = s - ((ex - sk).var(1, keepdim=True) / 2)
        elif mode == "affine":
            sm, em = sk.mean(1, keepdim=True), ex.mean(1, keepdim=True)
            a = ((sk - sm) * (ex - em)).sum(1, keepdim=True) / ((sk - sm) ** 2).sum(1, keepdim=True).clamp_min(1e-12)
            s = a * (s - sm) + em
        return s.scatter(1, idx, ex)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--screens", default="tern_gptq,q2_64_gptq,q4_0_gptq")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    W = he.load_head()
    ev = he.Evaluator(W)
    base = ev.score(lambda h: h @ W.T)["ppl"]
    del W
    q8 = deq("q8_0")
    out = []
    for sname in a.screens.split(","):
        Ws = deq(sname)
        for k in (16, 64, 256):
            for mode in ("none", "var", "affine"):
                r = ev.score(make(Ws, q8, k, mode))
                r.update(screen=sname, k=k, mode=mode)
                out.append(r)
                print(f"{sname:<11} k={k:<3} {mode:<6} ppl {r['ppl']:.4f}  d {r['ppl'] - base:+.4f}  top1 {100 * r['top1']:6.2f}%  "
                      f"KL {r['kl']:.5f}", flush=True)
        del Ws
    json.dump(out, open(os.path.join(HD, "results_twostage.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
