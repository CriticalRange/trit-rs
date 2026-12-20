"""Numerical check that rotate() preserves the Qwen3 function.

python converter/pipeline/test_rotate.py          # random weights, real dims, 2 layers
python converter/pipeline/test_rotate.py --real   # also first 2 layers of the real model (vocab sliced)
Reference forward is numpy float64: embed -> [RMSNorm, GQA attention w/ q_norm/k_norm + NEOX RoPE, causal;
RMSNorm, SwiGLU] x L -> RMSNorm -> head.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rotate import rotate


def rms(x, g, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * g


def rope_neox(x, base):  # x (T, H, hd)
    T, _, hd = x.shape
    half = hd // 2
    inv = base ** (-np.arange(half) * 2.0 / hd)
    ang = np.arange(T)[:, None] * inv[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def forward(w, cfg, tokens, n_layer):
    f = lambda n: np.asarray(w[n], dtype=np.float64)
    eps, hd, nh, nkv = cfg["rms_eps"], cfg["head_dim"], cfg["n_head"], cfg["n_head_kv"]
    x = f("token_embd.weight")[tokens]
    T = len(tokens)
    mask = np.triu(np.full((T, T), -np.inf), 1)
    for i in range(n_layer):
        p = f"blk.{i}."
        h = rms(x, f(p + "attn_norm.weight"), eps)
        q = (h @ f(p + "attn_q.weight").T).reshape(T, nh, hd)
        k = (h @ f(p + "attn_k.weight").T).reshape(T, nkv, hd)
        v = (h @ f(p + "attn_v.weight").T).reshape(T, nkv, hd)
        q = rope_neox(rms(q, f(p + "attn_q_norm.weight"), eps), cfg["rope_base"])
        k = rope_neox(rms(k, f(p + "attn_k_norm.weight"), eps), cfg["rope_base"])
        grp = nh // nkv
        k, v = np.repeat(k, grp, 1), np.repeat(v, grp, 1)
        s = np.einsum("thd,shd->hts", q, k) / np.sqrt(hd) + mask
        s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        o = np.einsum("hts,shd->thd", s, v).reshape(T, nh * hd)
        x = x + o @ f(p + "attn_output.weight").T
        h = rms(x, f(p + "ffn_norm.weight"), eps)
        g = h @ f(p + "ffn_gate.weight").T
        u = h @ f(p + "ffn_up.weight").T
        x = x + ((g / (1 + np.exp(-g))) * u) @ f(p + "ffn_down.weight").T
    head = f("output.weight") if "output.weight" in w else f("token_embd.weight")
    return x, rms(x, f("output_norm.weight"), eps) @ head.T


def random_model(cfg, n_layer, rng):
    d, hd, nh, nkv, ff, V = (cfg[k] for k in ("d_model", "head_dim", "n_head", "n_head_kv", "d_ff", "vocab"))
    r = lambda *s: (rng.standard_normal(s) * 0.02).astype(np.float32)
    g = lambda n: (1 + 0.5 * rng.standard_normal(n)).astype(np.float32)  # non-trivial norm weights
    w = {"token_embd.weight": r(V, d), "output_norm.weight": g(d)}
    for i in range(n_layer):
        p = f"blk.{i}."
        w.update({p + "attn_norm.weight": g(d), p + "ffn_norm.weight": g(d),
                  p + "attn_q_norm.weight": g(hd), p + "attn_k_norm.weight": g(hd),
                  p + "attn_q.weight": r(nh * hd, d), p + "attn_k.weight": r(nkv * hd, d),
                  p + "attn_v.weight": r(nkv * hd, d), p + "attn_output.weight": r(d, nh * hd),
                  p + "ffn_gate.weight": r(ff, d), p + "ffn_up.weight": r(ff, d), p + "ffn_down.weight": r(d, ff)})
    return w


def check(w, cfg, n_layer, label, rng):
    c = dict(cfg, n_layer=n_layer)
    tokens = rng.integers(0, w["token_embd.weight"].shape[0], 24)
    ok = True
    for vo in (False, True):
        wr = rotate(w, c, seed=1, rotate_vo=vo)
        x0, l0 = forward(w, c, tokens, n_layer)
        x1, l1 = forward(wr, c, tokens, n_layer)
        err = np.abs(l0 - l1).max()
        rel = err / np.abs(l0).max()
        # residual stream must equal x Q: check norms per token match
        nerr = np.abs(np.linalg.norm(x0, axis=1) - np.linalg.norm(x1, axis=1)).max() / np.linalg.norm(x0, axis=1).max()
        print(f"[{label}] rotate_vo={vo}: logits max|diff|={err:.3e} (rel {rel:.3e}, max|logit|={np.abs(l0).max():.3f}),"
              f" residual-norm rel diff={nerr:.3e}")
        ok &= rel < 1e-5 and nerr < 1e-5
    return ok


def main():
    rng = np.random.default_rng(0)
    cfg = dict(n_layer=2, d_model=2048, n_head=16, n_head_kv=8, head_dim=128, d_ff=512, vocab=1000,
               rms_eps=1e-6, rope_base=1e6)
    ok = check(random_model(cfg, 2, rng), cfg, 2, "random", rng)
    if "--real" in sys.argv:
        import gguf_io
        meta, w = gguf_io.load("models/Qwen3-1.7B-BF16.gguf")
        rc = gguf_io.config(meta)
        keep = {k: v for k, v in w.items() if not k.startswith("blk.") or int(k.split(".")[1]) < 2}
        keep["token_embd.weight"] = w["token_embd.weight"][:4096]
        del w
        ok &= check(keep, dict(rc, vocab=4096), 2, "real-2-layers", rng)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
