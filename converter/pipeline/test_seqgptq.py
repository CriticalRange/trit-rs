"""Tests for seqgptq.py.

  python converter/pipeline/test_seqgptq.py          tiny random Qwen3: forward/Hessian equivalence, no-quant identity,
                                                   GPTAQ closed form, seq vs gptaq asymmetric error
  python converter/pipeline/test_seqgptq.py --real   + first 3 layers of the real model on 4 calibration sequences
"""
import os, sys, tempfile
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib, seqgptq as sg
from test_calib import tiny_model


class DictModel(dict):
    def set(self, k, W):
        self[k] = np.asarray(W, np.float32)


def reference(w, cfg, toks, n_layers):
    """calib._block layer by layer with Hessian hooks -> (hidden states, {(i,name): H})."""
    x = torch.from_numpy(w["token_embd.weight"])[toks].contiguous()
    cos, sin = calib._rope_cache(cfg, toks.shape[1])
    n = toks.numel()
    Hs = {}
    for i in range(n_layers):
        L = calib._Layer(w, cfg, i)
        acc = {}
        def mk(name):
            def f(t):
                t2 = t.reshape(-1, t.shape[-1]); g = (t2.T @ t2).double()
                acc[name] = acc[name] + g if name in acc else g
            return f
        hooks = {nm: mk(nm) for nm in calib.HESS_NAMES}
        for b0 in range(0, toks.shape[0], 8):
            x[b0:b0 + 8] = calib._block(L, cfg, x[b0:b0 + 8], cos, sin, hooks)
        for nm in calib.HESS_NAMES:
            Hs[(i, nm)] = (acc[nm] / n).float().numpy()
    return x, Hs


def check_equivalence(w, cfg, toks, n_layers, tag):
    opt = dict(mode="seq", group=16, grid="sym", frac4=0.1, damp=0.01, act_order=False, alpha=1.0, no_quant=True)
    xr, Hr = reference(w, cfg, toks, n_layers)
    with tempfile.TemporaryDirectory() as d:
        m = DictModel(w)
        _, X, Xq = sg.run_layers(m, cfg, toks, opt, n_layers=n_layers, hess_dir=d, log=lambda s: None)
        dx = float((X - xr).abs().max()); dq = float((Xq - X).abs().max())
        dh = max(float(np.abs(np.load(os.path.join(d, f"blk{i}_{nm}.npy")) - Hr[(i, nm)]).max()
                       / (np.abs(Hr[(i, nm)]).max() + 1e-30)) for i in range(n_layers) for nm in calib.HESS_NAMES)
    print(f"[{tag}] no-quant: max|X - calib| = {dx:.3e}, max|X~ - X| = {dq:.3e}, max rel |H~ - H_calib| = {dh:.3e}")
    assert dx == 0.0 and dq == 0.0 and dh < 1e-6
    for k in w:
        assert m[k] is w[k] or np.array_equal(m[k], w[k]), k


def test_closed_form():
    rng = np.random.default_rng(0)
    n, d, o = 4000, 48, 20
    X = rng.standard_normal((n, d)) @ rng.standard_normal((d, d))
    Xt = X + 0.3 * rng.standard_normal((n, d))
    W = rng.standard_normal((o, d))
    Ht, D = Xt.T @ Xt / n, (X - Xt).T @ Xt / n
    Mt = np.linalg.solve(Ht, D.T)
    Ws = W + W @ Mt.T
    obj = lambda Q: np.sum((X @ W.T - Xt @ Q.T) ** 2)
    grad = -2 * (W @ X.T @ Xt) + 2 * Ws @ Xt.T @ Xt
    assert np.abs(grad).max() < 1e-6 * np.abs(W @ X.T @ Xt).max()
    assert obj(Ws) < obj(W)
    # obj(Q) = ||(Ws - Q) Xt||^2 + const for any Q
    Q1, Q2 = rng.standard_normal((o, d)), rng.standard_normal((o, d))
    lhs = obj(Q1) - obj(Q2)
    rhs = np.sum(((Ws - Q1) @ Xt.T) ** 2) - np.sum(((Ws - Q2) @ Xt.T) ** 2)
    assert abs(lhs - rhs) < 1e-8 * abs(lhs)
    print(f"closed form: obj(W)={obj(W):.1f} > obj(W*)={obj(Ws):.1f}; decomposition exact")


def test_tiny_quant():
    cfg, w = tiny_model(seed=1, L=3)
    toks = torch.from_numpy(np.random.default_rng(2).integers(0, cfg["vocab"], (16, 64)))
    res = {}
    for mode in ("seq", "gptaq"):
        opt = dict(mode=mode, group=16, grid="sym", frac4=0.1, damp=0.01, act_order=False, alpha=1.0)
        st, X, Xq = sg.run_layers(DictModel(w), cfg, toks, opt, log=lambda s: None)
        res[mode] = (np.mean(list(st["asym"].values())), st["layers"][-1]["drift"])
    print("tiny 3-layer: mean asym err / final drift  seq %.4f / %.4f   gptaq %.4f / %.4f" % (*res["seq"], *res["gptaq"]))
    assert res["gptaq"][0] < res["seq"][0]


def test_real(n_layers=3, n_seq=4):
    model = sg.LazyModel("models/Qwen3-1.7B-BF16.gguf")
    cfg = sg.calib_cfg(model.meta)
    ids = np.load("calib/train_ids.npy")
    toks = torch.from_numpy(ids[:n_seq * 512].astype(np.int64).reshape(n_seq, 512))
    keys = ["token_embd.weight"] + [k for k in model if any(k.startswith(f"blk.{i}.") for i in range(n_layers))]
    w = {k: model[k] for k in keys}
    check_equivalence(w, cfg, toks, n_layers, "real model, %d layers x %d seq" % (n_layers, n_seq))
    for mode in ("seq", "gptaq"):
        opt = dict(mode=mode, group=64, grid="sym", frac4=0.1, damp=0.01, act_order=False, alpha=1.0)
        st, _, _ = sg.run_layers(DictModel(w), cfg, toks, opt, n_layers=2, log=lambda s: None)
        print(f"[real {mode}] 2 layers: " + "  ".join(f"L{r['layer']} out {r['out_err']:.4f} asym {r['asym_err']:.4f} "
                                                      f"drift {r['drift']:.4f}" for r in st["layers"]))


def test_cuda(w, cfg, toks, n_layers, tag):
    """CUDA forward vs CPU forward (not bitwise: different GEMM kernels), no-quant and quantized."""
    for nq in (True, False):
        opt = dict(mode="gptaq", group=64 if cfg["d_model"] > 64 else 16, grid="sym", frac4=0.1, damp=0.01,
                   act_order=False, alpha=1.0, no_quant=nq)
        out = {}
        for dev in ("cpu", "cuda"):
            st, X, Xq = sg.run_layers(DictModel(w), cfg, toks, opt, n_layers=n_layers, batch=2, device=dev,
                                      log=lambda s: None)
            out[dev] = (X, Xq, st)
        rx = float((out["cuda"][0] - out["cpu"][0]).norm() / out["cpu"][0].norm())
        rq = float((out["cuda"][1] - out["cpu"][1]).norm() / out["cpu"][1].norm())
        ea = [np.mean(list(out[d][2]["asym"].values())) for d in ("cpu", "cuda")]
        print(f"[{tag} cuda vs cpu, no_quant={nq}] rel|dX| {rx:.2e} rel|dX~| {rq:.2e}  asym cpu {ea[0]:.5f} cuda {ea[1]:.5f}")
        assert rx < 1e-4 and (nq or abs(ea[0] - ea[1]) < 0.05 * ea[0] + 1e-6)


if __name__ == "__main__":
    if "--cuda" in sys.argv:
        cfg, w = tiny_model(seed=0, L=3)
        toks = torch.from_numpy(np.random.default_rng(1).integers(0, cfg["vocab"], (6, 32)))
        test_cuda(w, cfg, toks, 3, "tiny")
        model = sg.LazyModel("models/Qwen3-1.7B-BF16.gguf")
        cfg = sg.calib_cfg(model.meta)
        ids = np.load("calib/train_ids.npy")
        toks = torch.from_numpy(ids[:4 * 512].astype(np.int64).reshape(4, 512))
        w = {k: model[k] for k in ["token_embd.weight"] + [k for k in model if k.startswith(("blk.0.", "blk.1."))]}
        test_cuda(w, cfg, toks, 2, "real 2 layers x 4 seq")
        print("cuda tests passed"); sys.exit(0)
    cfg, w = tiny_model(seed=0, L=3)
    toks = torch.from_numpy(np.random.default_rng(1).integers(0, cfg["vocab"], (12, 32)))
    check_equivalence(w, cfg, toks, 3, "tiny")
    test_closed_form()
    test_tiny_quant()
    if "--real" in sys.argv:
        test_real()
    print("all tests passed")
