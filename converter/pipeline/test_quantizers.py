"""Tests + real-weight comparison for quantizers.py.

  python converter/pipeline/test_quantizers.py            # unit tests + real-weight table
  python converter/pipeline/test_quantizers.py --unit     # unit tests only
  python converter/pipeline/test_quantizers.py --real     # real-weight table only
Real check uses blk.10.attn_q / blk.10.ffn_down from models/Qwen3-1.7B-BF16.gguf with the calibration Hessians
calib/orig/blk10_H_attn_in.npy / blk10_H_down_in.npy if present (else, or with --synthetic, a synthetic H).
"""
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quantizers as qz  # noqa: E402


def synth_X(n, d, seed=0, n_out=4, out_scale=15.0, spread=0.7, rank=16):
    g = torch.Generator().manual_seed(seed)
    Z = torch.randn(n, d, generator=g)
    Z += torch.randn(n, rank, generator=g) @ torch.randn(rank, d, generator=g) * 0.5   # correlated channels
    scale = torch.exp(torch.randn(d, generator=g) * spread)
    scale[torch.randperm(d, generator=g)[:n_out]] *= out_scale                          # outlier channels
    return Z * scale


def synth_H(d, n=None, seed=0, **kw):
    n = n or max(4096, 2 * d)
    X = synth_X(n, d, seed, **kw)
    return (X.T @ X / n).numpy()


def synth_W(rows, cols, seed=1, n_out=20):
    rng = np.random.default_rng(seed)
    W = (rng.standard_normal((rows, cols)) * 0.02).astype(np.float32)
    idx = rng.integers(0, W.size, n_out)
    W.flat[idx] *= 10
    return W


# ------------------------------------------------------------------------------------------------ unit tests
def unit_tests():
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  PASS " if cond else "  FAIL ") + msg)
        ok &= bool(cond)

    rows, cols, g = 256, 512, 64
    W = synth_W(rows, cols)
    H = synth_H(cols)
    hd = np.diag(H).copy()
    print("unit tests (W %dx%d, group %d)" % (rows, cols, g))

    r = {k: qz.quantize_grid(W, g, k, H=H) for k in ("sym", "asym", "offset")}
    r["adaptive"] = qz.quantize_grid(W, g, "adaptive", frac4=0.1, H=H)
    r["adaptive_l"] = qz.quantize_grid(W, g, "adaptive", frac4=0.1, four="lloyd4", H=H)
    for k in ("asym", "offset", "adaptive", "adaptive_l"):
        check(r[k]["rel_err"] <= r["sym"]["rel_err"] + 1e-6,
              f"{k} weight err {r[k]['rel_err']:.4f} <= sym {r['sym']['rel_err']:.4f}")
    check(abs(r["sym"]["bpw"] - (math.log2(3) + 16 / g)) < 1e-9, f"sym bpw {r['sym']['bpw']:.4f} = log2(3)+16/g")
    check(abs(r["asym"]["bpw"] - (math.log2(3) + 32 / g)) < 1e-9, f"asym bpw {r['asym']['bpw']:.4f}")
    exp_ad = 0.9 * (math.log2(3) + 16 / g) + 0.1 * (2 + 16 / g) + 1 / g
    check(abs(r["adaptive"]["bpw"] - exp_ad) < 1e-3, f"adaptive bpw {r['adaptive']['bpw']:.4f} ~ {exp_ad:.4f}")
    check(abs(r["adaptive"]["frac4"] - 0.1) < 0.01, f"adaptive frac4 {r['adaptive']['frac4']:.3f}")

    # exactness of sym: brute force threshold search on a few groups
    x = W[:4, :g]
    best = []
    for row in x:
        a = np.sort(np.abs(row))[::-1]
        c = np.cumsum(a)
        k = np.arange(1, g + 1)
        best.append((a * a).sum() - (c * c / k).max())
    got = ((x - r["sym"]["W"][:4, :g]) ** 2).sum(1)
    check(np.allclose(got, best, rtol=2e-3, atol=1e-9), "sym = exact optimum (up to fp16 scale rounding)")

    # importance weighting
    rw = qz.quantize_grid(W, g, "sym", H_diag=hd, H=H)
    check(rw["wrel_err"] <= qz.quantize_grid(W, g, "sym", H_diag=hd)["wrel_err"] + 1e-9 and
          rw["output_error"] < r["sym"]["output_error"],
          f"H_diag-weighted sym output err {rw['output_error']:.4f} < plain {r['sym']['output_error']:.4f}")

    gp = qz.gptq(W, H, g, "sym", refine=False)
    gpr = qz.gptq(W, H, g, "sym", refine=True)
    check(gp["output_error"] < 0.8 * r["sym"]["output_error"],
          f"gptq-sym output err {gp['output_error']:.4f} << grid sym {r['sym']['output_error']:.4f}")
    check(gpr["output_error"] <= gp["output_error"] + 1e-7,
          f"refine {gpr['output_error']:.4f} <= no refine {gp['output_error']:.4f}")
    check(abs(gpr["output_error"] - qz.output_error(W, gpr["W"], H)) < 1e-4 * gpr["output_error"] + 1e-7,
          "refine analytic output error == recomputed")
    Hd0, U0, _ = qz._chol_inv_upper(H, 0.01)
    Uref = torch.linalg.cholesky(torch.linalg.inv(Hd0), upper=True)
    relU = float((U0 - Uref).norm() / Uref.norm())
    check(relU < 1e-6, f"flip-Cholesky U == chol(Hinv) (rel diff {relU:.1e})")
    ga = qz.gptq(W, H, g, "adaptive", frac4=0.1)
    check(ga["output_error"] < gpr["output_error"] and abs(ga["frac4"] - 0.1) < 0.01,
          f"gptq-adaptive {ga['output_error']:.4f} < gptq-sym {gpr['output_error']:.4f}, frac4 {ga['frac4']:.3f}")
    for gname in ("asym", "offset"):
        gg = qz.gptq(W, H, g, gname)
        check(gg["output_error"] < r[gname]["output_error"], f"gptq-{gname} {gg['output_error']:.4f} < grid")
    gao = qz.gptq(W, H, g, "sym", act_order=True)
    check(gao["output_error"] < r["sym"]["output_error"], f"gptq act_order {gao['output_error']:.4f} < grid sym")

    # dead columns
    Hd = H.copy(); Hd[:5, :] = 0; Hd[:, :5] = 0
    gd = qz.gptq(W, Hd, g, "sym")
    check(np.isfinite(gd["W"]).all() and np.isfinite(gd["output_error"]), "dead columns handled")

    prev = gpr["output_error"]
    mono = True
    for rk in (4, 8, 16, 32, 64):
        lr = qz.lowrank_patch(W, gpr["W"], rk, H)
        mono &= lr["output_error"] < prev
        print(f"    rank {rk:3d}: output err {lr['output_error']:.4f}  +bpw {lr['bpw_extra']:.4f}")
        prev = lr["output_error"]
    check(mono, "lowrank output err decreases monotonically with rank")
    lp = qz.lowrank_patch(W, r["sym"]["W"], 16)
    check(lp["rel_err"] < r["sym"]["rel_err"], "lowrank (Frobenius, H=None) reduces weight error")
    exp_lr = (16 * (rows + cols) * 8 + (rows + 16) * 16) / (rows * cols)
    check(abs(lp["bpw_extra"] - exp_lr) < 1e-12, f"lowrank bpw_extra {lp['bpw_extra']:.4f}")
    gl = qz.gptq_lowrank(W, H, rank=16, iters=2)
    lr16 = qz.lowrank_patch(W, gpr["W"], 16, H)
    check(gl["output_error"] <= lr16["output_error"] + 1e-7,
          f"gptq_lowrank alt {gl['output_error']:.4f} <= one-shot {lr16['output_error']:.4f}")
    print("unit tests:", "ALL PASS" if ok else "SOME FAILED")
    return ok


# ------------------------------------------------------------------------------------------------ real weights
def load_tensor(path, name):
    from gguf import GGUFReader
    r = GGUFReader(path)
    for t in r.tensors:
        if t.name == name:
            assert t.tensor_type.name == "BF16"
            u = np.asarray(t.data).view(np.uint16)
            return (u.astype(np.uint32) << 16).view(np.float32).copy()
    raise KeyError(name)


def real_table(calib_dir="calib/orig", synthetic=False):
    path = "models/Qwen3-1.7B-BF16.gguf"
    hfile = {"blk.10.attn_q.weight": "blk10_H_attn_in.npy", "blk.10.ffn_down.weight": "blk10_H_down_in.npy"}
    for name in ("blk.10.attn_q.weight", "blk.10.ffn_down.weight"):
        W = load_tensor(path, name)
        rows, cols = W.shape
        hp = os.path.join(calib_dir, hfile[name])
        if not synthetic and os.path.exists(hp):
            H = np.load(hp).astype(np.float32); hsrc = hp
        else:
            H = synth_H(cols, n=max(8192, cols + 2048), seed=3, spread=0.8, n_out=8, out_scale=20.0)
            hsrc = "synthetic"
        H /= np.trace(H) / cols
        hd = np.diag(H).copy()
        t = time.time(); hf = qz.h_factor(H); t_hf = time.time() - t
        t = time.time(); prep = qz.gptq_prepare(H); t_prep = time.time() - t
        print(f"\n{name}  shape {W.shape}  H={hsrc}")
        print(f"(one-off per input, shareable: h_factor {t_hf:.1f}s, gptq_prepare {t_prep:.1f}s; "
              f"gptq times below exclude it)")
        print(f"{'method':36s} {'w.rel.err':>9s} {'out.err':>8s} {'bpw':>6s} {'bpw1.6':>6s} {'bpw2b':>6s} {'time s':>7s}")

        def row(m, r, extra=0.0):
            print(f"{m:36s} {r['rel_err']:9.4f} {r['output_error']:8.4f} {r['bpw'] + extra:6.3f} "
                  f"{r['bpw_1p6'] + extra:6.3f} {r['bpw_2bit'] + extra:6.3f} {r['time']:7.2f}", flush=True)

        for g in (32, 64, 128):
            row(f"sym g{g}", qz.quantize_grid(W, g, "sym", H=H))
        row("sym g64 H_diag-weighted", qz.quantize_grid(W, 64, "sym", H_diag=hd, H=H))
        row("asym g64", qz.quantize_grid(W, 64, "asym", H=H))
        row("offset g64", qz.quantize_grid(W, 64, "offset", H=H))
        row("adaptive(0.1,u4) g64", qz.quantize_grid(W, 64, "adaptive", frac4=0.1, H=H))
        row("adaptive(0.1,lloyd4) g64", qz.quantize_grid(W, 64, "adaptive", frac4=0.1, four="lloyd4", H=H))
        G = lambda *a, **k: qz.gptq(W, H, *a, prep=prep, **k)
        row("gptq-sym g64 (no refine)", G(64, "sym", refine=False))
        gs = G(64, "sym")
        row("gptq-sym g64", gs)
        row("gptq-sym g64 fit_weight=none", G(64, "sym", fit_weight="none"))
        row("gptq-sym g64 act_order", G(64, "sym", act_order=True))
        row("gptq-sym g32", G(32, "sym"))
        row("gptq-sym g128", G(128, "sym"))
        row("gptq-asym g64", G(64, "asym"))
        row("gptq-offset g64", G(64, "offset"))
        row("gptq-adaptive(0.1) g64", G(64, "adaptive", frac4=0.1))
        row("gptq-adaptive(0.1,lloyd4) g64", G(64, "adaptive", frac4=0.1, four="lloyd4"))
        row("gptq-adaptive(0.25) g64", G(64, "adaptive", frac4=0.25))
        row("gptq-adaptive(0.1) g128", G(128, "adaptive", frac4=0.1))
        row("gptq-u4 g64 (pure 2-bit ref)", G(64, "u4"))
        for rk in (16, 32, 64):
            lr = qz.lowrank_patch(W, gs["W"], rk, H, hfac=hf)
            lr["time"] += gs["time"]
            row(f"gptq-sym g64 + lowrank r{rk}", dict(gs, **{k: lr[k] for k in ("rel_err", "output_error", "time")}),
                lr["bpw_extra"])
        gl = qz.gptq_lowrank(W, H, rank=32, iters=2, hfac=hf, prep=prep)
        row("gptq-sym g64 + r32 alternating", gl, gl["bpw_extra"])


if __name__ == "__main__":
    torch.manual_seed(0)
    args = sys.argv[1:]
    ok = True
    if "--real" not in args:
        ok = unit_tests()
    if "--unit" not in args:
        real_table(synthetic="--synthetic" in args)
    sys.exit(0 if ok else 1)
