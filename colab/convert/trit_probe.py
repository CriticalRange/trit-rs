"""PROBE: try quantizer settings for chosen matrix kinds on the REAL Hessians of a few layers, before a full conversion.

    import trit_run; trit_run.probe_run(cfg)       # notebook: PROBE = True

For every probe layer (cfg.probe_layers) and matrix kind (cfg.probe_kinds) every candidate setting is run with the
calibration statistics of 4/5 of the calibration batches ("fit") and scored on the held-out 1/5 (cfg.probe_holdout):

  ho_asym  = ||W X - Q X~||^2 / ||W X||^2  on held-out tokens   <- the number to pick by: how far the layer output of the
             quantized model (input X~ from the quantized upstream) is from the ORIGINAL model's output (input X)
  ho_out   = ||(W - Q) X~||^2 / ||W X~||^2 held-out  (the pipeline's out_err, but held-out)
  fit_out  = the same in-sample (= the out_err the conversion log prints; includes the GPTAQ shift W -> Wt)
  q_err    = ||(Wt - Q) X~||^2 / ||W X~||^2 in-sample: the pure quantization error vs the GPTQ target
  sat      = fraction of codes at the two ends of the grid

Reference rows: "bf16 W" (no quantization: ho_asym = what the upstream error alone costs at this matrix) and
"bf16 GPTAQ target" (Wt unquantized: whether the GPTAQ shift generalizes to held-out tokens).
Upstream layers: with cfg.reuse_from (an earlier run's folder) their codes are loaded, so X~ is realistic and GPTAQ has
something to compensate; otherwise upstream layers stay original (X~ = X inside the probe layer, GPTAQ rows are skipped).
Activation diagnostics per input: share of trace(H) carried by the top 1% tokens / the first token of each sequence,
top eigenvalue share and the fraction of the spectrum below the damping (0.01 * mean diag).
"""
import json
import math
import os
import time

import numpy as np
import torch

import trit_core as tc
import gptq_fast as gf

UP = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "attn_out", "gate_proj": "mlp_in",
      "up_proj": "mlp_in", "down_proj": "mlp_down"}


def candidates(cfg, kind, gptaq, full):
    """[(name, spec, cfg overrides that select it in a full run or None)]."""
    base = {"hi": True, "bits": 4, "scale": "mse", "act": True, "damp": cfg.damp_of(kind), "alpha": cfg.alpha_of(kind),
            "group": 32, "refine": True, "fd": cfg.factor_dtype, "had": True}
    C = [("bf16 W (no quantization)", {"ref": "W"}, None)]
    if gptaq:
        C.append((f"bf16 GPTAQ target (alpha {base['alpha']:g})", {"ref": "Wt", **base}, None))
    C.append(("2-bit mix (old, this matrix's frac4)", dict(base, hi=False), None))
    C.append(("q4 current hi path", base, {}))
    C.append(("q4 scale mse2 (free sign)", dict(base, scale="mse2"), {"hi_scale": "mse2"}))
    C.append(("q4 scale max (llama.cpp)", dict(base, scale="max"), {"hi_scale": "max"}))
    C.append(("q4 dynamic scales (no act-order)", dict(base, act=False), {"hi_act_order": False}))
    C.append(("q4 dynamic + mse2", dict(base, act=False, scale="mse2"), {"hi_act_order": False, "hi_scale": "mse2"}))
    for d in (0.001, 0.003, 0.01, 0.03, 0.1):
        if abs(d - base["damp"]) > 1e-12:
            C.append((f"q4 damp {d:g}", dict(base, damp=d), {"damp_kinds": {kind: d}}))
    if gptaq:
        for a in (0.0, 0.25, 0.5, 1.0):
            if abs(a - base["alpha"]) > 1e-12:
                C.append((f"q4 GPTAQ alpha {a:g}", dict(base, alpha=a), {"alpha_kinds": {kind: a}}))
    C.append(("q8 (8.5 bpw)", dict(base, bits=8), {"hi_bits": 8}))
    if full:
        C.append(("q4 refine off", dict(base, refine=False), None))
        C.append(("q4 fp32 factorization", dict(base, fd="float32"), None))
        C.append(("q4 fp64 factorization", dict(base, fd="float64"), None))
        C.append(("q4 RTN (no GPTQ)", dict(base, rtn=True), None))
        C.append(("q4 no Hadamard (diagnostic)", dict(base, had=False), None))
        C.append(("q4 no Hadamard, top-16 inputs exact (diag.)", dict(base, had=False, keep=16), None))
        C.append(("q4 group 64 (diag., no engine kernel)", dict(base, group=64), None))
        C.append(("q4 group 128 (diag., no engine kernel)", dict(base, group=128), None))
    return C


def _quad(A, S, B):
    return float(((A @ S) * B).double().sum())


def _act_diag(s_fit, s_ho, H, damp):
    tn = torch.cat(s_fit.get("tn", []) + s_ho.get("tn", [])).double()
    out = {}
    if tn.numel():
        srt = tn.sort(descending=True).values
        out["top1pct_tok_share"] = float(srt[:max(1, len(srt) // 100)].sum() / srt.sum())
        out["first_tok_share"] = float((s_fit.get("first", 0.0) + s_ho.get("first", 0.0)) / float(srt.sum()))
    try:
        ev = torch.linalg.eigvalsh(H.float()).double().clamp_min(0)
        md = float(torch.diagonal(H).mean())
        out["top_eig_share"] = float(ev[-1] / ev.sum())
        out["frac_eig_below_damp"] = float((ev < damp * md).double().mean())
    except Exception as e:                                   # noqa: BLE001  (diagnostic only)
        out["eig_error"] = str(e)[:80]
    return out


def _run(spec, W, H, D, dev, preps, frac4, cfg, Hn):
    """-> (Q, Wt, sat, bpw) in the ROTATED basis (W, H, D rotated)."""
    if spec.get("ref") == "W":
        return W, W, float("nan"), 16.0
    fd = {"auto": None, "float32": torch.float32, "float64": torch.float64}[spec["fd"]]
    if not spec["had"] and Hn is not None:                   # un-rotate, quantize, rotate back
        Hd = Hn.double()
        Wu, Hu = W @ Hn.T, Hd @ H @ Hd.T
        Du = Hd @ D @ Hd.T if D is not None else None
        keep = None
        if spec.get("keep"):
            keep = torch.zeros(W.shape[1], dtype=torch.bool, device=dev)
            keep[torch.diagonal(Hu).topk(spec["keep"]).indices] = True
        Q, Wt, sat, bpw = _run(dict(spec, had=True, keep_mask=keep), Wu, Hu, Du, dev, {}, frac4, cfg, None)
        return Q @ Hn, Wt @ Hn, sat, bpw
    pk = (spec["damp"], spec["act"], spec["fd"], id(H))
    if pk not in preps:
        preps[pk] = gf.prepare(H, spec["damp"], fd, dev, act_order=spec["act"])
    prep = preps[pk]
    Wt = gf.gptaq_target(W, D, prep, spec["alpha"]) if (D is not None and spec["alpha"]) else W.clone()
    if spec.get("ref") == "Wt":
        return Wt, Wt, float("nan"), 16.0
    if spec.get("rtn"):
        import quantizers as qz
        g = spec["group"]
        X = Wt.reshape(-1, g)
        h = prep["Hdiag"].reshape(1, -1, g).expand(Wt.shape[0], -1, g).reshape(-1, g)
        s = qz.fit_uniform(X, h, "q4", spec["scale"])
        return (s[:, None] * torch.round(X / s[:, None]).clamp(-8, 7)).reshape(Wt.shape), Wt, float("nan"), 4.5
    if not spec["hi"]:
        r = gf.gptq_multi([Wt], H, prep, group=cfg.group, grid=cfg.grid, frac4=[frac4])[0]
        return r["W"], Wt, float("nan"), r["bpw"]
    grid = "q4" if spec["bits"] == 4 else "q8"
    if (spec["bits"] == 4 and spec["scale"] == "mse" and spec["act"] and spec["refine"] and spec["group"] == 32
            and spec.get("keep_mask") is None):
        r = gf.gptq_multi([Wt], H, prep, group=32, grid="q4", frac4=0.0)[0]
        Kq = r["codes"]
        sat = float(((Kq == 0) | (Kq == 15)).float().mean())
    else:
        r = gf.gptq_uniform([Wt], H, prep, grid=grid, group=spec["group"], scale=spec["scale"], refine=spec["refine"],
                            keep=spec.get("keep_mask"))[0]
        sat = r["sat"]
    return r["W"], Wt, sat, r["bpw"]


@torch.no_grad()
def probe_matrix(m, kind, st_fit, st_ho, cfg, had, dev, log, gptaq_ok):
    n, nh = st_fit["n"], st_ho["n"]
    H = st_fit["H"].to(dev) / n
    C = st_fit["C"].to(dev) / n if "C" in st_fit else None
    D = (C - H) if (C is not None and cfg.method == "gptaq") else None
    Hh, Ch, Hxh = (st_ho[k].to(dev) / nh for k in ("H", "C", "Hx"))
    gptaq = D is not None and gptaq_ok and float(D.abs().max()) > 0
    if not gptaq:
        D = None
    Hn = had.get(m.in_features, dev)
    W = (m.w_dev if m.w_dev is not None else m.w_cpu.to(dev)).float()
    W = (W @ Hn if Hn is not None else W).contiguous()
    Hf, Hhf, Chf, Hxhf = H.float(), Hh.float(), Ch.float(), Hxh.float()
    den_fit, den_ho, den_hx = _quad(W, Hf, W), _quad(W, Hhf, W), _quad(W, Hxhf, W)
    frac4 = cfg.frac4 if m.frac4 is None else m.frac4
    rows, preps = [], {}
    for name, spec, ov in candidates(cfg, kind, gptaq, cfg.probe_set == "full"):
        t0 = time.time()
        try:
            Q, Wt, sat, bpw = _run(spec, W, H, D, dev, preps, frac4, cfg, Hn)
        except (RuntimeError, torch.OutOfMemoryError) as e:
            log(f"    {name}: FAILED {str(e)[:100]}")
            continue
        if dev.type == "cuda":
            torch.cuda.synchronize()
        E = W - Q
        rec = {"name": name, "cfg": ov, "bpw": bpw, "sat": sat, "sec": round(time.time() - t0, 2),
               "fit_out": _quad(E, Hf, E) / den_fit,
               "q_err": _quad(Wt - Q, Hf, Wt - Q) / den_fit,
               "ho_out": _quad(E, Hhf, E) / den_ho,
               "ho_asym": (den_hx - 2 * _quad(W, Chf, Q) + _quad(Q, Hhf, Q)) / den_hx}
        rows.append(rec)
        del Q, Wt, E
    del preps
    diag = _act_diag(st_fit, st_ho, H, cfg.damp_of(kind))
    return rows, diag, gptaq


def print_rows(rows, log):
    base = next((r for r in rows if r["name"] == "q4 current hi path"), None)
    log(f"    {'candidate':44s} {'bpw':>5s} {'ho_asym':>9s} {'vs cur':>7s} {'ho_out':>9s} {'fit_out':>9s} {'q_err':>9s} "
        f"{'sat':>6s} {'sec':>6s}")
    for r in rows:
        rel = r["ho_asym"] / base["ho_asym"] if base and base["ho_asym"] > 0 else float("nan")
        log(f"    {r['name']:44s} {r['bpw']:5.2f} {r['ho_asym']:9.5f} {rel:7.3f} {r['ho_out']:9.5f} {r['fit_out']:9.5f} "
            f"{r['q_err']:9.5f} {r['sat']:6.3f} {r['sec']:6.1f}")


def summarize(results, cfg, log):
    """Geometric mean over the probe layers of ho_asym / ho_asym(current hi path), per kind; recommendation."""
    log("=== PROBE SUMMARY: held-out layer-output error ho_asym relative to the current hi path (geometric mean over layers;"
        " < 1 = better) ===")
    summary, rec_cfg = {}, {}
    noise = 0.03
    for kind in cfg.probe_kinds:
        per = {}
        for res in results:
            if res["kind"] != kind:
                continue
            base = next((r["ho_asym"] for r in res["rows"] if r["name"] == "q4 current hi path"), None)
            if not base:
                continue
            for r in res["rows"]:
                per.setdefault(r["name"], {"v": [], "cfg": r["cfg"], "bpw": r["bpw"], "abs": []})
                per[r["name"]]["v"].append(max(r["ho_asym"], 1e-12) / base)
                per[r["name"]]["abs"].append(r["ho_asym"])
        if not per:
            continue
        log(f"  {kind}:")
        rows = []
        for name, d in per.items():
            gm = float(np.exp(np.mean(np.log(d["v"]))))
            rows.append({"name": name, "ratio": gm, "ho_asym_mean": float(np.mean(d["abs"])), "cfg": d["cfg"], "bpw": d["bpw"],
                         "n": len(d["v"])})
            log(f"    {name:44s} x{gm:6.3f}   mean ho_asym {np.mean(d['abs']):.5f}   ({d['bpw']:.2f} bpw)")
        summary[kind] = rows
        q4 = [r for r in rows if r["cfg"] is not None and r["cfg"].get("hi_bits", 4) == 4 and r["name"] != "q4 current hi path"]

        def best(filter_fn):
            c = [r for r in q4 if filter_fn(r["cfg"])]
            c.sort(key=lambda r: r["ratio"])
            return c[0] if c and c[0]["ratio"] < 1 - noise else None
        for grp, fn in (("scale/order", lambda c: set(c) <= {"hi_scale", "hi_act_order"}),
                        ("damp", lambda c: "damp_kinds" in c), ("alpha", lambda c: "alpha_kinds" in c)):
            b = best(fn)
            if b:
                log(f"    -> best {grp}: {b['name']} (x{b['ratio']:.3f})")
                for k, v in b["cfg"].items():
                    if isinstance(v, dict):
                        rec_cfg.setdefault(k, {}).update(v)
                    else:
                        rec_cfg.setdefault("_votes_" + k, []).append(v)
    out = {}
    for k, v in rec_cfg.items():
        if k.startswith("_votes_"):
            vals = [json.dumps(x) for x in v]
            top = max(set(vals), key=vals.count)
            out[k[len("_votes_"):]] = json.loads(top)
        else:
            out[k] = v
    if out:
        log("  RECOMMENDED overrides (each factor was probed alone; gains below 3% are treated as noise):")
        for k, v in out.items():
            log(f"    {k.upper()} = {v!r}")
    else:
        log("  no candidate beat the current hi path by more than 3% on held-out tokens: keep the current settings")
    q8 = {k: next((r["ratio"] for r in rows if r["name"].startswith("q8")), None) for k, rows in summary.items()}
    log("  8-bit (q8_0, +4 bpw on these matrices) vs current q4: " + ", ".join(f"{k} x{v:.3f}" for k, v in q8.items() if v))
    return {"per_kind": summary, "recommended": out}


@torch.no_grad()
def probe(model, tok, groups, cfg, calib, io, log=print):
    t0 = time.time()
    dev = tc.model_device(model)
    dtype = getattr(torch, cfg.dtype)
    had = tc.HadCache(cfg.had_seed, cfg.had)
    nl = len(groups)
    layers = sorted({int(x) for x in cfg.probe_layers if 0 <= int(x) < nl})
    kinds = tuple(cfg.probe_kinds)
    if not layers:
        raise ValueError(f"probe_layers {cfg.probe_layers}: none in 0..{nl - 1}")
    tc.release_all(groups)
    tc.mark_hi(groups, cfg, lambda *a: None)
    if cfg.alloc != "flat":
        tc.alloc_frac4(model, groups, cfg, lambda *a: None)
    up = os.path.join(cfg.reuse_from, "codes") if cfg.reuse_from else ""
    if up and not os.path.isdir(up):
        log(f"PROBE: {up} not found -> upstream layers stay original (no GPTAQ rows)")
        up = ""
    ids, mask = calib
    streams = tc.Streams(model, ids, mask, cfg, log)
    nb = streams.n_batches()
    hk = cfg.probe_holdout if nb >= cfg.probe_holdout else max(2, nb)
    if nb < 2:
        raise ValueError("PROBE needs >= 2 calibration batches (raise n_seq or lower batch)")
    log(f"=== PROBE: layers {layers}, kinds {list(kinds)}, set {cfg.probe_set}; {nb} batches, every {hk}-th held out; "
        f"upstream: {'codes of ' + cfg.reuse_from if up else 'ORIGINAL weights (X~ = X: GPTAQ inactive inside the probe)'} ===")
    pf = tc.Prefetcher(groups, dev, cfg.prefetch and cfg.resident)
    results = []
    n_up = 0
    try:
        for i in range(max(layers) + 1):
            gl = groups[i]
            pf.get(i)
            if i + 1 <= max(layers):
                pf.request(i + 1)
            if i in layers:
                ti = time.time()
                streams.i = i
                st_fit, st_ho = tc.layer_statistics(gl, streams, cfg, had, True, dev, holdout_every=hk)
                for g, mods in gl:
                    for m in mods:
                        kind = tc.matrix_kind(m.name)
                        if kind not in kinds:
                            continue
                        log(f"  layer {i} {kind} {m.out_features}x{m.in_features}"
                            f"{' kv-shared' if tc.is_kv_shared(tc.text_model(model), i) else ''}: "
                            f"{st_fit[g]['n']} fit / {st_ho[g]['n']} held-out tokens "
                            f"({st_fit[g]['n'] / m.in_features:.1f}x in_features)")
                        rows, diag, gq = probe_matrix(m, kind, st_fit[g], st_ho[g], cfg, had, dev, log, n_up > 0)
                        log("    activations: " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                                         for k, v in diag.items()))
                        print_rows(rows, log)
                        results.append({"layer": i, "kind": kind, "shape": [m.out_features, m.in_features],
                                        "tokens_fit": st_fit[g]["n"], "tokens_ho": st_ho[g]["n"], "gptaq": gq,
                                        "act_diag": diag, "rows": rows})
                del st_fit, st_ho
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                log(f"  layer {i} probed in {time.time() - ti:.0f}s (elapsed {(time.time() - t0) / 60:.1f} min)")
            if up and tc.load_layer_codes(cfg, io, gl, had, dev, dtype, root=cfg.reuse_from):
                for m in tc.layer_qlinears(gl):
                    m.load(dev, orig=False, quant=True)
                n_up += 1
            streams.advance(i)
            pf.release(i)
    finally:
        for m in tc.all_qlinears(groups):
            m.w_q = m.wq_dev = None
            m.had = None
        tc.release_all(groups)
    summ = summarize(results, cfg, log)
    out = {"layers": layers, "kinds": list(kinds), "set": cfg.probe_set, "holdout_every": hk, "upstream_codes": bool(up),
           "results": results, "summary": summ, "seconds": round(time.time() - t0)}
    io.put_json("probe.json", out)
    log(f"PROBE done in {(time.time() - t0) / 60:.1f} min -> probe.json")
    return out
