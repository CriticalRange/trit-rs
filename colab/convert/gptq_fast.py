"""Fast act-order GPTQ with ternary / adaptive grids - same algorithm and outputs as quantizers.gptq(act_order=True).

What is different from quantizers.gptq (results identical with factor_dtype=float64, float noise with float32):
  * explicit device (no global default device; several GPUs can work in parallel threads)
  * one factorization per Hessian: quantizers.gptq_prepare() built an (unused under act_order) inverse factor and
    gptq() then factorized the permuted Hessian again; here only the permuted one is built.  The GPTAQ correction
    W D Hd^-1 reuses the same factor (Hd^-1 = P^T U^T U P) instead of a separate LU solve.
  * float32 factorization by default on GPUs with slow float64 (L4, T4, RTX / G4 class): ~30x faster there.
  * matrices sharing one Hessian (q/k/v, gate/up) are swept together (rows are independent given H and the static
    act-order grids, which are still fitted per matrix -> identical adaptive 3/4-level selection)
  * no host<->device sync inside the column loop (the old code synced on every column in _mids/.all()); decision
    thresholds of all groups are precomputed once
  * row chunks bound the GPU memory of the sweep (rows are independent); refine chunk size from free memory.
"""
import time

import torch

import quantizers as qz


def _M(name, dev):
    return qz._GRIDS[name][0].to(dev)


def fit(X, h, name, weighted, chunk=65536):
    """quantizers._fit on X's device."""
    M = _M(name, X.device)
    th, Ls, es = [], [], []
    for s in range(0, X.shape[0], chunk):
        x, hh = X[s:s + chunk], h[s:s + chunk]
        t = qz._FITTERS[name](x, hh, weighted)
        L = t @ M.T
        th.append(t)
        Ls.append(L)
        es.append(qz._err(x, hh, L))
    return torch.cat(th), torch.cat(Ls), torch.cat(es)


def fast_fp64(dev):
    """GPUs with full-rate float64 (A100 / H100 / B200 class: compute capability x.0 >= 8.0)."""
    if dev.type != "cuda":
        return True
    major, minor = torch.cuda.get_device_capability(dev)
    return minor == 0 and major >= 8


def prepare(H, damp=0.01, factor_dtype=None, device=None, act_order=True):
    """H (in, in) float64 (any device) -> dict(Hd damped float64 diag, perm, U (upper, U^T U = Hp^-1 with Hp the
    act-order permuted damped Hessian), dtype).  Mirrors quantizers._chol_inv_upper + the act-order refactorization.
    act_order=False: natural column order (perm = identity; for gptq_uniform(dynamic=True))."""
    dev = torch.device(device) if device is not None else H.device
    if factor_dtype is None:
        factor_dtype = torch.float64 if fast_fp64(dev) else torch.float32
    with torch.device(dev):
        Hd = H.to(dev, torch.float64).clone()
        dead = torch.diagonal(Hd) <= 0
        Hd[dead, :] = 0
        Hd[:, dead] = 0
        d = torch.diagonal(Hd)
        live = ~dead
        live_mean = d[live].mean() if bool(live.any()) else torch.tensor(1.0, dtype=Hd.dtype)
        d[dead] = live_mean
        d += damp * live_mean
        n = Hd.shape[0]
        Hdiag = d.clone()
        perm = torch.argsort(Hdiag.float(), descending=True) if act_order else torch.arange(n)
        Hp = Hd[perm][:, perm]
        del Hd
        Hp = Hp.to(factor_dtype).flip(0, 1).contiguous()          # J Hp J
        lm = float(torch.diagonal(Hp).mean())
        U = None
        for k in range(10):
            Lr, info = torch.linalg.cholesky_ex(Hp)
            if int(info) == 0 and bool(torch.isfinite(Lr).all()):
                eye = torch.eye(n, dtype=factor_dtype)
                U = torch.linalg.solve_triangular(Lr, eye, upper=False)
                del eye, Lr
                U = U.flip(0, 1)                                     # J L^-1 J, upper
                if bool(torch.isfinite(U).all()):
                    break
                U = None
            if factor_dtype == torch.float32 and k == 1:              # escalate precision before damping more
                factor_dtype = torch.float64
                Hp = Hp.double()
                continue
            Hp.diagonal().add_((10.0 ** k) * 1e-4 * lm)
        if U is None:
            raise RuntimeError("Hessian not positive definite even after damping")
        del Hp
        return {"Hdiag": Hdiag.float(), "perm": perm, "U": U.float().contiguous(), "factor_dtype": str(factor_dtype),
                "device": dev, "act_order": bool(act_order)}


def gptaq_target(W, D, prep, alpha):
    """W + alpha W D Hd^-1  (W (rows, in) float32, D = (C - H) (in, in))."""
    perm, U = prep["perm"], prep["U"]
    Z = W @ D.to(W.device, torch.float32)
    Zp = Z[:, perm]
    Y = (Zp @ U.T) @ U
    out = torch.empty_like(Y)
    out[:, perm] = Y
    return W + alpha * out


def _static_grids(W, Hdiag, names, frac4, group, mix):
    rows, cols = W.shape
    G = cols // group
    X = W.reshape(rows * G, group)
    hpre = Hdiag.reshape(1, G, group).expand(rows, G, group).reshape(rows * G, group)
    thA, LA, eA = fit(X, hpre, names[0], True)
    thA, LA = mix.pad(thA, LA)
    types = torch.zeros(rows * G, dtype=torch.long)
    if len(names) > 1:
        thB, LB, eB = fit(X, hpre, names[1], True)
        thB, LB = mix.pad(thB, LB)
        sel = qz._select_adaptive(eA, eB, frac4)
        thA = torch.where(sel[:, None], thB, thA)
        LA = torch.where(sel[:, None], LB, LA)
        types[sel] = 1
    return thA.reshape(rows, G, -1), LA.reshape(rows, G, -1), types.reshape(rows, G)


def _mids_all(L):
    """L (G, R, K) sorted levels -> thresholds (G, R, K-1), +inf for padded duplicate levels; ok=False if unsorted."""
    ok = bool((L[..., 1:] >= L[..., :-1]).all())
    m = (L[..., 1:] + L[..., :-1]) * 0.5
    m = torch.where(L[..., 1:] > L[..., :-1], m, torch.full_like(m, float("inf")))
    return m.contiguous(), ok


def _sweep(Wt, U, gid, LG, MG, ok, blocksize):
    """GPTQ column sweep (permuted order). Wt (cols, r) permuted weights (modified), LG (G, r, K), MG mids."""
    cols, r = Wt.shape
    Qt = torch.empty(cols, r)
    IDXt = torch.empty(cols, r, dtype=torch.int8)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = Wt[i1:i2].clone()
        Err1 = torch.empty(i2 - i1, r)
        U1 = U[i1:i2, i1:i2]
        dU = torch.diagonal(U1)
        for i in range(i2 - i1):
            col = i1 + i
            g = gid[col]
            w = W1[i]
            L = LG[g]
            if ok:
                idx = torch.searchsorted(MG[g], w[:, None]).squeeze(1)
                q = L.gather(1, idx[:, None]).squeeze(1)
            else:
                q, idx = qz._nearest(w, L)
            Qt[col] = q
            IDXt[col] = idx
            err = (w - q) / dU[i]
            W1[i:].addr_(U1[i, i:], err, alpha=-1.0)
            Err1[i] = err
        if i2 < cols:
            Wt[i2:].addmm_(U[i1:i2, i2:].T, Err1, alpha=-1.0)
    return Qt, IDXt


def gptq_multi(Ws, H, prep, group=64, grid="adaptive", frac4=0.25, base="sym", four="u4", blocksize=128,
               refine=True, row_chunk=None, refine_elems=3e7):
    """GPTQ (act_order, static grids, refine) of several matrices sharing one Hessian.

    Ws: list of float32 (rows_k, in) on prep's device; H: the UNDAMPED Hessian (used by refine, as quantizers.gptq).
    Returns a list of dicts like quantizers.gptq (W / codes / theta / types as tensors on the device)."""
    dev = prep["device"]
    t0 = time.time()
    with torch.device(dev):
        names = qz._grid_names(grid, base, four)
        mix = qz._Mix(names)
        mix.Mall = mix.Mall.to(dev)
        Hdiag, perm, U = prep["Hdiag"], prep["perm"], prep["U"]
        cols = Ws[0].shape[1]
        assert cols % group == 0 and all(W.shape[1] == cols for W in Ws)
        G = cols // group
        f4 = list(frac4) if isinstance(frac4, (list, tuple)) else [frac4] * len(Ws)      # per matrix (alloc="sens")
        assert len(f4) == len(Ws)
        statics = [_static_grids(W, Hdiag, names, f, group, mix) for W, f in zip(Ws, f4)]
        rows = [W.shape[0] for W in Ws]
        R = sum(rows)
        gid = (perm // group).tolist()
        if row_chunk is None or row_chunk <= 0:
            row_chunk = R
        Qs, IDXs = [], []
        Wcat = torch.cat(Ws, 0) if len(Ws) > 1 else Ws[0]
        Lcat = torch.cat([s[1] for s in statics], 0) if len(Ws) > 1 else statics[0][1]
        for r0 in range(0, R, row_chunk):
            r1 = min(R, r0 + row_chunk)
            Wt = Wcat[r0:r1].T[perm].contiguous()
            LG = Lcat[r0:r1].permute(1, 0, 2).contiguous()               # (G, r, K)
            MG, ok = _mids_all(LG)
            Qt, IDXt = _sweep(Wt, U, gid, LG, MG, ok, blocksize)
            del Wt, MG, LG
            inv = torch.argsort(perm)
            Qs.append(Qt[inv].T.contiguous())
            IDXs.append(IDXt[inv].T.contiguous())
            del Qt, IDXt
        Q = torch.cat(Qs, 0) if len(Qs) > 1 else Qs[0]
        IDX = torch.cat(IDXs, 0) if len(IDXs) > 1 else IDXs[0]
        del Qs, IDXs, Lcat
        t_sweep = time.time() - t0
        out = []
        Hf = H.to(dev, torch.float32)
        r0 = 0
        for W0, (theta, Lall, types), rk in zip(Ws, statics, rows):
            Qk, IDXk = Q[r0:r0 + rk], IDX[r0:r0 + rk]
            r0 += rk
            res = {"grid": grid, "group": group}
            if refine:
                HW = W0 @ Hf
                den = float((HW * W0).double().sum())
                Qk, theta, nimp, e_old, e_new = qz._refine(W0, Hf, HW, IDXk, types, theta, mix, group,
                                                          chunk_elems=refine_elems)
                del HW
                res["refine_rows_improved"] = nimp
                res["output_error_before_refine"] = e_old / den
                res["output_error"] = e_new / den
            res["W"] = Qk
            res.update(qz._bpw(names, types.reshape(-1), group, rk * G, len(names) > 1))
            if len(names) > 1:
                res["frac4"] = float((types == 1).float().mean())
            res.update({"codes": IDXk, "theta": theta, "types": types, "grids": names})
            out.append(res)
        del Hf
        dt = time.time() - t0
        for r in out:
            r["time"] = dt
            r["time_sweep"] = t_sweep
        return out


# ================================================================================================ uniform grids (hi_kinds)
def _sweep_uniform(Wt, U, gid, SG, lo, hi, blocksize, group, fw, grid, scale, keep):
    """GPTQ column sweep for a uniform grid s*{lo..hi}: q = s * clamp(round(w / s)).  SG (G, r) static scales, or None
    for DYNAMIC groups (natural column order; the scale of a group is fitted when its first column is reached, on the
    error-compensated weights, importance fw).  keep (list of bool, permuted order) = columns kept exact (diagnostic)."""
    cols, r = Wt.shape
    G = cols // group
    dynamic = SG is None
    if dynamic:
        SG = torch.empty(G, r)
        blocksize = max(group, (blocksize + group - 1) // group * group)
    Qt = torch.empty(cols, r)
    Kt = torch.empty(cols, r, dtype=torch.int16)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = Wt[i1:i2].clone()
        Err1 = torch.empty(i2 - i1, r)
        U1 = U[i1:i2, i1:i2]
        dU = torch.diagonal(U1)
        for i in range(i2 - i1):
            col = i1 + i
            g = gid[col]
            if dynamic and col % group == 0:
                X = W1[i:i + group].T
                h = fw[col:col + group][None, :].expand(r, group)
                SG[g] = qz.fit_uniform(X, h, grid, scale)
            w = W1[i]
            if keep is not None and keep[col]:
                q = w.clone()
                k = torch.zeros_like(w)
            else:
                s = SG[g]
                k = torch.round(w / s).clamp_(lo, hi)
                q = k * s
            Qt[col] = q
            Kt[col] = k.to(torch.int16)
            err = (w - q) / dU[i]
            W1[i:].addr_(U1[i, i:], err, alpha=-1.0)
            Err1[i] = err
        if i2 < cols:
            Wt[i2:].addmm_(U[i1:i2, i2:].T, Err1, alpha=-1.0)
    return Qt, Kt, SG


def gptq_uniform(Ws, H, prep, grid="q4", group=32, scale="mse", blocksize=128, refine=True, row_chunk=None,
                 refine_elems=3e7, keep=None):
    """GPTQ of several matrices sharing one Hessian on a UNIFORM grid (q4: s*{-8..7}, q8: s*{-127..127}), one fp16 scale
    per `group` weights.  Same algorithm family as gptq_multi(grid="q4"):
      prep["act_order"] True : act-order, static scales fitted on Ws (data-free, diag(H)-weighted)  (gptq_multi's scheme)
      prep["act_order"] False: natural order, DYNAMIC scales fitted on the error-compensated weights (1/U_jj^2-weighted)
    scale: "mse" (the original q4 fitter) | "mse2" (free sign: the extra q4 level goes to the side of the largest |w|) |
    "max" (llama.cpp: d = max_signed / -8).  keep: bool (in,) columns kept EXACT (diagnostic only: not exportable).
    Returns dicts like gptq_multi (+ "sat": fraction of codes at the two ends of the grid)."""
    dev = prep["device"]
    t0 = time.time()
    lo, hi = qz.UNIFORM[grid]
    with torch.device(dev):
        mix = qz._Mix([grid])
        mix.Mall = mix.Mall.to(dev)
        Hdiag, perm, U = prep["Hdiag"], prep["perm"], prep["U"]
        dynamic = not prep.get("act_order", True)
        cols = Ws[0].shape[1]
        assert cols % group == 0 and all(W.shape[1] == cols for W in Ws)
        G = cols // group
        gid = (perm // group).tolist()
        fw = (1.0 / torch.diagonal(U) ** 2).float() if dynamic else None
        keep_p = keep.to(dev)[perm].tolist() if keep is not None else None
        rows = [W.shape[0] for W in Ws]
        R = sum(rows)
        Wcat = torch.cat(Ws, 0) if len(Ws) > 1 else Ws[0]
        if not dynamic:
            hpre = Hdiag.reshape(1, G, group)
            S = torch.cat([qz.fit_uniform(W.reshape(-1, group), hpre.expand(W.shape[0], G, group).reshape(-1, group),
                                          grid, scale).reshape(W.shape[0], G) for W in Ws], 0)          # (R, G)
        row_chunk = R if (row_chunk is None or row_chunk <= 0) else row_chunk
        inv = torch.argsort(perm)
        Qs, Ks, Ss = [], [], []
        for r0 in range(0, R, row_chunk):
            r1 = min(R, r0 + row_chunk)
            Wt = Wcat[r0:r1].T[perm].contiguous()
            SG = None if dynamic else S[r0:r1].T.contiguous()
            Qt, Kt, SG = _sweep_uniform(Wt, U, gid, SG, lo, hi, blocksize, group, fw, grid, scale, keep_p)
            del Wt
            Qs.append(Qt[inv].T.contiguous())
            Ks.append(Kt[inv].T.contiguous())
            Ss.append(SG.T.contiguous())
            del Qt, Kt
        Q = torch.cat(Qs, 0)
        K = torch.cat(Ks, 0)
        S = torch.cat(Ss, 0)
        del Qs, Ks, Ss
        t_sweep = time.time() - t0
        out = []
        Hf = H.to(dev, torch.float32)
        r0 = 0
        for W0, rk in zip(Ws, rows):
            Qk, Kk, Sk = Q[r0:r0 + rk], K[r0:r0 + rk], S[r0:r0 + rk]
            r0 += rk
            idx = (Kk.to(torch.int64) - lo)
            theta = Sk[:, :, None].clone()
            types = torch.zeros(rk, G, dtype=torch.long)
            res = {"grid": grid, "group": group, "scale": scale, "dynamic": dynamic,
                   "sat": float(((Kk == lo) | (Kk == hi)).float().mean())}
            if refine and keep is None:
                HW = W0 @ Hf
                den = float((HW * W0).double().sum())
                Qk, theta, nimp, e_old, e_new = qz._refine(W0, Hf, HW, idx, types, theta, mix, group, chunk_elems=refine_elems)
                del HW
                res["refine_rows_improved"] = nimp
                res["output_error_before_refine"] = e_old / den
                res["output_error"] = e_new / den
            res["W"] = Qk
            res.update(qz._bpw([grid], types.reshape(-1), group, rk * G, False))
            res.update({"codes": idx.to(torch.int8 if hi - lo < 128 else torch.int16), "theta": theta, "types": types,
                        "grids": [grid], "exportable": keep is None})
            out.append(res)
        del Hf
        dt = time.time() - t0
        for r in out:
            r["time"] = dt
            r["time_sweep"] = t_sweep
        return out
