"""Per-matrix ternary (~1.58-bit) quantizers.

Conventions (see CONTRACT.md): W float32 (out, in), y = x @ W.T, H = X^T X / n (in, in).
Groups = contiguous chunks of `group` columns within each row.
Every public function returns a dict {"W": effective dequantized float32 weights, "bpw": bits/weight, ...diagnostics}.

Bit accounting
  ternary code  log2(3) = 1.585 b/w (theoretical); practical packings reported as bpw_2bit / bpw_1p6 (5 trits/byte)
  4-level code  2 b/w
  every grid parameter (scale / offset / level) fp16 = 16 bits per group (parameters are actually rounded to fp16)
  adaptive grids: +1 flag bit per group
  low-rank factors: int8 entries + one fp16 scale per row of each factor

Grids (all are "levels = M @ theta" with a fixed per-grid matrix M, theta = per-group fp16 parameters):
  sym     {-a, 0, a}                    1 param   exact optimal a (sorted-cumsum search over all thresholds)
  asym    {-a, 0, b}                    2 params  exact optimal (the two sides decouple)
  offset  mu + a*{-1, 0, 1}             2 params  alternating (mu | a,T), started from mu=0 (=sym) and mu=mean
  u4      s*{-3, -1, 1, 3}              1 param   (2-bit uniform)
  lloyd4  4 free levels                 4 params  (2-bit non-uniform, weighted 1-D k-means from u4)
  q4      s*{-8, ..., 7}                1 param   (4-bit "q4_0" grid of the .trit `q4_0` linears: hi_kinds, group 32, 4.5 bpw)
  q8      s*{-127, ..., 127}            1 param   (8-bit "q8_0" grid of the .trit `q8_0` linears: hi_kinds + hi_bits=8, 8.5 bpw)
          q4/q8 are UNIFORM grids (fit_uniform: scale modes mse | mse2 (free sign) | max) used by gptq_fast.gptq_uniform
  adaptive: groups use `base` (sym/asym/offset) by default; the fraction `frac4` of groups with the largest
            error reduction from going to `four` (u4/lloyd4) get the 4-level grid.
"""
import math
import os
import time

import numpy as np
import torch

LOG2_3 = math.log2(3.0)

# Device selection: TRIT_DEVICE=cuda (or cuda:0) runs everything on the GPU; default "cpu" keeps the old behaviour.
# Set it before importing this module. All inputs/outputs stay numpy arrays, so callers don't change.
DEVICE = os.environ.get("TRIT_DEVICE", "cpu")
if DEVICE != "cpu":
    torch.set_default_device(DEVICE)

# name -> (M matrix rows=levels cols=params, ternary?, param count)
_GRIDS = {
    "sym":    (torch.tensor([[-1.0], [0.0], [1.0]]), True),
    "asym":   (torch.tensor([[-1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]), True),     # theta = (a, b)
    "offset": (torch.tensor([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]]), True),     # theta = (mu, a)
    "u4":     (torch.tensor([[-3.0], [-1.0], [1.0], [3.0]]), False),
    "lloyd4": (torch.eye(4), False),
    "q4":     (torch.arange(-8.0, 8.0)[:, None], False),                        # 16 levels, llama.cpp Q4_0 value d*(u-8)
    "q8":     (torch.arange(-127.0, 128.0)[:, None], False),                    # 255 levels, .trit q8_0 value d*q, q in -127..127
}
_CODE_BITS = {"q4": 4.0, "q8": 8.0}                                              # bits per code of the non-ternary grids that are not 2-bit
# uniform grids s*{lo..hi}: code index = k - lo.  Quantization is round(x/s) clamped (no level tables needed; a NEGATIVE
# s is allowed and puts the longer end of the asymmetric q4 range {-8..7} on the positive side, as llama.cpp's Q4_0 does)
UNIFORM = {"q4": (-8, 7), "q8": (-127, 127)}


def _grid_bits(name, group, packing="theory"):
    M, tern = _GRIDS[name]
    if tern:
        code = {"theory": LOG2_3, "2bit": 2.0, "1p6": 1.6}[packing]
    else:
        code = _CODE_BITS.get(name, 2.0)
    return code * group + 16.0 * M.shape[1]


# ----------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------
def _t(x, dtype=torch.float32):
    if isinstance(x, torch.Tensor):
        return x.to(device=DEVICE, dtype=dtype)
    return torch.from_numpy(np.ascontiguousarray(x)).to(device=DEVICE, dtype=dtype)


def _fp16(x):
    return x.half().float()


def _nearest(X, L):
    """X (N,g) or (N,), L (N,K) -> (q, idx) nearest level per element."""
    if X.dim() == 1:
        idx = (X[:, None] - L).abs().argmin(1)
        return L.gather(1, idx[:, None]).squeeze(1), idx
    idx = (X.unsqueeze(-1) - L.unsqueeze(1)).abs().argmin(-1)
    return L.gather(1, idx), idx


def _wsum(h, x):
    return (h * x).sum(1)


def _topk_scale(A, h):
    """A>=0 (N,g): optimal alpha for {0, alpha} approx of A when the kept set is a top-k by A (exact if h const)."""
    As, order = A.sort(1, descending=True)
    hs = h.gather(1, order)
    S1 = (hs * As).cumsum(1)
    S0 = hs.cumsum(1).clamp_min(1e-30)
    k = (S1 * S1 / S0).argmax(1, keepdim=True)
    return (S1.gather(1, k) / S0.gather(1, k)).squeeze(1)


def _lloyd_halfline(A, h, alpha, iters):
    for _ in range(iters):
        m = (A > alpha[:, None] * 0.5).float()
        S0 = _wsum(h, m)
        alpha = torch.where(S0 > 0, _wsum(h, A * m) / S0.clamp_min(1e-30), alpha)
    return alpha


def _err(X, h, L):
    q, _ = _nearest(X, L)
    return _wsum(h, (X - q) ** 2)


# ----------------------------------------------------------------------------------------------------------------
# grid fitters: X (N,g), h (N,g) importance (>0)  ->  theta (N,P) fp16-rounded
# ----------------------------------------------------------------------------------------------------------------
def _fit_sym(X, h, weighted):
    A = X.abs()
    a = _topk_scale(A, h)
    if weighted:
        a = _lloyd_halfline(A, h, a, 3)
    return _fp16(a)[:, None]


def _fit_asym(X, h, weighted):
    P, N = X.clamp_min(0), (-X).clamp_min(0)
    b, a = _topk_scale(P, h), _topk_scale(N, h)
    if weighted:
        b, a = _lloyd_halfline(P, h, b, 3), _lloyd_halfline(N, h, a, 3)
    return _fp16(torch.stack([a, b], 1))


def _fit_offset(X, h, weighted):
    M = _GRIDS["offset"][0]
    best_t, best_e = None, None
    hs = h.sum(1)
    for init in ("zero", "mean"):
        mu = torch.zeros(X.shape[0]) if init == "zero" else _wsum(h, X) / hs
        for _ in range(5):
            R = X - mu[:, None]
            A = R.abs()
            a = _topk_scale(A, h)
            if weighted:
                a = _lloyd_halfline(A, h, a, 2)
            T = torch.sign(R) * (A > a[:, None] * 0.5)
            mu = _wsum(h, X - a[:, None] * T) / hs
        th = _fp16(torch.stack([mu, a], 1))
        e = _err(X, h, th @ M.T)
        if best_t is None:
            best_t, best_e = th, e
        else:
            better = e < best_e
            best_t = torch.where(better[:, None], th, best_t)
            best_e = torch.where(better, e, best_e)
    return best_t


def _u4_codes(X, s):
    return (2.0 * torch.round((X / s[:, None] - 1.0) * 0.5) + 1.0).clamp(-3, 3)


def _fit_u4(X, h, weighted):
    rms = (_wsum(h, X * X) / h.sum(1)).sqrt().clamp_min(1e-12)
    best_s, best_e = None, None
    for c in np.linspace(0.3, 0.8, 11):
        s = rms * float(c)
        for _ in range(3):
            C = _u4_codes(X, s)
            s = _wsum(h, X * C) / _wsum(h, C * C).clamp_min(1e-30)
        e = _wsum(h, (X - s[:, None] * _u4_codes(X, s)) ** 2)
        if best_s is None:
            best_s, best_e = s, e
        else:
            better = e < best_e
            best_s = torch.where(better, s, best_s)
            best_e = torch.where(better, e, best_e)
    return _fp16(best_s)[:, None]


def _fit_lloyd4(X, h, weighted):
    L = _fit_u4(X, h, weighted) * torch.tensor([-3.0, -1.0, 1.0, 3.0])
    for _ in range(8):
        _, idx = _nearest(X, L)
        oh = torch.nn.functional.one_hot(idx, 4).float()            # (N,g,4)
        S0 = torch.einsum("ng,ngk->nk", h, oh)
        S1 = torch.einsum("ng,ngk->nk", h * X, oh)
        L = torch.where(S0 > 0, S1 / S0.clamp_min(1e-30), L)
        L, _ = L.sort(1)
    return _fp16(L)


def _q4_codes(X, s):
    return torch.round(X / s[:, None]).clamp(-8, 7)


def _fit_q4(X, h, weighted):
    """Scale s of levels s*{-8..7} (fp16): importance-weighted least squares with the codes fixed, started from several
    clipping points (amax/8 covers the negative end exactly, smaller scales clip the tails); best weighted error wins."""
    amax = X.abs().amax(1).clamp_min(1e-12)
    best_s, best_e = None, None
    for c in np.linspace(0.62, 1.0, 12):
        s = amax * float(c) / 7.5
        for _ in range(4):
            C = _q4_codes(X, s)
            s = (_wsum(h, X * C) / _wsum(h, C * C).clamp_min(1e-30)).clamp_min(1e-12)
        s = _fp16(s).clamp_min(6.2e-5)
        e = _wsum(h, (X - s[:, None] * _q4_codes(X, s)) ** 2)
        if best_s is None:
            best_s, best_e = s, e
        else:
            better = e < best_e
            best_s = torch.where(better, s, best_s)
            best_e = torch.where(better, e, best_e)
    return best_s[:, None]


def _uni_err(X, h, s, lo, hi):
    return _wsum(h, (X - s[:, None] * torch.round(X / s[:, None]).clamp(lo, hi)) ** 2)


def _fit_q4_signed(X, h, weighted):
    """q4 scale with a free SIGN: the extra level of {-8..7} goes to the side of the group's largest |w| (llama.cpp Q4_0
    convention: d = max_signed / -8).  Same clip search + least squares as _fit_q4, run on X and on -X; the better wins
    (a negative s is the flipped orientation).  >= _fit_q4 by construction (weighted error)."""
    sp = _fit_q4(X, h, weighted).squeeze(1)
    sn = _fit_q4(-X, h, weighted).squeeze(1)
    ep, en = _uni_err(X, h, sp, -8, 7), _uni_err(X, h, -sn, -8, 7)
    return torch.where(en < ep, -sn, sp)[:, None]


def _fit_q4_max(X, h, weighted):
    """llama.cpp Q4_0 RTN scale: d = max_signed / -8 (no clipping of the largest |w|)."""
    idx = X.abs().argmax(1)
    mx = X.gather(1, idx[:, None]).squeeze(1)
    d = _fp16(mx / -8.0)
    d = torch.where(d.abs() < 6.2e-5, torch.full_like(d, 6.2e-5), d)
    return d[:, None]


def _fit_q8(X, h, weighted):
    """q8 scale: amax / 127 rounded UP in fp16 (no clipping; at 255 levels MSE clipping gains nothing measurable)."""
    a = (X.abs().amax(1) / 127.0).clamp_min(6.2e-5)
    s = _fp16(a)
    s = torch.where(s < a, _fp16(s * (1.0 + 2.0 ** -10)), s)                    # next fp16 up if rounding went down
    return s[:, None]


_FITTERS = {"sym": _fit_sym, "asym": _fit_asym, "offset": _fit_offset, "u4": _fit_u4, "lloyd4": _fit_lloyd4, "q4": _fit_q4,
            "q8": _fit_q8}
# scale modes of the uniform (hi_kinds) grids: name -> fitter.  "mse" = the original q4 fitter (the default).
UNIFORM_FITTERS = {("q4", "mse"): _fit_q4, ("q4", "mse2"): _fit_q4_signed, ("q4", "max"): _fit_q4_max,
                   ("q8", "mse"): _fit_q8, ("q8", "mse2"): _fit_q8, ("q8", "max"): _fit_q8}


def fit_uniform(X, h, grid, mode="mse", weighted=True, chunk=65536):
    """Scales s (N,) of a uniform grid for groups X (N,g) (importance h); may be negative for mode mse2 / max."""
    f = UNIFORM_FITTERS[(grid, mode)]
    return torch.cat([f(X[i:i + chunk], h[i:i + chunk], weighted).squeeze(1) for i in range(0, X.shape[0], chunk)])


def _fit(X, h, name, weighted, chunk=65536):
    """Fit grid `name` on groups X (N,g). Returns theta (N,P), L (N,K), err (N,)."""
    M = _GRIDS[name][0]
    th, Ls, es = [], [], []
    for s in range(0, X.shape[0], chunk):
        x, hh = X[s:s + chunk], h[s:s + chunk]
        t = _FITTERS[name](x, hh, weighted)
        L = t @ M.T
        th.append(t); Ls.append(L); es.append(_err(x, hh, L))
    return torch.cat(th), torch.cat(Ls), torch.cat(es)


class _Mix:
    """Mixed per-group grid: type 0 = base (3 levels), type 1 = four (4 levels). Levels padded to K=4, params to P."""

    def __init__(self, names):
        self.names = list(names)
        self.K = max(_GRIDS[n][0].shape[0] for n in names)
        self.P = max(_GRIDS[n][0].shape[1] for n in names)
        Ms = []
        for n in names:
            M = _GRIDS[n][0]
            if M.shape[0] < self.K:                      # duplicate the top level (keeps levels sorted)
                M = torch.cat([M, M[-1:].expand(self.K - M.shape[0], -1)], 0)
            M = torch.cat([M, torch.zeros(self.K, self.P - M.shape[1])], 1)
            Ms.append(M)
        self.Mall = torch.stack(Ms)                       # (ntypes, K, P)

    def pad(self, theta, L):
        theta = torch.cat([theta, torch.zeros(theta.shape[0], self.P - theta.shape[1])], 1)
        if L.shape[1] < self.K:
            L = torch.cat([L, L[:, -1:].expand(-1, self.K - L.shape[1])], 1)
        return theta, L


def _grid_names(grid, base, four):
    if grid == "adaptive":
        return [base, four]
    if grid not in _GRIDS:
        raise ValueError(f"unknown grid {grid}")
    return [grid]


def _bpw(names, types, group, numel_groups, adaptive):
    out = {}
    for packing, key in (("theory", "bpw"), ("2bit", "bpw_2bit"), ("1p6", "bpw_1p6")):
        bits = 0.0
        for t, n in enumerate(names):
            bits += float((types == t).sum()) * _grid_bits(n, group, packing)
        if adaptive:
            bits += numel_groups
        out[key] = bits / (numel_groups * group)
    return out


# ----------------------------------------------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------------------------------------------
def output_error(W, Wq, H):
    """tr((W-Wq) H (W-Wq)^T) / tr(W H W^T)."""
    W, Wq, H = _t(W), _t(Wq), _t(H)
    E = W - Wq
    num = ((E @ H) * E).double().sum()
    den = ((W @ H) * W).double().sum()
    return float(num / den)


def _diag(W, Wq, H=None, H_diag=None, out_err=None):
    W, Wq = _t(W), _t(Wq)
    E = W - Wq
    d = {"rel_err": float((E.double() ** 2).sum() / (W.double() ** 2).sum())}
    if H_diag is not None:
        h = _t(H_diag)[None, :]
        d["wrel_err"] = float((h * E * E).double().sum() / (h * W * W).double().sum())
    if out_err is not None:
        d["output_error"] = out_err
    elif H is not None:
        d["output_error"] = output_error(W, Wq, H)
    return d


def _select_adaptive(e3, e4, frac4):
    """Global top-frac4 selection by error reduction. e3,e4 (N,). Returns bool mask (N,)."""
    gain = e3 - e4
    n4 = int(round(frac4 * gain.numel()))
    sel = torch.zeros_like(gain, dtype=torch.bool)
    if n4 > 0:
        sel[gain.topk(n4).indices] = True
    return sel


def quantize_grid(W, group=64, grid="sym", H_diag=None, frac4=0.1, base="sym", four="u4", H=None):
    """Data-free per-group grid quantization (optionally importance weighted by H_diag (in,)).

    grid: sym | asym | offset | u4 | lloyd4 | adaptive (base/four/frac4).  H (optional) only for diagnostics."""
    t0 = time.time()
    W_np = W
    W = _t(W)
    rows, cols = W.shape
    assert cols % group == 0
    G = cols // group
    X = W.reshape(rows * G, group)
    if H_diag is not None:
        hd = _t(H_diag).clamp_min(1e-12)
        h = hd.reshape(1, G, group).expand(rows, G, group).reshape(rows * G, group)
        weighted = True
    else:
        h = torch.ones(1, 1).expand(rows * G, group)
        weighted = False
    names = _grid_names(grid, base, four)
    mix = _Mix(names)
    th0, L0, e0 = _fit(X, h, names[0], weighted)
    th0, L0 = mix.pad(th0, L0)
    types = torch.zeros(rows * G, dtype=torch.long)
    if grid == "adaptive":
        th1, L1, e1 = _fit(X, h, names[1], weighted)
        th1, L1 = mix.pad(th1, L1)
        sel = _select_adaptive(e0, e1, frac4)
        th0 = torch.where(sel[:, None], th1, th0)
        L0 = torch.where(sel[:, None], L1, L0)
        types[sel] = 1
    Q = torch.cat([_nearest(X[s:s + 65536], L0[s:s + 65536])[0] for s in range(0, X.shape[0], 65536)])
    Wq = Q.reshape(rows, cols)
    res = {"W": Wq.cpu().numpy(), "grid": grid, "group": group}
    res.update(_bpw(names, types, group, rows * G, grid == "adaptive"))
    if grid == "adaptive":
        res["frac4"] = float((types == 1).float().mean())
    res.update(_diag(W, Wq, H, H_diag))
    res["time"] = time.time() - t0
    return res


def _mids(L):
    """Decision thresholds for sorted levels L (N,K); padded duplicate levels get +inf. None if unsorted."""
    if not bool((L[:, 1:] >= L[:, :-1]).all()):
        return None
    m = (L[:, 1:] + L[:, :-1]) * 0.5
    m = torch.where(L[:, 1:] > L[:, :-1], m, torch.full_like(m, float("inf")))
    return m.contiguous()


def _chol_inv_upper(H, damp):
    """Return (Hd float64 damped, U upper Cholesky factor of Hd^-1 (U^T U = Hd^-1), dead mask).

    Dead columns (diag 0) are decoupled.  Uses one Cholesky of the index-reversed matrix + a triangular inverse:
    if J Hd J = L L^T then Hd^-1 = U^T U with U = J L^-1 J (upper)."""
    H = _t(H, torch.float64).clone()
    dead = torch.diagonal(H) <= 0
    H[dead, :] = 0
    H[:, dead] = 0
    Hr, Lr = _damped_chol(H.flip(0, 1).contiguous(), damp)
    eye = torch.eye(H.shape[0], dtype=H.dtype)
    U = torch.linalg.solve_triangular(Lr, eye, upper=False).flip(0, 1)
    return Hr.flip(0, 1), U, dead


def gptq_prepare(H, damp=0.01):
    """(Hd damped float64, U upper factor of Hd^-1, dead mask) for gptq(prep=...)."""
    return _chol_inv_upper(H, damp)


def gptq(W, H, group=64, grid="sym", damp=0.01, blocksize=128, act_order=False, fit_weight="gptq",
         refine=True, frac4=0.1, base="sym", four="u4", prep=None):
    """GPTQ with ternary / adaptive grids.

    prep = gptq_prepare(H, damp) may be passed to reuse the inverse-Hessian factor across matrices that share an
    input (q/k/v, gate/up); it must have been built with the same damp.

    For each new group the grid parameters (and, for "adaptive", the 3-vs-4-level choice) are fitted on the
    CURRENT error-compensated weights of that group.  fit_weight: per-column importance used while fitting:
      "gptq" = 1/U_jj^2 (loss increase per unit squared error in GPTQ's sequential objective), "hdiag" = diag(H),
      "none" = plain.
    adaptive: a data-free pre-pass (diag(H)-weighted) picks the global top-frac4 groups; its per-column-group counts
      are used as budgets, and inside GPTQ the rows with the largest current error reduction get the 4-level grid
      (keeps the global fraction exactly at frac4).
    act_order: static groups (grid fitted on the original W, data-free with diag(H) weights), columns processed in
      order of decreasing diag(H).  Loses the "fit on current weights" property.
    refine: after GPTQ, re-solve all per-group parameters with the codes fixed, by exact least squares on the
      output error tr(E H E^T) per row (accepted per row only if it improves).
    Extra diagnostics: codes (int8 level index per weight), theta (rows, G, P) fp16 params, types (rows, G).
    """
    t0 = time.time()
    W0 = _t(W)
    rows, cols = W0.shape
    assert cols % group == 0
    G = cols // group
    Hd, U, dead = prep if prep is not None else gptq_prepare(H, damp)
    Hdiag = torch.diagonal(Hd).float()
    names = _grid_names(grid, base, four)
    mix = _Mix(names)
    adaptive = grid == "adaptive"

    if fit_weight == "gptq":
        fw = (1.0 / torch.diagonal(U) ** 2).float()
    elif fit_weight == "hdiag":
        fw = Hdiag.clone()
    else:
        fw = torch.ones(cols)
    weighted = fit_weight != "none"

    # data-free pre-pass (budgets for adaptive, static grids for act_order)
    budget = None
    if adaptive or act_order:
        X = W0.reshape(rows * G, group)
        hpre = Hdiag.reshape(1, G, group).expand(rows, G, group).reshape(rows * G, group)
        thA, LA, eA = _fit(X, hpre, names[0], True)
        thA, LA = mix.pad(thA, LA)
        typesA = torch.zeros(rows * G, dtype=torch.long)
        if adaptive:
            thB, LB, eB = _fit(X, hpre, names[1], True)
            thB, LB = mix.pad(thB, LB)
            sel = _select_adaptive(eA, eB, frac4)
            budget = sel.reshape(rows, G).sum(0)
            thA = torch.where(sel[:, None], thB, thA)
            LA = torch.where(sel[:, None], LB, LA)
            typesA[sel] = 1
        static = (thA.reshape(rows, G, -1), LA.reshape(rows, G, -1), typesA.reshape(rows, G))

    # work in the transposed layout (cols, rows): a weight column is a contiguous row
    if act_order:
        perm = torch.argsort(Hdiag, descending=True)
        _, U, _ = _chol_inv_upper(Hd[perm][:, perm], 0.0)
        Wt = W0.T[perm].contiguous()
        theta, Lall, types = static
        gid = perm // group
    else:
        perm = None
        Wt = W0.T.contiguous()
        theta = torch.zeros(rows, G, mix.P)
        Lall = torch.zeros(rows, G, mix.K)
        types = torch.zeros(rows, G, dtype=torch.long)
        blocksize = max(group, (blocksize + group - 1) // group * group)
    U = U.float()
    Qt = torch.zeros(cols, rows)
    IDXt = torch.zeros(cols, rows, dtype=torch.int8)

    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = Wt[i1:i2].clone()
        Err1 = torch.zeros(i2 - i1, rows)
        U1 = U[i1:i2, i1:i2]
        L = None
        for i in range(i2 - i1):
            col = i1 + i
            if act_order:
                L = Lall[:, gid[col]]
            elif col % group == 0:
                g = col // group
                Xg = W1[i:i + group].T
                hg = fw[col:col + group][None, :].expand(rows, group)
                th, Lg, e0 = _fit(Xg, hg, names[0], weighted)
                th, Lg = mix.pad(th, Lg)
                tg = torch.zeros(rows, dtype=torch.long)
                if adaptive and budget[g] > 0:
                    th1, L1, e1 = _fit(Xg, hg, names[1], weighted)
                    th1, L1 = mix.pad(th1, L1)
                    s = torch.zeros(rows, dtype=torch.bool)
                    s[(e0 - e1).topk(int(budget[g])).indices] = True
                    th = torch.where(s[:, None], th1, th)
                    Lg = torch.where(s[:, None], L1, Lg)
                    tg[s] = 1
                theta[:, g], Lall[:, g], types[:, g] = th, Lg, tg
                L = Lg
                mids = _mids(L)
            if act_order:
                mids = _mids(L)
            w = W1[i]
            if mids is not None:
                idx = torch.searchsorted(mids, w[:, None]).squeeze(1)
                q = L.gather(1, idx[:, None]).squeeze(1)
            else:
                q, idx = _nearest(w, L)
            Qt[col] = q
            IDXt[col] = idx.to(torch.int8)
            err = (w - q) / U1[i, i]
            W1[i:].addr_(U1[i, i:], err, alpha=-1.0)
            Err1[i] = err
        if i2 < cols:
            Wt[i2:].addmm_(U[i1:i2, i2:].T, Err1, alpha=-1.0)

    if act_order:
        inv = torch.argsort(perm)
        Qt, IDXt = Qt[inv], IDXt[inv]
    Q, IDX = Qt.T.contiguous(), IDXt.T.contiguous()
    res = {"grid": grid, "group": group, "time_gptq": time.time() - t0}
    Hf = _t(H)
    if refine:
        HW = W0 @ Hf
        den = float((HW * W0).double().sum())
        Q, theta, nimp, e_old, e_new = _refine(W0, Hf, HW, IDX, types, theta, mix, group)
        res["refine_rows_improved"] = nimp
        res["output_error_before_refine"] = e_old / den
        oe = e_new / den
    else:
        oe = None
    res["W"] = Q.cpu().numpy()
    res.update(_bpw(names, types.reshape(-1), group, rows * G, adaptive))
    if adaptive:
        res["frac4"] = float((types == 1).float().mean())
    res.update(_diag(W0, Q, Hf, Hdiag, out_err=oe))
    res.update({"codes": IDX.cpu().numpy(), "theta": theta.cpu().numpy(), "types": types.cpu().numpy(), "grids": names})
    res["time"] = time.time() - t0
    return res


def _refine(W, H, HW, IDX, types, theta, mix, group, chunk_elems=3e7):
    """Least-squares re-fit of all per-group params with codes fixed, minimising per row (w-q) H (w-q)^T.

    Per row r with q = C theta:  e(theta) = wHw - 2 theta.b + theta.A theta,  A = C^T H C,  b = C^T H w.
    Returns (Q, theta, n_rows_improved, total_err_old, total_err_new)."""
    rows, cols = W.shape
    G, P = cols // group, mix.P
    Hg = H.reshape(G, group, cols)
    R = max(1, int(chunk_elems // (G * P * cols)))
    Qout = torch.zeros(rows, cols)
    theta_out = theta.clone()
    nimp, E_old, E_new = 0, 0.0, 0.0
    for r0 in range(0, rows, R):
        r1 = min(rows, r0 + R)
        n = r1 - r0
        Mt = mix.Mall[types[r0:r1]]                                          # (n,G,K,P)
        idx = IDX[r0:r1].long().reshape(n, G, group)
        C = torch.gather(Mt, 2, idx.unsqueeze(-1).expand(n, G, group, P))    # (n,G,group,P)
        Cp = C.permute(1, 0, 3, 2).reshape(G, n * P, group)
        F = torch.bmm(Cp, Hg)                                                # (G, n*P, cols)
        F = F.view(G, n, P, G, group).permute(1, 3, 0, 2, 4).reshape(n * G, G * P, group)
        A = torch.bmm(F, C.reshape(n * G, group, P))                         # (n*G[m], G*P, P)
        A = A.view(n, G, G * P, P).permute(0, 2, 1, 3).reshape(n, G * P, G * P).double()
        b = torch.einsum("rgkp,rgk->rgp", C, HW[r0:r1].reshape(n, G, group)).reshape(n, G * P).double()
        wHw = (HW[r0:r1] * W[r0:r1]).double().sum(1)
        d = torch.diagonal(A, dim1=1, dim2=2)
        scale = d.mean(1, keepdim=True).clamp_min(1e-30)
        fix = (d <= 1e-9 * scale).double()
        Ar = A + torch.diag_embed(fix * scale + 1e-7 * scale.expand_as(d))
        th_new = _fp16(torch.linalg.solve(Ar, b).float()).reshape(n, G, P)
        th_old = theta[r0:r1]

        def err(th):
            t = th.reshape(n, G * P).double()
            return wHw - 2 * (t * b).sum(1) + (t * (A @ t.unsqueeze(-1)).squeeze(-1)).sum(1)

        e_old, e_new = err(th_old), err(th_new)
        better = e_new < e_old
        nimp += int(better.sum())
        th = torch.where(better[:, None, None], th_new, th_old)
        E_old += float(e_old.sum())
        E_new += float(torch.where(better, e_new, e_old).sum())
        Qout[r0:r1] = (C * th[:, :, None, :]).sum(-1).reshape(n, cols)
        theta_out[r0:r1] = th
    return Qout, theta_out, nimp, E_old, E_new


def h_factor(H, damp=0.01):
    """(Lc, Hd): Hd = H + damp*mean(diag H) I, Lc lower Cholesky factor (Hd = Lc Lc^T), float64.

    Any factor F with F F^T = Hd gives ||E F||_F^2 = tr(E Hd E^T), so the Cholesky factor replaces H^{1/2}
    (an eigendecomposition is ~40x slower at 6144).  Reuse for matrices sharing an input (q/k/v, gate/up)."""
    Hd, Lc = _damped_chol(_t(H, torch.float64).clone(), damp)
    return Lc, Hd


def _damped_chol(H, damp):
    """In place: dead diag -> 1, H += damp*mean(live diag) I (escalating if not PD). Returns (H, lower chol)."""
    d = torch.diagonal(H)
    dead = d <= 0
    live_mean = d[~dead].mean() if (~dead).any() else torch.tensor(1.0, dtype=H.dtype)
    H[dead, dead] = live_mean
    eye = torch.eye(H.shape[0], dtype=H.dtype)
    H += damp * live_mean * eye
    for k in range(8):
        Lc, info = torch.linalg.cholesky_ex(H)
        if info == 0:
            return H, Lc
        H += (10.0 ** k) * max(damp, 1e-4) * live_mean * eye
    raise RuntimeError("Hessian not positive definite even after damping")


def _q8_rows(M):
    s = _fp16(M.abs().amax(1, keepdim=True) / 127.0).clamp_min(1e-30)
    return torch.round(M / s).clamp(-127, 127) * s


def lowrank_patch(W, Wq, rank=32, H=None, damp=0.01, hfac=None):
    """Low-rank correction U V (int8 factors, fp16 per-row scales) minimising ||(W - Wq - U V) H^{1/2}||_F.

    Uses the (damped) Cholesky factor of H instead of H^{1/2} (same objective).  SVD via the smaller Gram matrix;
    V is int8-quantized first, then U is re-solved by least squares (H metric) given the quantized V, then quantized.
    Returns {"W": Wq + U V, "bpw_extra", "U", "V", diagnostics}.  hfac = h_factor(H, damp) may be passed to reuse."""
    t0 = time.time()
    W, Wq = _t(W), _t(Wq)
    rows, cols = W.shape
    E = W - Wq
    if rank <= 0:
        res = {"W": Wq.cpu().numpy(), "bpw_extra": 0.0, "rank": 0}
        res.update(_diag(W, Wq, None if H is None else _t(H)))
        return res
    if H is not None:
        Lc, Hd = hfac if hfac is not None else h_factor(H, damp)
        ES = E @ Lc.float()
        Hd = Hd.float()
    else:
        ES, Hd = E, None
    ESd = ES.double()
    if rows <= cols:                      # left singular vectors from the smaller Gram matrix
        ev, Ul = torch.linalg.eigh(ESd @ ESd.T)
        Ul = Ul[:, -rank:].flip(1)
        sig = ev[-rank:].flip(0).clamp_min(0).sqrt()
        Vt_s = (Ul.T @ ESd) / sig.clamp_min(1e-30)[:, None]       # (r, cols), orthonormal rows
    else:
        ev, Vr = torch.linalg.eigh(ESd.T @ ESd)
        Vt_s = Vr[:, -rank:].flip(1).T
        sig = ev[-rank:].flip(0).clamp_min(0).sqrt()
    # balanced factors in the original space: E ~ U V, V = sqrt(sig) Vt_s Lc^{-1}
    V = sig.sqrt()[:, None] * Vt_s
    if H is not None:
        V = torch.linalg.solve_triangular(Lc, V, upper=False, left=False)
    Vq = _q8_rows(V.float())
    # refit U given quantized V (in the H metric): U = E Hd Vq^T (Vq Hd Vq^T)^-1
    if Hd is not None:
        VH = Vq @ Hd
    else:
        VH = Vq
    A = (VH @ Vq.T).double()
    A += 1e-8 * torch.diagonal(A).mean() * torch.eye(rank, dtype=A.dtype)
    Ufull = torch.linalg.solve(A, (E @ VH.T).double().T).T.float()
    Uq = _q8_rows(Ufull)
    Wout = Wq + Uq @ Vq
    bits = rank * (rows + cols) * 8 + (rows + rank) * 16
    res = {"W": Wout.cpu().numpy(), "bpw_extra": bits / (rows * cols), "rank": rank, "U": Uq.cpu().numpy(), "V": Vq.cpu().numpy()}
    res.update(_diag(W, Wout, None if H is None else _t(H)))
    res["time"] = time.time() - t0
    return res


def gptq_lowrank(W, H, rank=32, iters=2, hfac=None, damp=0.01, **gptq_kw):
    """Alternate: Wq = GPTQ(W - P); P = lowrank_patch(W, Wq).  Keeps the best iterate by output error."""
    t0 = time.time()
    W = _t(W)
    hfac = hfac if hfac is not None else h_factor(H, damp)
    P = torch.zeros_like(W)
    best = None
    for it in range(iters):
        g = gptq((W - P).cpu().numpy(), H, damp=damp, **gptq_kw)
        lr = lowrank_patch(W, g["W"], rank, H, hfac=hfac)
        if best is None or lr["output_error"] < best["output_error"]:
            best = dict(g)
            best.update({k: lr[k] for k in ("W", "U", "V", "rel_err", "output_error", "bpw_extra")})
            best["iter"] = it
            best["bpw_total"] = g["bpw"] + lr["bpw_extra"]
        P = _t(lr["W"]) - _t(g["W"])
    best["time"] = time.time() - t0
    return best
