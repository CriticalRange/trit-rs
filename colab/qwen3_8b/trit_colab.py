#!/usr/bin/env python3
"""Trit (Colab edition): streaming Qwen3 BF16 GGUF -> ternary-family (~1.95 bit) converter + evaluator.

Self-contained (numpy, torch, gguf). Runs on CUDA (Colab T4) or CPU. One layer of weights is resident at a time.

  python trit_colab.py convert  --gguf Qwen3-8B-BF16.gguf --out OUT [--device cuda] [--n-seq 32] [--seq on|off]
                                [--eval-chunks 40] [--fake-gguf PATH] [--layers N] [--resume]
  python trit_colab.py eval     --gguf Qwen3-8B-BF16.gguf --codes OUT [--chunks 40] [--no-ref]
  python trit_colab.py selftest [--device cuda]          tiny random model: CPU vs device agreement
  python trit_colab.py rotcheck --gguf SRC --rot-gguf ROT --layers 0,5     compare rotation with rotate.py output

Recipe (default = best known): residual randomized-Hadamard rotation (seed 0, + per-kv-head V/O Hadamards),
online Hadamard on the ffn_down input (n = 2^k, 12*2^k or 20*2^k; seed 1234), GPTQ with act-order, adaptive grid
(ternary {-a,0,a} per 64-group, 25% of groups 4-level u4), least-squares refit of the group scales.

--seq on  (default): sequential GPTQ.  Inside layer i the matrices are quantized in dependency order
          (q/k/v -> attn_output -> gate/up -> ffn_down), each with Hessians from the calibration hidden states of the
          ALREADY-QUANTIZED model; the stream then advances through the quantized layer.
--seq off: convert.py behaviour: all Hessians from the original (unquantized, rotated) model's hidden states.

Math is identical to converter/pipeline/{rotate,had_down,quantizers,convert}.py (same RNG order), generalized in size.

Outputs in OUT/:
  codes/<tensor>.npz   codes2 (uint8, 4 codes per byte, little-endian 2-bit fields; see unpack_codes) or codes
                       (int8, with --codes-int8), shape, theta (rows, G, P) fp16, types (rows, G) int8 (0 = base grid,
                       1 = 4-level grid), grids, group, had_down.   load_codes(path) -> convert.py-style dict.
  rotation.json        seeds / sizes needed to rebuild the rotated basis (embeddings, head, Hadamards)
  results.json         bpw, per-matrix output errors, PPL (reference and quantized), timings, peak memory
  log.txt              progress log
Fake-quant GGUF (--fake-gguf): rotated model, effective weights as BF16, unit norms, explicit output.weight.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
MATS = [("attn_q", "q"), ("attn_k", "k"), ("attn_v", "v"), ("attn_output", "o"),
        ("ffn_gate", "gate"), ("ffn_up", "up"), ("ffn_down", "down")]
ATTR = dict(MATS)
NORMS = [("attn_norm", "attn_norm"), ("ffn_norm", "ffn_norm"), ("attn_q_norm", "q_norm"), ("attn_k_norm", "k_norm")]
ROT_SEED, HAD_SEED = 0, 1234

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# =====================================================================================================================
# misc
# =====================================================================================================================
class Log:
    def __init__(self, path=None):
        self.f = open(path, "a", encoding="utf-8") if path else None

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        if self.f:
            self.f.write(s + "\n"); self.f.flush()


def peak_ram_gb():
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)  # KB on Linux
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t),
                        ("d", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return round(c.PeakWorkingSetSize / 2 ** 30, 2)
    except Exception:
        return None


def peak_vram_gb(dev):
    if dev.type == "cuda":
        return round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2)
    return None


def free_mem(dev):
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def bf16r(t):
    """Round float tensor to BF16 (round-to-nearest-even, = gguf_io.f32_to_bf16) and back to float32."""
    return t.float().to(torch.bfloat16).float()


def fmt_t(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


# =====================================================================================================================
# GGUF access (metadata via GGUFReader, tensor data via plain file reads: private memory, freed when dropped)
# =====================================================================================================================
class Source:
    def __init__(self, path):
        from gguf import GGUFReader, GGUFValueType
        self.path = path
        r = GGUFReader(path)
        kv, arch = [], None
        for key, f in r.fields.items():
            if key == "general.architecture":
                arch = f.contents()
            if key in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"):
                continue
            vtype = f.types[0]
            kv.append((key, f.contents(), vtype, f.types[1] if vtype == GGUFValueType.ARRAY else None))
        self.info = {}
        for t in r.tensors:
            self.info[t.name] = (t.tensor_type.name, tuple(int(x) for x in reversed(t.shape.tolist())),
                                 int(t.data_offset), int(t.n_bytes))
        self.order = [t.name for t in r.tensors]
        self.arch, self.kv = arch, kv
        del r
        g = lambda k, d=None: self.field(f"{arch}.{k}", d)
        d = int(g("embedding_length")); nh = int(g("attention.head_count"))
        self.cfg = dict(n_layer=int(g("block_count")), d_model=d, d_ff=int(g("feed_forward_length")), n_head=nh,
                        n_kv_head=int(g("attention.head_count_kv")),
                        head_dim=int(g("attention.key_length", 0) or 0) or d // nh,
                        eps=float(g("attention.layer_norm_rms_epsilon", 1e-6)),
                        rope_base=float(g("rope.freq_base", 1e6)),
                        add_bos=bool(self.field("tokenizer.ggml.add_bos_token", False)),
                        bos_id=self.field("tokenizer.ggml.bos_token_id", None),
                        vocab=self.info["token_embd.weight"][1][0], tied="output.weight" not in self.info,
                        name=str(self.field("general.name", os.path.basename(path))))

    def field(self, key, default=None):
        for k, v, _, _ in self.kv:
            if k == key:
                return v
        return default

    def raw(self, name, row0=0, row1=None):
        qt, shape, off, nb = self.info[name]
        dt = {"BF16": np.uint16, "F32": np.float32, "F16": np.float16}.get(qt)
        if dt is None:
            raise ValueError(f"{name}: unsupported tensor type {qt} (need a BF16/F16/F32 GGUF)")
        if len(shape) == 1:
            with open(self.path, "rb") as f:
                f.seek(off)
                return np.fromfile(f, dtype=dt, count=shape[0])
        rows, cols = shape
        row1 = rows if row1 is None else row1
        isz = np.dtype(dt).itemsize
        with open(self.path, "rb") as f:
            f.seek(off + row0 * cols * isz)
            a = np.fromfile(f, dtype=dt, count=(row1 - row0) * cols)
        return a.reshape(row1 - row0, cols)

    def get(self, name, dev, row0=0, row1=None):
        a = self.raw(name, row0, row1)
        if a.dtype == np.uint16:
            return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16).to(dev).float()
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)

    def layer(self, i, dev):
        p = f"blk.{i}."
        L = {a: self.get(p + m + ".weight", dev) for m, a in MATS}
        L.update({a: self.get(p + m + ".weight", dev) for m, a in NORMS})
        return L

    def embed_rows(self, ids, dev, chunk=16384):
        """float32 rows token_embd[ids] (ids: 1-D int array), read in row chunks."""
        ids = np.asarray(ids).astype(np.int64)
        R = self.info["token_embd.weight"][1][0]
        out = torch.empty(len(ids), self.cfg["d_model"], device=dev)
        order = np.argsort(ids, kind="stable"); s = ids[order]
        for r0 in range(0, R, chunk):
            r1 = min(R, r0 + chunk)
            lo, hi = np.searchsorted(s, r0), np.searchsorted(s, r1)
            if lo == hi:
                continue
            blk = self.get("token_embd.weight", dev, r0, r1)
            out[torch.from_numpy(order[lo:hi]).to(dev)] = blk[torch.from_numpy(s[lo:hi] - r0).to(dev)]
        return out

    def head_name(self):
        return "token_embd.weight" if self.cfg["tied"] else "output.weight"


class StreamWriter:
    """GGUF writer that writes the header up front, then tensors one by one in spec order."""

    def __init__(self, path, src, specs):
        from gguf import GGUFWriter, GGMLQuantizationType as QT
        self.w = w = GGUFWriter(str(path), src.arch)
        for key, val, vtype, sub in src.kv:
            w.add_key_value(key, val, vtype, sub_type=sub)
        self.kinds, self.pending = {}, []
        for name, shape, kind in specs:
            n = int(np.prod(shape))
            if kind == "BF16":
                w.add_tensor_info(name, shape, np.dtype(np.uint16), 2 * n, raw_dtype=QT.BF16)
            else:
                w.add_tensor_info(name, shape, np.dtype(np.float32), 4 * n)
            self.kinds[name] = kind; self.pending.append(name)
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
        self.i = 0

    def write(self, name, t):
        if name != self.pending[self.i]:
            raise ValueError(f"expected tensor {self.pending[self.i]!r}, got {name!r}")
        if self.kinds[name] == "BF16":
            data = t.detach().to(torch.bfloat16).cpu().view(torch.int16).numpy().view(np.uint16)
        else:
            data = t.detach().float().cpu().numpy()
        self.w.write_tensor_data(np.ascontiguousarray(data))
        self.i += 1

    def close(self):
        if self.i != len(self.pending):
            raise RuntimeError(f"only {self.i}/{len(self.pending)} tensors written")
        self.w.close()


# =====================================================================================================================
# Hadamard transforms (Sylvester for 2^k, Paley-I bases 12 / 20 for the rest)
# =====================================================================================================================
def paley(q):
    """Paley-I Hadamard matrix of order q+1 (q prime, q = 3 mod 4). q=11 is had_down.paley12()."""
    res = {(x * x) % q for x in range(1, q)}
    chi = lambda a: 0 if a % q == 0 else (1 if a % q in res else -1)
    Qm = np.array([[chi(j - i) for j in range(q)] for i in range(q)], dtype=np.float64)
    S = np.zeros((q + 1, q + 1)); S[0, 1:] = 1; S[1:, 0] = -1; S[1:, 1:] = Qm
    H = S + np.eye(q + 1)
    assert np.allclose(H @ H.T, (q + 1) * np.eye(q + 1))
    return H


def fwht(x):
    """x @ H_n along the last dim (Sylvester/natural order = scipy.linalg.hadamard(n)), n a power of two."""
    n = x.shape[-1]
    shp = x.shape
    y = x.reshape(-1, n)
    h = 1
    while h < n:
        y = y.view(-1, n // (2 * h), 2, h)
        y = torch.stack((y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]), dim=2)
        h *= 2
    return y.reshape(shp)


class Had:
    """Orthogonal M = kron(H_b, H_m) diag(s) / sqrt(n), n = b*m, m = 2^k, b in {1, 12, 20}.

    b = 1:  M = hadamard(n) diag(s)/sqrt(n)  (rotate.random_hadamard)
    b = 12: M = had_down.matrix() for n = 6144 with s = had_down.signs()."""

    def __init__(self, n, signs, dev):
        self.n = n
        for b, q in ((1, None), (12, 11), (20, 19)):
            m = n // b
            if n % b == 0 and m >= 1 and (m & (m - 1)) == 0:
                break
        else:
            raise ValueError(f"no Hadamard construction for n={n} (supported: 2^k, 12*2^k, 20*2^k)")
        self.b, self.m = b, m
        self.Hb = None if b == 1 else torch.from_numpy(paley(q)).to(dev)
        self.s = torch.from_numpy(np.asarray(signs, np.float64)).to(dev)
        self.scale = 1.0 / math.sqrt(n)

    def _kron(self, x, transpose):
        if self.b == 1:
            return fwht(x)
        Hb = (self.Hb.T if transpose else self.Hb).to(x.dtype)
        y = x.reshape(*x.shape[:-1], self.b, self.m)
        y = torch.einsum("ki,...kj->...ij", Hb, y)
        return fwht(y).reshape(x.shape)

    def right(self, x, chunk=4096):
        """x @ M  (row-chunked; dtype of x is kept)."""
        if x.dim() == 2 and x.shape[0] > chunk:
            return torch.cat([self.right(x[r:r + chunk]) for r in range(0, x.shape[0], chunk)])
        return self._kron(x, False) * self.s.to(x.dtype) * self.scale

    def right_T(self, x, chunk=4096):
        """x @ M^T."""
        if x.dim() == 2 and x.shape[0] > chunk:
            return torch.cat([self.right_T(x[r:r + chunk]) for r in range(0, x.shape[0], chunk)])
        return self._kron(x * self.s.to(x.dtype), True) * self.scale

    def dense(self):
        return self.right(torch.eye(self.n, dtype=torch.float64, device=self.s.device))


class Rotation:
    """Mirror of rotate.py (seed 0, rotate_vo) + had_down.py, any Qwen3 size; same RNG draw order."""

    def __init__(self, cfg, dev, seed=ROT_SEED, had_down=True, had_seed=HAD_SEED):
        rng = np.random.default_rng(seed)
        d, hd, nkv = cfg["d_model"], cfg["head_dim"], cfg["n_kv_head"]
        self.cfg = cfg
        self.Q = Had(d, rng.choice([-1.0, 1.0], size=d), dev)
        self.hk_signs = [[rng.choice([-1.0, 1.0], size=hd) for _ in range(nkv)] for _ in range(cfg["n_layer"])]
        H = fwht(torch.eye(hd, dtype=torch.float64, device=dev))
        self.Hhd = H / math.sqrt(hd)
        self.D = None
        if had_down:
            ff = cfg["d_ff"]
            self.D = Had(ff, np.random.default_rng(had_seed).choice([-1.0, 1.0], size=ff), dev)
        self.dev = dev

    def Hk(self, i, k):
        return self.Hhd * torch.from_numpy(self.hk_signs[i][k]).to(self.dev)[None, :]

    def info(self):
        c = self.cfg
        return {"seed": ROT_SEED, "rotate_vo": True, "residual_hadamard": {"n": c["d_model"], "base": self.Q.b},
                "head_dim": c["head_dim"], "had_down": None if self.D is None else
                {"seed": HAD_SEED, "n": self.D.n, "base": self.D.b, "m": self.D.m},
                "convention": "see rotate.py / had_down.py; x' = x Q, residual readers W Q, writers Q^T W, "
                              "attn_v rows of kv head k <- Hk^T W, attn_output cols of q head h <- W Hk[h//grp]; "
                              "ffn_down codes are for W Hd (runtime: u -> u Hd before the ternary matmul)"}

    def layer(self, L, i):
        """Rotate one layer's original weights (dict of f32 tensors). Returns new dict, 2D weights BF16-rounded."""
        c = self.cfg
        hd, nh, nkv = c["head_dim"], c["n_head"], c["n_kv_head"]
        ga, gf = L["attn_norm"].double(), L["ffn_norm"].double()
        R = {}
        for a in ("q", "k"):
            R[a] = bf16r(self.Q.right(L[a].double() * ga[None, :]))
        Wv = self.Q.right(L["v"].double() * ga[None, :])
        Hk = [self.Hk(i, k) for k in range(nkv)]
        for k in range(nkv):
            Wv[k * hd:(k + 1) * hd] = Hk[k].T @ Wv[k * hd:(k + 1) * hd]
        R["v"] = bf16r(Wv); del Wv
        Wo = self.Q.right(L["o"].double().T.contiguous()).T.contiguous()
        grp = nh // nkv
        for h in range(nh):
            Wo[:, h * hd:(h + 1) * hd] = Wo[:, h * hd:(h + 1) * hd] @ Hk[h // grp]
        R["o"] = bf16r(Wo); del Wo
        for a in ("gate", "up"):
            R[a] = bf16r(self.Q.right(L[a].double() * gf[None, :]))
        R["down"] = bf16r(self.Q.right(L["down"].double().T.contiguous()).T)
        R["attn_norm"] = torch.ones_like(L["attn_norm"]); R["ffn_norm"] = torch.ones_like(L["ffn_norm"])
        R["q_norm"], R["k_norm"] = L["q_norm"], L["k_norm"]
        return R

    def embed(self, E):
        return bf16r(self.Q.right(E.double()))

    def head(self, Hd, g_out):
        return bf16r(self.Q.right(Hd.double() * g_out.double()[None, :]))


# =====================================================================================================================
# Quantizers: device-aware copy of converter/pipeline/quantizers.py (gptq path), same arithmetic
# =====================================================================================================================
LOG2_3 = math.log2(3.0)
_GRID_DEF = {"sym": ([[-1.0], [0.0], [1.0]], True), "asym": ([[-1.0, 0.0], [0.0, 0.0], [0.0, 1.0]], True),
             "offset": ([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]], True), "u4": ([[-3.0], [-1.0], [1.0], [3.0]], False),
             "lloyd4": (np.eye(4).tolist(), False)}
_MC = {}


def _M(name, dev):
    k = (name, str(dev))
    if k not in _MC:
        _MC[k] = torch.tensor(_GRID_DEF[name][0], dtype=torch.float32, device=dev)
    return _MC[k]


def _grid_bits(name, group):
    M, tern = _GRID_DEF[name]
    return (LOG2_3 if tern else 2.0) * group + 16.0 * len(M[0])


def _fp16(x):
    return x.half().float()


def _nearest(X, L):
    if X.dim() == 1:
        idx = (X[:, None] - L).abs().argmin(1)
        return L.gather(1, idx[:, None]).squeeze(1), idx
    idx = (X.unsqueeze(-1) - L.unsqueeze(1)).abs().argmin(-1)
    return L.gather(1, idx), idx


def _wsum(h, x):
    return (h * x).sum(1)


def _topk_scale(A, h):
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
    M = _M("offset", X.device)
    best_t, best_e = None, None
    hs = h.sum(1)
    for init in ("zero", "mean"):
        mu = torch.zeros(X.shape[0], device=X.device) if init == "zero" else _wsum(h, X) / hs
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
    L = _fit_u4(X, h, weighted) * torch.tensor([-3.0, -1.0, 1.0, 3.0], device=X.device)
    for _ in range(8):
        _, idx = _nearest(X, L)
        oh = torch.nn.functional.one_hot(idx, 4).float()
        S0 = torch.einsum("ng,ngk->nk", h, oh)
        S1 = torch.einsum("ng,ngk->nk", h * X, oh)
        L = torch.where(S0 > 0, S1 / S0.clamp_min(1e-30), L)
        L, _ = L.sort(1)
    return _fp16(L)


_FITTERS = {"sym": _fit_sym, "asym": _fit_asym, "offset": _fit_offset, "u4": _fit_u4, "lloyd4": _fit_lloyd4}


def _fit(X, h, name, weighted, chunk=65536):
    M = _M(name, X.device)
    th, Ls, es = [], [], []
    for s in range(0, X.shape[0], chunk):
        x, hh = X[s:s + chunk], h[s:s + chunk]
        t = _FITTERS[name](x, hh, weighted)
        L = t @ M.T
        th.append(t); Ls.append(L); es.append(_err(x, hh, L))
    return torch.cat(th), torch.cat(Ls), torch.cat(es)


class _Mix:
    def __init__(self, names, dev):
        self.names = list(names)
        self.K = max(len(_GRID_DEF[n][0]) for n in names)
        self.P = max(len(_GRID_DEF[n][0][0]) for n in names)
        Ms = []
        for n in names:
            M = _M(n, dev)
            if M.shape[0] < self.K:
                M = torch.cat([M, M[-1:].expand(self.K - M.shape[0], -1)], 0)
            M = torch.cat([M, torch.zeros(self.K, self.P - M.shape[1], device=dev)], 1)
            Ms.append(M)
        self.Mall = torch.stack(Ms)

    def pad(self, theta, L):
        theta = torch.cat([theta, torch.zeros(theta.shape[0], self.P - theta.shape[1], device=theta.device)], 1)
        if L.shape[1] < self.K:
            L = torch.cat([L, L[:, -1:].expand(-1, self.K - L.shape[1])], 1)
        return theta, L


def _grid_names(grid, base, four):
    if grid == "adaptive":
        return [base, four]
    if grid not in _GRID_DEF:
        raise ValueError(f"unknown grid {grid}")
    return [grid]


def _bpw(names, types, group, numel_groups, adaptive):
    bits = 0.0
    for t, n in enumerate(names):
        bits += float((types == t).sum()) * _grid_bits(n, group)
    if adaptive:
        bits += numel_groups
    return bits / (numel_groups * group)


def output_error(W, Wq, H):
    """tr((W-Wq) H (W-Wq)^T) / tr(W H W^T)."""
    E = W - Wq
    num = ((E @ H) * E).double().sum()
    den = ((W @ H) * W).double().sum()
    return float(num / den)


def _select_adaptive(e3, e4, frac4):
    gain = e3 - e4
    n4 = int(round(frac4 * gain.numel()))
    sel = torch.zeros_like(gain, dtype=torch.bool)
    if n4 > 0:
        sel[gain.topk(n4).indices] = True
    return sel


def _mids(L):
    if not bool((L[:, 1:] >= L[:, :-1]).all()):
        return None
    m = (L[:, 1:] + L[:, :-1]) * 0.5
    m = torch.where(L[:, 1:] > L[:, :-1], m, torch.full_like(m, float("inf")))
    return m.contiguous()


def _damped_chol(H, damp):
    """In place: dead diag -> live mean, H += damp*mean(live diag) I (escalating if not PD). (H, lower chol)."""
    d = torch.diagonal(H)
    dead = d <= 0
    live_mean = d[~dead].mean() if (~dead).any() else torch.tensor(1.0, dtype=H.dtype, device=H.device)
    H[dead, dead] = live_mean
    torch.diagonal(H).add_(damp * live_mean)            # == H += damp*live_mean*I (no dense identity)
    for k in range(8):
        Lc, info = torch.linalg.cholesky_ex(H)
        if int(info) == 0:
            return H, Lc
        del Lc
        torch.diagonal(H).add_((10.0 ** k) * max(damp, 1e-4) * live_mean)
    raise RuntimeError("Hessian not positive definite even after damping")


def _chol_inv_upper(H, damp, need_U=True):
    """(Hd damped float64, U upper factor of Hd^-1 or None, dead mask) -- quantizers._chol_inv_upper."""
    H = H.to(torch.float64).clone()
    dead = torch.diagonal(H) <= 0
    H[dead, :] = 0
    H[:, dead] = 0
    Hr, Lr = _damped_chol(H.flip(0, 1).contiguous(), damp)
    del H
    U = None
    if need_U:
        eye = torch.eye(Hr.shape[0], dtype=Hr.dtype, device=Hr.device)
        U = torch.linalg.solve_triangular(Lr, eye, upper=False)
        del eye, Lr
        U = U.flip(0, 1)
    else:
        del Lr
    return Hr.flip(0, 1), U, dead


def gptq_prepare(H, damp=0.01, act_order=False):
    """Shared per-input preparation. With act_order the plain-order inverse factor is never used (only the
    permuted one, cached here), so it is skipped."""
    Hd, U, dead = _chol_inv_upper(H, damp, need_U=not act_order)
    return {"Hd": Hd, "U": U, "dead": dead, "perm": None, "Uperm": None}


def gptq(W0, H, group=64, grid="adaptive", damp=0.01, blocksize=128, act_order=True, fit_weight="gptq",
         refine=True, frac4=0.25, base="sym", four="u4", prep=None):
    """quantizers.gptq on torch tensors of any device. W0 (rows, cols) f32, H (cols, cols) f32."""
    t0 = time.time()
    dev = W0.device
    rows, cols = W0.shape
    assert cols % group == 0
    G = cols // group
    if prep is None:
        prep = gptq_prepare(H, damp, act_order)
    Hd = prep["Hd"]
    Hdiag = torch.diagonal(Hd).float()
    names = _grid_names(grid, base, four)
    mix = _Mix(names, dev)
    adaptive = grid == "adaptive"
    weighted = fit_weight != "none"
    fw = None
    if not act_order:
        U = prep["U"]
        if fit_weight == "gptq":
            fw = (1.0 / torch.diagonal(U) ** 2).float()
        elif fit_weight == "hdiag":
            fw = Hdiag.clone()
        else:
            fw = torch.ones(cols, device=dev)

    budget = None
    if adaptive or act_order:
        X = W0.reshape(rows * G, group)
        hpre = Hdiag.reshape(1, G, group).expand(rows, G, group).reshape(rows * G, group)
        thA, LA, eA = _fit(X, hpre, names[0], True)
        thA, LA = mix.pad(thA, LA)
        typesA = torch.zeros(rows * G, dtype=torch.long, device=dev)
        if adaptive:
            thB, LB, eB = _fit(X, hpre, names[1], True)
            thB, LB = mix.pad(thB, LB)
            sel = _select_adaptive(eA, eB, frac4)
            budget = sel.reshape(rows, G).sum(0).tolist()
            thA = torch.where(sel[:, None], thB, thA)
            LA = torch.where(sel[:, None], LB, LA)
            typesA[sel] = 1
            del thB, LB, eB, sel
        static = (thA.reshape(rows, G, -1), LA.reshape(rows, G, -1), typesA.reshape(rows, G))
        del X, hpre, eA

    if act_order:
        if prep["Uperm"] is None:
            perm = torch.argsort(Hdiag, descending=True)
            _, Up, _ = _chol_inv_upper(Hd[perm][:, perm], 0.0)
            prep["perm"], prep["Uperm"] = perm, Up.float()
            del Up
        perm, U = prep["perm"], prep["Uperm"]
        Wt = W0.T[perm].contiguous()
        theta, Lall, types = static
        gid = (perm // group).tolist()
        Lg = [Lall[:, g].contiguous() for g in range(G)]
        Mg = [_mids(Lg[g]) for g in range(G)]
    else:
        perm = None
        Wt = W0.T.contiguous()
        theta = torch.zeros(rows, G, mix.P, device=dev)
        Lall = torch.zeros(rows, G, mix.K, device=dev)
        types = torch.zeros(rows, G, dtype=torch.long, device=dev)
        blocksize = max(group, (blocksize + group - 1) // group * group)
        U = U.float()
    Qt = torch.zeros(cols, rows, device=dev)
    IDXt = torch.zeros(cols, rows, dtype=torch.int8, device=dev)

    mids = None
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = Wt[i1:i2].clone()
        Err1 = torch.zeros(i2 - i1, rows, device=dev)
        U1 = U[i1:i2, i1:i2]
        L = None
        for i in range(i2 - i1):
            col = i1 + i
            if act_order:
                g = gid[col]
                L, mids = Lg[g], Mg[g]
            elif col % group == 0:
                g = col // group
                Xg = W1[i:i + group].T
                hg = fw[col:col + group][None, :].expand(rows, group)
                th, Lgg, e0 = _fit(Xg, hg, names[0], weighted)
                th, Lgg = mix.pad(th, Lgg)
                tg = torch.zeros(rows, dtype=torch.long, device=dev)
                if adaptive and budget[g] > 0:
                    th1, L1, e1 = _fit(Xg, hg, names[1], weighted)
                    th1, L1 = mix.pad(th1, L1)
                    s = torch.zeros(rows, dtype=torch.bool, device=dev)
                    s[(e0 - e1).topk(int(budget[g])).indices] = True
                    th = torch.where(s[:, None], th1, th)
                    Lgg = torch.where(s[:, None], L1, Lgg)
                    tg[s] = 1
                theta[:, g], Lall[:, g], types[:, g] = th, Lgg, tg
                L = Lgg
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
    del Wt, W1, Err1

    if act_order:
        inv = torch.argsort(perm)
        Qt, IDXt = Qt[inv], IDXt[inv]
    Q, IDX = Qt.T.contiguous(), IDXt.T.contiguous()
    del Qt, IDXt
    res = {"grid": grid, "group": group, "time_gptq": time.time() - t0}
    if refine:
        HW = W0 @ H
        Q, theta, nimp, e_old, e_new = _refine(W0, H, HW, IDX, types, theta, mix, group)
        res["refine_rows_improved"] = nimp
        del HW
    res["W"] = Q
    res["bpw"] = _bpw(names, types.reshape(-1), group, rows * G, adaptive)
    if adaptive:
        res["frac4"] = float((types == 1).float().mean())
    res.update({"codes": IDX, "theta": theta, "types": types, "grids": names, "time": time.time() - t0})
    return res


def _refine(W, H, HW, IDX, types, theta, mix, group, chunk_elems=3e7):
    rows, cols = W.shape
    G, P = cols // group, mix.P
    Hg = H.reshape(G, group, cols)
    R = max(1, int(chunk_elems // (G * P * cols)))
    Qout = torch.zeros(rows, cols, device=W.device)
    theta_out = theta.clone()
    nimp, E_old, E_new = 0, 0.0, 0.0
    for r0 in range(0, rows, R):
        r1 = min(rows, r0 + R)
        n = r1 - r0
        Mt = mix.Mall[types[r0:r1]]
        idx = IDX[r0:r1].long().reshape(n, G, group)
        C = torch.gather(Mt, 2, idx.unsqueeze(-1).expand(n, G, group, P))
        Cp = C.permute(1, 0, 3, 2).reshape(G, n * P, group)
        Fm = torch.bmm(Cp, Hg)
        Fm = Fm.view(G, n, P, G, group).permute(1, 3, 0, 2, 4).reshape(n * G, G * P, group)
        A = torch.bmm(Fm, C.reshape(n * G, group, P))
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


# ---------------------------------------------------------------- code files
def pack_codes(c):
    """int8 codes 0..3 (rows, cols), cols % 4 == 0 -> uint8 (rows, cols/4); code j of byte = bits 2j..2j+1."""
    c = c.to(torch.uint8).reshape(c.shape[0], -1, 4)
    return (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)).cpu().numpy()


def unpack_codes(p, shape):
    p = np.asarray(p, np.uint8)
    out = np.stack([(p >> (2 * j)) & 3 for j in range(4)], -1)
    return out.reshape(shape).astype(np.int8)


def load_codes(path):
    """-> dict like convert.py --save-codes: codes int8 (rows, cols), theta, types, grids, group, had_down."""
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    if "codes2" in d:
        d["codes"] = unpack_codes(d.pop("codes2"), tuple(d["shape"]))
    return d


def dequant(d, dev):
    """Effective weights in the quantized basis from a code dict (exactly the quantizer's res['W'])."""
    names = [str(x) for x in d["grids"]]
    mix = _Mix(names, dev)
    codes = torch.from_numpy(np.asarray(d["codes"])).to(dev).long()
    rows, cols = codes.shape
    group = int(d["group"]); G = cols // group
    types = torch.from_numpy(np.asarray(d["types"])).to(dev).long()
    theta = torch.from_numpy(np.asarray(d["theta"], np.float32)).to(dev)
    Mt = mix.Mall[types]                                                     # (rows, G, K, P)
    C = torch.gather(Mt, 2, codes.reshape(rows, G, group, 1).expand(rows, G, group, mix.P))
    return (C * theta[:, :, None, :]).sum(-1).reshape(rows, cols)


# =====================================================================================================================
# Qwen3 forward pieces (mirror converter/pipeline/calib.py)
# =====================================================================================================================
def rms(x, w, eps):
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x if w is None else x * w


def rope_cache(cfg, T, dev):
    hd = cfg["head_dim"]
    inv = 1.0 / (cfg["rope_base"] ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    ang = torch.arange(T, dtype=torch.float64)[:, None] * inv[None, :]
    return torch.cos(ang).float().to(dev), torch.sin(ang).float().to(dev)


def rope_neox(x, cos, sin):
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def attention(L, cfg, h, cos, sin):
    B, T, D = h.shape
    H, KV, hd, eps = cfg["n_head"], cfg["n_kv_head"], cfg["head_dim"], cfg["eps"]
    q = (h @ L["q"].T).view(B, T, H, hd)
    k = (h @ L["k"].T).view(B, T, KV, hd)
    v = (h @ L["v"].T).view(B, T, KV, hd)
    q = rms(q, L["q_norm"], eps).transpose(1, 2)
    k = rms(k, L["k_norm"], eps).transpose(1, 2)
    v = v.transpose(1, 2)
    q, k = rope_neox(q, cos, sin), rope_neox(k, cos, sin)
    rep = H // KV
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return a.transpose(1, 2).reshape(B, T, H * hd)


def mlp_in(L, cfg, x):
    h = rms(x, L["ffn_norm"], cfg["eps"])
    return F.silu(h @ L["gate"].T) * (h @ L["up"].T)


def block(L, cfg, x, cos, sin, hooks=None):
    h = rms(x, L["attn_norm"], cfg["eps"])
    if hooks: hooks["H_attn_in"](h)
    a = attention(L, cfg, h, cos, sin)
    if hooks: hooks["H_o_in"](a)
    x = x + a @ L["o"].T
    h = rms(x, L["ffn_norm"], cfg["eps"])
    if hooks: hooks["H_ffn_in"](h)
    m = F.silu(h @ L["gate"].T) * (h @ L["up"].T)
    if hooks: hooks["H_down_in"](m)
    return x + m @ L["down"].T


def gram(t):
    t2 = t.reshape(-1, t.shape[-1])
    return (t2.T @ t2).double()


class Acc(dict):
    def add(self, k, v):
        if k in self: self[k] += v
        else: self[k] = v


@torch.no_grad()
def stream_block(L, cfg, X, cos, sin, batch):
    for b0 in range(0, X.shape[0], batch):
        X[b0:b0 + batch] = block(L, cfg, X[b0:b0 + batch], cos, sin)


@torch.no_grad()
def ppl_from_hidden(E, toks, norm_w, head_get, cfg, n_head_rows, batch=8, slice_rows=32768):
    """llama-perplexity scoring from final hidden states E (n_chunks, n_ctx, d): logits at positions
    n_ctx/2 .. n_ctx-2 predict tokens n_ctx/2+1 .. n_ctx-1.  head_get(r0, r1) -> f32 head rows on device.
    Returns per-chunk summed NLL (float64 numpy) and the token count per chunk."""
    n, T, _ = E.shape
    first = T // 2
    dev = E.device
    nll = torch.zeros(n, dtype=torch.float64, device=dev)
    tgt = torch.from_numpy(np.asarray(toks)[:, first + 1:T].astype(np.int64)).to(dev)
    for c0 in range(0, n, batch):
        c1 = min(n, c0 + batch)
        x = rms(E[c0:c1, first:T - 1], norm_w, cfg["eps"])          # (b, T/2-1, d)
        logits = torch.cat([x @ head_get(r0, min(n_head_rows, r0 + slice_rows)).T
                            for r0 in range(0, n_head_rows, slice_rows)], -1).double()
        lp = torch.log_softmax(logits, -1).gather(-1, tgt[c0:c1, :, None])[..., 0]
        nll[c0:c1] = -lp.sum(1)
        del logits, lp
    return nll.cpu().numpy(), T - 1 - first


def ppl_summary(nll, per):
    out = {"ppl": float(np.exp(nll.sum() / (per * len(nll)))), "chunks": len(nll)}
    for k in (4, 10, 20):
        if len(nll) >= k:
            out[f"ppl_at_{k}"] = float(np.exp(nll[:k].sum() / (per * k)))
    return out


class Evaluator:
    """Streams the test chunks through the reference (original) and quantized (rotated basis) models in lockstep."""

    def __init__(self, src, rot, toks, dev, ref=True, quant=True, batch=8):
        self.src, self.rot, self.toks, self.dev, self.batch = src, rot, toks, dev, batch
        cfg = src.cfg
        self.cos, self.sin = rope_cache(cfg, toks.shape[1], dev)
        inp = toks.copy()
        if cfg["add_bos"] and cfg["bos_id"] is not None:
            inp[:, 0] = cfg["bos_id"]
        E = src.embed_rows(inp.reshape(-1), dev).reshape(*toks.shape, cfg["d_model"])
        self.Eref = E.clone() if ref else None
        if quant:
            self.Eq = (rot.embed(E.reshape(-1, cfg["d_model"])) if rot else E.reshape(-1, cfg["d_model"])
                       ).reshape(E.shape).contiguous()
        else:
            self.Eq = None
        del E

    def step_ref(self, Lo):
        if self.Eref is not None:
            stream_block(Lo, self.src.cfg, self.Eref, self.cos, self.sin, self.batch)

    def step_quant(self, Lq):
        if self.Eq is not None:
            stream_block(Lq, self.src.cfg, self.Eq, self.cos, self.sin, self.batch)

    @torch.no_grad()
    def finish(self, log=print):
        src, dev, cfg = self.src, self.dev, self.src.cfg
        hn = src.head_name()
        V = src.info[hn][1][0]
        g_out = src.get("output_norm.weight", dev)
        out = {}
        if self.Eref is not None:
            t = time.time()
            nll, per = ppl_from_hidden(self.Eref, self.toks, g_out, lambda a, b: src.get(hn, dev, a, b), cfg, V,
                                       self.batch)
            out["ref"] = ppl_summary(nll, per)
            log(f"  reference PPL {out['ref']['ppl']:.4f} ({time.time() - t:.0f}s)")
        if self.Eq is not None:
            t = time.time()
            if self.rot is not None:
                hq = lambda a, b: self.rot.head(src.get(hn, dev, a, b), g_out)
                nw = None
            else:
                hq, nw = (lambda a, b: src.get(hn, dev, a, b)), g_out
            nll, per = ppl_from_hidden(self.Eq, self.toks, nw, hq, cfg, V, self.batch)
            out["quant"] = ppl_summary(nll, per)
            log(f"  quantized PPL {out['quant']['ppl']:.4f} ({time.time() - t:.0f}s)")
        return out


def load_ids(path, n_seq, seq_len):
    ids = np.load(path)
    n_seq = min(n_seq, len(ids) // seq_len)
    return ids[:n_seq * seq_len].astype(np.int64).reshape(n_seq, seq_len)


def default_ids(name):
    for p in (os.path.join(HERE, "data", name), os.path.join(HERE, "..", "calib", name)):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{name} not found next to trit_colab.py (data/{name})")


# =====================================================================================================================
# conversion
# =====================================================================================================================
def _quant_group(mats, Lr, H, opt, rot, log):
    """Quantize matrices sharing one input. mats: list of GGUF type names. H: f32 Hessian in the original
    (rotated-model) basis.  Returns {type: (eff_weight_bf16r, res, out_err, W_quant_basis)}."""
    had = rot is not None and rot.D is not None and mats == ["ffn_down"] and opt["had_down"]
    if had:
        HM = rot.D.right(H.double())                                   # H Hd
        H = rot.D.right(HM.T.contiguous()).float()                     # (H Hd)^T Hd = Hd^T H Hd  (H symmetric)
        del HM
    prep = gptq_prepare(H, opt["damp"], opt["act_order"])
    out = {}
    for m in mats:
        W = Lr[ATTR[m]]
        if had:
            W = rot.D.right(W.double()).float()
        res = gptq(W, H, group=opt["group"], grid=opt["grid"], frac4=opt["frac4"], damp=opt["damp"],
                   act_order=opt["act_order"], prep=prep)
        Q = res["W"]
        oe = output_error(W, Q, H)
        eff = rot.D.right_T(Q.double()).float() if had else Q
        out[m] = (bf16r(eff), res, oe, had)
        del W
    del prep
    return out


def _save_codes(path, res, had, int8):
    c = res["codes"]
    d = dict(theta=res["theta"].half().cpu().numpy(), types=res["types"].to(torch.int8).cpu().numpy(),
             grids=np.array(res["grids"]), group=np.int64(res["group"]),
             had_down=np.bool_(had), shape=np.array(c.shape, np.int64), bpw=np.float64(res["bpw"]))
    if int8:
        d["codes"] = c.cpu().numpy().astype(np.int8)
    else:
        d["codes2"] = pack_codes(c)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, path)


@torch.no_grad()
def convert(a, log=None):
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "codes"), exist_ok=True)
    work = a.work or os.path.join(a.out, "work")
    os.makedirs(work, exist_ok=True)
    log = log or Log(os.path.join(a.out, "log.txt"))
    t_start = time.time()
    src = Source(a.gguf)
    cfg = src.cfg
    nl = cfg["n_layer"] if not a.layers else min(a.layers, cfg["n_layer"])
    seq = a.seq == "on"
    opt = dict(group=a.group, grid=a.grid, frac4=a.frac4, damp=a.damp, act_order=a.act_order, had_down=a.had_down)
    rot = Rotation(cfg, dev, had_down=a.had_down) if a.rotate else None
    if a.had_down and not a.rotate:
        raise SystemExit("--had-down requires the rotated recipe in this script")
    log(f"[trit] {cfg['name']}: {cfg['n_layer']} layers d={cfg['d_model']} ff={cfg['d_ff']} heads={cfg['n_head']}/"
        f"{cfg['n_kv_head']} hd={cfg['head_dim']} vocab={cfg['vocab']} tied={cfg['tied']}  device={dev}  "
        f"seq={a.seq} n_seq={a.n_seq} recipe: rotate={a.rotate} had_down={a.had_down} act_order={a.act_order} "
        f"grid={a.grid} frac4={a.frac4} group={a.group}")
    with open(os.path.join(a.out, "rotation.json"), "w") as f:
        json.dump({"rotation": rot.info() if rot else None, "cfg": cfg, "args": vars(a)}, f, indent=1)

    toks = load_ids(a.train_ids or default_ids("train_ids.npy"), a.n_seq, a.seq_len)
    n_tok = toks.size
    cos, sin = rope_cache(cfg, a.seq_len, dev)
    state_path = os.path.join(work, "state.pt")
    start = 0
    stats = {"out_err": {}, "bits": 0.0, "numel": 0, "layers": [], "frac4": {}}
    ev = None
    if a.resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        start, stats = st["next_layer"], st["stats"]
        X = st["X"].to(dev)
        if st.get("Eref") is not None or st.get("Eq") is not None:
            ev = Evaluator.__new__(Evaluator)
            ev.src, ev.rot, ev.dev, ev.batch = src, rot, dev, a.batch
            ev.toks = st["test_toks"]
            ev.cos, ev.sin = rope_cache(cfg, ev.toks.shape[1], dev)
            ev.Eref = st["Eref"].to(dev) if st.get("Eref") is not None else None
            ev.Eq = st["Eq"].to(dev) if st.get("Eq") is not None else None
        del st
        log(f"[trit] resumed at layer {start} from {state_path}")
        if a.fake_gguf:
            log("[trit] note: --fake-gguf is disabled when resuming"); a.fake_gguf = None
    else:
        E = src.embed_rows(toks.reshape(-1), dev)
        X = (rot.embed(E) if rot else E).reshape(*toks.shape, cfg["d_model"]).contiguous()
        del E
        if a.eval_chunks:
            tt = load_ids(a.test_ids or default_ids("test_ids.npy"), a.eval_chunks, 512)
            ev = Evaluator(src, rot, tt, dev, ref=not a.no_ref, quant=True, batch=a.batch)
    log(f"[trit] calibration: {toks.shape[0]} x {toks.shape[1]} tokens; eval chunks: "
        f"{0 if ev is None else ev.toks.shape[0]}; setup {time.time() - t_start:.0f}s")

    writer = None
    if a.fake_gguf:
        specs, top = [], ["token_embd.weight", "output_norm.weight", "output.weight"]
        shp = lambda n: src.info[n][1]
        specs += [("token_embd.weight", shp("token_embd.weight"), "BF16"),
                  ("output_norm.weight", shp("output_norm.weight"), "F32"),
                  ("output.weight", shp("token_embd.weight"), "BF16")]
        others = [n for n in src.order if n not in top and not n.startswith("blk.")]
        specs += [(n, shp(n), "BF16" if len(shp(n)) == 2 else "F32") for n in others]
        for i in range(nl):
            specs += [(n, shp(n), "BF16" if len(shp(n)) == 2 else "F32") for n in src.order
                      if n.startswith(f"blk.{i}.")]
        writer = StreamWriter(a.fake_gguf, src, specs)
        t = time.time()
        R = src.info["token_embd.weight"][1][0]
        for name in ("token_embd.weight", "output.weight"):
            parts = []
            for r0 in range(0, R, 16384):
                r1 = min(R, r0 + 16384)
                if name == "token_embd.weight":
                    w = rot.embed(src.get(name, dev, r0, r1)) if rot else src.get(name, dev, r0, r1)
                else:
                    hw = src.get(src.head_name(), dev, r0, r1)
                    w = rot.head(hw, src.get("output_norm.weight", dev)) if rot else hw
                parts.append(w.to(torch.bfloat16).cpu())
            full = torch.cat(parts); del parts
            if name == "token_embd.weight":
                writer.write(name, full)
                writer.write("output_norm.weight", torch.ones(cfg["d_model"]) if rot else
                             src.get("output_norm.weight", torch.device("cpu")))
            else:
                writer.write(name, full)
            del full
        for n in others:
            writer.write(n, src.get(n, torch.device("cpu")))
        log(f"[trit] fake-quant GGUF header + embeddings/head written ({time.time() - t:.0f}s)")

    t_loop = time.time()
    for i in range(start, nl):
        ti = time.time()
        tm = {}
        t = time.time()
        Lo = src.layer(i, dev)
        tm["load"] = time.time() - t
        if ev is not None:
            t = time.time(); ev.step_ref(Lo); sync(dev); tm["eval_ref"] = time.time() - t
        t = time.time()
        Lr = rot.layer(Lo, i) if rot else {k: (bf16r(v) if v.dim() == 2 else v) for k, v in Lo.items()}
        del Lo; free_mem(dev)
        sync(dev); tm["rotate"] = time.time() - t
        Lq = dict(Lr)
        results = {}

        def run_group(mats, H):
            t = time.time()
            r = _quant_group(mats, Lr, H, opt, rot, log)
            for m, (eff, res, oe, had) in r.items():
                Lq[ATTR[m]] = eff
                results[m] = (res, oe, had)
            sync(dev)
            tm["gptq"] = tm.get("gptq", 0.0) + time.time() - t

        bs = [(b0, min(X.shape[0], b0 + a.batch)) for b0 in range(0, X.shape[0], a.batch)]
        if not seq:
            # one-shot: all Hessians from the unquantized (rotated) model's hidden states
            t = time.time()
            acc = Acc()
            hooks = {n: (lambda n: lambda v: acc.add(n, gram(v)))(n) for n in
                     ("H_attn_in", "H_o_in", "H_ffn_in", "H_down_in")}
            for b0, b1 in bs:
                X[b0:b1] = block(Lr, cfg, X[b0:b1], cos, sin, hooks)
            Hs = {k: (v / n_tok).float() for k, v in acc.items()}
            del acc
            sync(dev); tm["calib"] = time.time() - t
            run_group(["attn_q", "attn_k", "attn_v"], Hs.pop("H_attn_in"))
            run_group(["attn_output"], Hs.pop("H_o_in"))
            run_group(["ffn_gate", "ffn_up"], Hs.pop("H_ffn_in"))
            run_group(["ffn_down"], Hs.pop("H_down_in"))
        else:
            tc = 0.0
            # 1. q/k/v from attn_norm(X~)
            t = time.time(); acc = Acc()
            for b0, b1 in bs:
                acc.add("H", gram(rms(X[b0:b1], Lq["attn_norm"], cfg["eps"])))
            tc += time.time() - t
            run_group(["attn_q", "attn_k", "attn_v"], (acc.pop("H") / n_tok).float())
            # 2. attn_output from attention with quantized q/k/v
            t = time.time(); acc = Acc()
            A = torch.empty(X.shape[0], X.shape[1], cfg["n_head"] * cfg["head_dim"], device=dev)
            for b0, b1 in bs:
                A[b0:b1] = attention(Lq, cfg, rms(X[b0:b1], Lq["attn_norm"], cfg["eps"]), cos, sin)
                acc.add("H", gram(A[b0:b1]))
            tc += time.time() - t
            run_group(["attn_output"], (acc.pop("H") / n_tok).float())
            # 3. residual + gate/up from ffn_norm(X~ + o~)
            t = time.time(); acc = Acc()
            for b0, b1 in bs:
                X[b0:b1] = X[b0:b1] + A[b0:b1] @ Lq["o"].T
                acc.add("H", gram(rms(X[b0:b1], Lq["ffn_norm"], cfg["eps"])))
            del A
            tc += time.time() - t
            run_group(["ffn_gate", "ffn_up"], (acc.pop("H") / n_tok).float())
            # 4. ffn_down from SiLU(gate~) * up~
            t = time.time(); acc = Acc()
            for b0, b1 in bs:
                acc.add("H", gram(mlp_in(Lq, cfg, X[b0:b1])))
            tc += time.time() - t
            run_group(["ffn_down"], (acc.pop("H") / n_tok).float())
            # 5. residual through the quantized ffn_down
            t = time.time()
            for b0, b1 in bs:
                X[b0:b1] = X[b0:b1] + mlp_in(Lq, cfg, X[b0:b1]) @ Lq["down"].T
            sync(dev); tm["calib"] = tc + time.time() - t
        # save codes, stats
        t = time.time()
        for m, _ in MATS:
            res, oe, had = results[m]
            key = f"blk.{i}.{m}.weight"
            _save_codes(os.path.join(a.out, "codes", key + ".npz"), res, had, a.codes_int8)
            stats["out_err"][key] = oe
            n = res["codes"].numel()
            stats["bits"] += res["bpw"] * n; stats["numel"] += n
            stats["frac4"][key] = res.get("frac4")
        tm["save"] = time.time() - t
        del results
        if ev is not None:
            t = time.time(); ev.step_quant(Lq); sync(dev); tm["eval_q"] = time.time() - t
        if writer is not None:
            t = time.time()
            for n in [n for n in src.order if n.startswith(f"blk.{i}.")]:
                kind = n[len(f"blk.{i}."):-len(".weight")]
                key = ATTR.get(kind) or dict(NORMS)[kind]
                writer.write(n, Lq[key])
            tm["write"] = time.time() - t
        del Lr, Lq; free_mem(dev)
        lay = [v for k, v in stats["out_err"].items() if k.startswith(f"blk.{i}.")]
        rec = {"layer": i, "seconds": round(time.time() - ti, 1), "out_err": float(np.mean(lay)),
               "t": {k: round(v, 1) for k, v in tm.items()}, "vram_gb": peak_vram_gb(dev), "ram_gb": peak_ram_gb()}
        stats["layers"].append(rec)
        done = i + 1 - start
        el = time.time() - t_loop
        eta = el / done * (nl - i - 1)
        log(f"layer {i + 1:2d}/{nl} {rec['seconds']:6.1f}s  out.err {rec['out_err']:.4f} (mean so far "
            f"{np.mean(list(stats['out_err'].values())):.4f})  [{' '.join(f'{k} {v:.0f}' for k, v in tm.items())}]  "
            f"elapsed {fmt_t(time.time() - t_start)}  ETA {fmt_t(eta)}  peak VRAM {rec['vram_gb']} GB "
            f"RAM {rec['ram_gb']} GB")
        if a.checkpoint_every and ((i + 1) % a.checkpoint_every == 0) and i + 1 < nl:
            t = time.time()
            st = {"next_layer": i + 1, "stats": stats, "X": X.cpu(),
                  "Eref": None if ev is None or ev.Eref is None else ev.Eref.cpu(),
                  "Eq": None if ev is None or ev.Eq is None else ev.Eq.cpu(),
                  "test_toks": None if ev is None else ev.toks}
            torch.save(st, state_path + ".tmp"); os.replace(state_path + ".tmp", state_path)
            del st
            log(f"  checkpoint saved ({time.time() - t:.0f}s)")
    if writer is not None:
        writer.close()
        log(f"[trit] fake-quant GGUF written: {a.fake_gguf}")
    del X; free_mem(dev)

    oe = stats["out_err"]
    types = [m for m, _ in MATS]
    rec = {"name": a.name, "model": cfg["name"], "gguf": os.path.basename(a.gguf), "device": str(dev),
           "args": vars(a), "cfg": cfg, "n_layers_done": nl,
           "bpw_linear": stats["bits"] / stats["numel"], "mean_out_err": float(np.mean(list(oe.values()))),
           "out_err_by_type": {m: float(np.mean([v for k, v in oe.items() if f".{m}." in k])) for m in types},
           "out_err": oe, "layers": stats["layers"]}
    if ev is not None and nl == cfg["n_layer"]:
        log("[trit] final evaluation ...")
        rec["eval"] = ev.finish(log)
    rec.update(seconds=round(time.time() - t_start), peak_vram_gb=peak_vram_gb(dev), peak_ram_gb=peak_ram_gb())
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(rec, f, indent=1)
    if os.path.exists(state_path) and nl == cfg["n_layer"]:
        os.remove(state_path)
    log(f"[trit] done in {fmt_t(rec['seconds'])}: bpw {rec['bpw_linear']:.4f}  mean out.err {rec['mean_out_err']:.4f}"
        + (f"  PPL ref {rec['eval'].get('ref', {}).get('ppl')}  quant {rec['eval']['quant']['ppl']:.4f}"
           if "eval" in rec else ""))
    return rec


# =====================================================================================================================
# standalone evaluation from saved codes
# =====================================================================================================================
@torch.no_grad()
def evaluate_codes(a, log=None):
    dev = torch.device(a.device)
    log = log or Log(os.path.join(a.codes, "log.txt"))
    t0 = time.time()
    src = Source(a.gguf)
    cfg = src.cfg
    info = json.load(open(os.path.join(a.codes, "rotation.json")))
    r = info["rotation"]
    rot = Rotation(cfg, dev, had_down=bool(r and r["had_down"])) if r else None
    toks = load_ids(a.test_ids or default_ids("test_ids.npy"), a.chunks, 512)
    ev = Evaluator(src, rot, toks, dev, ref=not a.no_ref, quant=True, batch=a.batch)
    log(f"[eval] {cfg['name']} {toks.shape[0]} chunks x 512, device {dev}")
    for i in range(cfg["n_layer"]):
        ti = time.time()
        Lo = src.layer(i, dev)
        ev.step_ref(Lo)
        Lr = rot.layer(Lo, i) if rot else {k: (bf16r(v) if v.dim() == 2 else v) for k, v in Lo.items()}
        del Lo
        for m, at in MATS:
            d = load_codes(os.path.join(a.codes, "codes", f"blk.{i}.{m}.weight.npz"))
            Q = dequant(d, dev)
            if bool(d["had_down"]):
                Q = rot.D.right_T(Q.double()).float()
            Lr[at] = bf16r(Q)
        ev.step_quant(Lr)
        del Lr; free_mem(dev)
        el = time.time() - t0
        log(f"  layer {i + 1}/{cfg['n_layer']} {time.time() - ti:.1f}s  ETA {fmt_t(el / (i + 1) * (cfg['n_layer'] - i - 1))}")
    out = ev.finish(log)
    out.update(seconds=round(time.time() - t0), peak_vram_gb=peak_vram_gb(dev), peak_ram_gb=peak_ram_gb())
    with open(os.path.join(a.codes, "eval.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


# =====================================================================================================================
# tests
# =====================================================================================================================
def write_tiny_gguf(path, seed=0, L=2, D=256, H=4, KV=2, hd=64, FF=768, V=512, tied=True):
    from gguf import GGUFWriter, GGMLQuantizationType as QT
    rng = np.random.default_rng(seed)
    w = GGUFWriter(path, "qwen3")
    w.add_block_count(L); w.add_embedding_length(D); w.add_feed_forward_length(FF); w.add_head_count(H)
    w.add_head_count_kv(KV); w.add_key_length(hd); w.add_value_length(hd); w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(1e6); w.add_name("tiny-qwen3")
    r = lambda *s: (rng.standard_normal(s) / np.sqrt(s[-1])).astype(np.float32)
    nrm = lambda k: (1 + 0.3 * rng.standard_normal(k)).astype(np.float32)

    def bf(a):
        u = np.ascontiguousarray(a, np.float32).view(np.uint32)
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    t2 = lambda n, a: w.add_tensor(n, bf(a), raw_shape=a.shape, raw_dtype=QT.BF16)
    t2("token_embd.weight", (rng.standard_normal((V, D)) / np.sqrt(D)).astype(np.float32))
    if not tied:
        t2("output.weight", r(V, D))
    w.add_tensor("output_norm.weight", nrm(D))
    for i in range(L):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", nrm(D)); w.add_tensor(p + "ffn_norm.weight", nrm(D))
        t2(p + "attn_q.weight", r(H * hd, D)); t2(p + "attn_k.weight", r(KV * hd, D))
        t2(p + "attn_v.weight", r(KV * hd, D)); t2(p + "attn_output.weight", r(D, H * hd))
        w.add_tensor(p + "attn_q_norm.weight", nrm(hd)); w.add_tensor(p + "attn_k_norm.weight", nrm(hd))
        t2(p + "ffn_gate.weight", r(FF, D)); t2(p + "ffn_up.weight", r(FF, D)); t2(p + "ffn_down.weight", r(D, FF))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def _ns(**kw):
    d = dict(name="run", device="cpu", work=None, n_seq=32, seq_len=512, seq="on", batch=8, group=64,
             grid="adaptive", frac4=0.25, damp=0.01, act_order=True, had_down=True, rotate=True, layers=0,
             eval_chunks=40, no_ref=False, fake_gguf=None, resume=False, checkpoint_every=4, train_ids=None,
             test_ids=None, codes_int8=False)
    d.update(kw)
    return argparse.Namespace(**d)


def selftest(a):
    """Tiny random Qwen3: (1) Hadamard/rotation identities, (2) function preservation of the rotation,
    (3) full conversion on CPU and on the target device, agreement of PPLs / errors / codes, (4) eval-from-codes."""
    import tempfile
    dev = torch.device(a.device)
    ok = True
    tmp = tempfile.mkdtemp(prefix="trit_selftest_")
    print(f"[selftest] dir {tmp}  device {dev}", flush=True)
    for n in (256, 768, 1280):
        Hm = Had(n, np.random.default_rng(1).choice([-1.0, 1.0], size=n), dev)
        M = Hm.dense()
        e = float((M.T @ M - torch.eye(n, dtype=torch.float64, device=dev)).abs().max())
        x = torch.randn(3, n, dtype=torch.float64, device=dev)
        e2 = float((Hm.right_T(Hm.right(x)) - x).abs().max())
        print(f"  Had({n}) base {Hm.b}: orthogonality {e:.1e}  inverse {e2:.1e}")
        ok &= e < 1e-10 and e2 < 1e-10
    try:
        from scipy.linalg import hadamard
        e = float(np.abs(fwht(torch.eye(64, dtype=torch.float64)).numpy() - hadamard(64)).max())
        print(f"  fwht == scipy.hadamard: {e}"); ok &= e == 0
    except ImportError:
        pass
    rng = np.random.default_rng(0)
    for tied in (True, False):
        g = os.path.join(tmp, f"tiny_{'tied' if tied else 'untied'}.gguf")
        write_tiny_gguf(g, tied=tied)
        np.save(os.path.join(tmp, "train.npy"), rng.integers(0, 512, 40000).astype(np.int32))
        np.save(os.path.join(tmp, "test.npy"), rng.integers(0, 512, 8 * 512).astype(np.int32))
        # function preservation: reference vs rotated (unquantized) forward
        src = Source(g)
        rot = Rotation(src.cfg, dev, had_down=True)
        toks = np.load(os.path.join(tmp, "test.npy")).astype(np.int64).reshape(-1, 512)[:2]
        ev = Evaluator(src, rot, toks, dev, batch=2)
        for i in range(src.cfg["n_layer"]):
            Lo = src.layer(i, dev); ev.step_ref(Lo)
            ev.step_quant({k: v for k, v in rot.layer(Lo, i).items()})
        r = ev.finish(log=lambda *x: None)
        rel = abs(r["ref"]["ppl"] / r["quant"]["ppl"] - 1)
        print(f"  tied={tied}: rotated (bf16) vs original PPL {r['quant']['ppl']:.4f} vs {r['ref']['ppl']:.4f} "
              f"(rel {rel:.1e})"); ok &= rel < 2e-3
        runs = {}
        devs = ["cpu"] + ([str(dev)] if dev.type != "cpu" else [])
        for dv in devs:
            for sq in ("on", "off"):
                out = os.path.join(tmp, f"out_{tied}_{dv.replace(':', '')}_{sq}")
                ns = _ns(device=dv, out=out, gguf=g, n_seq=16, eval_chunks=8, seq=sq, checkpoint_every=0,
                         train_ids=os.path.join(tmp, "train.npy"), test_ids=os.path.join(tmp, "test.npy"),
                         fake_gguf=os.path.join(out, "fake.gguf") if sq == "on" else None)
                runs[(dv, sq)] = (convert(ns, log=lambda *x: None), out)
                rr = runs[(dv, sq)][0]
                print(f"  tied={tied} {dv} seq={sq}: bpw {rr['bpw_linear']:.4f} out.err {rr['mean_out_err']:.4f} "
                      f"PPL ref {rr['eval']['ref']['ppl']:.3f} quant {rr['eval']['quant']['ppl']:.3f}")
        # eval from codes reproduces fused eval
        rr, out = runs[(devs[-1], "on")]
        e = evaluate_codes(_ns(device=devs[-1], codes=out, gguf=g, chunks=8, test_ids=os.path.join(tmp, "test.npy"),
                               no_ref=False, batch=8), log=lambda *x: None)
        d = abs(e["quant"]["ppl"] / rr["eval"]["quant"]["ppl"] - 1)
        print(f"  eval-from-codes PPL {e['quant']['ppl']:.4f} vs fused {rr['eval']['quant']['ppl']:.4f} (rel {d:.1e})")
        ok &= d < 1e-4
        # fake GGUF holds the same effective weights
        fk = Source(os.path.join(out, "fake.gguf"))
        cd = load_codes(os.path.join(out, "codes", "blk.1.ffn_down.weight.npz"))
        Q = dequant(cd, torch.device(devs[-1]))
        Q = Rotation(fk.cfg, Q.device, had_down=True).D.right_T(Q.double()).float()
        e = float((bf16r(Q).cpu() - fk.get("blk.1.ffn_down.weight", torch.device("cpu"))).abs().max())
        print(f"  fake GGUF == dequantized codes (ffn_down, max abs diff {e:.1e}); has output.weight: "
              f"{'output.weight' in fk.info}"); ok &= e < 1e-6 and "output.weight" in fk.info
        if len(devs) > 1:
            for sq in ("on", "off"):
                c, gpu = runs[("cpu", sq)][0], runs[(devs[1], sq)][0]
                dr = abs(c["eval"]["ref"]["ppl"] / gpu["eval"]["ref"]["ppl"] - 1)
                dq = abs(c["eval"]["quant"]["ppl"] / gpu["eval"]["quant"]["ppl"] - 1)
                de = abs(c["mean_out_err"] / gpu["mean_out_err"] - 1)
                agree = []
                for f in sorted(os.listdir(os.path.join(runs[("cpu", sq)][1], "codes"))):
                    x = load_codes(os.path.join(runs[("cpu", sq)][1], "codes", f))["codes"]
                    y = load_codes(os.path.join(runs[(devs[1], sq)][1], "codes", f))["codes"]
                    agree.append(float((x == y).mean()))
                print(f"  CPU vs {devs[1]} seq={sq}: ref PPL rel {dr:.1e}  quant PPL rel {dq:.1e}  out.err rel {de:.1e}"
                      f"  codes agree min {min(agree):.4f} mean {np.mean(agree):.4f}")
                # seq=off: same Hessians on both devices -> codes must agree almost everywhere.
                # seq=on: one flipped code changes every later Hessian (chaotic), so only the statistics must agree.
                ok &= dr < 1e-4 and dq < 2e-2 and de < 3e-2 and (sq == "on" or min(agree) > 0.99)
    print("[selftest]", "PASS" if ok else "FAIL", flush=True)
    return ok


@torch.no_grad()
def rotcheck(a):
    """Compare on-the-fly rotation with a rotate.py output GGUF (bf16 values), selected layers."""
    src, rs = Source(a.gguf), Source(a.rot_gguf)
    dev = torch.device(a.device)
    rot = Rotation(src.cfg, dev, had_down=False)
    out = {}
    for i in [int(x) for x in a.layers.split(",")]:
        R = rot.layer(src.layer(i, dev), i)
        for m, at in MATS + NORMS:
            ref = rs.get(f"blk.{i}.{m}.weight", dev)
            d = (R[at] - ref).abs()
            out[f"blk.{i}.{m}"] = {"exact_frac": float((d == 0).float().mean()),
                                   "max_rel": float(d.max() / ref.abs().max())}
    for n in ("token_embd.weight", "output.weight"):
        rows = 4096
        mine = rot.embed(src.get("token_embd.weight", dev, 0, rows)) if n == "token_embd.weight" else \
            rot.head(src.get(src.head_name(), dev, 0, rows), src.get("output_norm.weight", dev))
        ref = rs.get(n, dev, 0, rows)
        d = (mine - ref).abs()
        out[n + f"[:{rows}]"] = {"exact_frac": float((d == 0).float().mean()), "max_rel": float(d.max() / ref.abs().max())}
    for k, v in out.items():
        print(f"  {k:28s} exact {v['exact_frac']:.6f}  max rel diff {v['max_rel']:.2e}")
    return out


# =====================================================================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    dflt_dev = "cuda" if torch.cuda.is_available() else "cpu"
    c = sub.add_parser("convert")
    c.add_argument("--gguf", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--name", default="trit")
    c.add_argument("--device", default=dflt_dev)
    c.add_argument("--work", default=None, help="dir for the resume checkpoint (default OUT/work)")
    c.add_argument("--n-seq", type=int, default=32)
    c.add_argument("--seq-len", type=int, default=512)
    c.add_argument("--seq", default="on", choices=["on", "off"])
    c.add_argument("--batch", type=int, default=8)
    c.add_argument("--group", type=int, default=64)
    c.add_argument("--grid", default="adaptive")
    c.add_argument("--frac4", type=float, default=0.25)
    c.add_argument("--damp", type=float, default=0.01)
    c.add_argument("--no-act-order", dest="act_order", action="store_false")
    c.add_argument("--no-had-down", dest="had_down", action="store_false")
    c.add_argument("--no-rotate", dest="rotate", action="store_false")
    c.add_argument("--layers", type=int, default=0, help="debug: only the first N layers (no final PPL)")
    c.add_argument("--eval-chunks", type=int, default=40, help="test chunks for the fused PPL eval (0 = off)")
    c.add_argument("--no-ref", action="store_true", help="skip the reference (unquantized) PPL")
    c.add_argument("--fake-gguf", default=None, help="also stream-write a fake-quant BF16 GGUF here")
    c.add_argument("--resume", action="store_true")
    c.add_argument("--checkpoint-every", type=int, default=4)
    c.add_argument("--train-ids", default=None)
    c.add_argument("--test-ids", default=None)
    c.add_argument("--codes-int8", action="store_true", help="store codes as int8 (4x larger) instead of 2-bit")
    e = sub.add_parser("eval")
    e.add_argument("--gguf", required=True)
    e.add_argument("--codes", required=True)
    e.add_argument("--device", default=dflt_dev)
    e.add_argument("--chunks", type=int, default=40)
    e.add_argument("--batch", type=int, default=8)
    e.add_argument("--no-ref", action="store_true")
    e.add_argument("--test-ids", default=None)
    s = sub.add_parser("selftest")
    s.add_argument("--device", default=dflt_dev)
    r = sub.add_parser("rotcheck")
    r.add_argument("--gguf", required=True)
    r.add_argument("--rot-gguf", required=True)
    r.add_argument("--layers", default="0,13,27")
    r.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    if a.cmd == "convert":
        return convert(a)
    if a.cmd == "eval":
        return evaluate_codes(a)
    if a.cmd == "selftest":
        sys.exit(0 if selftest(a) else 1)
    if a.cmd == "rotcheck":
        return rotcheck(a)


if __name__ == "__main__":
    main()
