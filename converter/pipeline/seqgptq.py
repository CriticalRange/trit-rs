"""Sequential GPTQ with quantized inputs ("seq") and the asymmetric GPTAQ objective ("gptaq").

python converter/pipeline/seqgptq.py --name NAME --mode seq|gptaq [--rotated] [--act-order] [--grid sym|adaptive]
       [--frac4 0.25] [--group 64] [--had-down] [--n-seq 128] [--batch 8] [--damp 0.01] [--alpha 1.0]
       [--no-quant] [--n-layers N] [--save-hessians] [--keep-files] [--no-eval]

Two calibration streams are pushed through the model layer by layer:
  X  = hidden states of the ORIGINAL model,  X~ = hidden states of the PARTIALLY QUANTIZED model.
Inside layer i the matrices are quantized in dependency order, each time with inputs taken from the quantized stream:
  1. q/k/v       input  attn_norm(X~)
  2. attn_output input  attention(q~,k~,v~)                (q/k/v already quantized)
  3. gate/up     input  ffn_norm(X~ + o~)                    (o already quantized)
  4. ffn_down    input  SiLU(gate~) * up~                    (gate/up already quantized; u -> u Hd with --had-down)
  then X~ <- X~ + down~(.)  and the original stream advances with the original weights.

mode seq   : min_Q ||(W - Q) X~||^2       -> plain GPTQ with H~ = X~^T X~ / n, target W.
mode gptaq : min_Q ||W X - Q X~||^2       (GPTAQ / "GPTQv2", Li et al. 2025, asymmetric calibration)
             = ||(W* - Q) X~||^2 + const with W* = W C H~^-1, C = X^T X~ / n.  Written as a correction of W,
             W* = W + alpha * W dX^T X~ (X~^T X~ + lambda I)^-1,  dX = X - X~      (alpha = 1 is the exact optimum)
             which equals W exactly when the streams agree (damping does not bias the target).  GPTQ (incl.
             act-order / adaptive grids / refine) is then run on W* with H~.  Mathematically this is the same
             fixed point as the paper's per-column correction-term update (their extra term is the GPTQ error
             feedback of W* - W), but computed once in closed form per input.

Weights: read lazily from the GGUF (BF16 memmap) so the full fp32 model is never resident.  Quantized effective
weights are rounded to BF16 (exactly what the fake-quant GGUF stores) and that same rounded weight is what the
quantized stream uses.  Output: models/seq_NAME.gguf (+ _q8), PPL via convert.evaluate, one JSON line in
runs/trit_runs.jsonl.  Per-layer diagnostics in calib/seq/NAME_layers.json.

Metrics per matrix:
  out_err  (comparable to convert.py): tr((W-Q) H~ (W-Q)^T) / tr(W H~ W^T)   on the quantized-stream inputs
  asym_err (end-to-end, exact on the calibration data): ||W X - Q X~||^2 / ||W X||^2
  drift    after every layer: ||X - X~||^2 / ||X||^2 of the residual stream
"""
import argparse, json, os, subprocess, sys, time
from collections.abc import Mapping
import numpy as np
import torch
import torch.nn.functional as F

# --device cuda also runs the quantizers (GPTQ) on the GPU: quantizers.py reads TRIT_DEVICE at import.
if "--device" in sys.argv and sys.argv[sys.argv.index("--device") + 1] != "auto":
    os.environ["TRIT_DEVICE"] = sys.argv[sys.argv.index("--device") + 1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib, gguf_io, had_down, convert
import quantizers as qz
from gguf import GGUFReader, GGUFValueType, GGMLQuantizationType

TYPES = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]


# ---------------------------------------------------------------- lazy model (BF16 memmap + overrides)
class LazyModel(Mapping):
    """Mapping name -> float32 array, reading the GGUF lazily. set() stores BF16-rounded overrides (uint16)."""

    def __init__(self, path):
        self.r = GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}
        kv, arch = [], None
        for key, f in self.r.fields.items():           # same as gguf_io.load, without the tensors
            if key == "general.architecture":
                arch = f.contents()
            if key in gguf_io._SKIP_KEYS:
                continue
            vtype = f.types[0]
            kv.append((key, f.contents(), vtype, f.types[1] if vtype == GGUFValueType.ARRAY else None))
        self.meta = {"arch": arch, "kv": kv, "order": [t.name for t in self.r.tensors]}
        self.over = {}

    def __getitem__(self, name):
        if name in self.over:
            u, shape = self.over[name]
            return gguf_io.bf16_to_f32(u).reshape(shape)
        t = self.t[name]
        tt = t.tensor_type
        if tt == GGMLQuantizationType.BF16:
            w = gguf_io.bf16_to_f32(t.data.view(np.uint16))
        elif tt == GGMLQuantizationType.F32:
            w = np.array(t.data, dtype=np.float32)
        elif tt == GGMLQuantizationType.F16:
            w = np.array(t.data.view(np.float16), dtype=np.float32)
        else:
            raise ValueError(f"{name}: unsupported tensor type {tt.name}")
        return np.ascontiguousarray(w.reshape(tuple(int(x) for x in reversed(t.shape))))

    def set(self, name, W):
        W = np.asarray(W, dtype=np.float32)
        self.over[name] = (gguf_io.f32_to_bf16(W), W.shape)

    def __iter__(self):
        return iter(self.meta["order"])

    def __len__(self):
        return len(self.meta["order"])

    def __contains__(self, name):
        return name in self.t


def bf16_round(W):
    return gguf_io.bf16_to_f32(gguf_io.f32_to_bf16(W)).reshape(W.shape)


def calib_cfg(meta):
    c = gguf_io.config(meta)
    return dict(n_layer=c["n_layer"], d_model=c["d_model"], d_ff=c["d_ff"], n_head=c["n_head"],
                n_kv_head=c["n_head_kv"], head_dim=c["head_dim"], eps=c["rms_eps"], rope_base=c["rope_base"])


# ---------------------------------------------------------------- block pieces (mirror calib._block exactly)
class _L:
    def __init__(self, get, i):
        g = lambda n: torch.from_numpy(np.ascontiguousarray(get(f"blk.{i}.{n}.weight"), dtype=np.float32))
        self.attn_norm, self.ffn_norm = g("attn_norm"), g("ffn_norm")
        self.q, self.k, self.v, self.o = g("attn_q"), g("attn_k"), g("attn_v"), g("attn_output")
        self.q_norm, self.k_norm = g("attn_q_norm"), g("attn_k_norm")
        self.gate, self.up, self.down = g("ffn_gate"), g("ffn_up"), g("ffn_down")

    def to(self, dev):
        for k, v in self.__dict__.items():
            setattr(self, k, v.to(dev))
        return self

    def copy(self):
        n = _L.__new__(_L)
        n.__dict__.update(self.__dict__)
        return n


def _attn(L, cfg, h, cos, sin):
    B, T, D = h.shape
    H, KV, hd, eps = cfg["n_head"], cfg["n_kv_head"], cfg["head_dim"], cfg["eps"]
    ql, kl, vl = h @ L.q.T, h @ L.k.T, h @ L.v.T
    q, k, v = ql.view(B, T, H, hd), kl.view(B, T, KV, hd), vl.view(B, T, KV, hd)
    q = calib._rms(q, L.q_norm, eps).transpose(1, 2)
    k = calib._rms(k, L.k_norm, eps).transpose(1, 2)
    v = v.transpose(1, 2)
    q, k = calib._rope_neox(q, cos, sin), calib._rope_neox(k, cos, sin)
    rep = H // KV
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return a.transpose(1, 2).reshape(B, T, H * hd), (ql, kl, vl)


def _mlp_in(L, h):
    g, u = h @ L.gate.T, h @ L.up.T
    return F.silu(g) * u, (g, u)


# ---------------------------------------------------------------- accumulators
def _gram(a, b=None):
    a2 = a.reshape(-1, a.shape[-1])
    b2 = a2 if b is None else b.reshape(-1, b.shape[-1])
    return (a2.T @ b2).cpu().double()   # fp32 GEMM (CPU or GPU), fp64 accumulation on the CPU


class Acc:
    def __init__(self):
        self.d = {}

    def add(self, k, v):
        if k in self.d: self.d[k] += v
        else: self.d[k] = v


def _sq(t):
    return float(t.double().pow(2).sum())


# ---------------------------------------------------------------- quantization of one input group
def quantize_group(names, Ws, Ht, D, opt, had=None):
    """names: tensor keys; Ws: original weights (np f32, quantization basis); Ht: H~ (np/torch, quant. basis);
    D: dX^T X~ / n (gptaq) or None.  Returns list of (Q in quant. basis, res, target)."""
    Ht = torch.from_numpy(np.ascontiguousarray(Ht, dtype=np.float32)) if isinstance(Ht, np.ndarray) else Ht.float()
    prep = qz.gptq_prepare(Ht, opt["damp"])
    Mt = None
    if D is not None:                                  # W* = W + alpha W D Hd^-1  ->  W*^T = W^T + alpha Hd^-1 D^T W^T
        Hdamp = prep[0].detach().to("cpu", torch.float64)
        Dt = torch.from_numpy(np.ascontiguousarray(D, dtype=np.float64)).T.contiguous()
        Mt = torch.linalg.solve(Hdamp, Dt)                      # Hd^-1 D^T  (in, in), on the CPU
        del Hdamp, Dt
    out = []
    for name, W in zip(names, Ws):
        if opt.get("no_quant"):
            out.append((W, {"bpw": 16.0}, W)); continue
        tgt = W
        if Mt is not None:
            W64 = torch.from_numpy(np.asarray(W, np.float64))
            tgt = (W64 + opt["alpha"] * (W64 @ Mt.T)).float().numpy()
        res = qz.gptq(tgt, Ht, group=opt["group"], grid=opt["grid"], frac4=opt["frac4"], damp=opt["damp"],
                      act_order=opt["act_order"], prep=prep)
        out.append((np.asarray(res["W"], dtype=np.float32), res, tgt))
    return out


def quantize_group_safe(names, Ws, Ht, D, opt, log=print):
    """quantize_group on the quantizers' device; on CUDA OOM (shared GPU) redo this group on the CPU."""
    try:
        return quantize_group(names, Ws, Ht, D, opt)
    except torch.OutOfMemoryError:
        if qz.DEVICE == "cpu":
            raise
        torch.cuda.empty_cache()
        log(f"  CUDA OOM in GPTQ for {names} -> this group on the CPU")
        old, grids = qz.DEVICE, qz._GRIDS
        qz.DEVICE = "cpu"; torch.set_default_device("cpu")
        qz._GRIDS = {k: (M.cpu(), t) for k, (M, t) in grids.items()}
        try:
            return quantize_group(names, Ws, Ht, D, opt)
        finally:
            qz.DEVICE, qz._GRIDS = old, grids; torch.set_default_device(old)
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- the sequential pass
@torch.no_grad()
def run_layers(model, cfg, toks, opt, n_layers=None, batch=8, Hd=None, log=print, hess_dir=None, device="cpu"):
    """model: LazyModel-like (getitem + set). toks (n_seq, T) int64 torch. Returns (stats, X, Xq).
    device: where the forward GEMMs run. Streams, stored attention outputs, Hessian accumulation (fp64) and GPTQ
    stay on the CPU; each batch is moved to the device and back, so GPU memory is ~2 layers of weights + 1 batch."""
    dev = torch.device(device)
    mode = opt["mode"]
    n_seq, T = toks.shape
    n = n_seq * T
    emb = torch.from_numpy(model["token_embd.weight"])
    X = emb[toks].contiguous()
    del emb
    Xq = X.clone()
    with torch.device("cpu"):
        cos, sin = calib._rope_cache(cfg, T)
    cos, sin = cos.to(dev), sin.to(dev)
    D_ = lambda Z, b0, b1: Z[b0:b1].to(dev)
    stats = {"layers": [], "out_err": {}, "asym": {}, "bits": 0.0, "numel": 0, "pk_bits": 0.0}
    t0 = time.time()
    bs = [(b0, min(n_seq, b0 + batch)) for b0 in range(0, n_seq, batch)]
    nl = cfg["n_layer"] if n_layers is None else n_layers
    gptaq = mode == "gptaq"

    for i in range(nl):
        ti = time.time()
        Lo = _L(model.__getitem__, i).to(dev)
        Lq = Lo.copy()
        asym = Acc()                       # key -> [num, den]

        def asym_add(m, yo, yq):
            asym.add(m + ".num", _sq(yo - yq)); asym.add(m + ".den", _sq(yo))

        def do_quant(group_types, Hname, acc):
            Ht = (acc.d["H"] / n).float().numpy()
            D = (acc.d["D"] / n).numpy() if gptaq else None
            had = Hd is not None and group_types == ["ffn_down"]
            if hess_dir:
                np.save(os.path.join(hess_dir, f"blk{i}_{Hname}.npy"), Ht)
            if had:
                Ht = had_down.rotate_hessian(Ht, Hd)
                if D is not None:
                    D = Hd.T @ D @ Hd
            keys = [f"blk.{i}.{m}.weight" for m in group_types]
            Ws = [getattr(Lo, a).cpu().numpy() for a in [_ATTR[m] for m in group_types]]
            if had:
                Ws = [had_down.rotate_weight(W, Hd) for W in Ws]
            # free the GPU for the quantizer: park this layer's weights on the CPU while GPTQ runs
            if dev.type == "cuda":
                Lo.to("cpu"); Lq.to("cpu"); torch.cuda.empty_cache()
            res = quantize_group_safe(keys, Ws, Ht, D, opt, log)
            if dev.type == "cuda":
                torch.cuda.empty_cache(); Lo.to(dev); Lq.to(dev)
            for m, key, W, (Q, r, tgt) in zip(group_types, keys, Ws, res):
                stats["out_err"][key] = float(qz.output_error(W, Q, Ht)) if not opt.get("no_quant") else 0.0
                bpw = r.get("bpw_total", r["bpw"])
                stats["bits"] += bpw * W.size; stats["numel"] += W.size
                if "codes" in r and opt["grid"] == "sym":
                    stats["pk_bits"] += convert.packed_bpw(np.asarray(r["codes"]), opt["group"]) * W.size
                if opt.get("codes_dir") and "codes" in r:      # same format as convert.py --save-codes
                    np.savez(f"{opt['codes_dir']}/{key}.npz", codes=np.asarray(r["codes"], np.int8),
                             theta=np.asarray(r["theta"], np.float16), types=np.asarray(r["types"], np.int8),
                             grids=np.array(r["grids"]), group=opt["group"], had_down=had,
                             W_eff=np.asarray(Q, np.float32).astype(np.float16))
                eff = had_down.unrotate_weight(Q, Hd) if had else Q
                if not opt.get("no_quant"):
                    eff = bf16_round(eff)      # exactly what the fake-quant GGUF will contain
                    model.set(key, eff)
                setattr(Lq, _ATTR[m], torch.from_numpy(eff).to(dev))

        eps = cfg["eps"]
        # 1. q/k/v: input attn_norm(X~)
        acc = Acc()
        for b0, b1 in bs:
            hq = calib._rms(D_(Xq, b0, b1), Lq.attn_norm, eps)
            acc.add("H", _gram(hq))
            if gptaq:
                h = calib._rms(D_(X, b0, b1), Lo.attn_norm, eps)
                acc.add("D", _gram(h - hq, hq))
        do_quant(["attn_q", "attn_k", "attn_v"], "H_attn_in", acc)

        # 2. attn_output: input = attention with quantized q/k/v on X~
        A = torch.empty(n_seq, T, cfg["n_head"] * cfg["head_dim"], device="cpu")
        Aq = torch.empty_like(A, device="cpu")
        acc = Acc()
        for b0, b1 in bs:
            h = calib._rms(D_(X, b0, b1), Lo.attn_norm, eps)
            hq = calib._rms(D_(Xq, b0, b1), Lq.attn_norm, eps)
            a, lo = _attn(Lo, cfg, h, cos, sin)
            aq, lq = _attn(Lq, cfg, hq, cos, sin)
            for m, yo, yq in zip(["attn_q", "attn_k", "attn_v"], lo, lq):
                asym_add(m, yo, yq)
            del lo, lq
            acc.add("H", _gram(aq))
            if gptaq:
                acc.add("D", _gram(a - aq, aq))
            A[b0:b1], Aq[b0:b1] = a.cpu(), aq.cpu()
        do_quant(["attn_output"], "H_o_in", acc)

        # 3. residual update + gate/up input ffn_norm(X~)
        acc = Acc()
        for b0, b1 in bs:
            yo, yq = D_(A, b0, b1) @ Lo.o.T, D_(Aq, b0, b1) @ Lq.o.T
            asym_add("attn_output", yo, yq)
            x, xq = D_(X, b0, b1) + yo, D_(Xq, b0, b1) + yq
            X[b0:b1], Xq[b0:b1] = x.cpu(), xq.cpu()
            hq = calib._rms(xq, Lq.ffn_norm, eps)
            acc.add("H", _gram(hq))
            if gptaq:
                h = calib._rms(x, Lo.ffn_norm, eps)
                acc.add("D", _gram(h - hq, hq))
        del A, Aq
        do_quant(["ffn_gate", "ffn_up"], "H_ffn_in", acc)

        # 4. ffn_down input SiLU(gate~) * up~   (Hessians in the original basis; rotated by Hd in do_quant)
        acc = Acc()
        for b0, b1 in bs:
            h = calib._rms(D_(X, b0, b1), Lo.ffn_norm, eps)
            hq = calib._rms(D_(Xq, b0, b1), Lq.ffn_norm, eps)
            mo, (go, uo) = _mlp_in(Lo, h)
            mq, (gq, uq) = _mlp_in(Lq, hq)
            asym_add("ffn_gate", go, gq); asym_add("ffn_up", uo, uq)
            del go, uo, gq, uq
            acc.add("H", _gram(mq))
            if gptaq:
                acc.add("D", _gram(mo - mq, mq))
            del mo, mq
        do_quant(["ffn_down"], "H_down_in", acc)

        # 5. residual update through ffn_down (recompute the MLP input; cheaper on memory than storing it)
        dn = dd = 0.0
        for b0, b1 in bs:
            x, xq = D_(X, b0, b1), D_(Xq, b0, b1)
            mo, _ = _mlp_in(Lo, calib._rms(x, Lo.ffn_norm, eps))
            mq, _ = _mlp_in(Lq, calib._rms(xq, Lq.ffn_norm, eps))
            yo, yq = mo @ Lo.down.T, mq @ Lq.down.T
            del mo, mq
            asym_add("ffn_down", yo, yq)
            x, xq = x + yo, xq + yq
            X[b0:b1], Xq[b0:b1] = x.cpu(), xq.cpu()
            dn += _sq(x - xq); dd += _sq(x)
        for m in TYPES:
            stats["asym"][f"blk.{i}.{m}.weight"] = asym.d[m + ".num"] / max(asym.d[m + ".den"], 1e-30)
        lay = {k: v for k, v in stats["out_err"].items() if k.startswith(f"blk.{i}.")}
        las = {k: v for k, v in stats["asym"].items() if k.startswith(f"blk.{i}.")}
        rec = {"layer": i, "seconds": round(time.time() - ti, 1), "drift": dn / dd,
               "out_err": float(np.mean(list(lay.values()))), "asym_err": float(np.mean(list(las.values())))}
        stats["layers"].append(rec)
        log(f"layer {i:2d} {rec['seconds']:6.1f}s (total {time.time() - t0:6.0f}s)  out.err {rec['out_err']:.4f}  "
            f"asym.err {rec['asym_err']:.4f}  drift {rec['drift']:.4f}")
        del Lo, Lq
    return stats, X, Xq


_ATTR = {"attn_q": "q", "attn_k": "k", "attn_v": "v", "attn_output": "o", "ffn_gate": "gate", "ffn_up": "up",
         "ffn_down": "down"}


def wait_gpu(poll=30):
    while True:
        r = subprocess.run(["tasklist"], capture_output=True, text=True)
        if "llama-perplexity" not in r.stdout.lower():
            return
        print("waiting for another llama-perplexity to finish ...", flush=True)
        time.sleep(poll)


def peak_rss_gb():
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return {"peak_working_set_gb": round(c.PeakWorkingSetSize / 2 ** 30, 2),
                "peak_commit_gb": round(c.PeakPagefileUsage / 2 ** 30, 2)}
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", default="seq", choices=["seq", "gptaq"])
    ap.add_argument("--rotated", action="store_true")
    ap.add_argument("--act-order", action="store_true")
    ap.add_argument("--grid", default="sym")
    ap.add_argument("--frac4", type=float, default=0.1)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--alpha", type=float, default=1.0, help="gptaq: scale of the asymmetric target correction")
    ap.add_argument("--had-down", action="store_true")
    ap.add_argument("--n-seq", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=None, help="sequences per forward batch (default 8 cpu, 2 cuda)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="forward/Hessian GEMMs (auto = cuda if available); GPTQ itself always runs on the CPU")
    ap.add_argument("--gpu-mem-gb", type=float, default=1.2, help="cap on this process' CUDA allocations")
    ap.add_argument("--n-layers", type=int, default=None, help="debug: only process the first N layers")
    ap.add_argument("--no-quant", action="store_true", help="debug: identity quantizer")
    ap.add_argument("--save-hessians", action="store_true", help="save H~ to calib/seq/NAME/")
    ap.add_argument("--keep-files", action="store_true")
    ap.add_argument("--save-codes", action="store_true", help="save real codes to models/codes_NAME/ (convert.py format)")
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if dev == "cuda":
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_mem_gb * 2 ** 30 / tot))
    if a.batch is None:
        a.batch = 2 if dev == "cuda" else 8
    model = LazyModel(convert.ROT if a.rotated else convert.SRC)
    cfg = calib_cfg(model.meta)
    Hd = had_down.matrix() if a.had_down else None
    ids = np.load("calib/train_ids.npy")
    n_seq = min(a.n_seq, len(ids) // a.seq_len)
    toks = torch.from_numpy(ids[:n_seq * a.seq_len].astype(np.int64).reshape(n_seq, a.seq_len))
    opt = dict(mode=a.mode, group=a.group, grid=a.grid, frac4=a.frac4, damp=a.damp, act_order=a.act_order,
               alpha=a.alpha, no_quant=a.no_quant, codes_dir=f"models/codes_{a.name}" if a.save_codes else None)
    if opt["codes_dir"]:
        os.makedirs(opt["codes_dir"], exist_ok=True)
    os.makedirs("calib/seq", exist_ok=True)
    hess_dir = None
    if a.save_hessians:
        hess_dir = f"calib/seq/{a.name}"; os.makedirs(hess_dir, exist_ok=True)
    print(f"seqgptq {a.name}: {vars(a)}  n_seq={n_seq}  device={dev}  threads={torch.get_num_threads()}", flush=True)
    if dev == "cuda":
        free, tot = torch.cuda.mem_get_info()
        print(f"cuda free {free / 2 ** 30:.2f} / {tot / 2 ** 30:.2f} GB, cap {a.gpu_mem_gb} GB", flush=True)
    while True:
        try:
            stats, X, Xq = run_layers(model, cfg, toks, opt, n_layers=a.n_layers, batch=a.batch, Hd=Hd,
                                      hess_dir=hess_dir, log=lambda s: print(s, flush=True), device=dev)
            break
        except torch.OutOfMemoryError as e:           # shared GPU: halve the batch and restart from scratch
            if dev != "cuda" or a.batch == 1:
                raise
            a.batch //= 2
            print(f"CUDA OOM ({str(e)[:120]}) -> restarting with batch {a.batch}", flush=True)
            torch.cuda.empty_cache()
            model = LazyModel(convert.ROT if a.rotated else convert.SRC)
            t0 = time.time()
    del X, Xq
    t_quant = time.time() - t0
    oe, ae = stats["out_err"], stats["asym"]
    by = lambda d: {m: float(np.mean([v for k, v in d.items() if f".{m}." in k])) for m in TYPES}
    rec = {"name": a.name, "mode": a.mode, "rotated": a.rotated, "method": "gptq", "grid": a.grid, "frac4": a.frac4,
           "group": a.group, "rank": 0, "act_order": a.act_order, "damp": a.damp, "had_down": a.had_down,
           "alpha": a.alpha if a.mode == "gptaq" else None, "n_seq": n_seq, "ppl": None,
           "bpw_linear": stats["bits"] / stats["numel"],
           "bpw_packed": stats["pk_bits"] / stats["numel"] if stats["pk_bits"] else None,
           "mean_out_err": float(np.mean(list(oe.values()))), "out_err_by_type": by(oe),
           "mean_asym_err": float(np.mean(list(ae.values()))), "asym_err_by_type": by(ae),
           "final_drift": stats["layers"][-1]["drift"], "seconds_quant": round(t_quant)}
    rec["mem"] = peak_rss_gb()
    rec["device"] = dev
    if dev == "cuda":
        rec["mem"] = dict(rec["mem"] or {}, cuda_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
    with open(f"calib/seq/{a.name}_layers.json", "w") as f:
        json.dump({"args": vars(a), "layers": stats["layers"], "out_err": oe, "asym_err": ae}, f, indent=1)
    if not a.no_eval:
        out = f"models/seq_{a.name}.gguf"
        gguf_io.save(out, model.meta, model)
        wait_gpu()
        rec["ppl"], q8 = convert.evaluate(out)
        rec["seconds"] = round(time.time() - t0)
        with open("runs/trit_runs.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if not a.keep_files:
            os.remove(out); os.remove(q8)
    rec["mem"] = peak_rss_gb()
    print(json.dumps(rec, indent=1), flush=True)


if __name__ == "__main__":
    main()
