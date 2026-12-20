"""Ternary ("trit") conversion core: Gemma 4 and Qwen3 text decoders with Hugging Face transformers.

Same recipe as colab/gemma4_v1/trit_gemma.py (sequential GPTAQ per decoder layer, adaptive ternary/4-level grids, group 64,
act-order, damp 0.01, online Hadamard on every linear input) - same results up to float noise - with:

  * layer-resident GPU memory: all linear weights (W_orig and the finished W_q) live in CPU RAM (pinned); only the
    decoder layer being processed is on the GPU (the next one is prefetched on a side stream); the cached calibration
    streams, embeddings and the Hessians of the current layer are the rest.  Peak VRAM no longer creeps with depth.
  * Hessians / prep factors / temporaries freed per group, empty_cache between groups, VRAM logged per layer.
  * GPTQ from gptq_fast.py: one factorization, matrices sharing an input (q/k/v, gate/up) swept together, no
    per-column host syncs, row chunks sized from the free VRAM (big matrices never OOM), float32 factorization on
    GPUs with slow float64.
  * automatic hardware plan (GPU class / bf16 / VRAM / RAM / cores / number of GPUs) -> dtype, batch sizes, where the
    statistics live, row chunking; every choice can be overridden in Cfg.
  * background threads for Drive writes (codes are compressed and mirrored without stalling the GPU).
  * more than one GPU: the (independent) Hessian groups of a layer are quantized on different GPUs in parallel.
"""
import gc
import json
import math
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if "TRIT_DEVICE" not in os.environ:
    os.environ["TRIT_DEVICE"] = "cuda" if torch.cuda.is_available() else "cpu"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quantizers as qz  # noqa: E402
import gptq_fast as gf  # noqa: E402

torch.set_default_device(None)           # quantizers.py sets a global default device; we use explicit devices
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

HI_KINDS_OK = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
HI_GROUP = 32                             # q4_0 block size (the .trit `q4_0` tensor type and the engine kernels are fixed to it)
SUPPORTED = {"gemma4": "gemma4", "gemma4_text": "gemma4", "qwen3": "qwen3"}


# ================================================================================================ settings
@dataclass
class Cfg:
    model_id: str = "google/gemma-4-E2B-it"
    name: str = ""                        # output name (default: derived from model_id)
    out_root: str = "/content/drive/MyDrive/trit"     # final results + resumable state (Drive)
    work_root: str | None = "/content/trit_work"      # fast local scratch (mirrored to out_root in the background);
    #                                                   None = write directly to out_dir
    model_dir: str | None = None          # local HF snapshot (filled by load_model)
    # calibration
    n_seq: int = 128                      # calibration sequences (wiki_frac of them wikitext, rest chat)
    wiki_frac: float = 0.3                # was 0.5: the chat-based gates are the primary quality measure now
    seq_len: int = 512                    # wikitext chunk length (also the wikitext evaluation length)
    chat_seq_len: int = 1024              # chat sequences are cut at this length (0 = seq_len, the legacy behaviour)
    chat_max_new: int = 600               # was 400: more answers reach their end token (truncated ones are reported)
    wiki_max_chars: int = 0               # debug: use only the first N characters of wikitext (0 = all)
    chat_temperature: float = 0.7
    n_heldout: int = 24
    # recipe (identical to the previous pipeline)
    method: str = "gptaq"                 # gptaq | gptq
    alpha: float = 1.0
    had: bool = True
    had_seed: int = 1234
    group: int = 64
    grid: str = "adaptive"
    frac4: float = 0.25                   # fraction of 4-level (u4) groups; with alloc="sens" only the fallback
    alloc: str = "flat"                   # bit allocation: "flat" (frac4 everywhere) | "sens" (per matrix, see alloc_frac4)
    alloc_bpw: float = 2.1                # alloc="sens": target average (theory) bpw of the linears (flat frac4=0.25 -> 1.954)
    alloc_layer_scale: dict | None = None  # alloc="sens": optional {layer: multiplier} (e.g. from the SWEEP table)
    hi_kinds: tuple = ()                  # matrix kinds stored in a real 4-bit grid (.trit `q4_0` linears) instead of ternary/4-level,
    #                                       e.g. ("down_proj",) or ("down_proj", "o_proj"); () = off (the old behaviour, recipe unchanged)
    hi_bits: int = 4                      # 4 = q4_0 (16 levels, fp16 scale per 32 weights, 4.5 bpw) | 8 = q8_0 (255 levels, 8.5 bpw)
    hi_scale: str = "mse"                 # hi scale fit: "mse" (clip search + LS, the original) | "mse2" (same with a free sign: the
    #                                       extra q4 level -8 goes to the side of the largest |w|, as llama.cpp) | "max" (llama.cpp RTN d)
    hi_act_order: bool = True             # False = natural column order with DYNAMIC scales (fitted on the error-compensated weights)
    damp: float = 0.01
    damp_kinds: dict | None = None        # per matrix kind GPTQ damp, e.g. {"down_proj": 0.03}; other kinds use `damp`
    alpha_kinds: dict | None = None       # per matrix kind GPTAQ alpha, e.g. {"down_proj": 0.5}; other kinds use `alpha`
    # hardware plan: 0 / "auto" = decide from the machine; anything else overrides
    dtype: str = "auto"                   # auto | bfloat16 | float16 | float32
    batch: int = 0                        # calibration sequences per layer forward
    gen_batch: int = 0                    # sequences per generate() call
    eval_batch: int = 0
    row_chunk: int = 0                    # GPTQ rows per sweep chunk (0 = from free VRAM)
    factor_dtype: str = "auto"            # auto (fp64 on A100/H100, fp32 elsewhere) | float32 | float64
    stats_on_cpu: str = "auto"            # auto | on | off: layer statistics parked in CPU RAM while GPTQ runs
    ple_on_cpu: str = "auto"              # auto | on | off: Gemma Per-Layer-Embedding table in CPU RAM
    resident: bool = True                 # layer-resident weights (False: whole model on the GPU, needs 2x VRAM)
    prefetch: bool = True                 # copy the next layer to the GPU while the current one is quantized
    pin_memory: bool = True
    gpus: list | None = None              # GPU ids used for GPTQ (None = all visible; >1 -> groups run in parallel)
    cpu_threads: int = 0                  # 0 = all cores
    async_io: bool = True                 # background threads write codes / progress / chat caches
    asym_metric: str = "auto"             # auto | on | off  (X'X statistic for the asymmetric-error metric)
    # execution
    resume: bool = True
    save_w_eff: bool = False
    smoke_max_err: float = 0.5            # smoke test: max relative layer output error (real models ~0.05-0.2)
    sweep: bool = False                   # layer swap test after the evaluation (see trit_run.sweep)
    sweep_n: int = 12                     # held-out answers used by the sweep
    sweep_tokens: int = 96                # answer tokens per item used by the sweep
    sweep_stride: int = 1                 # 1 = every layer; k = every k-th layer (fast mode)
    # probe (trit_run.probe_run, run BEFORE a full conversion): candidate settings on the real Hessians of a few layers
    probe_layers: tuple = (9, 11, 20, 32)
    probe_kinds: tuple = ("down_proj", "o_proj", "up_proj")
    probe_set: str = "quick"              # quick (~13 candidates per matrix) | full (+ group 64/128, keep-outliers, fp32/64, ...)
    probe_holdout: int = 5                # every k-th calibration batch is held out (errors are reported on those tokens)
    reuse_from: str = ""                  # folder of an earlier run (e.g. /content/drive/MyDrive/trit/gemma-4-e2b-hi4): its
    #                                       calibration cache is copied (no re-generation) and the probe takes its codes as the
    #                                       quantized upstream layers (realistic GPTAQ inputs); does not change any result
    n_layers: int | None = None           # debug: only the first N layers
    no_quant: bool = False                # debug: w_q = w_orig
    seed: int = 0
    # evaluation
    eval_chunks: int = 40
    eval_max_new: int = 256
    wiki_detok: bool = True               # wikitext detokenization for the perplexity text
    # export
    ple: str = "q4_0"                     # gemma4 Per-Layer-Embedding table in the .trit: q4_0 (default, 1.2 GB smaller, same speed,
                                          #   no visible quality loss in the 6-prompt local A/B) | q8_0 | bf16 | f32
    embd: str = "q8_0"

    def __post_init__(self):
        if not self.name:
            self.name = default_name(self.model_id)
        if isinstance(self.hi_kinds, str):
            self.hi_kinds = (self.hi_kinds,)
        self.hi_kinds = tuple(sorted(self.hi_kinds or ()))
        bad = [k for k in self.hi_kinds if k not in HI_KINDS_OK]
        if bad:
            raise ValueError(f"hi_kinds {bad}: allowed {sorted(HI_KINDS_OK)}")
        if self.hi_bits not in (4, 8):
            raise ValueError("hi_bits: 4 (q4_0) or 8 (q8_0)")
        if self.hi_scale not in ("mse", "mse2", "max"):
            raise ValueError("hi_scale: mse | mse2 | max")
        for nm in ("damp_kinds", "alpha_kinds"):
            d = getattr(self, nm)
            if d:
                bad = [k for k in d if k not in HI_KINDS_OK]
                if bad:
                    raise ValueError(f"{nm} {bad}: allowed {sorted(HI_KINDS_OK)}")
                setattr(self, nm, {k: float(v) for k, v in sorted(d.items())})
            else:
                setattr(self, nm, None)
        if self.probe_set not in ("quick", "full"):
            raise ValueError("probe_set: quick | full")

    @property
    def out_dir(self):
        return os.path.join(self.out_root, self.name)

    @property
    def work_dir(self):
        return os.path.join(self.work_root, self.name) if self.work_root else self.out_dir

    @property
    def calib_len(self):
        return max(self.seq_len, self.chat_seq_len or 0)

    def recipe(self):
        keys = ["model_id", "n_seq", "wiki_frac", "seq_len", "chat_max_new", "chat_temperature", "method", "alpha",
                "had", "had_seed", "group", "grid", "frac4", "damp", "no_quant", "seed"]
        r = {k: getattr(self, k) for k in keys}
        if self.chat_seq_len not in (0, self.seq_len):          # keys that only exist when they differ from the legacy run
            r["chat_seq_len"] = self.chat_seq_len
        if self.alloc != "flat":
            r.update(alloc=self.alloc, alloc_bpw=self.alloc_bpw,
                     alloc_layer_scale={str(k): v for k, v in sorted((self.alloc_layer_scale or {}).items())})
        if self.hi_kinds:                                       # key only exists when on: old recipes / resumes stay valid
            r.update(hi_kinds=list(self.hi_kinds), hi_bits=self.hi_bits)
            if self.hi_scale != "mse":
                r["hi_scale"] = self.hi_scale
            if not self.hi_act_order:
                r["hi_act_order"] = False
        if self.damp_kinds:
            r["damp_kinds"] = dict(self.damp_kinds)
        if self.alpha_kinds:
            r["alpha_kinds"] = dict(self.alpha_kinds)
        return r

    def damp_of(self, kind):
        return (self.damp_kinds or {}).get(kind, self.damp)

    def alpha_of(self, kind):
        return (self.alpha_kinds or {}).get(kind, self.alpha)

    def hi_legacy(self):
        """The original hi path (gptq_multi grid q4): bit-identical to the codes of earlier runs."""
        return self.hi_bits == 4 and self.hi_scale == "mse" and self.hi_act_order


def default_name(model_id):
    base = model_id.rstrip("/").split("/")[-1].lower()
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in base).replace("-it", "").replace("__", "_")


STOP_HINT = ("Non-finite activations in {dtype}. Gemma activations can overflow float16. Use an A100/L4/G4 class "
             "runtime (bfloat16), or set dtype='float32' if the GPU has enough memory.")


# TRIT_QUIET=1 (set by the notebook): only these lines reach the screen; the log file always gets everything.
_SCREEN = re.compile(r"^(===|\[orig \]|\[quant\]|QUALITY|\s*\[(PASS|WARN|FAIL|INFO)\]|\s*OVERALL|WARNING|ERROR|conversion done|"
                     r"exporting|EXPORT|ALL DONE|evaluation done|calibration total|\s*smoke test|\s*generated \d+/\d+|"
                     r"\s*\w+_proj\s+restored|restored )")


class Logger:
    def __init__(self, path=None):
        self.path = path
        self.lock = threading.Lock()
        self.show_rest = False  # the probe summary is printed in full (it gets pasted back)

    def _on_screen(self, s):
        if os.environ.get("TRIT_QUIET") != "1":
            return True
        self.show_rest = self.show_rest or "PROBE SUMMARY" in s
        layer = re.match(r"layer\s+(\d+)\s", s)
        if layer:  # every 5th layer is enough to see progress
            return int(layer.group(1)) % 5 == 0
        return self.show_rest or bool(_SCREEN.match(s.lstrip(chr(10))))

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        with self.lock:
            if self._on_screen(s):
                print(s, flush=True)
            if self.path:
                try:
                    with open(self.path, "a", encoding="utf-8") as f:
                        f.write(s + "\n")
                except OSError:
                    pass


# ================================================================================================ background I/O
class Mirror:
    """Writes files into work_dir (fast, local) and mirrors them to out_dir (Drive) on background threads."""

    def __init__(self, cfg, log=print):
        self.cfg, self.log = cfg, log
        self.same = os.path.abspath(cfg.work_dir) == os.path.abspath(cfg.out_dir)
        self.pool = ThreadPoolExecutor(2) if cfg.async_io else None
        self.futs = []
        self.locks, self.lk = {}, threading.Lock()
        os.makedirs(cfg.work_dir, exist_ok=True)
        os.makedirs(cfg.out_dir, exist_ok=True)

    def path(self, rel):
        return os.path.join(self.cfg.work_dir, rel)

    def _lock(self, rel):
        with self.lk:
            return self.locks.setdefault(rel, threading.Lock())

    @staticmethod
    def _replace(a, b):
        for k in range(20):                   # Windows: the target may be open for a moment (antivirus, a reader)
            try:
                os.replace(a, b)
                return
            except PermissionError:
                time.sleep(0.05 * (k + 1))
        os.replace(a, b)

    def _job(self, rel, fn):
        p = self.path(rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with self._lock(rel):                 # writes / mirror copies of one file never overlap
            fn(p)
            if not self.same:
                q = os.path.join(self.cfg.out_dir, rel)
                os.makedirs(os.path.dirname(q), exist_ok=True)
                shutil.copyfile(p, q + ".tmp")
                self._replace(q + ".tmp", q)

    def put(self, rel, fn):
        """fn(local_path) writes the file; runs in the background."""
        if self.pool is None:
            self._job(rel, fn)
        else:
            self.futs.append(self.pool.submit(self._job, rel, fn))
            self.futs = [f for f in self.futs if not f.done() or f.exception() is not None]

    def put_json(self, rel, obj):
        def w(p):
            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=1, ensure_ascii=False)
            self._replace(p + ".tmp", p)
        self.put(rel, w)

    def flush(self):
        for f in self.futs:
            f.result()
        self.futs = []

    def restore(self):
        """Copy resumable state (codes, progress, chat caches) from out_dir to work_dir if missing locally."""
        if self.same:
            return 0
        n = 0
        for root, _, files in os.walk(self.cfg.out_dir):
            for fn in files:
                if fn.endswith(".tmp") or fn.endswith(".trit"):
                    continue
                src = os.path.join(root, fn)
                rel = os.path.relpath(src, self.cfg.out_dir)
                dst = self.path(rel)
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copyfile(src, dst)
                    n += 1
        return n

    def seed_cache(self, src_dir):
        """cfg.reuse_from: copy the calibration / chat caches (cache/*) of an earlier run if missing here.  The cache file
        names carry a hash of every setting that changes their content, so a copied file is only used when it matches."""
        src = os.path.join(src_dir, "cache")
        if not src_dir or not os.path.isdir(src) or os.path.abspath(src_dir) in (os.path.abspath(self.cfg.out_dir),
                                                                                 os.path.abspath(self.cfg.work_dir)):
            return 0
        n = 0
        for fn in os.listdir(src):
            dst = self.path(os.path.join("cache", fn))
            if fn.endswith(".tmp") or os.path.exists(dst):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(os.path.join(src, fn), dst)
            n += 1
        return n


# ================================================================================================ hardware plan
def hw_profile():
    import psutil
    hw = {"cuda": torch.cuda.is_available(), "cpus": os.cpu_count() or 1,
          "ram_gb": psutil.virtual_memory().total / 2 ** 30, "ram_free_gb": psutil.virtual_memory().available / 2 ** 30,
          "gpus": []}
    if hw["cuda"]:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            try:
                bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            except TypeError:
                bf16 = p.major >= 8
            free, tot = torch.cuda.mem_get_info(i)
            hw["gpus"].append({"id": i, "name": p.name, "vram_gb": tot / 2 ** 30, "free_gb": free / 2 ** 30,
                               "cc": f"{p.major}.{p.minor}", "bf16": bf16, "fp64_fast": gf.fast_fp64(torch.device(f"cuda:{i}"))})
    return hw


def gpu_class(g):
    """Descriptive class from capabilities only (no hardcoded product names)."""
    if g["vram_gb"] >= 60:
        return "large (>= 60 GB, e.g. G4 / H100 class)"
    if g["vram_gb"] >= 35:
        return "big (A100-40/80 class)" if g["fp64_fast"] else "big (>= 35 GB)"
    if g["vram_gb"] >= 20:
        return "mid (L4 / 24 GB class)"
    return "small (T4 / < 20 GB class)"


def free_gb(dev=0):
    return torch.cuda.mem_get_info(dev)[0] / 2 ** 30 if torch.cuda.is_available() else 0.0


def plan(cfg, hw, log=print, widths=None, vocab=None, kv_bytes_per_token=None):
    """Fill every auto setting of cfg from the hardware (and optionally model sizes). Returns the decisions dict."""
    d = {}
    if not hw["gpus"]:
        d["device"] = "cpu"
    g0 = hw["gpus"][0] if hw["gpus"] else None
    if cfg.dtype == "auto":
        cfg.dtype = "float32" if g0 is None else ("bfloat16" if g0["bf16"] else "float16")
        if g0 is not None and not g0["bf16"]:
            log("WARNING: no native bfloat16 on this GPU (T4?). float16 is used and the run stops if activations "
                "overflow. An A100 / L4 / G4 runtime is recommended.")
    d["dtype"] = cfg.dtype
    vram = g0["free_gb"] if g0 else 0.0
    maxin = max(widths) if widths else 6144
    if cfg.cpu_threads <= 0:
        cfg.cpu_threads = hw["cpus"]
    torch.set_num_threads(cfg.cpu_threads)
    d["cpu_threads"] = cfg.cpu_threads
    if cfg.ple_on_cpu == "auto":
        cfg.ple_on_cpu = "on" if (g0 is None or g0["vram_gb"] < 40) else "off"
    # tokens per statistics forward: the Gram matrices need fp32 copies of the layer inputs (x, x_q, rotated)
    if cfg.batch <= 0:
        tok = int(min(65536, max(4096, vram * 2 ** 30 * 0.10 / (maxin * 4 * 6)))) if g0 else 2048
        cfg.batch = int(max(1, min(cfg.n_seq, tok // cfg.calib_len)))
    if cfg.eval_batch <= 0:
        v = vocab or 262144
        cfg.eval_batch = int(max(1, min(16, vram * 2 ** 30 * 0.15 / (cfg.seq_len // 2 * v * 4 * 3)))) if g0 else 1
    if cfg.gen_batch <= 0:
        per_tok = kv_bytes_per_token or 100_000
        ctx = 1200
        cfg.gen_batch = int(max(1, min(96, vram * 2 ** 30 * 0.35 / (per_tok * ctx)))) if g0 else 4
    if cfg.stats_on_cpu == "auto":
        stats_gb = 3 * maxin * maxin * 8 / 2 ** 30                      # H, C, Hx of the widest group
        cfg.stats_on_cpu = "on" if (g0 is None or stats_gb > 0.2 * vram) else "off"
    if cfg.asym_metric == "auto":
        cfg.asym_metric = "on" if (g0 and g0["vram_gb"] >= 20) else "off"
    ids = [g["id"] for g in hw["gpus"]] if cfg.gpus is None else list(cfg.gpus)
    cfg.gpus = ids
    for k in ("batch", "gen_batch", "eval_batch", "stats_on_cpu", "ple_on_cpu", "asym_metric", "resident", "prefetch",
              "factor_dtype", "gpus", "row_chunk"):
        d[k] = getattr(cfg, k)
    if g0:
        d["gpu"] = f"{g0['name']} {g0['vram_gb']:.0f} GB, {gpu_class(g0)}, cc {g0['cc']}, fp64 {'full' if g0['fp64_fast'] else 'slow'}"
    d["ram_gb"] = round(hw["ram_gb"], 1)
    log("hardware plan: " + json.dumps(d, default=str))
    return d


# ================================================================================================ Hadamard
def paley12():
    q = 11
    res = {(x * x) % q for x in range(1, q)}
    chi = lambda a: 0 if a % q == 0 else (1 if a % q in res else -1)
    Qm = np.array([[chi(j - i) for j in range(q)] for i in range(q)], dtype=np.float64)
    S = np.zeros((12, 12))
    S[0, 1:] = 1
    S[1:, 0] = -1
    S[1:, 1:] = Qm
    H = S + np.eye(12)
    assert np.allclose(H @ H.T, 12 * np.eye(12))
    return H


def sylvester(n):
    H = np.ones((1, 1))
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def _pow2(n):
    return n >= 1 and (n & (n - 1)) == 0


def had_kind(n):
    if n % 12 == 0 and _pow2(n // 12):
        return "paley12xsylvester"
    if _pow2(n):
        return "sylvester"
    return None


def had_matrix(n, seed):
    kind = had_kind(n)
    if kind is None:
        return None
    base = np.kron(paley12(), sylvester(n // 12)) if kind == "paley12xsylvester" else sylvester(n)
    s = np.random.default_rng(seed).choice([-1.0, 1.0], size=n)
    return base * s[None, :] / np.sqrt(n)


class HadCache:
    def __init__(self, seed, enabled=True):
        self.seed, self.enabled, self.m, self.lock = seed, enabled, {}, threading.Lock()

    def get(self, n, device="cpu"):
        if not self.enabled:
            return None
        device = torch.device(device)
        with self.lock:
            if ("np", n) not in self.m:
                H = had_matrix(n, self.seed)
                if H is not None:
                    assert float(np.abs(H.T @ H - np.eye(n)).max()) < 1e-9, f"Hadamard {n} not orthogonal"
                self.m[("np", n)] = H
            if self.m[("np", n)] is None:
                return None
            if (n, str(device)) not in self.m:
                self.m[(n, str(device))] = torch.from_numpy(self.m[("np", n)]).float().to(device)
            return self.m[(n, str(device))]


# ================================================================================================ model wrapping
class _State:
    mode = "orig"


STATE = _State()


class QLinear(nn.Module):
    """Linear whose weights live in CPU RAM (w_cpu original, w_q quantized, plain tensors: model.to() ignores them);
    w_dev / wq_dev are the GPU copies while the layer is resident.  STATE.mode picks which one forward uses."""

    def __init__(self, lin, name, pin=True):
        super().__init__()
        self.name = name
        self.in_features, self.out_features = lin.in_features, lin.out_features
        w = lin.weight.detach().cpu().contiguous()
        if pin and torch.cuda.is_available():
            try:
                w = w.pin_memory()
            except RuntimeError:
                pass
        self.w_cpu = w
        self.bias = lin.bias
        self.w_q = None                   # CPU tensor, model dtype
        self.w_dev = None
        self.wq_dev = None
        self.had = None
        self.frac4 = None                 # per-matrix fraction of u4 groups (alloc="sens"); None = cfg.frac4
        self.hi = False                   # cfg.hi_kinds: real 4-bit (q4_0) grid instead of ternary / 4-level groups
        self.force_orig = False           # sweep: this matrix keeps its ORIGINAL weights even in mode "quant"

    def forward(self, x):
        W = self.wq_dev if (STATE.mode == "quant" and self.wq_dev is not None and not self.force_orig) else self.w_dev
        if W is None:
            raise RuntimeError(f"{self.name}: weights are not on the GPU (layer not resident)")
        return F.linear(x, W, self.bias)

    def load(self, dev, orig=True, quant=True):
        if orig and self.w_dev is None:
            self.w_dev = self.w_cpu.to(dev, non_blocking=True)
        if quant and self.w_q is not None and self.wq_dev is None:
            self.wq_dev = self.w_q.to(dev, non_blocking=True)

    def unload(self):
        self.w_dev = self.wq_dev = None


class CpuScaledEmbedding(nn.Module):
    """Scaled embedding whose (huge) table stays in CPU RAM; output moved to `device` (Gemma 4 PLE table)."""

    def __init__(self, emb, device):
        super().__init__()
        self.table = emb.weight.detach().to("cpu")
        self.scale = emb.embed_scale.to(self.table.dtype).cpu()
        self.out_device = device
        self.num_embeddings, self.embedding_dim = self.table.shape

    def forward(self, ids):
        out = F.embedding(ids.to("cpu"), self.table) * self.scale
        return out.to(self.out_device)


GROUP_ORDER = [("attn_in", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
               ("attn_out", ["self_attn.o_proj"]),
               ("mlp_in", ["mlp.gate_proj", "mlp.up_proj"]),
               ("mlp_down", ["mlp.down_proj"])]
EXCLUDE = ("per_layer",)


def _get(mod, path):
    for p in path.split("."):
        mod = getattr(mod, p, None)
        if mod is None:
            return None
    return mod


def _set(mod, path, new):
    parts = path.split(".")
    for p in parts[:-1]:
        mod = getattr(mod, p)
    setattr(mod, parts[-1], new)


def text_model(model):
    m = model.model
    return m.language_model if hasattr(m, "language_model") else m


def wrap_targets(model, cfg=None, log=print):
    """Replace target linears by QLinear (idempotent). Returns {layer_idx: [(group_name, [QLinear, ...]), ...]}."""
    tm = text_model(model)
    prefix = "model.language_model" if hasattr(model.model, "language_model") else "model"
    pin = True if cfg is None else cfg.pin_memory
    groups = {}
    for i, layer in enumerate(tm.layers):
        gl, seen = [], set()
        for gname, paths in GROUP_ORDER:
            mods = []
            for p in paths:
                lin = _get(layer, p)
                if lin is None:
                    continue
                if not isinstance(lin, QLinear):
                    lin = QLinear(lin, f"{prefix}.layers.{i}.{p}", pin)
                    _set(layer, p, lin)
                mods.append(lin)
                seen.add(p)
            if mods:
                gl.append((gname, mods))
        for n, m in layer.named_modules():
            if isinstance(m, nn.Linear) and n not in seen and not any(e in n for e in EXCLUDE):
                raise RuntimeError(f"layer {i}: unexpected linear {n} - update GROUP_ORDER")
        groups[i] = gl
    return groups


def all_qlinears(groups):
    return [m for gl in groups.values() for _, ms in gl for m in ms]


def layer_qlinears(gl):
    return [m for _, ms in gl for m in ms]


def is_kv_shared(tm, i):
    return bool(getattr(tm.layers[i].self_attn, "is_kv_shared_layer", False))


def layer_type(tm, i):
    lt = getattr(tm.config, "layer_types", None)
    return str(lt[i]) if lt else "attn"


def param_report(model, groups, log=print):
    tm = text_model(model)
    qls = all_qlinears(groups)
    tgt = sum(m.w_cpu.numel() for m in qls)
    text_total = sum(p.numel() for p in tm.parameters())
    ple_mod = getattr(tm, "embed_tokens_per_layer", None)
    if isinstance(ple_mod, CpuScaledEmbedding):
        text_total += ple_mod.table.numel()
    ple = ple_mod.num_embeddings * ple_mod.embedding_dim if ple_mod is not None else 0
    emb = tm.embed_tokens.weight.numel()
    r = {"target_matrices": len(qls), "target_params": tgt, "text_params": text_total + tgt,
         "embed_tokens": emb, "ple_table": ple}
    log(f"targets: {len(qls)} matrices, {tgt / 1e6:.1f} M params | embed {emb / 1e6:.1f} M, PLE table {ple / 1e6:.1f} M")
    return r


# ================================================================================================ loading
def model_kind(model_dir_or_id):
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(model_dir_or_id)
    mt = getattr(c, "model_type", None)
    if mt not in SUPPORTED:
        raise ValueError(f"model_type {mt!r} is not supported (supported: {sorted(set(SUPPORTED))}). "
                         f"Gemma 4 and Qwen3 are implemented; see README.md for how to add an architecture.")
    return SUPPORTED[mt]


def fetch_model(cfg, log=print):
    from huggingface_hub import snapshot_download
    if os.path.isdir(cfg.model_id):
        cfg.model_dir = cfg.model_id
    elif cfg.model_dir is None:
        t0 = time.time()
        cfg.model_dir = snapshot_download(cfg.model_id, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model",
                                                                          "*.txt", "*.tiktoken"])
        log(f"model files: {cfg.model_dir} ({time.time() - t0:.0f}s)")
    return cfg.model_dir


def load_model(cfg, hw=None, log=print):
    """Load on the CPU, wrap the target linears (weights stay in CPU RAM), move everything else to the GPU.
    Returns (model, tok, kind, device)."""
    from transformers import AutoTokenizer
    path = fetch_model(cfg, log)
    kind = model_kind(path)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(path)
    t0 = time.time()
    dtype = getattr(torch, cfg.dtype)
    if kind == "gemma4":
        try:
            from transformers import Gemma4ForConditionalGeneration as M
        except ImportError:
            from transformers import AutoModelForImageTextToText as M
    else:
        from transformers import AutoModelForCausalLM as M
    model = M.from_pretrained(path, dtype=dtype, use_kernels=False)
    for n in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if getattr(model.model, n, None) is not None:
            setattr(model.model, n, None)
    model.eval()
    model.requires_grad_(False)
    tm = text_model(model)
    if cfg.ple_on_cpu == "on" and getattr(tm, "embed_tokens_per_layer", None) is not None:
        tm.embed_tokens_per_layer = CpuScaledEmbedding(tm.embed_tokens_per_layer, dev)
        log("Per-Layer-Embedding table kept in CPU RAM")
    groups = wrap_targets(model, cfg, log)
    gc.collect()
    model.to(dev)                       # everything except the QLinear weights (plain CPU tensors) and the CPU PLE table
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    log(f"loaded {cfg.model_id} [{kind}] in {time.time() - t0:.0f}s  dtype={cfg.dtype}  non-layer weights on {dev}"
        + (f"  VRAM used {torch.cuda.memory_allocated() / 2 ** 30:.2f} GB" if dev.type == "cuda" else ""))
    return model, tok, kind, groups, dev


def model_device(model):
    return text_model(model).embed_tokens.weight.device


def linear_bytes(groups):
    return sum(m.w_cpu.numel() * m.w_cpu.element_size() for m in all_qlinears(groups))


def resident_all(model, groups, mode="orig"):
    """Whole model on the GPU for generation / evaluation: mode orig -> original weights; quant -> w_q where it exists."""
    dev = model_device(model)
    need = linear_bytes(groups) / 2 ** 30
    if dev.type == "cuda" and need > free_gb(dev.index or 0) * 0.95 + sum(
            m.w_dev.numel() * m.w_dev.element_size() / 2 ** 30 for m in all_qlinears(groups) if m.w_dev is not None):
        raise MemoryError(f"the model's linear weights ({need:.1f} GB) do not fit in the free VRAM "
                          f"({free_gb(dev.index or 0):.1f} GB); generation / evaluation need the whole model on the GPU")
    for m in all_qlinears(groups):
        if mode == "quant" and m.w_q is not None:
            m.w_dev = None
            m.load(dev, orig=False, quant=True)
        else:
            m.wq_dev = None
            m.load(dev, orig=True, quant=False)
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    STATE.mode = mode


def release_all(groups):
    for m in all_qlinears(groups):
        m.unload()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def use_mode(model, groups, mode):
    """Switch the whole (resident) model between original and ternary weights (one weight upload)."""
    resident_all(model, groups, mode)


# ================================================================================================ capture / streams
class StopForward(Exception):
    pass


def _to(obj, dev, memo=None):
    memo = {} if memo is None else memo
    if torch.is_tensor(obj):
        k = (id(obj), str(dev))
        if k not in memo:
            memo[k] = obj.to(dev)
        return memo[k]
    if isinstance(obj, tuple):
        return tuple(_to(o, dev, memo) for o in obj)
    if isinstance(obj, list):
        return [_to(o, dev, memo) for o in obj]
    if isinstance(obj, dict):
        return {k: _to(v, dev, memo) for k, v in obj.items()}
    return obj


class Streams:
    """Cached hidden states of the ORIGINAL model (X) and of the PARTIALLY QUANTIZED model (X~) at the input of the
    current decoder layer, so layer i costs single-layer forwards.  Everything else a decoder layer receives (per-layer
    PLE slice, RoPE cos/sin, masks, position ids, ...) is captured ONCE per batch by running the model with every decoder
    layer stubbed to the identity (no weights needed) and replayed verbatim.  KV sharing (Gemma 4): each stream/batch
    keeps its own KVSharingDict."""

    def __init__(self, model, ids, mask, cfg, log=print):
        self.model, self.tm, self.dev = model, text_model(model), model_device(model)
        self.cpu_kw = cfg.stats_on_cpu == "on" or self.dev.type == "cpu"
        self.batches = [(b0, min(len(ids), b0 + cfg.batch)) for b0 in range(0, len(ids), cfg.batch)]
        self.masks = [mask[b0:b1].to(self.dev).reshape(-1) for b0, b1 in self.batches]
        self.X = {"orig": [], "quant": []}
        self.kv = {"orig": [], "quant": []}
        self.kw = []
        self.i = 0
        self.has_kv = False
        t0 = time.time()
        L = len(self.tm.layers)
        for b0, b1 in self.batches:
            rec = [None] * L
            x0 = []
            memo = {}
            tgt = "cpu" if self.cpu_kw else self.dev

            def mk(li):
                def stub(*args, **kwargs):
                    if li == 0:
                        x0.append(args[0].detach().clone())
                    if "shared_kv_states" in kwargs:
                        self.has_kv = True
                    kw = {k: v for k, v in kwargs.items() if k != "shared_kv_states"}
                    rec[li] = _to((tuple(args[1:]), kw), tgt, memo)
                    return args[0]
                return stub

            for li in range(L):
                self.tm.layers[li].forward = mk(li)
            STATE.mode = "orig"
            try:
                with torch.no_grad():
                    self.model.model(input_ids=ids[b0:b1].to(self.dev), attention_mask=mask[b0:b1].to(self.dev).long(),
                                     use_cache=False)
            finally:
                for li in range(L):
                    del self.tm.layers[li].forward
            assert all(r is not None for r in rec), "not every decoder layer was called"
            self.kw.append(rec)
            self.X["orig"].append(x0[0])
            self.X["quant"].append(x0[0].clone())
            if self.has_kv:
                from transformers.cache_utils import KVSharingDict
                self.kv["orig"].append(KVSharingDict())
                self.kv["quant"].append(KVSharingDict())
        log(f"streams: {len(ids)} sequences cached ({len(self.batches)} batches of <= {cfg.batch}, layer kwargs on "
            f"{'CPU' if self.cpu_kw else 'GPU'}) in {time.time() - t0:.0f}s")

    def n_batches(self):
        return len(self.batches)

    def layer(self, i, stream, b):
        args, kw = self.kw[b][i]
        if self.cpu_kw:
            memo = {}
            args, kw = _to(args, self.dev, memo), _to(kw, self.dev, memo)
        if self.has_kv:
            kw = dict(kw, shared_kv_states=self.kv[stream][b])
        with torch.no_grad():
            out = self.tm.layers[i](self.X[stream][b], *args, **kw)
        return out[0] if isinstance(out, tuple) else out

    def run_stats(self, mode, b, stop):
        """orig stream runs layer i fully and advances; quant stream stops right after layer i's last target input."""
        if mode == "orig":
            stop["on"] = False
            STATE.mode = "orig"
            self.X["orig"][b] = self.layer(self.i, "orig", b)
        else:
            stop["on"] = True
            STATE.mode = "quant"
            try:
                self.layer(self.i, "quant", b)
            except StopForward:
                return
            raise RuntimeError("early exit hook did not fire")

    def advance(self, i, streams=("orig", "quant")):
        for st in streams:
            STATE.mode = st
            for b in range(len(self.batches)):
                self.X[st][b] = self.layer(i, st, b)
        STATE.mode = "orig"


def _gram(a, b=None):
    return (a.T @ (a if b is None else b)).double()


@torch.no_grad()
def layer_statistics(gl, streams, cfg, had, asym, dev, holdout_every=0):
    """Per Hessian group: H~ = X~'X~, C = X'X~, Hx = X'X (float64 sums over all calibration tokens).
    holdout_every=k > 0 (probe): every k-th batch goes to a second, HELD-OUT set of statistics (always with C and Hx), and
    per-token squared norms of X~ are kept ("tn", "first": share of the first token of each sequence).  Returns
    (fit, heldout) then; otherwise only the fit statistics (the conversion path, unchanged)."""
    stats = {g: {"n": 0} for g, _ in gl}
    ho = {g: {"n": 0, "tn": [], "first": 0.0} for g, _ in gl} if holdout_every else None
    if ho is not None:
        for s in stats.values():
            s.update(tn=[], first=0.0)
    cap = {}
    hooks = []
    last = gl[-1][0]
    stop = {"on": True}

    def mk(gname):
        def hook(mod, args):
            cap[gname] = args[0]
            if gname == last and stop["on"]:
                raise StopForward
        return hook

    for gname, mods in gl:
        hooks.append(mods[0].register_forward_pre_hook(mk(gname)))
    try:
        for bidx in range(streams.n_batches()):
            m = streams.masks[bidx]
            outs = {}
            for mode in ("orig", "quant"):
                cap.clear()
                streams.run_stats(mode, bidx, stop)
                for gname, _ in gl:
                    x = cap[gname].reshape(-1, cap[gname].shape[-1])[m].float()
                    if not bool(torch.isfinite(x).all()):
                        raise FloatingPointError(STOP_HINT.format(dtype=cap[gname].dtype))
                    Hn = had.get(x.shape[1], dev)
                    if Hn is not None:
                        x = x @ Hn
                    outs[(mode, gname)] = x
            for gname, _ in gl:
                X, Xq = outs[("orig", gname)], outs[("quant", gname)]
                held = ho is not None and bidx % holdout_every == holdout_every - 1
                s = ho[gname] if held else stats[gname]
                todo = [("H", Xq, None)]
                if cfg.method == "gptaq" or asym or ho is not None:
                    todo.append(("C", X, Xq))
                if asym or ho is not None:
                    todo.append(("Hx", X, None))
                if ho is not None:
                    tn = (Xq.double() ** 2).sum(1)
                    s["tn"].append(tn.cpu())
                    rows = m.view(-1, cap[gname].shape[-2]) if cap[gname].dim() == 3 else None
                    if rows is not None:                     # index of the first real token of every sequence in x
                        cnt = rows.sum(1)
                        starts = torch.cumsum(cnt, 0) - cnt
                        s["first"] += float(tn[starts[cnt > 0]].sum())
                for k, a, b in todo:
                    v = _gram(a, b)
                    if k in s:
                        s[k] += v
                    else:
                        s[k] = v
                s["n"] += X.shape[0]
            del outs
    finally:
        for h in hooks:
            h.remove()
        STATE.mode = "orig"
    return (stats, ho) if ho is not None else stats


# ================================================================================================ quantization
def _row_chunk(cfg, dev, cols, rows_total, group, levels=4):
    if cfg.row_chunk and cfg.row_chunk > 0:
        return cfg.row_chunk
    if dev.type != "cuda":
        return None
    free = torch.cuda.mem_get_info(dev)[0]
    per_row = cols * 24 + (cols // group) * levels * 4 * 4 * 3
    rc = int(0.5 * free / max(per_row, 1))
    return None if rc >= rows_total else max(256, rc)


def _metrics(W0s, Qs, H, C, Hx, dev, targets=None):
    """out_err = ||(W-Q) X~||^2 / ||W X~||^2 ; asym_err (when Hx given) = ||W X - Q X~||^2 / ||W X||^2.  float32 matmuls.
    q_err (when the GPTQ targets Wt are given) = ||(Wt-Q) X~||^2 / ||W X~||^2: the pure quantization error.  Under GPTAQ
    (alpha > 0) out_err ALSO contains the deliberate shift Wt - W that compensates the upstream (quantized-stream) error, so
    out_err of a 4-bit matrix mostly measures the upstream error, not its own 4-bit error; q_err is the 4-bit error."""
    Hf = H.float()
    out = []
    for j, (W, Q) in enumerate(zip(W0s, Qs)):
        E = W - Q
        den = ((W @ Hf) * W).double().sum()
        out.append({"out_err": float(((E @ Hf) * E).double().sum() / den)})
        if targets is not None and targets[j] is not None:
            E = targets[j] - Q
            out[-1]["q_err"] = float(((E @ Hf) * E).double().sum() / den)
        del E
    del Hf
    if Hx is not None:
        parts = [[0.0, 0.0, 0.0] for _ in W0s]
        for k, S in enumerate((Hx, C, H)):
            Sf = S.to(dev).float()
            for j, (W, Q) in enumerate(zip(W0s, Qs)):
                A, B = (W, W) if k == 0 else (W, Q) if k == 1 else (Q, Q)
                parts[j][k] = float(((A @ Sf) * B).double().sum())
            del Sf
        for j, (a, b, c) in enumerate(parts):
            out[j]["asym_err"] = (a - 2 * b + c) / a
    return out


def mat_spec(cfg, m):
    """Quantizer settings of one matrix (from cfg + its QLinear flags).  Keys: hi, bits, scale, act, damp, alpha, frac4."""
    k = matrix_kind(m.name)
    return {"hi": bool(m.hi), "bits": cfg.hi_bits, "scale": cfg.hi_scale, "act": bool(cfg.hi_act_order) if m.hi else True,
            "damp": cfg.damp_of(k), "alpha": cfg.alpha_of(k), "frac4": cfg.frac4 if m.frac4 is None else m.frac4,
            "group": HI_GROUP if m.hi else cfg.group, "grid": cfg.grid}


def _spec_key(s):
    return (s["hi"], s["bits"] if s["hi"] else 0, s["scale"] if s["hi"] else "", s["act"], s["damp"], s["alpha"],
            s["group"], s["grid"] if not s["hi"] else "")


def gptq_specs(W0s, specs, H, D, dev, fd, cfg, preps=None):
    """GPTQ (+ GPTAQ target when D is given) of matrices sharing one Hessian H, each with its own spec (mat_spec).
    Matrices with equal specs are swept together (rows are independent given H and the static grids, so splitting a
    shared-input group - e.g. only up_proj of gate/up is hi - gives exactly what each would get in a joint sweep).
    One factorization per (damp, act-order).  Returns (results in input order, GPTQ targets Wt)."""
    nin = W0s[0].shape[1]
    own = preps is None
    preps = {} if preps is None else preps
    res, targets = [None] * len(W0s), [None] * len(W0s)
    keys = []
    for s in specs:
        if _spec_key(s) not in keys:
            keys.append(_spec_key(s))
    for key in keys:
        idx = [j for j, s in enumerate(specs) if _spec_key(s) == key]
        s = specs[idx[0]]
        pk = (s["damp"], s["act"], str(fd))
        if pk not in preps:
            preps[pk] = gf.prepare(H, s["damp"], fd, dev, act_order=s["act"])
        prep = preps[pk]
        if D is not None and s["alpha"]:
            Wt = [gf.gptaq_target(W0s[j], D, prep, s["alpha"]) for j in idx]
        else:
            Wt = [W0s[j].clone() for j in idx]
        rows = sum(w.shape[0] for w in Wt)
        if s["hi"]:
            grid = "q4" if s["bits"] == 4 else "q8"
            lv = 16 if s["bits"] == 4 else 2
            rc = _row_chunk(cfg, dev, nin, rows, HI_GROUP, levels=lv)
            if s["bits"] == 4 and s["scale"] == "mse" and s["act"]:        # the original hi path (bit-identical codes)
                r = gf.gptq_multi(Wt, H, prep, group=HI_GROUP, grid="q4", frac4=0.0, row_chunk=rc)
            else:
                r = gf.gptq_uniform(Wt, H, prep, grid=grid, group=HI_GROUP, scale=s["scale"], row_chunk=rc)
        else:
            rc = _row_chunk(cfg, dev, nin, rows, s["group"])
            r = gf.gptq_multi(Wt, H, prep, group=s["group"], grid=s["grid"], frac4=[specs[j]["frac4"] for j in idx],
                              row_chunk=rc)
        for j, rj, w in zip(idx, r, Wt):
            res[j], targets[j] = rj, w
        del Wt
    if own:
        preps.clear()
    return res, targets


def quantize_group(mods, st, cfg, had, dev, log, force_f32=False):
    """GPTAQ for matrices sharing one input. Returns [(Q cpu float32 (rotated basis), res dict of numpy, metrics, eff (dev))]."""
    n = st["n"]
    H = st["H"].to(dev).div_(n)
    C = st["C"].to(dev).div_(n) if "C" in st else None
    D = (C - H) if (C is not None and cfg.method == "gptaq") else None
    Hx = st["Hx"].to(dev).div_(n) if "Hx" in st else None
    nin = mods[0].in_features
    Hn = had.get(nin, dev)
    W0s = []
    for m in mods:
        W = (m.w_dev if (m.w_dev is not None and m.w_dev.device == dev) else m.w_cpu.to(dev)).float()
        W0s.append((W @ Hn if Hn is not None else W).contiguous())
    if cfg.no_quant:
        return [(W.cpu(), {"bpw": 16.0}, {"out_err": 0.0}, None) for W in W0s]
    fd = {"auto": None, "float32": torch.float32, "float64": torch.float64}[cfg.factor_dtype]
    if force_f32:
        fd = torch.float32
    specs = [mat_spec(cfg, m) for m in mods]
    res, targets = gptq_specs(W0s, specs, H, D, dev, fd, cfg)
    del D
    Qs = [r["W"] for r in res]
    met = _metrics(W0s, Qs, H, C, Hx, dev, targets)
    del H, C, Hx, targets
    outs = []
    for m, r, Q, mt in zip(mods, res, Qs, met):
        eff = Q @ Hn.T if Hn is not None else Q
        arrs = {k: (v.cpu().numpy() if torch.is_tensor(v) else v) for k, v in r.items() if k != "W"}
        outs.append((Q.cpu() if cfg.save_w_eff else None, arrs, mt, eff))
    return outs


def quantize_group_safe(mods, st, cfg, had, devs, k, log):
    """Device k of devs; on CUDA OOM retry with float32 factorization, then on the CPU (slow)."""
    dev = devs[k % len(devs)]
    names = [m.name.split("layers.")[-1] for m in mods]
    try:
        return quantize_group(mods, st, cfg, had, dev, log)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        log(f"  CUDA OOM in GPTQ for {names}: retry with float32 factorization and 1/4 row chunk")
        old = cfg.row_chunk
        try:
            cfg.row_chunk = max(256, (_row_chunk(cfg, dev, mods[0].in_features, 10 ** 9, cfg.group) or 4096) // 4)
            return quantize_group(mods, st, cfg, had, dev, log, force_f32=True)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            log(f"  CUDA OOM again for {names} -> this group on the CPU (slow)")
            cfg.row_chunk = old
            st2 = {k_: (v.cpu() if torch.is_tensor(v) else v) for k_, v in st.items()}
            return quantize_group(mods, st2, cfg, had, torch.device("cpu"), log)
        finally:
            cfg.row_chunk = old


# ------------------------------------------------------------------------------------------------ bit allocation
# relative priority of a matrix kind for 4-level (u4) groups. Measured earlier on Qwen: v_proj, o_proj, ffn_up, ffn_down have
# the highest relative output error, q/k/gate the lowest.  KV-shared layers (Gemma 4: layers 15-34, ff = 12288) get more on
# down/up because those wide matrices carry the whole layer's MLP.  Every number is a prior, not a measurement: the SWEEP
# table of a first run tells which layers deserve more (alloc_layer_scale).
KIND_PRIORITY = {"q_proj": 0.5, "k_proj": 0.5, "gate_proj": 0.7, "up_proj": 1.5, "v_proj": 2.0, "o_proj": 2.0, "down_proj": 1.8}
KVSHARED_BOOST = {"down_proj": 1.3, "up_proj": 1.15, "o_proj": 1.1}


def matrix_kind(name):
    return name.rsplit(".", 2)[-2] if name.endswith(".weight") else name.rsplit(".", 1)[-1]


def bpw_of(f, group, grid_names=("sym", "u4")):
    """Theory bpw of a matrix with a fraction f of 4-level groups (+ 1 type bit per group when adaptive)."""
    b0, b1 = (qz._grid_bits(n, group) for n in grid_names)
    return ((1 - f) * b0 + f * b1 + 1.0) / group


def mark_hi(groups, cfg, log=print):
    """cfg.hi_kinds: flag the matrices that get the real 4-bit grid.  Returns the number of flagged matrices."""
    n = 0
    for m in all_qlinears(groups):
        m.hi = bool(cfg.hi_kinds) and matrix_kind(m.name) in cfg.hi_kinds
        n += m.hi
    if cfg.hi_kinds:
        fmt = "q4_0: 16 levels" if cfg.hi_bits == 4 else "q8_0: 255 levels"
        extra = ("" if cfg.hi_legacy() else f", scale fit {cfg.hi_scale}, " +
                 ("act-order static scales" if cfg.hi_act_order else "dynamic scales (no act-order)"))
        log(f"hi_kinds {list(cfg.hi_kinds)}: {n} matrices ({sum(m.w_cpu.numel() for m in all_qlinears(groups) if m.hi) / 1e6:.1f} M params) "
            f"get a real {cfg.hi_bits}-bit grid ({fmt}, fp16 scale per {HI_GROUP}, {bpw_hi(cfg.hi_bits):.2f} bpw{extra}) in the .trit; "
            f"alloc_bpw / frac4 apply to the other matrices only")
    if cfg.damp_kinds or cfg.alpha_kinds:
        log(f"per-kind GPTQ settings: damp {cfg.damp_kinds or {}} (others {cfg.damp}), GPTAQ alpha {cfg.alpha_kinds or {}} "
            f"(others {cfg.alpha})")
    return n


def bpw_hi(bits=4):
    return qz._grid_bits("q4" if bits == 4 else "q8", HI_GROUP) / HI_GROUP


def alloc_frac4(model, groups, cfg, log=print):
    """alloc="sens": sets QLinear.frac4 of every matrix so that the parameter-weighted average theory bpw equals
    cfg.alloc_bpw, with frac4_m = clip(s * priority_m, 0, 1) (s found by bisection).  alloc="flat": all None (-> cfg.frac4).
    Returns {name: frac4}."""
    qls = all_qlinears(groups)
    for m in qls:
        if getattr(m, "hi", False):
            m.frac4 = None
    if cfg.alloc == "flat":
        for m in qls:
            m.frac4 = None
        return {}
    if cfg.alloc != "sens":
        raise ValueError(f"unknown alloc {cfg.alloc!r} (flat | sens)")
    if cfg.grid != "adaptive":
        raise ValueError("alloc='sens' needs grid='adaptive' (a ternary + 4-level mix)")
    tm = text_model(model)
    lscale = {int(k): float(v) for k, v in (cfg.alloc_layer_scale or {}).items()}
    pr, n = [], []
    for i, gl in groups.items():
        for m in layer_qlinears(gl):
            if getattr(m, "hi", False):
                continue
            k = matrix_kind(m.name)
            p = KIND_PRIORITY.get(k, 1.0) * (KVSHARED_BOOST.get(k, 1.0) if is_kv_shared(tm, i) else 1.0) * lscale.get(i, 1.0)
            pr.append(p)
            n.append(m.w_cpu.numel())
    pr, n = np.array(pr), np.array(n, dtype=np.float64)

    def avg(s):
        f = np.clip(s * pr, 0.0, 1.0)
        return float((n * np.array([bpw_of(x, cfg.group) for x in f])).sum() / n.sum())

    lo, hi = 0.0, 1.0
    while avg(hi) < cfg.alloc_bpw and hi < 1e6:
        hi *= 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if avg(mid) < cfg.alloc_bpw else (lo, mid)
    s = 0.5 * (lo + hi)
    f = np.clip(s * pr, 0.0, 1.0)
    out, j = {}, 0
    for i, gl in groups.items():
        for m in layer_qlinears(gl):
            if getattr(m, "hi", False):
                continue
            m.frac4 = float(round(f[j], 4))
            out[m.name] = m.frac4
            j += 1
    achieved = avg(s)
    log(f"bit allocation 'sens'{' (matrices other than ' + ','.join(cfg.hi_kinds) + ')' if cfg.hi_kinds else ''}: "
        f"target {cfg.alloc_bpw:.3f} bpw -> planned average {achieved:.3f} bpw "
        f"(flat frac4={cfg.frac4} would be {bpw_of(cfg.frac4, cfg.group):.3f}); scale s={s:.3f}")
    if achieved < cfg.alloc_bpw - 0.01:
        log(f"  WARNING: target {cfg.alloc_bpw} bpw is above the maximum ({bpw_of(1.0, cfg.group):.3f}); all matrices 4-level")
    return out


def alloc_table(prog, tm, log=print, key="frac4"):
    """Per matrix kind (kv-shared layers separately): count, params, mean/min/max frac4, mean out_err, bpw. Returns rows."""
    rows = {}
    for li, rec in prog["layers"].items():
        for name, v in rec["matrices"].items():
            kind = matrix_kind(name)
            r = rows.setdefault((kind, bool(rec.get("kv_shared"))), {"n": 0, "params": 0, "f": [], "err": [], "qerr": [],
                                                                    "bits": 0.0, "hi": False, "grid": "mixed2"})
            r["hi"] = r["hi"] or bool(v.get("hi"))
            if v.get("hi"):
                r["grid"] = v.get("grid", "q4_0")
            k = v["shape"][0] * v["shape"][1]
            r["n"] += 1
            r["params"] += k
            r["f"].append(v.get("frac4", 0.0))
            r["err"].append(v["out_err"])
            if "q_err" in v:
                r["qerr"].append(v["q_err"])
            r["bits"] += k * v["bpw"]
    out = []
    log("per-matrix allocation / error (out_err = relative layer-output error of the matrix vs the ORIGINAL weights, incl. the "
        "GPTAQ shift; q_err = its pure quantization error vs the GPTQ target)")
    log(f"  {'matrix':10s} {'kv-shared':9s} {'n':>3s} {'Mparams':>8s} {'frac4 mean [min..max] | grid':>28s} {'bpw':>6s} {'out_err':>8s} {'q_err':>8s}")
    for (kind, kv), r in sorted(rows.items(), key=lambda t: (t[0][1], t[0][0])):
        row = {"matrix": kind, "kv_shared": kv, "n": r["n"], "params": r["params"], "frac4_mean": float(np.mean(r["f"])),
               "frac4_min": float(np.min(r["f"])), "frac4_max": float(np.max(r["f"])), "bpw": r["bits"] / r["params"],
               "out_err": float(np.mean(r["err"])), "hi": r["hi"], "grid": r["grid"]}
        if r["qerr"]:
            row["q_err"] = float(np.mean(r["qerr"]))
        out.append(row)
        gtxt = (f"{r['grid']} (hi_kinds)".ljust(28) if r["hi"] else
                f"{row['frac4_mean']:8.3f} [{row['frac4_min']:.2f}..{row['frac4_max']:.2f}]".ljust(28))
        log(f"  {kind:10s} {str(kv):9s} {r['n']:3d} {r['params'] / 1e6:8.1f} {gtxt} {row['bpw']:6.3f} {row['out_err']:8.4f}"
            + (f" {row['q_err']:8.4f}" if "q_err" in row else ""))
    return out


# ------------------------------------------------------------------------------------------------ codes I/O
def codes_rel(name):
    return os.path.join("codes", name + ".npz")


def save_codes(io, cfg, m, res):
    codes = np.asarray(res["codes"])
    d = dict(codes=codes.astype(np.int16 if codes.size and int(codes.max()) > 127 else np.int8),
             theta=np.asarray(res["theta"], np.float16),
             types=np.asarray(res["types"], np.int8), grids=np.array(res["grids"]), group=int(res.get("group", cfg.group)),
             had_down=m.had is not None, had=m.had is not None,
             had_n=m.had["n"] if m.had else 0, had_seed=m.had["seed"] if m.had else 0,
             had_kind=m.had["kind"] if m.had else "", hf_name=m.name,
             shape=np.array([m.out_features, m.in_features]))
    if res.get("W_eff") is not None:
        d["W_eff"] = np.asarray(res["W_eff"], np.float32).astype(np.float16)

    def w(p):
        np.savez_compressed(p + ".tmp.npz", **d)
        Mirror._replace(p + ".tmp.npz", p)
    io.put(codes_rel(m.name), w)


def decode_codes(z, device="cpu"):
    """Effective weight in the quantized basis from codes/theta/types/grids."""
    names = [str(x) for x in z["grids"]]
    group = int(z["group"])
    device = torch.device(device)
    if names == ["q8"]:                    # uniform 255-level grid: value = theta * (code + lo), no level table
        lo = qz.UNIFORM["q8"][0]
        codes = torch.from_numpy(z["codes"].astype(np.float32)).to(device)
        theta = torch.from_numpy(z["theta"].astype(np.float32)).to(device)
        rows, cols = codes.shape
        return ((codes.view(rows, cols // group, group) + lo) * theta).reshape(rows, cols)
    Ms = []
    K = max(qz._GRIDS[n][0].shape[0] for n in names)
    P = max(qz._GRIDS[n][0].shape[1] for n in names)
    for n in names:
        M = qz._GRIDS[n][0].to(device)
        if M.shape[0] < K:
            M = torch.cat([M, M[-1:].expand(K - M.shape[0], -1)], 0)
        M = torch.cat([M, torch.zeros(K, P - M.shape[1], device=device)], 1)
        Ms.append(M)
    Mall = torch.stack(Ms)
    codes = torch.from_numpy(z["codes"].astype(np.int64)).to(device)
    theta = torch.from_numpy(z["theta"].astype(np.float32)).to(device)
    types = torch.from_numpy(z["types"].astype(np.int64)).to(device)
    rows, cols = codes.shape
    G = cols // group
    L = (Mall[types] * theta[:, :, None, :]).sum(-1)
    return torch.gather(L, 2, codes.view(rows, G, group)).reshape(rows, cols)


def load_layer_codes(cfg, io, gl, had, dev, dtype, root=None):
    """Resume: set w_q (CPU) of all matrices of a layer from saved codes. Returns True if all present.
    root: read the codes of ANOTHER run's folder (probe upstream, cfg.reuse_from) instead of this run's."""
    mods = layer_qlinears(gl)
    pth = (lambda rel: os.path.join(root, rel)) if root else io.path
    if not all(os.path.exists(pth(codes_rel(m.name))) for m in mods):
        return False
    for m in mods:
        z = np.load(pth(codes_rel(m.name)))
        Q = decode_codes(z, dev).float()
        Hn = had.get(m.in_features, dev) if bool(z["had"]) else None
        eff = Q @ Hn.T if Hn is not None else Q
        m.w_q = eff.to(dtype).cpu()
        m.had = {"n": int(z["had_n"]), "seed": int(z["had_seed"]), "kind": str(z["had_kind"])} if Hn is not None else None
    return True


# ================================================================================================ conversion
class Prefetcher:
    """Copies the weights of the next layer to the GPU on a side stream while the current layer is being quantized."""

    def __init__(self, groups, dev, enabled):
        self.groups, self.dev = groups, dev
        self.pool = ThreadPoolExecutor(1) if (enabled and dev.type == "cuda") else None
        self.pending = {}
        self.stream = torch.cuda.Stream(dev) if self.pool is not None else None

    def _copy(self, i):
        with torch.cuda.stream(self.stream):
            for m in layer_qlinears(self.groups[i]):
                m.load(self.dev, orig=True, quant=True)
        self.stream.synchronize()

    def request(self, i):
        if self.pool is not None and i in self.groups and i not in self.pending:
            self.pending[i] = self.pool.submit(self._copy, i)

    def get(self, i):
        f = self.pending.pop(i, None)
        if f is not None:
            f.result()
        for m in layer_qlinears(self.groups[i]):
            m.load(self.dev, orig=True, quant=True)

    def release(self, i):
        for m in layer_qlinears(self.groups[i]):
            m.unload()


def quantize_one_layer(model, groups, i, cfg, had, asym, streams, io, devs, log, save=True):
    """Statistics + GPTAQ for every target of decoder layer i (its weights must be resident). Sets w_q / wq_dev."""
    dev = model_device(model)
    tm = text_model(model)
    gl = groups[i]
    dtype = getattr(torch, cfg.dtype)
    ti = time.time()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    streams.i = i
    st = layer_statistics(gl, streams, cfg, had, asym, dev)
    t_stats = time.time() - ti
    tokens = {g: int(s_["n"]) for g, s_ in st.items()}
    tok_ratio = {g: round(tokens[g] / ms[0].in_features, 2) for g, ms in gl}
    park = cfg.stats_on_cpu == "on"
    if park:
        for s_ in st.values():
            for k in ("H", "C", "Hx"):
                if k in s_:
                    s_[k] = s_[k].cpu()
        torch.cuda.empty_cache()
    rec = {"layer": i, "layer_type": layer_type(tm, i), "kv_shared": is_kv_shared(tm, i), "matrices": {},
           "hessian_tokens": tokens, "tokens_per_in_feature": tok_ratio}
    if i == min(groups) or (rec["kv_shared"] and not any(is_kv_shared(tm, j) for j in groups if j < i)):
        log(f"  layer {i}: tokens per Hessian " + ", ".join(
            f"{g} {tokens[g]} tok / in_features {ms[0].in_features} = {tok_ratio[g]:.1f}x" for g, ms in gl)
            + ("   (rule of thumb: >= 8x; fewer -> the GPTQ solution overfits the calibration tokens)"))
    tasks = list(enumerate(gl))
    # big groups first so that parallel GPUs balance
    order = sorted(tasks, key=lambda t: -sum(m.out_features for m in t[1][1]) * t[1][1][0].in_features)
    results = {}
    if len(devs) > 1:
        with ThreadPoolExecutor(len(devs)) as ex:
            futs = {gi: ex.submit(quantize_group_safe, ms, st[g], cfg, had, devs, k, log)
                    for k, (gi, (g, ms)) in enumerate(order)}
            results = {gi: f.result() for gi, f in futs.items()}
    else:
        for k, (gi, (g, ms)) in enumerate(order):
            results[gi] = quantize_group_safe(ms, st[g], cfg, had, devs, 0, log)
            st[g] = None
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    for gi, (g, mods) in tasks:
        for m, (Qc, arrs, met, eff) in zip(mods, results[gi]):
            Hn_n = m.in_features
            m.had = {"n": Hn_n, "seed": cfg.had_seed, "kind": had_kind(Hn_n)} if (cfg.had and had_kind(Hn_n)) else None
            if eff is None:
                m.w_q = m.w_cpu.clone()
            else:
                m.w_q = eff.to(dev).to(dtype).cpu()
                m.wq_dev = eff.to(dev).to(dtype)
            r = {"shape": [m.out_features, m.in_features], **met, "bpw": float(arrs.get("bpw", 16.0)), "had": m.had}
            if "frac4" in arrs:
                r["frac4"] = arrs["frac4"]
            if m.hi:
                r["hi"] = True
                r["grid"] = "q4_0" if cfg.hi_bits == 4 else "q8_0"
                if "sat" in arrs:
                    r["sat"] = arrs["sat"]
            rec["matrices"][m.name] = r
            if save and not cfg.no_quant:
                if Qc is not None:
                    arrs["W_eff"] = Qc.numpy()
                save_codes(io, cfg, m, arrs)
    del st, results
    gc.collect()
    ta = time.time()
    streams.advance(i, ("quant",))
    t_stats += time.time() - ta
    mats = rec["matrices"].values()
    rec["out_err"] = float(np.mean([v["out_err"] for v in mats]))
    if all("q_err" in v for v in mats):
        rec["q_err"] = float(np.mean([v["q_err"] for v in mats]))
    if asym:
        rec["asym_err"] = float(np.mean([v["asym_err"] for v in mats]))
    rec["seconds"] = round(time.time() - ti, 1)
    rec["seconds_stats"] = round(t_stats, 1)
    if dev.type == "cuda":
        rec["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    return rec


def convert(model, tok, groups, cfg, calib, io, log=print, hw=None, layers=None, save=True):
    """Sequential GPTAQ over all decoder layers (or only `layers`; the others are just advanced). Returns the progress dict."""
    dev = model_device(model)
    dtype = getattr(torch, cfg.dtype)
    prep_report = param_report(model, groups, log)
    had = HadCache(cfg.had_seed, cfg.had)
    for n in sorted({ms[0].in_features for gl in groups.values() for _, ms in gl}):
        H = had.get(n, "cpu")
        log(f"  in_features {n}: " + (f"Hadamard {had_kind(n)} (orthogonality verified)" if H is not None
                                      else "no Hadamard (size not 12*2^k / 2^k)" if cfg.had else "no Hadamard"))
    asym = cfg.asym_metric == "on"
    prog = {"recipe": cfg.recipe(), "layers": {}, "params": prep_report}
    pp = "progress.json"
    if cfg.resume and os.path.exists(io.path(pp)):
        with open(io.path(pp)) as f:
            old = json.load(f)
        if old.get("recipe") != cfg.recipe():
            raise RuntimeError(f"{io.path(pp)} was written with a different recipe:\n{old.get('recipe')}\nvs\n"
                               f"{cfg.recipe()}\nChange the output name or set resume=False to start over.")
        prog["layers"] = old.get("layers", {})
    ids, mask = calib
    nl = len(groups) if cfg.n_layers is None else min(cfg.n_layers, len(groups))
    layers = list(range(nl)) if layers is None else layers
    tm = text_model(model)
    devs = [torch.device(f"cuda:{g}") for g in (cfg.gpus or [0])] if dev.type == "cuda" else [torch.device("cpu")]
    release_all(groups)
    mark_hi(groups, cfg, log)
    prog["alloc"] = alloc_frac4(model, groups, cfg, log) if cfg.alloc != "flat" else None
    streams = Streams(model, ids, mask, cfg, log)
    pf = Prefetcher(groups, dev, cfg.prefetch and cfg.resident)
    t_start = time.time()
    done_time = 0.0
    n_done = 0
    for i in range(nl):
        gl = groups[i]
        pf.get(i)
        if i + 1 < nl:
            pf.request(i + 1)
        if i not in layers:                  # smoke test: only some layers are quantized, the others just advance
            streams.advance(i)
            pf.release(i)
            continue
        if cfg.resume and str(i) in prog["layers"] and load_layer_codes(cfg, io, gl, had, dev, dtype):
            for m in layer_qlinears(gl):
                m.load(dev, orig=False, quant=True)
            streams.advance(i)
            pf.release(i)
            log(f"layer {i:2d}: resumed from saved codes")
            continue
        rec = quantize_one_layer(model, groups, i, cfg, had, asym, streams, io, devs, log, save=save)
        pf.release(i)
        prog["layers"][str(i)] = rec
        io.put_json(pp, prog) if save else None
        done_time += rec["seconds"]
        n_done += 1
        eta = done_time / n_done * (nl - i - 1)
        log(f"layer {i:2d} [{rec['layer_type'][:7]}{' kv-shared' if rec['kv_shared'] else ''}] "
            f"{rec['seconds']:6.1f}s (stats {rec['seconds_stats']:.0f}s)  out.err {rec['out_err']:.4f}"
            + (f"  q.err {rec['q_err']:.4f}" if "q_err" in rec else "")
            + (f"  asym.err {rec['asym_err']:.4f}" if asym else "")
            + (f"  peak VRAM {rec['peak_vram_gb']:.1f} GB  free {free_gb(dev.index or 0):.1f} GB" if "peak_vram_gb" in rec else "")
            + f"  | elapsed {(time.time() - t_start) / 60:.1f} min, ETA {eta / 60:.1f} min")
    rr = [(v, li, g) for li, rec in prog["layers"].items() for g, v in rec.get("tokens_per_in_feature", {}).items()]
    if rr:
        v, li, g = min(rr)
        prog["min_tokens_per_in_feature"] = {"ratio": v, "layer": li, "group": g}
        log(f"Hessian tokens per in_features: min {v:.1f}x (layer {li}, {g}); " + ("OK" if v >= 8 else
            "WARNING: below 8x - raise N_SEQ (or chat_seq_len) so that the widest inputs are not under-sampled"))
    numel = bits = 0.0
    for rec in prog["layers"].values():
        for v in rec["matrices"].values():
            k = v["shape"][0] * v["shape"][1]
            numel += k
            bits += k * v["bpw"]
    prog["bpw_linear"] = bits / max(numel, 1)
    if prog["layers"]:
        prog["alloc_table"] = alloc_table(prog, tm, log)
    prog["seconds_total"] = round(time.time() - t_start)
    del streams
    gc.collect()
    release_all(groups)
    if save:
        io.put_json(pp, prog)
        io.flush()
    log(f"conversion done: {len(prog['layers'])} layers, mean bpw (linears) {prog['bpw_linear']:.3f}, "
        f"{prog['seconds_total'] / 60:.1f} min")
    return prog
