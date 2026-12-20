"""Ternary ("trit") conversion of Gemma 4 text decoders with Hugging Face transformers (Colab-friendly).

Recipe (same as our Qwen pipeline): sequential GPTAQ per decoder layer, GPTQ with adaptive ternary/4-level grids
(group 64, frac4 0.25, act-order, damp 0.01), optional online Hadamard on every linear input.

  * Every nn.Linear inside the text decoder layers is a target (q/k/v/o, gate/up/down; KV-shared layers have no
    k/v).  NOT quantized: token embedding / tied lm_head, Per-Layer-Embedding table and the PLE projections
    (per_layer_input_gate, per_layer_projection, per_layer_model_projection), norms, vision/audio towers.
  * Each target is wrapped in QLinear (w_orig + w_q).  STATE.mode = "orig" -> original weights everywhere,
    "quant" -> w_q where a layer is already quantized, else w_orig.
  * Layer i: for every calibration batch run the model twice up to layer i (early exit right after layer i's last
    target linear): pass A mode "orig" -> X (original-model inputs), pass B mode "quant" -> X~ (layers < i quantized).
    Accumulated in float64: H~ = X~'X~, C = X'X~ (D = C - H~ = dX'X~) and optionally Hx = X'X (only for the
    asymmetric-error metric).  Then per matrix  W* = W + alpha W D (H~ + lambda I)^-1  (lambda from
    quantizers.gptq_prepare, as seqgptq.py) and quantizers.gptq(W*, H~, ...).
    Simplification vs seqgptq.py: inside layer i all matrices see inputs where layers < i are quantized and layer i
    itself is still original (seqgptq quantizes q/k/v first and feeds o_proj from the quantized q/k/v, etc.).
  * Online Hadamard (had=True): a linear with in_features n = 12*2^k or 2^k is quantized in the basis W Hn,
    Hn = (Paley12 kron Sylvester 2^k  or  Sylvester n) * diag(signs from numpy default_rng(seed)) / sqrt(n).
    Runtime semantics: y = (x Hn) Q^T, i.e. effective weight Q Hn^T (fake-quant uses that).  Hessians are taken from
    the rotated activations x Hn directly.  n = 6144 reproduces converter/pipeline/had_down.py exactly.
"""
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if "TRIT_DEVICE" not in os.environ:
    os.environ["TRIT_DEVICE"] = "cuda" if torch.cuda.is_available() else "cpu"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quantizers as qz  # noqa: E402

# quantizers.py sets the global default device at import; we scope it with `with torch.device(qz.DEVICE)` instead,
# so that transformers / tokenizers keep creating tensors on the CPU as usual.
torch.set_default_device(None)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# ================================================================================================ settings
@dataclass
class Cfg:
    model_id: str = "google/gemma-4-E2B-it"
    out_dir: str = "/content/drive/MyDrive/trit/gemma4_e2b"
    # calibration
    n_wiki: int = 64
    n_chat: int = 64
    seq_len: int = 512
    chat_max_new: int = 400
    chat_temperature: float = 0.7
    gen_batch: int = 16
    # recipe
    method: str = "gptaq"          # gptaq | gptq (plain, symmetric: target W, H~ only)
    alpha: float = 1.0
    had: bool = True
    had_seed: int = 1234
    group: int = 64
    grid: str = "adaptive"
    frac4: float = 0.25
    damp: float = 0.01
    act_order: bool = True
    # execution
    batch: int = 8                 # calibration sequences per forward
    dtype: str = "auto"            # auto | bfloat16 | float16 | float32
    offload: str = "auto"          # auto | on | off : PLE table + statistics in CPU RAM (auto: on if VRAM < 40 GB)
    asym_metric: str = "auto"      # auto | on | off : accumulate X'X for the asymmetric-error metric (auto: VRAM>=20GB)
    resume: bool = True            # reuse finished layers found in out_dir (codes are decoded back into w_q)
    save_w_eff: bool = False       # also store the fp16 effective weight in every .npz (big)
    save_fakequant: bool = False   # save all w_q as one safetensors file (HF names)
    n_layers: int | None = None    # debug: only quantize the first N layers
    no_quant: bool = False         # debug: w_q = w_orig (mode quant must reproduce mode orig)
    cache_streams: bool = True     # cache layer inputs of both streams (O(L)); False = re-run the model per layer
    seed: int = 0
    # evaluation
    eval_chunks: int = 40
    eval_batch: int = 2
    n_heldout: int = 16
    eval_max_new: int = 150

    def recipe(self):
        keys = ["model_id", "n_wiki", "n_chat", "seq_len", "chat_max_new", "chat_temperature", "method", "alpha",
                "had", "had_seed", "group", "grid", "frac4", "damp", "act_order", "no_quant", "seed"]
        return {k: getattr(self, k) for k in keys}


STOP_HINT = ("Non-finite activations in {dtype}. Gemma activations can overflow float16. Use an L4 or A100 runtime "
             "(bfloat16), or set DTYPE='float32' if the GPU has enough memory.")


class Logger:
    def __init__(self, path=None):
        self.path = path

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(s + "\n")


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
    """Dense orthogonal Hn (float64 numpy) or None if n is not 12*2^k / 2^k."""
    kind = had_kind(n)
    if kind is None:
        return None
    base = np.kron(paley12(), sylvester(n // 12)) if kind == "paley12xsylvester" else sylvester(n)
    s = np.random.default_rng(seed).choice([-1.0, 1.0], size=n)
    return base * s[None, :] / np.sqrt(n)


class HadCache:
    def __init__(self, seed, device, enabled=True):
        self.seed, self.device, self.enabled, self.m = seed, device, enabled, {}

    def get(self, n):
        if not self.enabled:
            return None
        if n not in self.m:
            H = had_matrix(n, self.seed)
            if H is not None:
                err = float(np.abs(H.T @ H - np.eye(n)).max())
                assert err < 1e-9, f"Hadamard {n} not orthogonal ({err})"
                H = torch.from_numpy(H).float().to(self.device)
            self.m[n] = H
        return self.m[n]


# ================================================================================================ model wrapping
class _State:
    mode = "orig"


STATE = _State()


class QLinear(nn.Module):
    """Linear with original and (fake-)quantized weights; STATE.mode picks which is used."""

    def __init__(self, lin, name):
        super().__init__()
        self.name = name
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.w_orig = lin.weight          # keep the very same Parameter (no copy)
        self.bias = lin.bias
        self.w_q = None
        self.had = None                   # {"n", "seed", "kind"} once quantized with a Hadamard

    def forward(self, x):
        W = self.w_q if (STATE.mode == "quant" and self.w_q is not None) else self.w_orig
        return F.linear(x, W, self.bias)


class CpuScaledEmbedding(nn.Module):
    """Gemma4TextScaledWordEmbedding with the (huge) table kept in CPU RAM; output moved to `device`."""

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
EXCLUDE = ("per_layer",)   # PLE gate/projection inside decoder layers stay original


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
    """The Gemma4TextModel inside Gemma4ForConditionalGeneration (or a CausalLM)."""
    m = model.model
    return m.language_model if hasattr(m, "language_model") else m


def wrap_targets(model, log=print):
    """Replace target linears by QLinear. Returns {layer_idx: [(group_name, [QLinear, ...]), ...]}."""
    tm = text_model(model)
    prefix = "model.language_model" if hasattr(model.model, "language_model") else "model"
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
                    lin = QLinear(lin, f"{prefix}.layers.{i}.{p}")
                    _set(layer, p, lin)
                mods.append(lin)
                seen.add(p)
            if mods:
                gl.append((gname, mods))
        # any other linear in the layer (future variants) -> its own group, before mlp_down is not guaranteed;
        # we refuse silently-unknown structure instead of guessing the execution order
        for n, m in layer.named_modules():
            if isinstance(m, nn.Linear) and n not in seen and not any(e in n for e in EXCLUDE):
                raise RuntimeError(f"layer {i}: unexpected linear {n} - update GROUP_ORDER")
        groups[i] = gl
    return groups


def param_report(model, groups, log=print):
    tm = text_model(model)
    tgt = sum(m.w_orig.numel() for gl in groups.values() for _, ms in gl for m in ms)
    nmat = sum(len(ms) for gl in groups.values() for _, ms in gl)
    text_total = sum(p.numel() for p in tm.parameters())
    if isinstance(getattr(tm, "embed_tokens_per_layer", None), CpuScaledEmbedding):
        text_total += tm.embed_tokens_per_layer.table.numel()
    ple = tm.embed_tokens_per_layer.num_embeddings * tm.embed_tokens_per_layer.embedding_dim \
        if getattr(tm, "embed_tokens_per_layer", None) is not None else 0
    emb = tm.embed_tokens.weight.numel()
    other_mm = sum(p.numel() for n, p in model.named_parameters() if "language_model" not in n and "lm_head" not in n)
    r = {"target_matrices": nmat, "target_params": tgt, "text_params": text_total,
         "kept_text_params": text_total - tgt, "embed_tokens": emb, "ple_table": ple,
         "vision_audio_params": other_mm}
    log(f"targets: {nmat} matrices, {tgt / 1e6:.1f} M params | rest of text model {(text_total - tgt) / 1e6:.1f} M "
        f"(embed {emb / 1e6:.1f} M (tied lm_head), PLE table {ple / 1e6:.1f} M) | vision+audio {other_mm / 1e6:.1f} M")
    return r


# ================================================================================================ loading
def pick_dtype(cfg):
    if cfg.dtype != "auto":
        return getattr(torch, cfg.dtype)
    if not torch.cuda.is_available():
        return torch.float32
    try:
        native = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        native = torch.cuda.get_device_capability()[0] >= 8
    return torch.bfloat16 if native else torch.float16


def _vram_gb():
    return torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if torch.cuda.is_available() else 0.0


def want_offload(cfg):
    """PLE table in CPU RAM + layer statistics parked in CPU RAM while GPTQ runs (auto: GPUs < 40 GB)."""
    if cfg.offload in ("on", "off"):
        return cfg.offload == "on"
    return torch.cuda.is_available() and _vram_gb() < 40


def want_asym(cfg):
    if cfg.asym_metric in ("on", "off"):
        return cfg.asym_metric == "on"
    return _vram_gb() >= 20


def load_model(cfg, log=print):
    from transformers import AutoTokenizer
    try:
        from transformers import Gemma4ForConditionalGeneration as M
    except ImportError:
        from transformers import AutoModelForImageTextToText as M
    dtype = pick_dtype(cfg)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    t0 = time.time()
    # Whole model straight to the GPU (streamed from safetensors, little CPU RAM), then the vision/audio towers are
    # dropped: the text-only forward never touches them (they only run when pixel_values / input_features are given),
    # and dropping them (instead of CPU offload hooks) keeps model.device == the text model's device for generate().
    # use_kernels=False: no hub-kernel downloads / module swaps (deterministic, and avoids HF rate limits)
    model = M.from_pretrained(cfg.model_id, dtype=dtype, device_map={"": 0} if dev != "cpu" else None,
                              use_kernels=False)
    for n in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if getattr(model.model, n, None) is not None:
            setattr(model.model, n, None)
    model.eval()
    model.requires_grad_(False)
    tm = text_model(model)
    if want_offload(cfg) and getattr(tm, "embed_tokens_per_layer", None) is not None:
        tm.embed_tokens_per_layer = CpuScaledEmbedding(tm.embed_tokens_per_layer, dev)
        log("offload: Per-Layer-Embedding table kept in CPU RAM")
    gc.collect()
    if dev != "cpu":
        torch.cuda.empty_cache()
    log(f"loaded {cfg.model_id} in {time.time() - t0:.0f}s  dtype={dtype}  device={dev}"
        + (f"  VRAM used {torch.cuda.memory_allocated() / 2 ** 30:.2f} GB" if dev != "cpu" else ""))
    return model, tok


def model_device(model):
    return text_model(model).embed_tokens.weight.device


# ================================================================================================ data
CHAT_PROMPTS = [
    # math / reasoning
    "A train travels 180 km in 2.5 hours. What is its average speed in km/h?",
    "Solve for x: 3x + 7 = 25. Show your steps.",
    "What is 15% of 240?",
    "A rectangle has a perimeter of 30 cm and a length of 9 cm. What is its area?",
    "If a shirt costs $40 and is discounted by 30%, what is the final price?",
    "Explain why the sum of the angles in a triangle is 180 degrees.",
    "What is the derivative of x^3 * sin(x)?",
    "I have 3 red balls and 5 blue balls in a bag. If I draw one at random, what is the probability it is red?",
    "Convert 72 degrees Fahrenheit to Celsius.",
    "Is 221 a prime number? Explain.",
    "A recipe needs 2 cups of flour for 12 cookies. How much flour for 30 cookies?",
    "What is the next number in the sequence 2, 6, 12, 20, 30, ...?",
    # code
    "Write a Python function that checks whether a string is a palindrome.",
    "Write a JavaScript function that returns the largest number in an array.",
    "Explain what a SQL JOIN does, with a short example.",
    "What is the difference between a list and a tuple in Python?",
    "Write a bash command that counts the lines in all .txt files in a folder.",
    "Fix the bug: def add(a, b): return a - b",
    "Write a Python class for a simple bank account with deposit and withdraw methods.",
    "Explain recursion to a beginner programmer with an example.",
    "What does the 'git rebase' command do?",
    "Write a C function that computes the factorial of n iteratively.",
    "How do I read a CSV file with pandas and print the first five rows?",
    "What is Big-O notation? Give the complexity of binary search.",
    # facts / science / history
    "Why is the sky blue?",
    "Who wrote 'Pride and Prejudice' and what is it about?",
    "Explain photosynthesis in simple terms.",
    "What caused the fall of the Western Roman Empire?",
    "How does a vaccine train the immune system?",
    "What is the difference between weather and climate?",
    "Name the planets of the solar system in order from the Sun.",
    "What is inflation and why do central banks care about it?",
    "How do airplanes stay in the air?",
    "What is the tallest mountain in the world and how tall is it?",
    "Explain the theory of evolution by natural selection.",
    "What was the significance of the printing press?",
    # instructions / writing
    "Write a short, polite email asking my manager for a day off next Friday.",
    "Give me five tips to sleep better.",
    "Summarize the plot of Romeo and Juliet in three sentences.",
    "Write a haiku about autumn leaves.",
    "Suggest a healthy breakfast that takes less than 10 minutes to make.",
    "How should I prepare for a job interview?",
    "Write a short story opening about a lighthouse keeper who finds a message in a bottle.",
    "Give me a packing list for a three-day hiking trip.",
    "Rewrite this sentence to sound more formal: 'Hey, can you send me that file asap?'",
    "List the pros and cons of working from home.",
    "Explain the rules of chess briefly.",
    "What are good ways to learn a new language as an adult?",
    # explanations
    "Explain how a neural network learns, in plain language.",
    "What is the difference between RAM and storage?",
    "How does compound interest work? Give an example.",
    "Explain what DNS is and why the internet needs it.",
    "What is quantum entanglement, explained simply?",
    "Why do we have seasons on Earth?",
    "What is the difference between a virus and a bacterium?",
    "How does a refrigerator keep food cold?",
    # multilingual
    "Türkiye'nin başkenti neresidir ve bu şehir hakkında kısa bilgi verir misin?",
    "Erkläre kurz, wie ein Elektroauto funktioniert.",
    "¿Cuáles son los beneficios de hacer ejercicio regularmente?",
    "Explique-moi la différence entre un volcan actif et un volcan éteint.",
    "请用简单的话解释什么是人工智能。",
    "日本の有名な観光地を三つ教えてください。",
    "Translate to English: 'Bugün hava çok güzel, parka gidelim mi?'",
    "Translate to French: 'The meeting has been moved to Thursday afternoon.'",
]

HELDOUT_PROMPTS = [
    "A car uses 6 liters of fuel per 100 km. How much fuel does it need for 350 km?",
    "Write a Python function that returns the n-th Fibonacci number.",
    "What is the boiling point of water at sea level in Fahrenheit?",
    "Explain the difference between a compiler and an interpreter.",
    "Give three tips for writing a good resume.",
    "What is the capital of Australia?",
    "Explain what an API is to a non-technical person.",
    "If 5 workers build a wall in 8 days, how long would 10 workers take?",
    "What are the main causes of climate change?",
    "Write a SQL query that selects all users older than 30 from a table called users.",
    "Describe the water cycle.",
    "Write a limerick about a cat who loves coffee.",
    "Almanya'nın en kalabalık şehri hangisidir?",
    "What is the Pythagorean theorem? Give an example.",
    "How do I make a good cup of tea?",
    "What is the difference between 'affect' and 'effect'?",
]

EVAL_PROMPTS = [
    "What is the capital of France?",
    "A shop sells pens for 3 dollars each. If you buy 4 or more, you get 25 percent off the total. How much do 6 pens cost?",
    "Write a Python function that reverses a string.",
    "Explain in two sentences why the Moon has phases.",
    "List three fruits that are red.",
    "Türkiye'nin en büyük gölü hangisidir?",
]


def chat_prompt_ids(tok, prompt):
    s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False).input_ids


def eos_ids(model, tok):
    e = model.generation_config.eos_token_id
    e = list(e) if isinstance(e, (list, tuple)) else [e]
    return sorted(set(int(x) for x in e if x is not None) | {int(tok.convert_tokens_to_ids("<turn|>"))} - {-1})


@torch.no_grad()
def generate(model, tok, prompts, max_new, temperature=None, batch=16, seed=0, log=print, on_batch=None):
    """Returns list of dicts {prompt, prompt_ids, gen_ids (incl. the eos token if produced), answer}."""
    dev = model_device(model)
    eos = eos_ids(model, tok)
    pad = tok.pad_token_id
    out = []
    torch.manual_seed(seed)
    for b in range(0, len(prompts), batch):
        P = [chat_prompt_ids(tok, p) for p in prompts[b:b + batch]]
        L = max(len(p) for p in P)
        ids = torch.tensor([[pad] * (L - len(p)) + p for p in P], device=dev)
        am = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in P], device=dev)
        kw = dict(do_sample=True, temperature=temperature, top_p=0.95, top_k=64) if temperature else \
            dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        g = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=max_new, pad_token_id=pad,
                           eos_token_id=eos, **kw)
        for p, prompt, row in zip(P, prompts[b:b + batch], g[:, L:].tolist()):
            gen = []
            for t in row:
                gen.append(t)
                if t in eos:
                    break
            ans = tok.decode([t for t in gen if t not in eos], skip_special_tokens=True).strip()
            out.append({"prompt": prompt, "prompt_ids": p, "gen_ids": gen, "answer": ans})
        if on_batch is not None:
            on_batch(out)
        log(f"  generated {min(b + batch, len(prompts))}/{len(prompts)}")
    return out


def _wikitext(split):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return "".join(ds["text"])


def wiki_tokens(tok, split, max_chars=None):
    text = _wikitext(split)
    if max_chars:
        text = text[:max_chars]
    return np.array(tok(text, add_special_tokens=False).input_ids, dtype=np.int64)


def chunks_with_bos(ids, n, T, bos, rng=None):
    """n chunks of T tokens; token 0 of every chunk replaced by BOS (llama-perplexity convention)."""
    nmax = len(ids) // T
    if n > nmax:
        n = nmax
    starts = (np.sort(rng.choice(nmax, n, replace=False)) if rng is not None else np.arange(n)) * T
    X = np.stack([ids[s:s + T] for s in starts]).copy()
    X[:, 0] = bos
    return X


def chat_cache_path(cfg, name):
    h = hashlib.sha1(json.dumps([cfg.model_id, cfg.chat_max_new, cfg.chat_temperature, cfg.seed]).encode()).hexdigest()[:8]
    return os.path.join(cfg.out_dir, f"chat_{name}_{h}.json")


def get_chat_data(model, tok, cfg, prompts, name, temperature, log=print):
    """Answers of the original model; cached on Drive after every generation batch (a stop loses <= 1 batch)."""
    path = chat_cache_path(cfg, name)
    have = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            have = {it["prompt"]: it for it in json.load(f)["items"]}
    todo = [p for p in prompts if p not in have]
    if not todo:
        log(f"chat data '{name}': {len(prompts)} answers from cache {path}")
        return [have[p] for p in prompts]
    log(f"chat data '{name}': {len(prompts) - len(todo)} cached, generating {len(todo)} answers with the ORIGINAL "
        f"model (max {cfg.chat_max_new} tok, batch {cfg.gen_batch})")
    os.makedirs(cfg.out_dir, exist_ok=True)

    def save(new_items):
        d = dict(have)
        d.update({it["prompt"]: it for it in new_items})
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"model_id": cfg.model_id, "temperature": temperature, "max_new": cfg.chat_max_new,
                       "items": list(d.values())}, f, ensure_ascii=False)
        os.replace(path + ".tmp", path)

    STATE.mode = "orig"
    t0 = time.time()
    new = generate(model, tok, todo, cfg.chat_max_new, temperature, cfg.gen_batch, cfg.seed, log, on_batch=save)
    have.update({it["prompt"]: it for it in new})
    log(f"  done in {time.time() - t0:.0f}s, cached to {path}")
    return [have[p] for p in prompts]


def chat_sequences(items, T, pad):
    """prompt+answer token ids cut/padded to T. Returns (ids (n,T) int64, mask (n,T) bool)."""
    ids = np.full((len(items), T), pad, dtype=np.int64)
    mask = np.zeros((len(items), T), dtype=bool)
    for r, it in enumerate(items):
        s = (it["prompt_ids"] + it["gen_ids"])[:T]
        ids[r, :len(s)] = s
        mask[r, :len(s)] = True
    return ids, mask


def build_calibration(model, tok, cfg, log=print):
    T = cfg.seq_len
    parts_ids, parts_mask = [], []
    if cfg.n_wiki > 0:
        wt = wiki_tokens(tok, "train")
        w = chunks_with_bos(wt, cfg.n_wiki, T, tok.bos_token_id, np.random.default_rng(cfg.seed))
        parts_ids.append(w)
        parts_mask.append(np.ones_like(w, dtype=bool))
        log(f"calibration: {len(w)} wikitext-2 train chunks x {T}")
    if cfg.n_chat > 0:
        if cfg.n_chat > len(CHAT_PROMPTS):
            log(f"n_chat={cfg.n_chat} > {len(CHAT_PROMPTS)} built-in prompts -> using {len(CHAT_PROMPTS)}")
        prompts = CHAT_PROMPTS[:cfg.n_chat]
        items = get_chat_data(model, tok, cfg, prompts, "calib", cfg.chat_temperature, log)
        c_ids, c_mask = chat_sequences(items, T, tok.pad_token_id)
        parts_ids.append(c_ids)
        parts_mask.append(c_mask)
        log(f"calibration: {len(c_ids)} chat sequences (mean {c_mask.sum(1).mean():.0f} real tokens)")
    ids = np.concatenate(parts_ids)
    mask = np.concatenate(parts_mask)
    log(f"calibration total: {len(ids)} sequences, {int(mask.sum())} tokens")
    return torch.from_numpy(ids), torch.from_numpy(mask)


# ================================================================================================ capture
class StopForward(Exception):
    pass


@torch.no_grad()
def run_until(model, ids, mask, stop_mod, capture, dev):
    """Forward (text only) until `stop_mod` has received its input; `capture` dict filled by hooks."""
    try:
        model.model(input_ids=ids.to(dev), attention_mask=mask.to(dev).long(), use_cache=False)
    except StopForward:
        return
    raise RuntimeError("early exit hook did not fire")


def _to(obj, dev):
    if torch.is_tensor(obj):
        return obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_to(o, dev) for o in obj)
    if isinstance(obj, list):
        return [_to(o, dev) for o in obj]
    if isinstance(obj, dict):
        return {k: _to(v, dev) for k, v in obj.items()}
    return obj


class Streams:
    """Cached hidden states of the ORIGINAL model (X) and of the PARTIALLY QUANTIZED model (X~) at the input of the
    current decoder layer, so layer i costs single-layer forwards instead of two forwards through layers 0..i.

    Everything else a decoder layer receives (per-layer PLE input slice, RoPE cos/sin per layer type, attention mask
    per layer type, position ids, ...) is captured from ONE real full forward per batch with forward pre-hooks
    (with_kwargs) and replayed verbatim.  KV sharing: every stream/batch keeps its own KVSharingDict, filled by the
    'store' layers when the stream passes through them and read by the 'reuse' layers - exactly as in the model."""

    def __init__(self, model, ids, mask, cfg, log=print):
        from transformers.cache_utils import KVSharingDict
        self.model, self.tm, self.dev = model, text_model(model), model_device(model)
        self.cpu_kw = want_offload(cfg)
        self.batches = [(b0, min(len(ids), b0 + cfg.batch)) for b0 in range(0, len(ids), cfg.batch)]
        self.masks = [mask[b0:b1].to(self.dev).reshape(-1) for b0, b1 in self.batches]
        self.X = {"orig": [], "quant": []}
        self.kv = {"orig": [], "quant": []}
        self.kw = []
        self.i = 0
        t0 = time.time()
        L = len(self.tm.layers)
        for b0, b1 in self.batches:
            rec = [None] * L

            def mk(li):
                def hook(mod, args, kwargs):
                    if li == 0:
                        rec0.append(args[0].detach().clone())
                    kw = {k: v for k, v in kwargs.items() if k != "shared_kv_states"}
                    rec[li] = _to((tuple(args[1:]), kw), "cpu" if self.cpu_kw else self.dev)
                    if li == L - 1:
                        raise StopForward
                return hook

            rec0 = []
            hs = [self.tm.layers[li].register_forward_pre_hook(mk(li), with_kwargs=True) for li in range(L)]
            STATE.mode = "orig"
            try:
                with torch.no_grad():
                    self.model.model(input_ids=ids[b0:b1].to(self.dev), attention_mask=mask[b0:b1].to(self.dev).long(),
                                     use_cache=False)
            except StopForward:
                pass
            finally:
                for h in hs:
                    h.remove()
            assert all(r is not None for r in rec), "not every decoder layer was called"
            self.kw.append(rec)
            self.X["orig"].append(rec0[0])
            self.X["quant"].append(rec0[0].clone())
            self.kv["orig"].append(KVSharingDict())
            self.kv["quant"].append(KVSharingDict())
        log(f"streams: {len(ids)} sequences cached ({len(self.batches)} batches, layer kwargs on "
            f"{'CPU' if self.cpu_kw else 'GPU'}) in {time.time() - t0:.0f}s")

    def n_batches(self):
        return len(self.batches)

    def layer(self, i, stream, b):
        args, kw = self.kw[b][i]
        if self.cpu_kw:
            args, kw = _to(args, self.dev), _to(kw, self.dev)
        with torch.no_grad():
            return self.tm.layers[i](self.X[stream][b], *args, shared_kv_states=self.kv[stream][b], **kw)

    def run_stats(self, mode, b, stop):
        """Called by layer_statistics: orig stream runs layer i fully and advances; quant stream stops early."""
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
def layer_statistics(model, gl, ids, mask, cfg, had, asym, log, streams=None):
    """Two passes per batch over layer i (full-model passes with early exit, or single-layer passes on cached
    streams). Returns per group dict {H, C, Hx?, n}."""
    dev = model_device(model)
    stats = {g: {"n": 0} for g, _ in gl}
    cap = {}
    hooks = []
    last = gl[-1][0]
    stop = {"on": True}

    def mk(gname):
        def hook(mod, args):
            x = args[0]
            cap[gname] = x
            if gname == last and stop["on"]:
                raise StopForward
        return hook

    for gname, mods in gl:
        hooks.append(mods[0].register_forward_pre_hook(mk(gname)))
    try:
        nb = streams.n_batches() if streams is not None else (len(ids) + cfg.batch - 1) // cfg.batch
        for bidx in range(nb):
            if streams is None:
                b0 = bidx * cfg.batch
                bi, bm = ids[b0:b0 + cfg.batch], mask[b0:b0 + cfg.batch]
                m = bm.to(dev).reshape(-1)
            else:
                m = streams.masks[bidx]
            outs = {}
            for mode in ("orig", "quant"):
                STATE.mode = mode
                cap.clear()
                if streams is None:
                    run_until(model, bi, bm, None, cap, dev)
                else:
                    streams.run_stats(mode, bidx, stop)
                for gname, _ in gl:
                    x = cap[gname].reshape(-1, cap[gname].shape[-1])[m].float()
                    if not bool(torch.isfinite(x).all()):
                        raise FloatingPointError(STOP_HINT.format(dtype=cap[gname].dtype))
                    Hn = had.get(x.shape[1])
                    if Hn is not None:
                        x = x @ Hn
                    outs[(mode, gname)] = x
            for gname, _ in gl:
                X, Xq = outs[("orig", gname)], outs[("quant", gname)]
                s = stats[gname]
                todo = [("H", Xq, None)]
                if cfg.method == "gptaq" or asym:
                    todo.append(("C", X, Xq))
                if asym:
                    todo.append(("Hx", X, None))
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
    return stats


# ================================================================================================ quantization
def _gptq_on_device(Ws, H, D, Hx, C, cfg):
    """Ws: list of W' (rotated basis, float32, CPU). H/D/Hx/C float64 (any device; moved one at a time).
    Runs on qz.DEVICE. Returns ([(Q cpu float32, res)], [metrics])."""
    dv = qz.DEVICE
    with torch.device(dv):
        H = H.to(dv)
        prep = qz.gptq_prepare(H, cfg.damp)
        Mt = None
        if D is not None and cfg.method == "gptaq":
            Mt = torch.linalg.solve(prep[0], D.to(dv).T.contiguous())        # Hd^-1 D^T  (in, in) float64
        D = None
        Hf = H.float()
        out = []
        for W in Ws:
            if cfg.no_quant:
                out.append((W.clone(), {"bpw": 16.0}))
                continue
            tgt = W.to(dv)
            if Mt is not None:
                W64 = tgt.double()
                tgt = (W64 + cfg.alpha * (W64 @ Mt.T)).float()
                del W64
            res = qz.gptq(tgt, Hf, group=cfg.group, grid=cfg.grid, frac4=cfg.frac4, damp=cfg.damp,
                          act_order=cfg.act_order, prep=prep)
            del tgt
            out.append((torch.from_numpy(np.asarray(res["W"], np.float32)), res))
        del Mt, prep
        metrics = []
        for W, (Q, res) in zip(Ws, out):
            W, Q = W.to(dv), Q.to(dv)
            E = W - Q
            metrics.append({"out_err": float(((E @ Hf) * E).double().sum() / ((W @ Hf) * W).double().sum())})
            del E
        del Hf
        if Hx is not None:          # asym error ||W X - Q X~||^2 / ||W X||^2 = (wHxw - 2 wCq + qHq) / wHxw
            parts = [[0.0, 0.0, 0.0] for _ in Ws]
            for k, S in enumerate((Hx, C, H)):
                S = S.to(dv)
                for j, (W, (Q, res)) in enumerate(zip(Ws, out)):
                    W64, Q64 = W.to(dv).double(), Q.to(dv).double()
                    A, B = (W64, W64) if k == 0 else (W64, Q64) if k == 1 else (Q64, Q64)
                    parts[j][k] = float(((A @ S) * B).sum())
                    del W64, Q64
                del S
            for j, (a, b, c) in enumerate(parts):
                metrics[j]["asym_err"] = (a - 2 * b + c) / a
        return out, metrics


def quantize_layer_group(mods, st, cfg, had, log, park=None):
    n = st["n"]
    H = st["H"].div_(n)                                   # in place: no extra copies of the (in, in) statistics
    C = st["C"].div_(n) if "C" in st else None
    D = (C - H) if C is not None else None                # dX' X~ / n
    Hx = st["Hx"].div_(n) if "Hx" in st else None
    nin = mods[0].in_features
    Hn = had.get(nin)
    Ws = []
    for m in mods:
        W = m.w_orig.detach().float()
        if Hn is not None:
            W = W @ Hn.to(W.device)
        Ws.append(W.cpu())
    proactive = park is not None and nin >= 8192 and _vram_gb() < 40 and park.possible()
    try:
        if proactive:        # 12288-wide GPTQ needs ~12 GB of fp64 workspace: make room up front if RAM allows
            park.out()
        out, metrics = _gptq_on_device(Ws, H, D, Hx, C, cfg)
    except torch.OutOfMemoryError:
        if qz.DEVICE == "cpu":
            raise
        torch.cuda.empty_cache()
        out = None
        if park is not None and not park.parked and park.possible():
            log(f"  CUDA OOM in GPTQ for {[m.name.split('.')[-1] for m in mods]} -> parking the model in CPU RAM "
                f"and retrying on the GPU")
            try:
                park.out()
                out, metrics = _gptq_on_device(Ws, H, D, Hx, C, cfg)
            except torch.OutOfMemoryError:
                out = None
                torch.cuda.empty_cache()
            finally:
                if not proactive:
                    park.back()
    finally:
        if proactive:
            park.back()
    if out is None:
        log(f"  CUDA OOM in GPTQ for {[m.name for m in mods]} -> this group on the CPU (slow)")
        old, grids = qz.DEVICE, qz._GRIDS
        qz.DEVICE = "cpu"
        qz._GRIDS = {k: (M.cpu(), t) for k, (M, t) in grids.items()}
        try:
            out, metrics = _gptq_on_device(Ws, H.cpu(), None if D is None else D.cpu(),
                                           None if Hx is None else Hx.cpu(), None if C is None else C.cpu(), cfg)
        finally:
            qz.DEVICE, qz._GRIDS = old, grids
            torch.cuda.empty_cache()
    results = []
    for m, (Q, res), met in zip(mods, out, metrics):
        dev = m.w_orig.device
        Qd = Q.to(dev).float()
        eff = Qd @ Hn.to(dev).T if Hn is not None else Qd
        m.w_q = eff.to(m.w_orig.dtype)
        m.had = {"n": nin, "seed": cfg.had_seed, "kind": had_kind(nin)} if Hn is not None else None
        results.append((m, Q, res, met))
    return results


class Parker:
    """Moves the text model's weights (and all w_q) to CPU RAM and back, to free the GPU for a big GPTQ."""

    def __init__(self, model, groups):
        self.tm, self.groups = text_model(model), groups
        self.dev = model_device(model)
        self.parked = False

    def _bytes(self):
        n = sum(p.numel() * p.element_size() for p in self.tm.parameters())
        return n + sum(m.w_q.numel() * m.w_q.element_size() for gl in self.groups.values() for _, ms in gl
                       for m in ms if m.w_q is not None)

    def possible(self):
        try:
            import psutil
            return psutil.virtual_memory().available > self._bytes() + 3 * 2 ** 30
        except ImportError:
            return False

    def _move(self, dev):
        self.tm.to(dev)
        for gl in self.groups.values():
            for _, ms in gl:
                for m in ms:
                    if m.w_q is not None:
                        m.w_q = m.w_q.to(dev)

    def out(self):
        self._move("cpu")
        self.parked = True
        torch.cuda.empty_cache()

    def back(self):
        if self.parked:
            self._move(self.dev)
            self.parked = False


# ------------------------------------------------------------------------------------------------ codes I/O
def codes_path(cfg, name):
    return os.path.join(cfg.out_dir, "codes", name + ".npz")


def save_codes(cfg, m, Q, res):
    os.makedirs(os.path.join(cfg.out_dir, "codes"), exist_ok=True)
    d = dict(codes=np.asarray(res["codes"], np.int8), theta=np.asarray(res["theta"], np.float16),
             types=np.asarray(res["types"], np.int8), grids=np.array(res["grids"]), group=cfg.group,
             had_down=m.had is not None, had=m.had is not None,
             had_n=m.had["n"] if m.had else 0, had_seed=m.had["seed"] if m.had else 0,
             had_kind=m.had["kind"] if m.had else "", hf_name=m.name,
             shape=np.array([m.out_features, m.in_features]))
    if cfg.save_w_eff:
        d["W_eff"] = np.asarray(Q.cpu().numpy(), np.float32).astype(np.float16)   # quantized basis (= Q(W Hn))
    tmp = codes_path(cfg, m.name) + ".tmp.npz"
    np.savez_compressed(tmp, **d)
    os.replace(tmp, codes_path(cfg, m.name))


def decode_codes(z, device="cpu"):
    """Effective weight in the quantized basis from codes/theta/types/grids (what an engine must compute)."""
    names = [str(x) for x in z["grids"]]
    group = int(z["group"])
    with torch.device(device):
        Ms = []
        K = max(qz._GRIDS[n][0].shape[0] for n in names)
        P = max(qz._GRIDS[n][0].shape[1] for n in names)
        for n in names:
            M = qz._GRIDS[n][0].to(device)
            if M.shape[0] < K:
                M = torch.cat([M, M[-1:].expand(K - M.shape[0], -1)], 0)
            M = torch.cat([M, torch.zeros(K, P - M.shape[1])], 1)
            Ms.append(M)
        Mall = torch.stack(Ms)                                             # (T,K,P)
        codes = torch.from_numpy(z["codes"].astype(np.int64)).to(device)
        theta = torch.from_numpy(z["theta"].astype(np.float32)).to(device)
        types = torch.from_numpy(z["types"].astype(np.int64)).to(device)
        rows, cols = codes.shape
        G = cols // group
        L = (Mall[types] * theta[:, :, None, :]).sum(-1)                   # (rows,G,K)
        q = torch.gather(L, 2, codes.view(rows, G, group))
        return q.reshape(rows, cols)


def load_layer_codes(cfg, gl, had):
    """Resume: set w_q of all matrices of a layer from saved codes. Returns True if all present."""
    mods = [m for _, ms in gl for m in ms]
    if not all(os.path.exists(codes_path(cfg, m.name)) for m in mods):
        return False
    for m in mods:
        z = np.load(codes_path(cfg, m.name))
        dev = m.w_orig.device
        Q = decode_codes(z, dev).float()
        Hn = had.get(m.in_features) if bool(z["had"]) else None
        m.w_q = (Q @ Hn.to(dev).T if Hn is not None else Q).to(m.w_orig.dtype)
        m.had = {"n": int(z["had_n"]), "seed": int(z["had_seed"]), "kind": str(z["had_kind"])} if Hn is not None else None
    return True


# ================================================================================================ conversion
def _progress_path(cfg):
    return os.path.join(cfg.out_dir, "progress.json")


def quantize_one_layer(model, groups, i, ids, mask, cfg, had, asym, parker, log, save=True, streams=None):
    """Statistics (2 passes per batch) + GPTAQ for every target of decoder layer i. Sets w_q; returns the record."""
    dev = model_device(model)
    tm = text_model(model)
    gl = groups[i]
    ti = time.time()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if streams is not None:
        streams.i = i
    st = layer_statistics(model, gl, ids, mask, cfg, had, asym, log, streams)
    t_stats = time.time() - ti
    if want_offload(cfg):
        for s_ in st.values():
            for k in ("H", "C", "Hx"):
                if k in s_:
                    s_[k] = s_[k].cpu()
        torch.cuda.empty_cache()
    rec = {"layer": i, "layer_type": tm.config.layer_types[i],
           "kv_shared": bool(getattr(tm.layers[i].self_attn, "is_kv_shared_layer", False)), "matrices": {}}
    for gname, mods in gl:
        for m, Q, res, met in quantize_layer_group(mods, st[gname], cfg, had, log, parker):
            r = {"shape": [m.out_features, m.in_features], **met,
                 "bpw": float(res.get("bpw", 16.0)), "had": m.had}
            if "frac4" in res:
                r["frac4"] = res["frac4"]
            rec["matrices"][m.name] = r
            if save and not cfg.no_quant:
                save_codes(cfg, m, Q, res)
        st[gname] = None
    del st
    gc.collect()
    if streams is not None:            # X~ <- quantized layer i (X was advanced during the statistics pass)
        ta = time.time()
        streams.advance(i, ("quant",))
        t_stats += time.time() - ta
    mats = rec["matrices"].values()
    rec["out_err"] = float(np.mean([v["out_err"] for v in mats]))
    if asym:
        rec["asym_err"] = float(np.mean([v["asym_err"] for v in mats]))
    rec["seconds"] = round(time.time() - ti, 1)
    rec["seconds_stats"] = round(t_stats, 1)
    if dev.type == "cuda":
        rec["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    return rec


def smoke_test(model, tok, cfg, log=print, n_wiki=2, n_chat=2, max_err=0.2):
    """Quick real-model check before the full run: inventory, orig==quant with nothing quantized, then quantize
    layers [0, 1, first KV-shared (= first double-wide MLP)] with 4 calibration sequences (layers in between stay
    original - fine for a smoke test).  Raises RuntimeError on FAIL; resets all w_q afterwards."""
    import copy
    dev = model_device(model)
    tm = text_model(model)
    groups = wrap_targets(model, log)
    param_report(model, groups, log)
    fails, t0 = [], time.time()

    def chk(name, ok, info=""):
        log(f"[{'PASS' if ok else 'FAIL'}] {name} {info}")
        if not ok:
            fails.append(name)

    # inventory
    inv = {}
    for i, gl in groups.items():
        kv = bool(getattr(tm.layers[i].self_attn, "is_kv_shared_layer", False))
        key = f"{tm.config.layer_types[i]}{'/kv-shared' if kv else ''}"
        names = tuple(m.name.split(".")[-1] + str(tuple(m.w_orig.shape)) for _, ms in gl for m in ms)
        inv.setdefault(key, {}).setdefault(names, []).append(i)
    for key, d in inv.items():
        for names, layers in d.items():
            log(f"  {key:30s} layers {layers}: {', '.join(names)}")
    complete = all({"q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"} <= {m.name.split(".")[-1] for _, ms in gl
                                                                                   for m in ms} and
                   (getattr(tm.layers[i].self_attn, "is_kv_shared_layer", False) or
                    {"k_proj", "v_proj"} <= {m.name.split(".")[-1] for _, ms in gl for m in ms})
                   for i, gl in groups.items())
    chk("all target linears found (q/o/gate/up/down everywhere, k/v in non-shared layers)", complete,
        f"{sum(len(ms) for gl in groups.values() for _, ms in gl)} matrices in {len(groups)} layers")
    for gl in groups.values():
        for _, ms in gl:
            for m in ms:
                m.w_q, m.had = None, None
    wt = wiki_tokens(tok, "test", 300000)
    ids_eval = torch.from_numpy(chunks_with_bos(wt, 2, cfg.seq_len, tok.bos_token_id))
    with torch.no_grad():
        STATE.mode = "orig"
        lo = model(input_ids=ids_eval.to(dev), use_cache=False, logits_to_keep=64).logits.float()
        STATE.mode = "quant"
        lq = model(input_ids=ids_eval.to(dev), use_cache=False, logits_to_keep=64).logits.float()
        STATE.mode = "orig"
    chk("logits finite (orig)", bool(torch.isfinite(lo).all()), f"dtype {tm.embed_tokens.weight.dtype}")
    chk("mode quant with 0 quantized layers == mode orig (exact)", torch.equal(lo, lq))
    # calibration: 2 wiki + 2 chat (short answers, separate cache)
    sc = copy.copy(cfg)
    sc.n_wiki, sc.n_chat, sc.chat_max_new = n_wiki, n_chat, 96
    sc.out_dir = os.path.join(cfg.out_dir, "smoke")
    os.makedirs(sc.out_dir, exist_ok=True)
    tt = time.time()
    calib = build_calibration(model, tok, sc, log)
    log(f"  smoke calibration built in {time.time() - tt:.0f}s; sample answer: "
        f"{get_chat_data(model, tok, sc, CHAT_PROMPTS[:n_chat], 'calib', sc.chat_temperature, lambda *a: None)[0]['answer'][:200]!r}")
    first_shared = next((i for i in groups if getattr(tm.layers[i].self_attn, "is_kv_shared_layer", False)), None)
    layers = sorted({0, 1} | ({first_shared} if first_shared is not None else set()))
    had = HadCache(cfg.had_seed, dev, cfg.had)
    asym = want_asym(cfg)
    parker = Parker(model, groups) if dev.type == "cuda" else None
    recs = []
    streams = Streams(model, calib[0], calib[1], sc, log) if sc.cache_streams else None
    for i in range(max(layers) + 1):
        if i not in layers:
            if streams is not None:
                streams.advance(i)
            continue
        rec = quantize_one_layer(model, groups, i, calib[0], calib[1], sc, had, asym, parker, log, save=False,
                                 streams=streams)
        recs.append(rec)
        log(f"  layer {i} [{rec['layer_type']}{' kv-shared' if rec['kv_shared'] else ''}] {rec['seconds']}s "
            f"(stats {rec['seconds_stats']}s) peak VRAM {rec.get('peak_vram_gb', 0)} GB  mean out.err "
            f"{rec['out_err']:.4f}" + (f" asym.err {rec['asym_err']:.4f}" if asym else ""))
        for n, v in rec["matrices"].items():
            log(f"     {n.split('layers.')[-1]:28s} {str(v['shape']):14s} out.err {v['out_err']:.4f}"
                + (f" asym {v['asym_err']:.4f}" if "asym_err" in v else "") + f"  bpw {v['bpw']:.3f}")
        # GPTAQ deliberately moves Q towards W* != W, so out.err (vs W) can exceed the asymmetric error it minimises;
        # judge by asym.err when it is measured (GPUs >= 20 GB), else by out.err
        key = "asym_err" if asym else "out_err"
        bad = {n: round(v[key], 4) for n, v in rec["matrices"].items() if not (np.isfinite(v[key]) and v[key] < max_err)}
        chk(f"layer {i}: all {key} finite and < {max_err}", not bad, str(bad) if bad else
            f"(worst {max(v[key] for v in rec['matrices'].values()):.4f})")
    with torch.no_grad():
        STATE.mode = "quant"
        lq = model(input_ids=ids_eval.to(dev), use_cache=False, logits_to_keep=64).logits.float()
        STATE.mode = "orig"
    chk("logits finite with quantized layers", bool(torch.isfinite(lq).all()))
    if dev.type == "cuda":
        log(f"  peak VRAM during smoke test {max(r.get('peak_vram_gb', 0) for r in recs):.1f} GB of {_vram_gb():.1f} GB")
    # rough time estimate: per-layer cost scales with sequences; GPTQ part independent of them
    n_full = len(calib_ids_count(cfg))
    L = len(groups)
    per_seq = [r["seconds_stats"] / len(calib[0]) / (1 if sc.cache_streams else r["layer"] + 1) for r in recs]
    unit = np.mean(per_seq) * n_full
    g_sh = [r["seconds"] - r["seconds_stats"] for r in recs if r["kv_shared"]]
    g_un = [r["seconds"] - r["seconds_stats"] for r in recs if not r["kv_shared"]]
    n_sh = sum(1 for i in groups if getattr(tm.layers[i].self_attn, "is_kv_shared_layer", False))
    est = unit * (L if sc.cache_streams else L * (L + 1) / 2) + np.mean(g_un) * (L - n_sh) + (np.mean(g_sh) if g_sh else np.mean(g_un)) * n_sh
    log(f"  rough full-conversion estimate: {est / 60:.0f} min (+ chat generation + evaluation)")
    for gl in groups.values():
        for _, ms in gl:
            for m in ms:
                m.w_q, m.had = None, None
    del streams
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    log(f"smoke test {'PASSED' if not fails else 'FAILED'} in {time.time() - t0:.0f}s")
    if fails:
        raise RuntimeError(f"SMOKE TEST FAILED: {fails}  -> do not run the full conversion; send this output back.")
    return recs


def calib_ids_count(cfg):
    return range(cfg.n_wiki + min(cfg.n_chat, len(CHAT_PROMPTS)))


def convert(model, tok, cfg, calib=None, log=print):
    """Sequential GPTAQ over all decoder layers. Returns the progress dict (per-layer stats)."""
    os.makedirs(cfg.out_dir, exist_ok=True)
    dev = model_device(model)
    groups = wrap_targets(model, log)
    prep_report = param_report(model, groups, log)
    had = HadCache(cfg.had_seed, dev, cfg.had)
    for n in sorted({ms[0].in_features for gl in groups.values() for _, ms in gl}):
        H = had.get(n)
        log(f"  in_features {n}: " + (f"Hadamard {had_kind(n)} (orthogonality verified)" if H is not None
                                      else "no Hadamard (size not 12*2^k / 2^k)" if cfg.had else "no Hadamard"))
    asym = want_asym(cfg)
    prog = {"recipe": cfg.recipe(), "layers": {}, "params": prep_report}
    pp = _progress_path(cfg)
    if os.path.exists(pp) and cfg.resume:
        with open(pp) as f:
            old = json.load(f)
        if old.get("recipe") != cfg.recipe():
            raise RuntimeError(f"{pp} was written with a different recipe:\n{old.get('recipe')}\nvs\n{cfg.recipe()}\n"
                               "Change OUT_DIR or set RESUME=False to start over.")
        prog["layers"] = old.get("layers", {})
    if calib is None:
        calib = build_calibration(model, tok, cfg, log)
    ids, mask = calib
    nl = len(groups) if cfg.n_layers is None else min(cfg.n_layers, len(groups))
    tm = text_model(model)
    t_start = time.time()
    done_time = 0.0
    n_this_session = 0
    parker = Parker(model, groups) if dev.type == "cuda" else None
    streams = Streams(model, ids, mask, cfg, log) if cfg.cache_streams else None
    for i in range(nl):
        gl = groups[i]
        if cfg.resume and str(i) in prog["layers"] and load_layer_codes(cfg, gl, had):
            if streams is not None:
                streams.advance(i)
            log(f"layer {i:2d}: resumed from saved codes")
            continue
        rec = quantize_one_layer(model, groups, i, ids, mask, cfg, had, asym, parker, log, streams=streams)
        t_stats = rec["seconds_stats"]
        prog["layers"][str(i)] = rec
        with open(pp + ".tmp", "w") as f:
            json.dump(prog, f, indent=1)
        os.replace(pp + ".tmp", pp)
        done_time += rec["seconds"]
        n_this_session += 1
        # later layers are bigger (double-wide MLP) -> ETA is a slight underestimate early on
        eta = done_time / n_this_session * (nl - i - 1)
        log(f"layer {i:2d} [{rec['layer_type'][:7]}{' kv-shared' if rec['kv_shared'] else ''}] "
            f"{rec['seconds']:6.1f}s (stats {t_stats:.0f}s)  out.err {rec['out_err']:.4f}"
            + (f"  asym.err {rec['asym_err']:.4f}" if asym else "")
            + (f"  peak VRAM {rec['peak_vram_gb']:.1f} GB" if "peak_vram_gb" in rec else "")
            + f"  | elapsed {(time.time() - t_start) / 60:.1f} min, ETA {eta / 60:.1f} min")
    numel = bits = 0.0
    for rec in prog["layers"].values():
        for v in rec["matrices"].values():
            k = v["shape"][0] * v["shape"][1]
            numel += k
            bits += k * v["bpw"]
    prog["bpw_linear"] = bits / max(numel, 1)
    prog["seconds_total"] = round(time.time() - t_start)
    with open(pp, "w") as f:
        json.dump(prog, f, indent=1)
    log(f"conversion done: {len(prog['layers'])} layers, mean bpw (linears) {prog['bpw_linear']:.3f}, "
        f"{prog['seconds_total'] / 60:.1f} min")
    return prog


def no_quant_copy(model):
    """Debug: w_q = w_orig for all targets (mode quant must give identical logits)."""
    groups = wrap_targets(model)
    for gl in groups.values():
        for _, ms in gl:
            for m in ms:
                m.w_q = m.w_orig.detach().clone()


# ================================================================================================ evaluation
@torch.no_grad()
def _logprobs_at(logits, targets):
    lp = torch.log_softmax(logits.float(), -1)
    return lp.gather(-1, targets[..., None]).squeeze(-1)


@torch.no_grad()
def ppl_wiki(model, chunks, mode, batch=2):
    """llama-perplexity style: positions T/2..T-2 predict T/2+1..T-1."""
    STATE.mode = mode
    dev = model_device(model)
    T = chunks.shape[1]
    first = T // 2
    nll, cnt = 0.0, 0
    for b in range(0, len(chunks), batch):
        x = chunks[b:b + batch].to(dev)
        lg = model(input_ids=x, use_cache=False, logits_to_keep=T - first).logits       # positions first..T-1
        if not bool(torch.isfinite(lg).all()):
            raise FloatingPointError(STOP_HINT.format(dtype=lg.dtype))
        lp = _logprobs_at(lg[:, :-1], x[:, first + 1:])
        nll -= float(lp.double().sum())
        cnt += lp.numel()
        del lg, lp
    STATE.mode = "orig"
    return math.exp(nll / cnt)


@torch.no_grad()
def ppl_chat(model, items, mode, T=1024):
    """PPL of the given answers (answer tokens only) under `mode`."""
    STATE.mode = mode
    dev = model_device(model)
    nll, cnt = 0.0, 0
    for it in items:
        s = (it["prompt_ids"] + it["gen_ids"])[:T]
        p = len(it["prompt_ids"])
        if len(s) <= p:
            continue
        x = torch.tensor([s], device=dev)
        lg = model(input_ids=x, use_cache=False).logits[0]
        if not bool(torch.isfinite(lg).all()):
            raise FloatingPointError(STOP_HINT.format(dtype=lg.dtype))
        lp = _logprobs_at(lg[p - 1:-1], x[0, p:])
        nll -= float(lp.double().sum())
        cnt += lp.numel()
    STATE.mode = "orig"
    return math.exp(nll / max(cnt, 1))


def evaluate(model, tok, cfg, log=print, chunks=None, side_by_side=True):
    res = {}
    if chunks is None:
        wt = wiki_tokens(tok, "test")
        chunks = torch.from_numpy(chunks_with_bos(wt, cfg.eval_chunks, cfg.seq_len, tok.bos_token_id))
    for mode in ("orig", "quant"):
        t0 = time.time()
        res[f"ppl_wiki_{mode}"] = ppl_wiki(model, chunks, mode, cfg.eval_batch)
        log(f"wikitext-2 test PPL ({len(chunks)}x{chunks.shape[1]})  {mode:5s}: {res[f'ppl_wiki_{mode}']:.3f}"
            f"   ({time.time() - t0:.0f}s)")
    held = get_chat_data(model, tok, cfg, HELDOUT_PROMPTS[:cfg.n_heldout], "heldout", cfg.chat_temperature, log)
    for mode in ("orig", "quant"):
        res[f"ppl_chat_{mode}"] = ppl_chat(model, held, mode)
        log(f"chat PPL (original model's answers to {len(held)} held-out prompts)  {mode:5s}: "
            f"{res[f'ppl_chat_{mode}']:.3f}")
    if side_by_side:
        samples = []
        outs = {}
        for mode in ("orig", "quant"):
            STATE.mode = mode
            outs[mode] = generate(model, tok, EVAL_PROMPTS, cfg.eval_max_new, None, len(EVAL_PROMPTS), log=lambda *a: None)
        STATE.mode = "orig"
        for k, p in enumerate(EVAL_PROMPTS):
            o, q = outs["orig"][k]["answer"], outs["quant"][k]["answer"]
            samples.append({"prompt": p, "orig": o, "quant": q})
            log("=" * 100 + f"\nPROMPT: {p}\n--- original ---\n{o}\n--- ternary ---\n{q}")
        res["chat_samples"] = samples
    return res


def write_manifest(model, cfg, prog, ev, extra=None, log=print):
    import transformers
    tm = text_model(model)
    m = {"model_id": cfg.model_id, "transformers_version": transformers.__version__, "torch_version": torch.__version__,
         "recipe": cfg.recipe(), "settings": asdict(cfg), "dtype": str(tm.embed_tokens.weight.dtype),
         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
         "not_quantized": ["embed_tokens (tied lm_head)", "embed_tokens_per_layer (PLE table)",
                           "per_layer_model_projection", "layers.*.per_layer_input_gate",
                           "layers.*.per_layer_projection", "all norms", "vision/audio towers (not used: text-only conversion)"],
         "codes_format": "codes/<hf_name>.npz: codes int8 (rows, cols) level index; theta fp16 (rows, G, P); "
                         "types int8 (rows, G) index into grids; grids; group; had/had_n/had_seed/had_kind: weight "
                         "is quantized in the basis W*Hn, runtime computes x*Hn (Hn = (Paley12 kron Sylvester or "
                         "Sylvester) * diag(rng(seed) signs) / sqrt(n)); effective weight = Q*Hn^T",
         "bpw_linear": prog.get("bpw_linear"), "params": prog.get("params"), "layers": prog.get("layers"),
         "eval": ev}
    if extra:
        m.update(extra)
    p = os.path.join(cfg.out_dir, "manifest.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)
    log(f"manifest written: {p}")
    return p


def save_fakequant(model, cfg, log=print):
    from safetensors.torch import save_file
    groups = wrap_targets(model)
    d = {m.name + ".weight": m.w_q.detach().cpu().contiguous() for gl in groups.values() for _, ms in gl for m in ms
         if m.w_q is not None}
    p = os.path.join(cfg.out_dir, "fakequant_linears.safetensors")
    save_file(d, p)
    log(f"fake-quant linears ({len(d)} tensors) -> {p}")
    return p


def load_fakequant(model, path):
    """Put saved fake-quant weights into w_q (load the original model first, then call this)."""
    from safetensors.torch import load_file
    groups = wrap_targets(model)
    d = load_file(path)
    for gl in groups.values():
        for _, ms in gl:
            for m in ms:
                k = m.name + ".weight"
                if k in d:
                    m.w_q = d[k].to(m.w_orig.device, m.w_orig.dtype)
