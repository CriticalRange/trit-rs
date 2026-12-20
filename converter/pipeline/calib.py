"""Torch (CPU, float32) Qwen3 forward from a weights dict + llama.cpp-compatible perplexity + Hessian collection.

API
  load_gguf(path) -> (cfg, weights)          cfg: dict from qwen3.* metadata; weights: dict[str, np.float32 array]
  perplexity(weights, cfg, ids, n_ctx=512, n_chunks=None, batch=4) -> float
        llama-perplexity scoring: consecutive non-overlapping n_ctx chunks, no BOS (Qwen3 add_bos_token=False),
        score only predictions of tokens n_ctx/2+1 .. n_ctx-1 of each chunk from logits at n_ctx/2 .. n_ctx-2.
  collect_hessians(weights, cfg, ids, out_dir, n_seq=128, seq_len=512, batch=8) -> meta dict
        Layer-by-layer (GPTQ style): all n_seq hidden states are kept (n_seq*seq_len*d_model float32) and pushed
        through one block at a time, so only one layer's Hessians live in memory. Saves out_dir/blk{i}_{name}.npy
        (float32, H = X^T X / n_tokens, accumulated in float64) for name in H_attn_in, H_o_in, H_ffn_in, H_down_in,
        plus meta.json.

Weights layout (CONTRACT.md): GGUF tensor names, 2D arrays (out, in), y = x @ W.T. Works on rotated weights
(norm weights 1, explicit output.weight) as well as the original tied model.

CLI: python converter/pipeline/calib.py --model models/Qwen3-1.7B-BF16.gguf --out calib/orig --n-seq 128
     [--ppl-chunks 4]   (also prints PPL on calib/test_ids.npy)
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HESS_NAMES = ("H_attn_in", "H_o_in", "H_ffn_in", "H_down_in")


# ---------------------------------------------------------------- loading
def _bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def load_gguf(path):
    """Private BF16/F32/F16 GGUF loader -> (cfg, weights float32)."""
    from gguf import GGUFReader
    r = GGUFReader(path)

    def field(k, default=None):
        f = r.fields.get(k)
        if f is None:
            return default
        return f.contents()

    arch = field("general.architecture", "qwen3")
    p = arch + "."
    cfg = dict(
        arch=arch,
        n_layer=int(field(p + "block_count")),
        d_model=int(field(p + "embedding_length")),
        d_ff=int(field(p + "feed_forward_length")),
        n_head=int(field(p + "attention.head_count")),
        n_kv_head=int(field(p + "attention.head_count_kv")),
        head_dim=int(field(p + "attention.key_length", 0) or 0),
        eps=float(field(p + "attention.layer_norm_rms_epsilon", 1e-6)),
        rope_base=float(field(p + "rope.freq_base", 1e6)),
        add_bos=bool(field("tokenizer.ggml.add_bos_token", False)),
        bos_id=field("tokenizer.ggml.bos_token_id", None),
    )
    if not cfg["head_dim"]:
        cfg["head_dim"] = cfg["d_model"] // cfg["n_head"]
    weights = {}
    for t in r.tensors:
        tt = t.tensor_type.name
        if tt == "BF16":
            a = _bf16_to_f32(np.asarray(t.data).view(np.uint16))
        elif tt == "F32":
            a = np.array(t.data, dtype=np.float32)
        elif tt == "F16":
            a = np.asarray(t.data).view(np.float16).astype(np.float32)
        else:
            raise ValueError(f"{t.name}: unsupported tensor type {tt}")
        shape = tuple(int(x) for x in reversed(t.shape.tolist()))  # numpy (out, in) order
        weights[t.name] = a.reshape(shape)
    cfg["vocab"] = weights["token_embd.weight"].shape[0]
    return cfg, weights


# ---------------------------------------------------------------- model pieces
def _T(w):
    t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
    return t


def _rms(x, w, eps):
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x if w is None else x * w


def _rope_cache(cfg, T):
    hd = cfg["head_dim"]
    inv = 1.0 / (cfg["rope_base"] ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    ang = torch.arange(T, dtype=torch.float64)[:, None] * inv[None, :]  # (T, hd/2)
    return torch.cos(ang).float(), torch.sin(ang).float()


def _rope_neox(x, cos, sin):
    # x: (B, H, T, hd); NEOX = rotate halves
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class _Layer:
    """Holds torch views of one block's weights."""

    def __init__(self, weights, cfg, i):
        g = lambda n: _T(weights[f"blk.{i}.{n}.weight"])
        self.attn_norm, self.ffn_norm = g("attn_norm"), g("ffn_norm")
        self.q, self.k, self.v, self.o = g("attn_q"), g("attn_k"), g("attn_v"), g("attn_output")
        self.q_norm, self.k_norm = g("attn_q_norm"), g("attn_k_norm")
        self.gate, self.up, self.down = g("ffn_gate"), g("ffn_up"), g("ffn_down")


def _block(L, cfg, x, cos, sin, hooks=None):
    """x: (B, T, D). hooks: dict name -> fn(2D input tensor) for Hessian accumulation."""
    B, T, D = x.shape
    H, KV, hd, eps = cfg["n_head"], cfg["n_kv_head"], cfg["head_dim"], cfg["eps"]
    h = _rms(x, L.attn_norm, eps)
    if hooks: hooks["H_attn_in"](h)
    q = (h @ L.q.T).view(B, T, H, hd)
    k = (h @ L.k.T).view(B, T, KV, hd)
    v = (h @ L.v.T).view(B, T, KV, hd)
    q = _rms(q, L.q_norm, eps).transpose(1, 2)
    k = _rms(k, L.k_norm, eps).transpose(1, 2)
    v = v.transpose(1, 2)
    q, k = _rope_neox(q, cos, sin), _rope_neox(k, cos, sin)
    rep = H // KV
    if rep > 1:  # q head h uses kv head h // rep (llama.cpp / HF convention)
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    a = a.transpose(1, 2).reshape(B, T, H * hd)
    if hooks: hooks["H_o_in"](a)
    x = x + a @ L.o.T
    h = _rms(x, L.ffn_norm, eps)
    if hooks: hooks["H_ffn_in"](h)
    m = F.silu(h @ L.gate.T) * (h @ L.up.T)
    if hooks: hooks["H_down_in"](m)
    return x + m @ L.down.T


def _head(weights):
    return _T(weights["output.weight"] if "output.weight" in weights else weights["token_embd.weight"])


@torch.no_grad()
def forward_logits(weights, cfg, ids, layers=None):
    """ids: (B, T) int array -> logits (B, T, V) float32 torch."""
    ids = torch.as_tensor(np.asarray(ids), dtype=torch.long)
    emb = _T(weights["token_embd.weight"])
    x = emb[ids]
    cos, sin = _rope_cache(cfg, ids.shape[1])
    if layers is None:
        layers = [_Layer(weights, cfg, i) for i in range(cfg["n_layer"])]
    for L in layers:
        x = _block(L, cfg, x, cos, sin)
    x = _rms(x, _T(weights["output_norm.weight"]), cfg["eps"])
    return x @ _head(weights).T


@torch.no_grad()
def perplexity(weights, cfg, ids, n_ctx=512, n_chunks=None, batch=4, verbose=True):
    ids = np.asarray(ids)
    total = len(ids) // n_ctx
    n_chunks = total if n_chunks is None else min(n_chunks, total)
    layers = [_Layer(weights, cfg, i) for i in range(cfg["n_layer"])]
    first = n_ctx // 2
    nll, cnt = 0.0, 0
    for c0 in range(0, n_chunks, batch):
        c1 = min(n_chunks, c0 + batch)
        toks = np.stack([ids[c * n_ctx:(c + 1) * n_ctx] for c in range(c0, c1)]).astype(np.int64)
        inp = toks.copy()
        if cfg.get("add_bos") and cfg.get("bos_id") is not None:
            inp[:, 0] = cfg["bos_id"]  # llama-perplexity replaces the first token with BOS
        logits = forward_logits(weights, cfg, inp, layers)[:, first:n_ctx - 1].double()
        tgt = torch.from_numpy(toks[:, first + 1:n_ctx])
        lp = torch.log_softmax(logits, -1).gather(-1, tgt[..., None])[..., 0]
        nll -= float(lp.sum()); cnt += lp.numel()
        if verbose:
            print(f"  chunks {c1}/{n_chunks}: ppl {np.exp(nll / cnt):.4f}", flush=True)
    return float(np.exp(nll / cnt))


# ---------------------------------------------------------------- Hessians
@torch.no_grad()
def collect_hessians(weights, cfg, ids, out_dir, n_seq=128, seq_len=512, batch=8, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    ids = np.asarray(ids)
    n_seq = min(n_seq, len(ids) // seq_len)
    toks = torch.from_numpy(ids[:n_seq * seq_len].astype(np.int64).reshape(n_seq, seq_len))
    t0 = time.time()
    emb = _T(weights["token_embd.weight"])
    X = emb[toks].contiguous()  # (n_seq, T, D) residual stream, updated in place layer by layer
    cos, sin = _rope_cache(cfg, seq_len)
    n_tokens = n_seq * seq_len
    timings = []
    for i in range(cfg["n_layer"]):
        ti = time.time()
        L = _Layer(weights, cfg, i)
        acc = {}

        def mk(name):
            def f(t):
                t2 = t.reshape(-1, t.shape[-1])
                g = (t2.T @ t2).double()  # float32 GEMM over one batch, float64 accumulation across batches
                if name in acc: acc[name] += g
                else: acc[name] = g
            return f

        hooks = {n: mk(n) for n in HESS_NAMES}
        for b0 in range(0, n_seq, batch):
            b1 = min(n_seq, b0 + batch)
            X[b0:b1] = _block(L, cfg, X[b0:b1], cos, sin, hooks)
        for n in HESS_NAMES:
            Hm = (acc[n] / n_tokens).float().numpy()
            np.save(os.path.join(out_dir, f"blk{i}_{n}.npy"), Hm)
        del acc, L
        timings.append(time.time() - ti)
        if verbose:
            print(f"  layer {i}: {timings[-1]:.1f}s (total {time.time() - t0:.0f}s)", flush=True)
    meta = dict(n_tokens=int(n_tokens), n_seq=int(n_seq), seq_len=int(seq_len), batch=int(batch),
                seconds_total=round(time.time() - t0, 1), seconds_per_layer=[round(t, 1) for t in timings],
                threads=torch.get_num_threads(), source="consecutive chunks from start of calib ids",
                names=list(HESS_NAMES))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-seq", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--train-ids", default="calib/train_ids.npy")
    ap.add_argument("--test-ids", default="calib/test_ids.npy")
    ap.add_argument("--ppl-chunks", type=int, default=0, help="also report PPL on N test chunks")
    a = ap.parse_args()
    t = time.time()
    cfg, w = load_gguf(a.model)
    print(f"loaded {a.model} in {time.time() - t:.0f}s: {cfg}", flush=True)
    if a.ppl_chunks:
        print("ppl", perplexity(w, cfg, np.load(a.test_ids), n_chunks=a.ppl_chunks))
    meta = collect_hessians(w, cfg, np.load(a.train_ids), a.out, n_seq=a.n_seq, seq_len=a.seq_len, batch=a.batch)
    print(json.dumps({k: v for k, v in meta.items() if k != "seconds_per_layer"}))


if __name__ == "__main__":
    main()
