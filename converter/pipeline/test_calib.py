"""Tests for calib.py.

  python converter/pipeline/test_calib.py            fast synthetic tests (tiny random Qwen3)
  python converter/pipeline/test_calib.py --full     + real-model PPL check vs llama.cpp (4 chunks, ref 15.5146)
                                                   + sanity checks on calib/orig Hessians if present
"""
import os, sys, tempfile
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib

LLAMA_PPL_4CHUNKS = 15.5146  # llama-perplexity -c 512 --chunks 4 -ngl 0 on the BF16 GGUF


def tiny_model(seed=0, L=2, D=64, H=4, KV=2, hd=16, FF=96, V=101):
    rng = np.random.default_rng(seed)
    cfg = dict(arch="qwen3", n_layer=L, d_model=D, d_ff=FF, n_head=H, n_kv_head=KV, head_dim=hd,
               eps=1e-6, rope_base=1e6, add_bos=False, bos_id=None, vocab=V)
    r = lambda *s: (rng.standard_normal(s) / np.sqrt(s[-1])).astype(np.float32)
    n = lambda k: (1 + 0.3 * rng.standard_normal(k)).astype(np.float32)
    w = {"token_embd.weight": rng.standard_normal((V, D)).astype(np.float32), "output_norm.weight": n(D)}
    for i in range(L):
        p = f"blk.{i}."
        w.update({p + "attn_norm.weight": n(D), p + "ffn_norm.weight": n(D),
                  p + "attn_q.weight": r(H * hd, D), p + "attn_k.weight": r(KV * hd, D),
                  p + "attn_v.weight": r(KV * hd, D), p + "attn_output.weight": r(D, H * hd),
                  p + "attn_q_norm.weight": n(hd), p + "attn_k_norm.weight": n(hd),
                  p + "ffn_gate.weight": r(FF, D), p + "ffn_up.weight": r(FF, D), p + "ffn_down.weight": r(D, FF)})
    return cfg, w


def reference_logits(w, cfg, ids):
    """Independent naive numpy-ish reference (explicit loops over heads, explicit mask)."""
    x = torch.from_numpy(w["token_embd.weight"])[torch.as_tensor(ids)].double()
    T = x.shape[0]; H, KV, hd = cfg["n_head"], cfg["n_kv_head"], cfg["head_dim"]
    g = lambda k: torch.from_numpy(w[k]).double()
    rms = lambda v, s: v / torch.sqrt((v * v).mean(-1, keepdim=True) + cfg["eps"]) * s
    pos = torch.arange(T, dtype=torch.float64)
    inv = cfg["rope_base"] ** (-torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    ang = pos[:, None] * inv[None]
    def rope(v):  # NEOX: pairs (j, j+hd/2)
        a, b = v[:, :hd // 2], v[:, hd // 2:]
        return torch.cat([a * ang.cos() - b * ang.sin(), b * ang.cos() + a * ang.sin()], 1)
    mask = torch.triu(torch.full((T, T), -1e30, dtype=torch.float64), 1)
    for i in range(cfg["n_layer"]):
        p = f"blk.{i}."
        h = rms(x, g(p + "attn_norm.weight"))
        q, k, v = h @ g(p + "attn_q.weight").T, h @ g(p + "attn_k.weight").T, h @ g(p + "attn_v.weight").T
        outs = []
        for hh in range(H):
            kv = hh // (H // KV)
            qh = rope(rms(q[:, hh * hd:(hh + 1) * hd], g(p + "attn_q_norm.weight")))
            kh = rope(rms(k[:, kv * hd:(kv + 1) * hd], g(p + "attn_k_norm.weight")))
            s = qh @ kh.T / np.sqrt(hd) + mask
            outs.append(torch.softmax(s, -1) @ v[:, kv * hd:(kv + 1) * hd])
        x = x + torch.cat(outs, 1) @ g(p + "attn_output.weight").T
        h = rms(x, g(p + "ffn_norm.weight"))
        x = x + (torch.nn.functional.silu(h @ g(p + "ffn_gate.weight").T) * (h @ g(p + "ffn_up.weight").T)) @ g(p + "ffn_down.weight").T
    x = rms(x, g("output_norm.weight"))
    head = g("output.weight") if "output.weight" in w else g("token_embd.weight")
    return x @ head.T


def test_forward_matches_reference():
    cfg, w = tiny_model()
    ids = np.random.default_rng(1).integers(0, cfg["vocab"], 40)
    a = calib.forward_logits(w, cfg, ids[None])[0].double()
    b = reference_logits(w, cfg, ids)
    err = float((a - b).abs().max() / b.abs().max())
    assert err < 1e-4, err
    print("forward vs reference: rel max err", err)


def test_untied_head_used():
    cfg, w = tiny_model()
    ids = np.arange(20)[None] % cfg["vocab"]
    w2 = dict(w); w2["output.weight"] = w["token_embd.weight"].copy()
    assert torch.allclose(calib.forward_logits(w, cfg, ids), calib.forward_logits(w2, cfg, ids), atol=1e-5)
    w2["output.weight"] = -w["token_embd.weight"]
    assert torch.allclose(calib.forward_logits(w, cfg, ids), -calib.forward_logits(w2, cfg, ids), atol=1e-4)
    print("untied output.weight honoured")


def test_hessians():
    cfg, w = tiny_model()
    ids = np.random.default_rng(2).integers(0, cfg["vocab"], 6 * 32)
    with tempfile.TemporaryDirectory() as d:
        meta = calib.collect_hessians(w, cfg, ids, d, n_seq=6, seq_len=32, batch=4, verbose=False)
        assert meta["n_tokens"] == 192
        # brute-force: capture inputs of layer 1 via explicit forward
        toks = torch.as_tensor(ids.reshape(6, 32))
        x = torch.from_numpy(w["token_embd.weight"])[toks]
        cos, sin = calib._rope_cache(cfg, 32)
        caps = {}
        for i in range(cfg["n_layer"]):
            hooks = {n: (lambda n: lambda t: caps.setdefault((i, n), []).append(t.reshape(-1, t.shape[-1]).clone()))(n)
                     for n in calib.HESS_NAMES}
            x = calib._block(calib._Layer(w, cfg, i), cfg, x, cos, sin, hooks)
        for (i, n), xs in caps.items():
            X = torch.cat(xs).double()
            Href = (X.T @ X / X.shape[0]).numpy()
            Hm = np.load(os.path.join(d, f"blk{i}_{n}.npy"))
            assert Hm.dtype == np.float32 and Hm.shape == Href.shape
            assert np.abs(Hm - Href).max() / np.abs(Href).max() < 1e-5, (i, n)
            assert np.allclose(Hm, Hm.T, atol=1e-6 * np.abs(Hm).max())
        assert caps[(0, "H_down_in")][0].shape[1] == cfg["d_ff"]
    print("hessians match brute force")


def test_perplexity_scoring():
    cfg, w = tiny_model()
    ids = np.random.default_rng(3).integers(0, cfg["vocab"], 3 * 16 + 5)
    p = calib.perplexity(w, cfg, ids, n_ctx=16, batch=2, verbose=False)
    nll = []
    for c in range(3):
        t = ids[c * 16:(c + 1) * 16]
        lg = torch.log_softmax(reference_logits(w, cfg, t), -1)
        nll += [-float(lg[j, t[j + 1]]) for j in range(8, 15)]
    ref = float(np.exp(np.mean(nll)))
    assert abs(p - ref) / ref < 1e-4, (p, ref)
    print("perplexity scoring ok", p, ref)


def test_full():
    cfg, w = calib.load_gguf("models/Qwen3-1.7B-BF16.gguf")
    assert (cfg["n_layer"], cfg["d_model"], cfg["n_head"], cfg["n_kv_head"], cfg["head_dim"]) == (28, 2048, 16, 8, 128)
    p = calib.perplexity(w, cfg, np.load("calib/test_ids.npy"), n_chunks=4)
    rel = abs(p - LLAMA_PPL_4CHUNKS) / LLAMA_PPL_4CHUNKS
    print(f"PPL 4 chunks: ours {p:.4f} llama.cpp {LLAMA_PPL_4CHUNKS} rel diff {rel:.4%}")
    assert rel < 0.005
    if os.path.exists("calib/orig/meta.json"):
        for n in calib.HESS_NAMES:
            Hm = np.load(f"calib/orig/blk0_{n}.npy").astype(np.float64)
            ev = np.linalg.eigvalsh((Hm + Hm.T) / 2)
            print(f"blk0 {n}: asym {np.abs(Hm - Hm.T).max():.2e} diag mean {np.diag(Hm).mean():.4g} "
                  f"eig min {ev[0]:.3g} max {ev[-1]:.3g}")
            assert ev[0] > -1e-4 * ev[-1]


if __name__ == "__main__":
    test_forward_matches_reference()
    test_untied_head_used()
    test_hessians()
    test_perplexity_scoring()
    if "--full" in sys.argv:
        test_full()
    print("ALL OK")
