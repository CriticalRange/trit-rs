"""EmbeddingGemma 2 text model -> .trit (arch "eg2-text"): 4-bit linears (q4_0, Hadamard basis), ternary token table.

    python converter/eg2/export.py          # writes models/embeddinggemma-2-text.trit + runs/eg2/engine_*.

Linears are GPTQ-calibrated layer by layer as W T with T = H_n / sqrt(n) over the whole input width, which is what
the engine's online Hadamard (signs all +1) computes: (x T)(W T)^T = x W^T.
"""
import os
import sys
import time

os.environ["TRIT_DEVICE"] = "cuda"
sys.path.insert(0, "converter/pipeline")
sys.path.insert(0, "converter/eg2")

import numpy as np
import torch

import quantizers as qz
import quantize as q
from eval import OUT, load, testset
from export_trit import Writer

PATH = "models/embeddinggemma-2-text.trit"


def u16(a):
    return np.asarray(a, np.float32).astype(np.float16).view(np.uint16)


def table_arrays(W):
    """Ternary rows: per 64 weights 13 bytes of base-3 digits (5 per byte) + one fp16 scale."""
    codes, theta = [], []
    for i in range(0, len(W), 8192):
        g = W[i:i + 8192].reshape(-1, 64)
        a = np.abs(g).max(1)
        t = (np.sign(g) + 1).astype(np.uint8)
        t = np.concatenate([t, np.zeros((len(t), 1), np.uint8)], 1).reshape(len(t), 13, 5)
        codes.append((t * np.array([1, 3, 9, 27, 81], np.uint8)).sum(2).astype(np.uint8))
        theta.append(u16(a))
    return {"codes_t5": np.concatenate(codes), "theta": np.concatenate(theta)}


def q4_arrays(r):
    u = r["codes"].astype(np.uint8).reshape(-1, 32)
    qs = u[:, :16] | (u[:, 16:] << 4)
    d = np.repeat(r["theta"][..., 0].reshape(-1), 2)
    return {"qs": qs.reshape(-1), "d": u16(d)}


if __name__ == "__main__":
    t0 = time.time()
    proc, model = load()
    tok, lm = proc.tokenizer, model.language_model
    emb = lm.embed_tokens.weight
    E = q.table(emb.detach().float().cpu().numpy(), "sym")
    q.put(emb, E)
    w = Writer(PATH)
    w.add("embed", {"type": "tern_rows", "shape": list(E.shape)}, table_arrays(E))
    print(f"table {time.time() - t0:.0f}s", flush=True)

    xs = [tok(t, return_tensors="pt", truncation=True, max_length=q.MAX_LEN).to("cuda") for t in q.calib_texts()]
    for k, (linears, last) in enumerate(q.text_stages(lm)):
        H = q.hessians(xs, lm, linears, last)
        for n, m in linears.items():
            W = m.weight.detach().float().cpu().numpy()
            T = q.hadamard(W.shape[1])
            r = qz.gptq(W @ T, T @ H[n] @ T, group=64, grid="q4")
            d = r["theta"][..., 0]
            assert np.abs(r["W"] - (d[..., None] * (r["codes"].reshape(*d.shape, 64) - 8.0)).reshape(W.shape)).max() < 1e-5
            w.add(n, {"type": "q4_0", "shape": list(W.shape)}, q4_arrays(r))
            q.put(m.weight, r["W"] @ T)
        print(f"  stage {k + 1} {time.time() - t0:.0f}s", flush=True)

    sd = lm.state_dict()
    for n, v in sd.items():
        if n.endswith("norm.weight"):
            a = v.float().cpu().numpy()
            w.add(n[:-7], {"type": "f32", "shape": list(a.shape)}, {"data": a})
    cfg = lm.config
    scal = [float(l.layer_scalar) for l in lm.layers]
    w.close({"format": "trit", "version": 2, "arch": "eg2-text", "config": {
        "n_layer": cfg.num_hidden_layers, "d_model": cfg.hidden_size, "n_head": cfg.num_attention_heads,
        "vocab": cfg.vocab_size, "ple_dim": cfg.hidden_size_per_layer_input, "embedding_dim": cfg.embedding_dim,
        "layer_types": list(cfg.layer_types),
        "layer_head_dim": [l.self_attn.head_dim for l in lm.layers],
        "layer_n_head_kv": [l.self_attn.k_proj.out_features // l.self_attn.head_dim for l in lm.layers],
        "layer_scalar": scal, "sliding_window": cfg.sliding_window, "rms_eps": cfg.rms_norm_eps,
        "embed_scale": float(torch.tensor(cfg.hidden_size ** 0.5, dtype=torch.bfloat16)),
        "theta_sliding": cfg.rope_parameters["sliding_attention"]["rope_theta"],
        "theta_full": cfg.rope_parameters["full_attention"]["rope_theta"]}})
    print(f"wrote {PATH}: {os.path.getsize(PATH) / 1e6:.1f} MB", flush=True)

    # engine inputs + reference: token ids of the text eval set (queries then documents), torch fake-quant embeddings
    qs, ds = testset()["text"]
    ids = [tok(t)["input_ids"] for t in qs + ds]
    open(f"{OUT}/engine_tokens.txt", "w").write("".join(" ".join(map(str, i)) + "\n" for i in ids))
    ref = []
    for i in ids:
        with torch.inference_mode():
            h = lm(input_ids=torch.tensor([i], device="cuda")).last_hidden_state.float()[0]
        ref.append(torch.nn.functional.normalize(h.mean(0), dim=0).cpu().numpy())
    np.stack(ref).astype(np.float32).tofile(f"{OUT}/engine_ref.f32")
    print(f"done {time.time() - t0:.0f}s", flush=True)
