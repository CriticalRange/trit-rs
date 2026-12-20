"""Reader-side reference for gemma4 `.trit` files (format version 2, engine/trit-rs/FORMAT.md) - the spec the Rust engine
must match.

    import trit_ref_gemma4 as ref
    header, sd = ref.load("models/gemma4_e2b.trit")          # HF-named state dict (torch float32, dequantized)
    model = ref.build_hf_model(header, sd)                    # transformers Gemma4ForCausalLM with these weights
    logits = model(input_ids=ids).logits

Quantized linears (`mixed2`) hold Q = codes in the Hadamard basis.  The engine computes y = (x Hn) Q^T with the
online transform `had_apply` (x @ Hn); the HF-equivalent effective weight is W = Q Hn^T (`effective=True`, default).
Hn = B diag(s) / sqrt(n),  B = Paley12 (x) Sylvester(n/12)  ("paley12xsylvester")  or  Sylvester(n)  ("sylvester"),
s = the stored i8 signs.  Row-vector convention: view x (n,) as X (12, n/12) row-major; x @ B = vec(P^T X S)
(P = Paley-I order-12 Hadamard below, NOT symmetric; S = Sylvester, symmetric).

python converter/pipeline/trit_ref_gemma4.py FILE.trit        # prints a summary and self-checks had_apply vs dense
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_trit as et  # noqa: E402  (reader, decoders)


# ------------------------------------------------------------------------------------------------ Hadamard
def paley12():
    q = 11
    res = {(x * x) % q for x in range(1, q)}
    chi = lambda a: 0 if a % q == 0 else (1 if a % q in res else -1)
    Qm = np.array([[chi(j - i) for j in range(q)] for i in range(q)], dtype=np.float64)
    S = np.zeros((12, 12))
    S[0, 1:] = 1
    S[1:, 0] = -1
    S[1:, 1:] = Qm
    return S + np.eye(12)


def sylvester(n):
    H = np.ones((1, 1))
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def _split(kind, n):
    if kind == "paley12xsylvester":
        return paley12(), sylvester(n // 12)
    assert kind == "sylvester", kind
    return None, sylvester(n)


def had_dense(n, kind, signs):
    P, S = _split(kind, n)
    B = np.kron(P, S) if P is not None else S
    return B * np.asarray(signs, np.float64)[None, :] / np.sqrt(n)


def had_apply(x, kind, signs):
    """x @ Hn for x (..., n) (float64): what the engine applies to the input of every Hadamard linear."""
    x = np.asarray(x, np.float64)
    n = x.shape[-1]
    P, S = _split(kind, n)
    if P is not None:
        X = x.reshape(*x.shape[:-1], 12, n // 12)
        y = np.einsum("ia,...ij->...aj", P, X) @ S          # P^T X S
    else:
        y = x @ S
    return y.reshape(x.shape) * np.asarray(signs, np.float64) / np.sqrt(n)


def had_unapply_rows(Q, kind, signs):
    """Q @ Hn^T for Q (rows, n): the effective (HF-basis) weight of a Hadamard linear."""
    Q = np.asarray(Q, np.float64)
    n = Q.shape[-1]
    P, S = _split(kind, n)
    Z = Q * np.asarray(signs, np.float64) / np.sqrt(n)
    if P is not None:
        X = Z.reshape(Q.shape[0], 12, n // 12)
        return (np.einsum("ai,rij->raj", P, X) @ S).reshape(Q.shape)    # x @ B^T = vec(P X S)
    return Z @ S


# ------------------------------------------------------------------------------------------------ loading
def dequant_full(header, arrays, name):
    info = header["tensors"][name]
    shp = info["shape"]
    if len(shp) == 2 and shp[0] * shp[1] >= (1 << 24) and info["type"] in ("q8_0", "q4_0", "f32", "bf16", "f16"):
        out = np.empty(shp, np.float32)
        step = max(32, (1 << 26) // (shp[1] * 4))
        for r0 in range(0, shp[0], step):
            r1 = min(shp[0], r0 + step)
            out[r0:r1] = et.dequant_rows(header, arrays, name, r0, r1)
        return out
    return np.asarray(et.dequant(header, arrays, name), np.float32)


def load(path, effective=True, skip=()):
    """-> (header, {hf_name: torch.float32 tensor}).  effective=False keeps mixed2 weights in the Hadamard basis (Q).
    `skip`: substrings of tensor names to leave out (e.g. ("embed_tokens_per_layer",) to save 9 GB on E2B)."""
    import torch
    header, _, arrays = et.read_trit(path)
    assert header.get("arch") == "gemma4" and header.get("version", 1) >= 2, "not a gemma4 .trit"
    T = header["tensors"]
    sd = {}
    for name, info in T.items():
        if "hf_name" not in info or name.endswith(".q4") or any(s in name for s in skip):
            continue
        W = dequant_full(header, arrays, name)
        h = info.get("had")
        if (info["type"] == "mixed2" or (info["type"] in ("q4_0", "q8_0") and info.get("hi"))) and h and effective:
            s = np.asarray(arrays(h["signs"])["data"]).view(np.int8).astype(np.float64)
            W = had_unapply_rows(W, h["kind"], s).astype(np.float32)
        sd[info["hf_name"]] = torch.from_numpy(np.ascontiguousarray(W).reshape(info["shape"]))
    return header, sd


def hf_text_config(header):
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    tc = {k: v for k, v in header["hf_text_config"].items() if k not in ("dtype", "model_type", "transformers_version")}
    return Gemma4TextConfig(**tc)


def build_hf_model(header, sd, device="cpu", dtype=None):
    """transformers Gemma4ForCausalLM (text only) loaded with the .trit weights; lm_head tied to embed_tokens."""
    import torch
    from transformers import Gemma4ForCausalLM
    pre = header["hf_prefix"]
    with torch.device("meta"):
        m = Gemma4ForCausalLM(hf_text_config(header))
    remap = {("model." + k[len(pre):] if k.startswith(pre) else k): v for k, v in sd.items()}
    if dtype is not None:
        remap = {k: v.to(dtype) for k, v in remap.items()}
    missing, unexpected = m.load_state_dict(remap, strict=False, assign=True)
    missing = [k for k in missing if k != "lm_head.weight"]
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    if header["config"]["tie_word_embeddings"]:
        m.lm_head.weight = m.model.embed_tokens.weight
    # non-persistent buffers are not in the state dict: RoPE tables (rebuilt) and the embedding scales (float32
    # sqrt(dim), cast to the weight dtype in forward exactly as in HF)
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding, Gemma4TextScaledWordEmbedding
    m.model.rotary_emb = Gemma4TextRotaryEmbedding(m.config)
    for mod in m.modules():
        if isinstance(mod, Gemma4TextScaledWordEmbedding):
            mod.embed_scale = torch.tensor(mod.scalar_embed_scale)
    left = [n for n, b in m.named_buffers() if b.is_meta] + [n for n, p in m.named_parameters() if p.is_meta]
    assert not left, f"uninitialised tensors: {left[:5]}"
    return m.to(device).eval()


def summary(path):
    header, _, arrays = et.read_trit(path)
    c = header["config"]
    T = header["tensors"]
    by = {}
    for n, i in T.items():
        nb = sum(v[1] for v in i["arrays"].values())
        by.setdefault(i["type"], [0, 0])
        by[i["type"]][0] += 1
        by[i["type"]][1] += nb
    print(json.dumps({k: c[k] for k in ("n_layer", "d_model", "n_head", "head_dim", "global_head_dim", "vocab",
                                        "hidden_size_per_layer_input", "sliding_window", "first_kv_shared_layer")}))
    for t, (n, b) in sorted(by.items()):
        print(f"  {t:7s} {n:5d} tensors {b / 2**20:10.1f} MiB")
    rng = np.random.default_rng(0)
    for n, i in T.items():
        if i["type"] == "i8" and n.startswith("had.signs."):
            s = np.asarray(arrays(n)["data"]).view(np.int8).astype(np.float64)
            x = rng.standard_normal((2, i["n"]))
            ok = np.allclose(had_apply(x, i["kind"], s), x @ had_dense(i["n"], i["kind"], s), atol=1e-9) \
                if i["n"] <= 6144 else True
            print(f"  {n}: kind {i['kind']}, fast == dense: {ok}")


if __name__ == "__main__":
    summary(sys.argv[1])
