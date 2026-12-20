"""Function-preserving randomized-Hadamard rotation (QuaRot/SpinQuant style) for Qwen3 weights dicts.

rotate(weights, cfg, seed=0, rotate_vo=True, inplace=False) -> new weights dict (float32)
  inplace=False: input dict is not modified. inplace=True: entries of `weights` are replaced as they are
  rotated (saves ~8 GB peak RAM on the full model) and the same dict is returned.

Conventions: 2D weights are (out, in), y = x @ W.T. Rotated residual x' = x Q, Q = H_d diag(s) / sqrt(d).
  1. RMSNorm weights are fused into the following linears (W <- W diag(g)) and set to 1:
     attn_norm -> attn_q/k/v, ffn_norm -> ffn_gate/up, output_norm -> output head.
  2. residual readers (attn_q/k/v, ffn_gate/up, output head): W <- W Q
     residual writers (attn_output, ffn_down):                W <- Q^T W
     token_embd: E <- E Q;  output.weight (untied) = (E_orig diag(g_out)) Q.
  3. rotate_vo: per-kv-head Hadamard Hk = H_hd diag(s_k)/sqrt(hd) on the value outputs:
     attn_v rows of kv head k <- Hk^T W ; attn_output columns of query head h <- W Hk, k = h // (n_head/n_head_kv).
  q_norm / k_norm and q/k head dims are untouched (RoPE + per-head norm are not rotation invariant).
"""
import numpy as np
from scipy.linalg import hadamard


def random_hadamard(n, rng):
    """Orthogonal Q = H_n diag(+-1) / sqrt(n) (float64)."""
    s = rng.choice([-1.0, 1.0], size=n)
    return hadamard(n).astype(np.float64) * s[None, :] / np.sqrt(n)


def _f64(a):
    return np.asarray(a, dtype=np.float64)


def rotate(weights, cfg, seed=0, rotate_vo=True, inplace=False):
    d = cfg["d_model"]
    hd = cfg["head_dim"]
    nh, nkv = cfg["n_head"], cfg["n_head_kv"]
    rng = np.random.default_rng(seed)
    Q = random_hadamard(d, rng)
    out = weights if inplace else dict(weights)

    def put(name, a):
        out[name] = np.ascontiguousarray(a, dtype=np.float32)

    E = _f64(weights["token_embd.weight"])
    g_out = _f64(weights["output_norm.weight"])
    head = _f64(weights["output.weight"]) if "output.weight" in weights else E
    put("output.weight", (head * g_out[None, :]) @ Q)
    put("token_embd.weight", E @ Q)
    del E, head
    put("output_norm.weight", np.ones(d))

    for i in range(cfg["n_layer"]):
        p = f"blk.{i}."
        ga = _f64(weights[p + "attn_norm.weight"])
        gf = _f64(weights[p + "ffn_norm.weight"])
        for n in ("attn_q", "attn_k"):
            put(p + n + ".weight", (_f64(weights[p + n + ".weight"]) * ga[None, :]) @ Q)
        Wv = (_f64(weights[p + "attn_v.weight"]) * ga[None, :]) @ Q
        Wo = Q.T @ _f64(weights[p + "attn_output.weight"])
        if rotate_vo:
            Hk = [random_hadamard(hd, rng) for _ in range(nkv)]
            for k in range(nkv):
                Wv[k * hd:(k + 1) * hd] = Hk[k].T @ Wv[k * hd:(k + 1) * hd]
            grp = nh // nkv
            for h in range(nh):
                Wo[:, h * hd:(h + 1) * hd] = Wo[:, h * hd:(h + 1) * hd] @ Hk[h // grp]
        put(p + "attn_v.weight", Wv)
        put(p + "attn_output.weight", Wo)
        for n in ("ffn_gate", "ffn_up"):
            put(p + n + ".weight", (_f64(weights[p + n + ".weight"]) * gf[None, :]) @ Q)
        put(p + "ffn_down.weight", Q.T @ _f64(weights[p + "ffn_down.weight"]))
        put(p + "attn_norm.weight", np.ones(d))
        put(p + "ffn_norm.weight", np.ones(d))
    return out
