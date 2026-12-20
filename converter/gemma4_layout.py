"""Gemma 4 text decoder (E2B / E4B style), Hugging Face safetensors source.

Facts mirror transformers' models/gemma4 (modeling_gemma4.py / configuration_gemma4.py, transformers 5.x):

  * Decoder layer i (all RMSNorms are y = x / sqrt(mean(x^2) + eps) * w, weight used as is, no "1 + w"):
        r = x;  h = input_layernorm(x);  h = attn(h);  h = post_attention_layernorm(h);  x = r + h
        r = x;  h = pre_feedforward_layernorm(x);  h = down(act(gate(h)) * up(h));  h = post_feedforward_layernorm(h)
        x = r + h
        r = x;  h = act(per_layer_input_gate(x)) * ple_i;  h = per_layer_projection(h)
        h = post_per_layer_input_norm(h);  x = r + h
        x = x * layer_scalar                       (persistent buffer [1], in the checkpoint)
    act = gelu_pytorch_tanh (hidden_activation).
  * Attention: q = q_norm(q_proj(h)) per head (RMSNorm over head_dim), RoPE; k = k_norm(k_proj(h)), RoPE;
    v = v_norm(v_proj(h)) with v_norm an RMSNorm WITHOUT weight; softmax scaling 1.0 (no 1/sqrt(d)); no attention
    softcap.  sliding layers: key j visible to query i iff i - sliding_window < j <= i.
    head_dim = head_dim (sliding) or global_head_dim (full); kv heads = num_key_value_heads (num_global_key_value_heads
    for full layers only when attention_k_eq_v).  attention_k_eq_v (full layers: no v_proj, v = k) is not used by
    E2B.
  * KV sharing: the last num_kv_shared_layers layers have no k/v projections (nor k_norm/v_norm) and reuse the
    keys/values of the last non-shared layer of the same layer_type ("store" layer).  With use_double_wide_mlp the
    shared layers have intermediate_size * 2.
  * Embeddings: h0 = embed_tokens[ids] * sqrt(hidden_size), the scale rounded to the checkpoint dtype (bf16:
    sqrt(1536) = 39.19 -> 39.25).  lm_head is tied to embed_tokens; logits = cap * tanh(logits / cap),
    cap = final_logit_softcapping.
  * Per-Layer Embeddings (PLE), P = hidden_size_per_layer_input, L = num_hidden_layers:
        tok = embed_tokens_per_layer[ids] * sqrt(P)                         -> (L, P)
        ctx = per_layer_projection_norm(reshape(per_layer_model_projection(h0) * hidden_size^-0.5, (L, P)))
        ple = (ctx + tok) * 2^-0.5;  ple_i = ple[i]                         (norm over P, shared weight)
"""
import math

import numpy as np

class Arch:
    """(base class of the original multi-architecture converter)"""

# calibration groups of trit_gemma.py (matrices sharing one input) - the Gemma "MATS"
GROUP_ORDER = [("attn_in", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
               ("attn_out", ["self_attn.o_proj"]),
               ("mlp_in", ["mlp.gate_proj", "mlp.up_proj"]),
               ("mlp_down", ["mlp.down_proj"])]
LAYER_NORMS = ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
               "post_feedforward_layernorm", "post_per_layer_input_norm", "self_attn.q_norm", "self_attn.k_norm"]
PLE_LINEARS = ["per_layer_input_gate", "per_layer_projection"]          # not quantized (small)
GLOBAL = {"embed": "embed_tokens.weight", "ple": "embed_tokens_per_layer.weight",
          "ple_proj": "per_layer_model_projection.weight", "ple_norm": "per_layer_projection_norm.weight",
          "norm": "norm.weight", "head": "lm_head.weight"}
HF_PREFIXES = ("model.language_model.", "model.")      # Gemma4ForConditionalGeneration / Gemma4ForCausalLM


def bf16_round(x):
    """float -> nearest bf16 value (round to nearest even), as torch's .to(bfloat16)."""
    b = np.array([x], np.float32).view(np.uint32)
    b = ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return float(b.view(np.float32)[0])


def text_config(cfg):
    """HF config.json dict (Gemma4Config or Gemma4TextConfig) -> text config dict."""
    return cfg.get("text_config", cfg)


class Gemma4(Arch):
    name = "gemma4"
    source = "hf"
    hf_model_types = ("gemma4", "gemma4_text")
    gguf_arch = "gemma4"
    supports_rotation = False       # rotate.py is Qwen-only; Gemma uses an online Hadamard on every linear input
    tied_embeddings = True
    GROUP_ORDER, LAYER_NORMS, PLE_LINEARS, GLOBAL = GROUP_ORDER, LAYER_NORMS, PLE_LINEARS, GLOBAL

    # ---------------------------------------------------------------- derived per-layer structure
    @staticmethod
    def layer_types(tc):
        lt = tc.get("layer_types")
        if lt is None:
            lt = ["sliding_attention" if (i + 1) % 6 else "full_attention" for i in range(tc["num_hidden_layers"])]
        lt = list(lt)
        lt[-1] = "full_attention"          # HF forces the last layer to full attention
        return lt

    def kv_sharing_modes(self, tc):
        """Per layer None | 'store' | 'reuse' (configuration_gemma4.Gemma4TextConfig.kv_sharing_modes)."""
        L, ns = tc["num_hidden_layers"], tc.get("num_kv_shared_layers", 0) or 0
        lt = self.layer_types(tc)
        if ns == L:
            return ["reuse"] * L
        first = L - ns
        modes = [None if i < first else "reuse" for i in range(L)]
        rev = lt[:first][::-1]
        if sorted(set(rev)) != sorted(set(lt)):
            raise ValueError("layer types producing a KV cache differ from the types using them")
        for k in set(lt):
            modes[first - 1 - rev.index(k)] = "store"
        return modes

    def kv_source(self, tc):
        """Per layer: index of the layer whose K/V it uses (itself unless KV-shared)."""
        lt, modes = self.layer_types(tc), self.kv_sharing_modes(tc)
        store = {lt[i]: i for i, m in enumerate(modes) if m == "store"}
        return [store[lt[i]] if m == "reuse" else i for i, m in enumerate(modes)]

    def layer_overrides(self, tc, i):
        """Per-layer overrides of head_dim / num_key_value_heads.  Older configs (the released E2B config.json) give
        global_head_dim / num_global_key_value_heads; transformers >= 5.2x serializes the resolved per_layer_config
        {layer index: overrides} instead (Gemma4TextConfig.__post_init__)."""
        plc = tc.get("per_layer_config")
        if plc is not None:
            return dict(plc.get(str(i)) or plc.get(i) or {})
        if self.layer_types(tc)[i] != "full_attention":
            return {}
        o = {"head_dim": int(tc.get("global_head_dim") or 512)}
        g = tc.get("num_global_key_value_heads")
        if tc.get("attention_k_eq_v", True) and g is not None:
            o["num_key_value_heads"] = int(g)
        return o

    def head_dim(self, tc, i):
        return int(self.layer_overrides(tc, i).get("head_dim", tc["head_dim"]))

    def n_head_kv(self, tc, i):
        return int(self.layer_overrides(tc, i).get("num_key_value_heads", tc["num_key_value_heads"]))

    def d_ff(self, tc, i):
        reuse = self.kv_sharing_modes(tc)[i] == "reuse"
        return int(tc["intermediate_size"]) * (2 if (tc.get("use_double_wide_mlp") and reuse) else 1)

    def has_v_proj(self, tc, i):
        return not (tc.get("attention_k_eq_v", False) and self.layer_types(tc)[i] == "full_attention")

    # ---------------------------------------------------------------- tensor inventory (names without HF prefix)
    def block_linears(self, tc, i):
        """[(module path, tensor name)] quantization targets of layer i in execution order (KV-shared: no k/v)."""
        reuse = self.kv_sharing_modes(tc)[i] == "reuse"
        out = []
        for _, paths in GROUP_ORDER:
            for p in paths:
                if reuse and p in ("self_attn.k_proj", "self_attn.v_proj"):
                    continue
                if p == "self_attn.v_proj" and not self.has_v_proj(tc, i):
                    continue
                out.append((p, f"layers.{i}.{p}.weight"))
        return out

    def hessian_groups(self, tc, i):
        lin = {p for p, _ in self.block_linears(tc, i)}
        return [(g, [p for p in ps if p in lin]) for g, ps in GROUP_ORDER if any(p in lin for p in ps)]

    def block_norms(self, tc, i):
        reuse = self.kv_sharing_modes(tc)[i] == "reuse"
        return [f"layers.{i}.{n}.weight" for n in LAYER_NORMS if not (reuse and n == "self_attn.k_norm")]

    def block_small(self, tc, i):
        """Non-quantized small tensors of layer i: PLE gate/projection (2-D) and layer_scalar (1-D)."""
        return [f"layers.{i}.{p}.weight" for p in PLE_LINEARS] + [f"layers.{i}.layer_scalar"]

    def linear_shape(self, tc, i, path):
        d, nh = int(tc["hidden_size"]), int(tc["num_attention_heads"])
        hd, kv, ff = self.head_dim(tc, i), self.n_head_kv(tc, i), self.d_ff(tc, i)
        return {"self_attn.q_proj": (nh * hd, d), "self_attn.k_proj": (kv * hd, d), "self_attn.v_proj": (kv * hd, d),
                "self_attn.o_proj": (d, nh * hd), "mlp.gate_proj": (ff, d), "mlp.up_proj": (ff, d),
                "mlp.down_proj": (d, ff)}[path]

    # ---------------------------------------------------------------- RoPE
    @staticmethod
    def rope_params(tc):
        rp = tc.get("rope_parameters") or {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
            "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0}}
        return rp

    def rope(self, tc):
        """Per layer type: theta, head_dim, n_rot = number of rotated frequency pairs.
        inv_freq[k] = theta^(-2k / head_dim) for k < n_rot, 0 for n_rot <= k < head_dim/2 (identity), NEOX pairing
        (k, k + head_dim/2) with rotate_half; cos/sin attention scaling 1.0."""
        out = {}
        lt = self.layer_types(tc)
        for t, p in self.rope_params(tc).items():
            if t not in lt or p is None:
                continue
            i = lt.index(t)
            hd = self.head_dim(tc, i)
            rt = p.get("rope_type", "default")
            if rt == "default":
                n_rot = hd // 2
                prf = 1.0
            elif rt == "proportional":
                prf = float(p.get("partial_rotary_factor", 1.0))
                n_rot = int(prf * hd // 2)
                if float(p.get("factor", 1.0)) != 1.0:
                    raise NotImplementedError("proportional RoPE with factor != 1")
            else:
                raise NotImplementedError(f"rope_type {rt}")
            out[t] = {"rope_type": rt, "theta": float(p["rope_theta"]), "partial_rotary_factor": prf,
                      "head_dim": hd, "n_rot": n_rot, "pairing": "neox"}
        return out

    # ---------------------------------------------------------------- .trit header config
    def engine_config(self, tc, src_dtype="bfloat16", generation=None):
        for k, bad in (("enable_moe_block", True), ("use_bidirectional_attention", "all")):
            if tc.get(k) == bad:
                raise NotImplementedError(f"gemma4 export: {k}={bad} not supported")
        if not tc.get("hidden_size_per_layer_input"):
            raise NotImplementedError("gemma4 export expects Per-Layer Embeddings (hidden_size_per_layer_input > 0)")
        L, d = int(tc["num_hidden_layers"]), int(tc["hidden_size"])
        P = int(tc["hidden_size_per_layer_input"])
        lt = self.layer_types(tc)
        modes = self.kv_sharing_modes(tc)
        rnd = bf16_round if src_dtype in ("bfloat16", "BF16") else (lambda x: float(np.float32(x)))
        eos = tc.get("eos_token_id")
        if generation and generation.get("eos_token_id") is not None:
            eos = generation["eos_token_id"]
        eos = sorted(set(eos if isinstance(eos, list) else [eos])) if eos is not None else []
        return {
            "arch": "gemma4", "n_layer": L, "d_model": d, "n_head": int(tc["num_attention_heads"]),
            "n_head_kv": int(tc["num_key_value_heads"]), "head_dim": int(tc["head_dim"]),
            "global_head_dim": self.head_dim(tc, lt.index("full_attention")),
            "layer_types": lt,
            "layer_head_dim": [self.head_dim(tc, i) for i in range(L)],
            "layer_n_head_kv": [self.n_head_kv(tc, i) for i in range(L)],
            "layer_d_ff": [self.d_ff(tc, i) for i in range(L)],
            "d_ff": int(tc["intermediate_size"]), "use_double_wide_mlp": bool(tc.get("use_double_wide_mlp", False)),
            "sliding_window": int(tc["sliding_window"]),
            "sliding_window_rule": "key j visible to query i iff i - sliding_window < j <= i",
            "rope": self.rope(tc),
            "num_kv_shared_layers": int(tc.get("num_kv_shared_layers", 0) or 0),
            "first_kv_shared_layer": L - int(tc.get("num_kv_shared_layers", 0) or 0),
            "kv_sharing": [m or "own" for m in modes],
            "kv_source": self.kv_source(tc),
            "attention_k_eq_v": bool(tc.get("attention_k_eq_v", False)),
            "attn_scale": 1.0, "attn_softcap": None,
            "hidden_size_per_layer_input": P,
            "vocab": int(tc["vocab_size"]), "vocab_per_layer_input": int(tc.get("vocab_size_per_layer_input",
                                                                               tc["vocab_size"])),
            "final_logit_softcapping": tc.get("final_logit_softcapping"),
            "rms_eps": float(tc["rms_norm_eps"]), "norm": "rmsnorm x*w (weight as stored, no 1+w); v_norm without weight",
            "embed_scale": rnd(math.sqrt(d)), "embed_scale_exact": math.sqrt(d),
            "ple_embed_scale": rnd(math.sqrt(P)),
            "ple_model_projection_scale": d ** -0.5, "ple_input_scale": 2.0 ** -0.5,
            "activation": tc.get("hidden_activation", "gelu_pytorch_tanh"),
            "tie_word_embeddings": bool(tc.get("tie_word_embeddings", True)),
            "max_position_embeddings": int(tc.get("max_position_embeddings", 131072)),
            "bos_id": tc.get("bos_token_id"), "eos_ids": eos, "pad_id": tc.get("pad_token_id"), "add_bos": True,
            "source_dtype": src_dtype,
        }


ADAPTER = Gemma4()
