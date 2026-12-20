"""Qwen3 dense decoder (GGUF source, llama.cpp tensor names).

Model facts (Qwen3-1.7B, read from GGUF metadata): 28 layers, d_model 2048, 16 query / 8 kv heads, head_dim 128,
ffn 6144 (SwiGLU), vocab 151936, tied embeddings, RMSNorm (x * w) eps 1e-6, NEOX RoPE base 1e6, per-head q/k RMSNorm.
Rotation (rotate.py) folds attn_norm / ffn_norm into the following linears and unties the head.
"""
from .base import Arch

# (GGUF short name, Hessian key from calib.collect_hessians): the 7 quantized linears of a block, execution order
MATS = [("attn_q", "H_attn_in"), ("attn_k", "H_attn_in"), ("attn_v", "H_attn_in"), ("attn_output", "H_o_in"),
        ("ffn_gate", "H_ffn_in"), ("ffn_up", "H_ffn_in"), ("ffn_down", "H_down_in")]
BLK_LINEARS = tuple(m for m, _ in MATS)
BLK_NORMS = ("attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm")
# norm whose gain sits in front of the Hessian's input (divided out when mapping Hessians into the rotated basis)
HESSIAN_NORM = {"H_attn_in": "attn_norm", "H_ffn_in": "ffn_norm"}
TOKEN_EMBD = "token_embd.weight"
OUTPUT = "output.weight"            # absent in the source = tied to token_embd
OUTPUT_NORM = "output_norm.weight"
HF_TO_GGUF = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
              "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
              "mlp.down_proj": "ffn_down", "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
              "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm"}


def blk(i, short):
    return f"blk.{i}.{short}.weight"


class Qwen3(Arch):
    name = "qwen3"
    source = "gguf"
    gguf_arch = "qwen3"
    hf_model_types = ("qwen3",)
    supports_rotation = True
    tied_embeddings = True
    MATS, BLK_LINEARS, BLK_NORMS, HESSIAN_NORM = MATS, BLK_LINEARS, BLK_NORMS, HESSIAN_NORM
    TOKEN_EMBD, OUTPUT, OUTPUT_NORM = TOKEN_EMBD, OUTPUT, OUTPUT_NORM

    def block_linears(self, cfg, i):
        return [(m, blk(i, m)) for m in BLK_LINEARS]

    def block_norms(self, cfg, i):
        return [blk(i, n) for n in BLK_NORMS]

    def hessian_groups(self, cfg, i):
        out = []
        for m, hn in MATS:
            if not out or out[-1][0] != hn:
                out.append((hn, []))
            out[-1][1].append(m)
        return out

    def norm_for_hessian(self, i, hessian_key):
        return blk(i, HESSIAN_NORM[hessian_key])

    def engine_config(self, field, n_vocab):
        """.trit header config from GGUF metadata. field(key, default) reads a GGUF KV; n_vocab = token count."""
        a = field("general.architecture", "qwen3")
        g = lambda k, d=None: field(f"{a}.{k}", d)
        d_model, n_head = int(g("embedding_length")), int(g("attention.head_count"))
        return dict(arch=a, n_layer=int(g("block_count")), d_model=d_model, n_head=n_head,
                    n_head_kv=int(g("attention.head_count_kv")),
                    head_dim=int(g("attention.key_length", 0) or d_model // n_head),
                    d_ff=int(g("feed_forward_length")), vocab=n_vocab,
                    rms_eps=float(g("attention.layer_norm_rms_epsilon")), rope_base=float(g("rope.freq_base")),
                    add_bos=bool(field("tokenizer.ggml.add_bos_token", False)),
                    eos_id=int(field("tokenizer.ggml.eos_token_id", -1)))


ADAPTER = Qwen3()
