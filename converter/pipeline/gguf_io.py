"""GGUF <-> numpy weights dict.

load(path) -> (meta, weights)   weights: name -> float32 ndarray, 2D as (out, in), 1D norms
save(path, meta, weights)       2D -> BF16 (round-to-nearest-even), 1D -> F32, metadata copied verbatim
config(meta) -> dict            n_layer, d_model, n_head, n_head_kv, head_dim, d_ff, vocab, rms_eps, rope_base

meta = {"arch": str, "kv": [(key, value, vtype, subtype_or_None), ...], "order": [tensor names in source order]}
A weights key not in meta["order"] (e.g. the untied `output.weight`) is written after the source tensors
(llama.cpp finds tensors by name, so position does not matter; we put it right after output_norm/token_embd).
"""
import numpy as np
import gguf
from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType


def bf16_to_f32(u16):
    return (np.asarray(u16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(f):
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # round-to-nearest-even


_SKIP_KEYS = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}


def load(path):
    r = GGUFReader(path)
    kv = []
    arch = None
    for key, f in r.fields.items():
        if key == "general.architecture":
            arch = f.contents()
        if key in _SKIP_KEYS:
            continue
        vtype = f.types[0]
        sub = f.types[1] if vtype == GGUFValueType.ARRAY else None
        kv.append((key, f.contents(), vtype, sub))
    weights, order = {}, []
    for t in r.tensors:
        name = t.name
        tt = t.tensor_type
        if tt == GGMLQuantizationType.BF16:
            w = bf16_to_f32(t.data.view(np.uint16))
        elif tt == GGMLQuantizationType.F32:
            w = np.array(t.data, dtype=np.float32)
        elif tt == GGMLQuantizationType.F16:
            w = np.array(t.data.view(np.float16), dtype=np.float32)
        else:
            raise ValueError(f"{name}: unsupported tensor type {tt.name}")
        shape = tuple(int(x) for x in reversed(t.shape))  # numpy (out, in)
        weights[name] = np.ascontiguousarray(w.reshape(shape))
        order.append(name)
    meta = {"arch": arch, "kv": kv, "order": order}
    return meta, weights


def _get(meta, key):
    for k, v, _, _ in meta["kv"]:
        if k == key:
            return v
    raise KeyError(key)


def config(meta):
    a = meta["arch"]
    d_model = int(_get(meta, f"{a}.embedding_length"))
    n_head = int(_get(meta, f"{a}.attention.head_count"))
    try:
        head_dim = int(_get(meta, f"{a}.attention.key_length"))
    except KeyError:
        head_dim = d_model // n_head
    try:
        vocab = len(_get(meta, "tokenizer.ggml.tokens"))
    except KeyError:
        vocab = None
    return {
        "n_layer": int(_get(meta, f"{a}.block_count")),
        "d_model": d_model,
        "n_head": n_head,
        "n_head_kv": int(_get(meta, f"{a}.attention.head_count_kv")),
        "head_dim": head_dim,
        "d_ff": int(_get(meta, f"{a}.feed_forward_length")),
        "vocab": vocab,
        "rms_eps": float(_get(meta, f"{a}.attention.layer_norm_rms_epsilon")),
        "rope_base": float(_get(meta, f"{a}.rope.freq_base")),
    }


def _write_order(meta, weights):
    order = [n for n in meta["order"] if n in weights]
    extra = [n for n in weights if n not in meta["order"]]
    if not extra:
        return order
    # insert extras right after output_norm (or token_embd), else at the end
    anchor = "output_norm.weight" if "output_norm.weight" in order else (
        "token_embd.weight" if "token_embd.weight" in order else None)
    if anchor is None:
        return order + extra
    i = order.index(anchor) + 1
    return order[:i] + extra + order[i:]


def save(path, meta, weights):
    w = GGUFWriter(str(path), meta["arch"])
    for key, val, vtype, sub in meta["kv"]:
        w.add_key_value(key, val, vtype, sub_type=sub)
    for name in _write_order(meta, weights):
        a = np.asarray(weights[name])
        if a.ndim >= 2:
            w.add_tensor(name, f32_to_bf16(a), raw_shape=a.shape, raw_dtype=GGMLQuantizationType.BF16)
        else:
            w.add_tensor(name, np.ascontiguousarray(a, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
