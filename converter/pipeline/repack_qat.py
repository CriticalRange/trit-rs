"""Repack Google's QAT-mobile Gemma 4 checkpoint (transformers `quant_method: gemma`) into a `.trit` file.

python converter/pipeline/repack_qat.py models/gemma4_e2b_qat_mobile models/gemma-4-e2b-qat-mobile.trit --verify

Lossless: packed int2/int4/int8 bytes and f32 scales are copied verbatim (no re-quantization, no Hadamard).
Format: engine/trit-rs/FORMAT.md "QAT tensors (`qat`)".
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arch import gemma4 as g4  # noqa: E402
from export_trit import HF_DTYPE, HFSrc, Writer, enc_bf16, enc_f32, read_trit  # noqa: E402

P = "model.language_model."
CHUNK = 4096


def raw(src, key):
    """Tensor with its stored dtype (torch; bf16 allowed)."""
    return src._h(key).get_tensor(key)


def f32(src, key):
    return np.ascontiguousarray(raw(src, key).float().numpy())


def bits_of(src, key, cols):
    import torch
    s = src._h(key).get_slice(key)
    shp = s.get_shape()
    if str(s.get_dtype()) == "I8":
        assert shp[1] == cols, (key, shp)
        return 8
    assert str(s.get_dtype()) == "U8" and cols % shp[1] == 0, (key, shp, cols)
    return {4: 2, 2: 4}[cols // shp[1]]


def scalar(src, key):
    return float(f32(src, key).reshape(-1)[0])


def unpack(packed, bits):
    """numpy decode, same bit order as transformers' gemma_quant._unpack_int2/_unpack_int4."""
    if bits == 8:
        return packed.view(np.int8)
    u = packed.view(np.uint8)
    n, m = 8 // bits, (1 << bits) - 1
    z = 1 << (bits - 1)
    return np.stack([((u >> (bits * i)) & m).astype(np.int8) - z for i in range(n)], -1).reshape(u.shape[0], -1)


def qat_table(w, name, src, wkey, skey, cols, extra):
    bits = bits_of(src, wkey, cols)
    rows = src.shape(wkey)[0]

    def chunks():
        sl = src._h(wkey).get_slice(wkey)
        for r0 in range(0, rows, CHUNK):
            yield {"w": sl[r0:min(rows, r0 + CHUNK)].numpy()}

    w.add_chunked(name, {"type": "qat", "bits": bits, "shape": [rows, cols], "hf_name": wkey, "scale_name": skey,
                         **extra}, chunks())
    # scales after the weights
    w._align()
    b = f32(src, skey).tobytes()
    w.tensors[name]["arrays"]["scale"] = [w.off, len(b)]
    w.tmp.write(b)
    w.off += len(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    ad = g4.Gemma4()
    src = HFSrc(a.base)
    assert src.config["quantization_config"]["quant_method"] == "gemma"
    tc = g4.text_config(src.config)
    d = tc["hidden_size"]
    emb = P + "embed_tokens.embedding_quantized"
    emb_scale = P + "embed_tokens.embedding_scale"
    cfg = ad.engine_config(tc, HF_DTYPE[src.dtype(P + "norm.weight")], src.json("generation_config.json"))
    tokc = src.json("tokenizer_config.json", {}) or {}
    if "add_bos_token" in tokc:
        cfg["add_bos"] = bool(tokc["add_bos_token"])
    # the head is stored separately by the checkpoint but is byte-identical to the embedding: stored once
    assert np.array_equal(raw(src, "lm_head.weight").numpy(), raw(src, emb).numpy()), "lm_head differs from embedding"
    assert np.array_equal(f32(src, "lm_head.weight_scale"), f32(src, emb_scale))
    assert scalar(src, "lm_head.input_activation_scale") == 0 and scalar(src, "lm_head.output_activation_scale") == 0
    cfg["tie_word_embeddings"] = True

    w = Writer(a.out)
    nlin = {2: 0, 4: 0, 8: 0}
    for i in range(cfg["n_layer"]):
        for nm in ad.block_norms(tc, i):
            info, arr = enc_f32(f32(src, P + nm))
            w.add(nm, {**info, "hf_name": P + nm}, arr)
        lin = [(n, ad.linear_shape(tc, i, p)) for p, n in ad.block_linears(tc, i)]
        L = cfg["hidden_size_per_layer_input"]
        lin += [(f"layers.{i}.per_layer_input_gate.weight", (L, d)), (f"layers.{i}.per_layer_projection.weight", (d, L))]
        for nm, shp in lin:
            key = P + nm
            mod = key[:-len(".weight")]
            bits = bits_of(src, key, shp[1])
            nlin[bits] += 1
            wt = raw(src, key).numpy()
            assert wt.shape[0] == shp[0], (key, wt.shape, shp)
            w.add(nm, {"type": "qat", "bits": bits, "shape": list(shp), "hf_name": key,
                       "act_in": scalar(src, mod + ".input_activation_scale"),
                       "act_out": scalar(src, mod + ".output_activation_scale")},
                  {"w": wt, "scale": f32(src, mod + ".weight_scale").reshape(-1)})
        nm = f"layers.{i}.layer_scalar"
        info, arr = enc_f32(f32(src, P + nm))
        w.add(nm, {**info, "hf_name": P + nm}, arr)
    for nm in ("norm.weight", "per_layer_projection_norm.weight"):
        info, arr = enc_f32(f32(src, P + nm))
        w.add(nm, {**info, "hf_name": P + nm}, arr)
    k = P + "per_layer_model_projection.weight"
    info, arr = enc_bf16(f32(src, k)) if src.dtype(k) == "BF16" else enc_f32(f32(src, k))
    w.add("per_layer_model_projection.weight", {**info, "hf_name": k}, arr)
    qat_table(w, "embed_tokens.weight", src, emb, emb_scale, d, {"note": "token embedding and tied output head"})
    qat_table(w, "embed_tokens_per_layer.weight", src, P + "embed_tokens_per_layer.embedding_quantized",
              P + "embed_tokens_per_layer.embedding_scale", cfg["n_layer"] * cfg["hidden_size_per_layer_input"],
              {"blocks": cfg["n_layer"]})

    tok = src.json("tokenizer.json")
    voc = [""] * cfg["vocab"]
    mv = tok["model"]["vocab"]
    for t_, j in (mv.items() if isinstance(mv, dict) else ((t[0], j) for j, t in enumerate(mv))):
        if j < len(voc):
            voc[j] = t_
    for at in tok.get("added_tokens", []):
        if at["id"] < len(voc):
            voc[at["id"]] = at["content"]
    vb = [x.encode("utf-8", "surrogatepass") for x in voc]
    offs = np.zeros(len(vb) + 1, np.uint32)
    offs[1:] = np.cumsum([len(b) for b in vb])
    w.add("vocab", {"type": "vocab", "shape": [len(vb)]}, {"offsets": offs, "bytes": np.frombuffer(b"".join(vb), np.uint8)})
    tok_info = {"kind": "hf_tokenizer_json", "tensor": "tokenizer.json", "model": tok["model"]["type"]}
    for fn in ("tokenizer.json", "chat_template.jinja"):
        with open(os.path.join(a.base, fn), "rb") as f:
            b = np.frombuffer(f.read(), np.uint8)
        w.add(fn, {"type": "bytes", "shape": [len(b)]}, {"data": b})
    tok_info["chat_template"] = "chat_template.jinja"
    w.close({"format": "trit", "version": 2, "arch": "gemma4", "config": cfg, "hf_prefix": P, "hf_text_config": tc,
             "flags": {"rotated": False, "had": None, "tied_source": True, "qat": "gemma"},
             "source": {"base": a.base}, "tokenizer": tok_info})
    print(f"wrote {a.out}: {os.path.getsize(a.out) / 2**20:.1f} MiB, linears 2/4/8-bit {nlin[2]}/{nlin[4]}/{nlin[8]}")
    if a.verify:
        verify(a.out, src)


def verify(path, src):
    """Decode every tensor of the file and compare with a decode of the source (bit-exact)."""
    header, _, arrays = read_trit(path)
    n = {"qat": 0, "float": 0}
    for name, info in header["tensors"].items():
        t = info["type"]
        if t == "qat":
            rows, cols = info["shape"]
            bits = info["bits"]
            arr = arrays(name)
            key = info["hf_name"]
            skey = info.get("scale_name", key[:-len(".weight")] + ".weight_scale")
            sc = np.asarray(arr["scale"]).view(np.float32).reshape(rows, -1)
            ssc = f32(src, skey).reshape(rows, -1)
            assert np.array_equal(sc.view(np.uint32), ssc.view(np.uint32)), f"VERIFY FAIL {name}: scales"
            wb = np.asarray(arr["w"]).reshape(rows, cols * bits // 8)
            sl = src._h(key).get_slice(key)
            for r0 in range(0, rows, CHUNK):
                r1 = min(rows, r0 + CHUNK)
                ref = sl[r0:r1].numpy()
                blk = cols // sc.shape[1]
                if rows < CHUNK or r0 % (CHUNK * 16) == 0:      # decoded values (big tables: sampled chunks)
                    x = unpack(wb[r0:r1], bits) * np.repeat(sc[r0:r1], blk, 1)
                    y = unpack(ref.view(np.uint8), bits) * np.repeat(ssc[r0:r1], blk, 1)
                    assert np.array_equal(x, y), f"VERIFY FAIL {name}: decoded weights"
                assert np.array_equal(wb[r0:r1], ref.view(np.uint8)), f"VERIFY FAIL {name}: packed bytes"
            if "act_in" in info:
                mod = key[:-len(".weight")]
                for f, s in (("act_in", "input"), ("act_out", "output")):
                    assert np.float32(info[f]) == np.float32(scalar(src, f"{mod}.{s}_activation_scale")), name
            n["qat"] += 1
        elif "hf_name" in info:
            ref = f32(src, info["hf_name"]).reshape(-1)
            a = np.asarray(arrays(name)["data"])
            got = a.view(np.float32) if t == "f32" else (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            assert np.array_equal(got, ref), f"VERIFY FAIL {name}"
            n["float"] += 1
    print(f"verify OK: {n['qat']} qat tensors (packed bytes, scales, activation scales exact), {n['float']} float tensors exact")


if __name__ == "__main__":
    main()
