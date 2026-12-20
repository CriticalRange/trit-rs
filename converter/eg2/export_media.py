"""EmbeddingGemma 2 vision + audio towers -> models/embeddinggemma-2-media.trit (arch "eg2-media").

    python converter/eg2/export_media.py     # after export.py

Linears are 4-bit (q4_0), GPTQ layer by layer in the basis of a block-256 Sylvester Hadamard (engine applies the same).
Also writes the engine's preprocessed inputs and the PyTorch 4-bit reference embeddings to runs/eg2/.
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
from export import q4_arrays
from export_trit import Writer, read_trit
from towers import inputs, linears, media

PATH = "models/embeddinggemma-2-media.trit"
TEXT = "models/embeddinggemma-2-text.trit"


def quantize_tower(w, xs, run, stages, t0):
    R = q.hadamard(256)
    for k, (lin, last) in enumerate(stages):
        H = q.hessians(xs, run, lin, last)
        for n, m in lin.items():
            if n.endswith("relative_k_proj"):
                continue                      # constant output, exported precomputed
            W = m.weight.detach().float().cpu().numpy()
            r = qz.gptq(q.rot(W, R), q.rot(q.rot(H[n], R).T, R), group=64, grid="q4")
            w.add(n.removesuffix(".linear"), {"type": "q4_0", "shape": list(W.shape)}, q4_arrays(r))
            q.put(m.weight, q.rot(r["W"], R))
        print(f"  stage {k + 1}/{len(stages)} {time.time() - t0:.0f}s", flush=True)


def f32(w, name, t):
    a = t.detach().float().cpu().numpy()
    w.add(name, {"type": "f32", "shape": list(a.shape)}, {"data": a})


def load_text(lm):
    """Put the exported 4-bit text weights (as dequantized from the .trit) into the torch model."""
    header, _, arrays = read_trit(TEXT)
    mods = dict(lm.named_modules())
    rename = {"ple": "ple.per_layer_model_projection", "out": "embedding_projection"}
    for name, info in header["tensors"].items():
        if info["type"] != "q4_0":
            continue
        a = arrays(name)
        qs = np.asarray(a["qs"]).reshape(-1, 16)
        u = np.concatenate([qs & 15, qs >> 4], 1).astype(np.float32)
        d = np.asarray(a["d"]).view(np.float16).astype(np.float32)
        W = (d[:, None] * (u - 8)).reshape(info["shape"])
        q.put(mods[rename.get(name, name)].weight, W @ q.hadamard(info["shape"][1]))
    a = arrays("embed")
    b = np.asarray(a["codes_t5"]).reshape(-1, 13)
    t = np.stack([(b // 3 ** i) % 3 for i in range(5)], 2).reshape(len(b), 65)[:, :64].astype(np.float32) - 1
    th = np.asarray(a["theta"]).view(np.float16).astype(np.float32)
    q.put(lm.embed_tokens.weight, (t * th[:, None]).reshape(header["tensors"]["embed"]["shape"]))


if __name__ == "__main__":
    t0 = time.time()
    proc, model = load()
    v, a = model.vision_tower, model.audio_tower
    at = a.layers[0].self_attn
    w = Writer(PATH)

    # relative keys per distance d = query - key in 0..max_past: a constant of each audio layer
    inv = a.rel_pos_enc.inv_timescales.float().reshape(1, -1)
    d = torch.arange(at.max_past_horizon + 1, device=inv.device, dtype=torch.float32)[:, None] * inv
    pe = torch.cat([d.sin(), d.cos()], 1)
    for i, l in enumerate(a.layers):
        s = l.self_attn
        f32(w, f"a.{i}.rel_k", pe @ s.relative_k_proj.weight.float().T)
        f32(w, f"a.{i}.q_scale", s.q_scale * torch.nn.functional.softplus(s.per_dim_scale.float()))

    imgs, auds = media()
    vs = [(linears("v.patch", v.patch_embedder), v.patch_embedder)]
    vs += [(linears(f"v.{i}", l), l) for i, l in enumerate(v.encoder.layers)]
    vs += [(linears("v.out", model.embed_vision), model.embed_vision)]
    quantize_tower(w, inputs(proc, imgs, "images", model.dtype), model, vs, t0)
    sub = a.subsample_conv_projection
    au = [(linears("a.sub", sub), sub)]
    au += [(linears(f"a.{i}", l), l) for i, l in enumerate(a.layers)]
    au += [({"a.proj": a.output_proj}, a.output_proj), (linears("a.out", model.embed_audio), model.embed_audio)]
    quantize_tower(w, inputs(proc, auds, "audio", model.dtype), model, au, t0)

    # everything that stays in float
    for part, mod in (("v", v), ("a", a)):
        for n, p in mod.named_parameters():
            if "norm" in n or "conv" in n and "linear" not in n:
                f32(w, f"{part}.{n.removeprefix('encoder.layers.').removeprefix('layers.').removesuffix('.weight')}", p)
    f32(w, "a.proj.bias", a.output_proj.bias)
    tab = v.patch_embedder.position_embedding_table.detach().float().cpu().numpy()
    w.add("v.pos", {"type": "f16", "shape": list(tab.shape)}, {"data": tab.astype(np.float16).view(np.uint16)})
    clips = {}
    for n, m in a.named_modules():
        if hasattr(m, "input_min"):
            clips["a." + n.removeprefix("layers.")] = [float(m.input_min), float(m.input_max),
                                                      float(m.output_min), float(m.output_max)]
    w.close({"format": "trit", "version": 2, "arch": "eg2-media", "config": {
        "image_token_id": model.config.image_token_id, "audio_token_id": model.config.audio_token_id,
        "v_layers": len(v.encoder.layers), "v_heads": v.encoder.layers[0].self_attn.config.num_attention_heads,
        "v_head_dim": v.encoder.layers[0].self_attn.head_dim, "v_theta": v.config.rope_parameters["rope_theta"],
        "v_pool": v.config.pooling_kernel_size, "eps": v.config.rms_norm_eps,
        "a_layers": len(a.layers), "a_heads": at.num_heads, "a_chunk": at.chunk_size, "a_past": at.max_past_horizon,
        "a_cap": at.attention_logits_soft_cap, "a_res": a.layers[0].feed_forward1.post_layer_scale, "clips": clips}})
    print(f"wrote {PATH}: {os.path.getsize(PATH) / 1e6:.1f} MB", flush=True)

    # engine inputs (preprocessed by the HF processor) and the PyTorch 4-bit reference embeddings
    load_text(model.language_model)
    sets = testset()
    ref, names = [], []
    with open(f"{OUT}/media_inputs.bin", "wb") as f:
        items = [(n, it) for n in ("doc_image", "shape_image", "audio") for it in sets[n][1]]
        f.write(np.uint32(len(items)).tobytes())
        for name, it in items:
            audio = name == "audio"
            x = proc(text=proc.audio_token if audio else proc.image_token, return_tensors="pt",
                     **{"audio" if audio else "images": it}).to("cuda")
            for k, val in x.items():
                if val.is_floating_point():
                    x[k] = val.to(model.dtype)
            ids = x["input_ids"][0].cpu().numpy().astype(np.uint32)
            if audio:
                feat = x["input_features"][0][x["input_features_mask"][0].bool()].float().cpu().numpy()
                pos = None
            else:
                p = x["image_position_ids"][0]
                keep = (p != -1).all(1)
                feat = x["pixel_values"][0][keep].float().cpu().numpy()
                pos = p[keep].cpu().numpy().astype(np.uint32)
            f.write(np.array([2 if audio else 1, len(ids)], np.uint32).tobytes() + ids.tobytes())
            f.write(np.array(feat.shape, np.uint32).tobytes() + feat.astype(np.float32).tobytes())
            if pos is not None:
                f.write(pos.tobytes())
            with torch.inference_mode():
                h = model(**x).last_hidden_state.float()[0]
            m = x.get("attention_mask")
            e = h.mean(0) if m is None or m.shape[1] != h.shape[0] else (h * m[0, :, None]).sum(0) / m[0].sum()
            ref.append(torch.nn.functional.normalize(e, dim=0).cpu().numpy())
    np.stack(ref).astype(np.float32).tofile(f"{OUT}/media_ref.f32")
    print(f"done {time.time() - t0:.0f}s", flush=True)
