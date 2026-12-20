"""All three towers quantized: ternary table, 4-bit text backbone (from quantize.py q4), vision/audio at argv grid.

    python converter/eg2/towers.py q4|u4|sym
"""
import os
import sys

sys.path.insert(0, "converter/eg2")

import numpy as np
import torch

import quantize as q
from eval import DATA, OUT, draw_text, evaluate, load, load_wav, speak

N = 64


def media():
    words = [t.split("text: ")[1].split() for t in q.calib_texts()[:2 * N]]
    sents = [" ".join(w[3:19]).replace("@", "") for w in words]
    wavs = [f"{DATA}/calib_{i}.wav" for i in range(N)]
    if not os.path.exists(wavs[-1]):
        speak(sents[N:], wavs)
    return [draw_text(s) for s in sents[:N]], [load_wav(p) for p in wavs]


def inputs(proc, items, key, dtype):
    out = []
    for it in items:
        token = proc.image_token if key == "images" else proc.audio_token
        x = proc(text=token, return_tensors="pt", **{key: it}).to("cuda")
        for k, v in x.items():
            if v.is_floating_point():
                x[k] = v.to(dtype)
        out.append(x)
    return out


def linears(prefix, mod):
    return {f"{prefix}.{n}": m for n, m in mod.named_modules() if isinstance(m, torch.nn.Linear)}


if __name__ == "__main__":
    grid = sys.argv[1]
    proc, model = load()
    lm = model.language_model
    saved = torch.load(f"{OUT}/text_q4.pt")["linears"]
    rename = {"ple": "ple.per_layer_model_projection", "out": "embedding_projection"}
    for n, w in saved.items():
        q.put(lm.get_submodule(rename.get(n, n)).weight, w.float().numpy())
    q.put(lm.embed_tokens.weight, q.table(lm.embed_tokens.weight.detach().float().cpu().numpy(), "sym"))

    imgs, auds = media()
    v, a = model.vision_tower, model.audio_tower
    vs = [(linears("v.patch", v.patch_embedder), v.patch_embedder)]
    vs += [(linears(f"v.{i}", l), l) for i, l in enumerate(v.encoder.layers)]
    vs += [(linears("v.out", model.embed_vision), model.embed_vision)]
    q.quantize_sequential(inputs(proc, imgs, "images", model.dtype), model, vs, grid)
    sub = a.subsample_conv_projection
    au = [(linears("a.sub", sub), sub)]
    au += [(linears(f"a.{i}", l), l) for i, l in enumerate(a.layers)]
    au += [({"a.proj": a.output_proj}, a.output_proj), (linears("a.out", model.embed_audio), model.embed_audio)]
    q.quantize_sequential(inputs(proc, auds, "audio", model.dtype), model, au, grid)
    print(f"== table ternary, text q4, towers {grid}", flush=True)
    evaluate(proc, model, torch.load(f"{OUT}/ref.pt"))
