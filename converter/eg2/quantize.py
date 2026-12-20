"""EmbeddingGemma 2 text model: fake-quantize (dequantized weights back into torch) and evaluate.

    python converter/eg2/quantize.py

Backbone linears: ternary GPTQ (group 64) with a Hessian from wikitext calibration run through the original model
(all layers at once, not sequential).  Token table: data-free per-group grid (q8 or ternary).
"""
import glob
import os
import sys
import time

os.environ["TRIT_DEVICE"] = "cuda"
sys.path.insert(0, "converter/pipeline")
sys.path.insert(0, "converter/eg2")

import numpy as np
import torch

import quantizers as qz
from eval import DP, OUT, evaluate, load

N_CALIB, MAX_LEN = 256, 128


def calib_texts():
    f = glob.glob("data/wikitext-2-raw/**/*train*", recursive=True)[0]
    lines = [l.strip() for l in open(f, encoding="utf-8") if len(l) > 300]
    rng = np.random.default_rng(0)
    return [DP + lines[i] for i in rng.choice(len(lines), N_CALIB, replace=False)]


class Stop(Exception):
    pass


def hadamard(n=256):
    H = np.ones((1, 1), np.float32)
    while len(H) < n:
        H = np.block([[H, H], [H, -H]])
    return H / np.float32(np.sqrt(n))


def rot(W, R):
    """W (out, in) times block-diagonal R on the input side (R symmetric orthonormal, so rot(rot(W)) == W)."""
    return (W.reshape(len(W), -1, len(R)) @ R).reshape(W.shape)


def hessians(xs, run, linears, last):
    """Input Gram matrices of `linears`, over calibration inputs; the forward stops after module `last`."""
    H = {}

    def hook(name):
        def f(mod, args):
            x = args[0].reshape(-1, mod.in_features).float()
            H[name] = H.get(name, 0) + x.T @ x
        return f

    def stop(*_):
        raise Stop

    hs = [m.register_forward_pre_hook(hook(n)) for n, m in linears.items()]
    hs.append(last.register_forward_hook(stop))
    for x in xs:
        try:
            with torch.inference_mode():
                run(**x)
        except Stop:
            pass
    for h in hs:
        h.remove()
    return {n: (h / h.diagonal().mean()).cpu().numpy() for n, h in H.items()}


def quantize_sequential(xs, run, stages, grid="sym"):
    """stages = [(linears dict, module after which the forward may stop)] in execution order.  Each stage is
    calibrated on inputs produced by the already-quantized earlier stages.  Weights are rotated by a block
    Hadamard before GPTQ and rotated back (the engine applies the same rotation to the input online)."""
    R = hadamard()
    out, bits, n_w, t0 = {}, 0.0, 0, time.time()
    for k, (linears, last) in enumerate(stages):
        H = hessians(xs, run, linears, last)
        for n, m in linears.items():
            if n not in H:          # used through .weight, never called: left as is
                print(f"  no calibration input for {n}, kept", flush=True)
                continue
            W = m.weight.detach().float().cpu().numpy()
            try:
                r = qz.gptq(rot(W, R), rot(rot(H[n], R).T, R), group=64, grid=grid)
            except RuntimeError as e:          # degenerate Hessian: fall back to data-free rounding, and say so
                print(f"  FALLBACK {n}: {e} (finite H: {np.isfinite(H[n]).all()})", flush=True)
                r = qz.quantize_grid(rot(W, R), group=64, grid=grid)
            out[n] = rot(r["W"], R)
            put(m.weight, out[n])
            bits, n_w = bits + r["bpw"] * W.size, n_w + W.size
        print(f"  stage {k + 1}/{len(stages)} {time.time() - t0:.0f}s", flush=True)
    print(f"  {n_w / 1e6:.1f}M weights at {bits / n_w:.2f} bpw", flush=True)
    return out


def text_stages(lm):
    stages = [({"ple": lm.ple.per_layer_model_projection}, lm.ple)]
    for i, layer in enumerate(lm.layers):
        stages.append(({f"layers.{i}.{n}": m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}, layer))
    stages.append(({"out": lm.embedding_projection}, lm.embedding_projection))
    return stages


def table(W, grid, chunk=4096):
    out = np.empty_like(W)
    for i in range(0, len(W), chunk):
        out[i:i + chunk] = qz.quantize_grid(W[i:i + chunk], group=64, grid=grid)["W"]
    return out


def put(param, W):
    param.data.copy_(torch.from_numpy(np.ascontiguousarray(W)).to(param.device))


if __name__ == "__main__":
    t0 = time.time()
    proc, model = load()
    if not callable(getattr(proc, "tokenizer", None)):
        tok = proc
    else:
        tok = proc.tokenizer
    lm = model.language_model
    emb = lm.embed_tokens.weight
    put(emb, table(emb.detach().float().cpu().numpy(), "sym"))
    print(f"table ternary {time.time() - t0:.0f}s", flush=True)
    xs = [tok(t, return_tensors="pt", truncation=True, max_length=MAX_LEN).to("cuda") for t in calib_texts()]
    grid = sys.argv[1] if len(sys.argv) > 1 else "sym"
    tern = quantize_sequential(xs, lm, text_stages(lm), grid)
    print(f"== table ternary, backbone {grid} (rotated, sequential)", flush=True)
    evaluate(proc, model, torch.load(f"{OUT}/ref.pt"))
    torch.save({"linears": {n: torch.from_numpy(np.ascontiguousarray(w)).bfloat16() for n, w in tern.items()}},
               f"{OUT}/text_{grid}.pt")
