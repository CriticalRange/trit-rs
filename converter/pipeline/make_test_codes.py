"""Small stand-in for `convert.py --save-codes` on a few layers (for testing export_trit.py / trit-rs before the
full conversion exists).  Mirrors convert.py's per-layer loop exactly (rotated model, RotatedHessians, optional
had_down, gptq with prep reuse) and writes models/codes_<name>/<tensor>.npz with the same fields.

python converter/pipeline/make_test_codes.py --name test --layers 0 1 [--grid adaptive --frac4 0.25 --act-order --had-down]
Only the needed tensors are read from models/rot_r.gguf (memory-mapped), so peak RAM stays ~2 GB.
"""
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import quantizers as qz, had_down
from convert import RotatedHessians, MATS, ROT
from gguf import GGUFReader
import gguf_io


def read_tensor(r, name):
    for t in r.tensors:
        if t.name == name:
            tt = t.tensor_type.name
            if tt == "BF16":
                a = gguf_io.bf16_to_f32(np.asarray(t.data).view(np.uint16))
            elif tt == "F32":
                a = np.array(t.data, dtype=np.float32)
            elif tt == "F16":
                a = np.asarray(t.data).view(np.float16).astype(np.float32)
            else:
                raise ValueError(tt)
            return np.ascontiguousarray(a.reshape(tuple(int(x) for x in reversed(t.shape.tolist()))))
    raise KeyError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="test")
    ap.add_argument("--layers", type=int, nargs="+", default=[0])
    ap.add_argument("--grid", default="adaptive")
    ap.add_argument("--frac4", type=float, default=0.25)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--no-act-order", action="store_true")
    ap.add_argument("--no-had-down", action="store_true")
    a = ap.parse_args()
    out = f"models/codes_{a.name}"
    os.makedirs(out, exist_ok=True)
    r = GGUFReader(ROT)
    cfg = gguf_io.config(_cfg_from_reader(r))
    hmap = RotatedHessians(cfg)
    Hd = None if a.no_had_down else had_down.matrix()
    t0 = time.time()
    for i in a.layers:
        Hs, preps = {}, {}
        for m, hn in MATS:
            key = f"blk.{i}.{m}.weight"
            W = read_tensor(r, key)
            had = Hd is not None and m == "ffn_down"
            if had:
                W = had_down.rotate_weight(W, Hd)
            if hn not in Hs:
                Hs[hn] = hmap(i, hn, np.load(f"calib/orig/blk{i}_{hn}.npy"))
                if had:
                    Hs[hn] = had_down.rotate_hessian(Hs[hn], Hd)
            H = Hs[hn]
            if hn not in preps:
                preps[hn] = qz.gptq_prepare(H, a.damp)
            res = qz.gptq(W, H, prep=preps[hn], group=a.group, grid=a.grid, frac4=a.frac4, damp=a.damp,
                          act_order=not a.no_act_order)
            Wq = np.asarray(res["W"], dtype=np.float32)
            np.savez(f"{out}/{key}.npz", codes=np.asarray(res["codes"], np.int8),
                     theta=np.asarray(res["theta"], np.float16), types=np.asarray(res["types"], np.int8),
                     grids=np.array(res["grids"]), group=a.group, had_down=had, W_eff=Wq.astype(np.float16))
            print(f"{key}: out.err {qz.output_error(W, Wq, H):.4f}  {time.time() - t0:.0f}s", flush=True)


def _cfg_from_reader(r):
    kv = []
    for k, f in r.fields.items():
        if k.startswith("qwen3.") or k == "tokenizer.ggml.tokens":
            kv.append((k, f.contents() if k != "tokenizer.ggml.tokens" else [0] * len(f.data), None, None))
    return {"arch": "qwen3", "kv": kv, "order": []}


if __name__ == "__main__":
    main()
