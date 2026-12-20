"""Rewrite selected `mixed2` matrices of a gemma4 .trit as `q4_0` (hi_kinds layout) WITHOUT changing the weights:
every mixed2 level (theta * {-1,0,1} or theta * {-3,-1,1,3}) is exactly representable in the q4_0 grid d * (u - 8) with
d = theta, so the model is mathematically identical (only the int8 activation grouping differs: 32 instead of 64).
Used to (1) speed-test the q4_0 linear path on a real E2B file and (2) check on a real model that the engine's
q4_0 path gives the same answers as the mixed2 path.

  python engine/trit-rs/tools/mixed2_to_hi.py IN.trit OUT.trit [--kinds down_proj o_proj]

Memory: ~ the PLE table (2.3 GB) at a time.  Output is IN + ~4% (down_proj mixed2 2.27 bpw -> q4_0 4.5 bpw).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "converter", "pipeline"))
import export_trit as et  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--kinds", nargs="+", default=["down_proj"])
a = ap.parse_args()
header, _, arrays = et.read_trit(a.src)
assert header.get("arch") == "gemma4"
w = et.Writer(a.dst)
n_hi = 0
old_bytes = new_bytes = 0
for name, info in header["tensors"].items():
    arr = {k: np.asarray(v) for k, v in arrays(name).items()}
    kind = name.rsplit(".", 2)[-2] if name.endswith(".weight") else ""
    if info["type"] == "mixed2" and kind in a.kinds:
        rows, cols = info["shape"]
        G = cols // 64
        c = et.unpack2(et.unpack_t5(info, arr) if info.get("pack") == "t5" else arr["codes"], rows, cols).reshape(rows, G, 64).astype(np.int16)
        th = arr["theta"].view(np.float16).reshape(rows, G)
        ty = np.unpackbits(arr["types"], bitorder="little")[:rows * G].reshape(rows, G)
        A = np.array([et.GRID_AFFINE[g][0] for g in info["grids"]], np.float32)[ty]
        B = np.array([et.GRID_AFFINE[g][1] for g in info["grids"]], np.float32)[ty]
        k = (c * A[:, :, None] + B[:, :, None]).astype(np.int16)           # integer level in -3..3
        u = (k + 8).astype(np.uint8).reshape(-1, 32)
        assert u.min() >= 0 and u.max() <= 15
        qs = (u[:, :16] | (u[:, 16:] << 4)).astype(np.uint8)
        d = np.repeat(th, 2, axis=1)                                        # one d per 32 = theta of its 64-group
        new = {k_: v for k_, v in info.items() if k_ not in ("arrays", "grids", "group", "frac4", "sym_code3_fixed")}
        new.update(type="q4_0", hi={"bits": 4, "grid": "q4", "group": 32, "from": "mixed2 (exact)"})
        old_bytes += sum(v.nbytes for v in arr.values())
        arr = {"qs": qs.reshape(-1), "d": et.f16_bits(d.reshape(-1))}
        new_bytes += sum(v.nbytes for v in arr.values())
        w.add(name, new, arr)
        n_hi += 1
    else:
        w.add(name, {k_: v for k_, v in info.items() if k_ != "arrays"}, arr)
hdr = {k_: v for k_, v in header.items() if k_ != "tensors"}
if n_hi:
    hdr["flags"] = dict(hdr["flags"], hi_linears={"type": "q4_0", "kinds": sorted(a.kinds), "count": n_hi,
                                                   "note": "exact re-encoding of mixed2 levels (mixed2_to_hi.py)"})
w.close(hdr)
print(f"{a.dst}: {n_hi} matrices {old_bytes / 1e6:.0f} MB mixed2 -> {new_bytes / 1e6:.0f} MB q4_0; total {os.path.getsize(a.dst) / 1e9:.3f} GB")
