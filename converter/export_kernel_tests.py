"""Export real Qwen3-1.7B matrices, ternarized + packed by converter/pipeline/packing.py, as test data for trit-rs.

Run from the project root:  python converter/export_kernel_tests.py
Writes engine/trit-rs/testdata/<name>/ for name in attn_q (2048x2048), ffn_up (6144x2048), ffn_down (2048x6144),
all taken from blk.10 of models/Qwen3-1.7B-BF16.gguf.

Binary format: every *.bin file is a raw little-endian array with no header; dtype/shape are in header.json.
  header.json  flat JSON object: name, tensor, rows, cols, pc (cols padded to 256), group (=64), r (TWN ratio),
               p0 (zero fraction), bitmap_sb, bitmap_nnz, bpw_<fmt>, x_seed, and "files": {file: [dtype, shape]}.
  scales_f16.bin   uint16 (fp16 bits) (rows, cols/64)  per-group alpha, already rounded to fp16
  trit5.bin        uint8  (rows*pc/256*52,)            packing.pack(T,"trit5")["data"]
  2bit.bin         uint8  (rows*pc/4,)                 packing.pack(T,"2bit")["data"]
  bitmap_bitmap.bin uint8 (rows*pc/8,)                 presence bitmap, MSB-first in each byte
  bitmap_signs.bin  uint8 (ceil(nnz/8),)               global sign bit stream (1 = negative), MSB-first
  bitmap_sb_off.bin uint32 (ceil(nblocks/sb),)         sign-bit offset of the first block of each superblock
  codes_i8.bin     int8   (rows, cols)                 the ternary codes T (for debugging)
  x.bin            float32 (cols,)                     activation vector
  y_ref.bin        float64 (rows,)                     (T * alpha_fp16) @ x in float64
  w_f32.bin        float32 (rows, cols)                dequantized W = T*alpha_fp16 (f32 baseline)
  q8_w.bin         int8   (rows, cols)                 Q8_0-like requant of w_f32: per 32 weights, d = amax/127
  q8_scales.bin    float32 (rows, cols/32)             the per-32 scales d
  y_q8_ref.bin     float64 (rows,)                     (q8_w * d) @ x in float64
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "pipeline"))
import packing  # noqa: E402

GGUF = os.path.join(ROOT, "models", "Qwen3-1.7B-BF16.gguf")
OUT = os.path.join(ROOT, "trit-rs", "testdata")
MATS = {"attn_q": "blk.10.attn_q.weight", "ffn_up": "blk.10.ffn_up.weight", "ffn_down": "blk.10.ffn_down.weight"}
GROUP, R, SB = 64, 0.8, 16


def load_tensors(names):
    rd = GGUFReader(GGUF)
    out = {}
    for t in rd.tensors:
        if t.name in names:
            assert t.tensor_type == GGMLQuantizationType.BF16, t.tensor_type
            w = (np.asarray(t.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            out[t.name] = np.ascontiguousarray(w.reshape(tuple(int(x) for x in reversed(t.shape))))
    return out


def make_x(cols, seed):
    """Post-RMSNorm-like activation: N(0,1) with ~0.5% outlier channels at ~15x (stresses int8 x-quant)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(cols).astype(np.float32)
    idx = rng.choice(cols, max(1, cols // 200), replace=False)
    x[idx] *= 15.0
    return x


def q8_requant(W):
    rows, cols = W.shape
    b = W.reshape(rows, cols // 32, 32)
    amax = np.abs(b).max(2)
    d = (amax / 127.0).astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0).astype(np.float32)
    q = np.clip(np.rint(b * inv[..., None]), -127, 127).astype(np.int8)
    return q.reshape(rows, cols), d


def main():
    W_all = load_tensors(set(MATS.values()))
    for i, (name, tname) in enumerate(MATS.items()):
        W = W_all[tname]
        rows, cols = W.shape
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        T, alpha = packing.ternarize_twn(W, group=GROUP, r=R)
        a16 = alpha.astype(np.float16)
        files = {}

        def wr(fn, arr):
            arr = np.ascontiguousarray(arr)
            arr.astype(arr.dtype.newbyteorder("<"), copy=False).tofile(os.path.join(d, fn))
            files[fn] = [str(arr.dtype), list(arr.shape)]

        wr("scales_f16.bin", a16.view(np.uint16))
        wr("codes_i8.bin", T)
        hdr = {"name": name, "tensor": tname, "rows": rows, "cols": cols, "group": GROUP, "r": R}
        for fmt in ("trit5", "2bit", "bitmap"):
            p = packing.pack(T, fmt, group=GROUP, **({"sb": SB} if fmt == "bitmap" else {}))
            assert np.array_equal(packing.unpack(p), T)
            hdr["pc"] = p["pc"]
            hdr[f"bpw_{fmt}"] = packing.bpw(p)
            if fmt == "bitmap":
                wr("bitmap_bitmap.bin", p["bitmap"])
                wr("bitmap_signs.bin", p["signs"])
                wr("bitmap_sb_off.bin", p["sb_off"].astype(np.uint32))
                hdr["bitmap_sb"] = p["sb"]
                hdr["bitmap_nnz"] = p["nnz"]
            else:
                wr(f"{fmt}.bin", p["data"])
        hdr["p0"] = packing.entropy_bits(T)["p0"]
        x = make_x(cols, seed=1000 + i)
        hdr["x_seed"] = 1000 + i
        wr("x.bin", x)
        Wd = (T.reshape(rows, -1, GROUP).astype(np.float32) * a16.astype(np.float32)[..., None]).reshape(rows, cols)
        y = (T.reshape(rows, -1, GROUP).astype(np.float64) * a16.astype(np.float64)[..., None]).reshape(rows, cols) \
            @ x.astype(np.float64)
        wr("y_ref.bin", y.astype(np.float64))
        wr("w_f32.bin", Wd)
        q, s = q8_requant(Wd)
        wr("q8_w.bin", q)
        wr("q8_scales.bin", s)
        yq = (q.reshape(rows, -1, 32).astype(np.float64) * s.astype(np.float64)[..., None]).reshape(rows, cols) \
            @ x.astype(np.float64)
        wr("y_q8_ref.bin", yq)
        hdr["files"] = files
        with open(os.path.join(d, "header.json"), "w") as f:
            json.dump(hdr, f, indent=1)
        print(name, rows, cols, f"p0={hdr['p0']:.3f}",
              {k: round(v, 4) for k, v in hdr.items() if k.startswith("bpw_")})


if __name__ == "__main__":
    main()
