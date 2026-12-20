"""Export the quantized output heads from converter/head_eval.py (calib/head/q_*.npz) for trit-rs tests/bench.

python converter/head_export.py [--n-x 4]
Writes engine/trit-rs/testdata/head/ (raw little-endian arrays, shapes in header.json):
  x.bin        f32 (n_x, 2048)   real final hidden states (test chunk 0, positions 256.. of calib/head/test_h.npy)
  q8_w.bin     i8  (V, 2048)     q8_0 codes;              q8_d.bin  f32 (V, 64)  per-32 scales (fp16 values)
  q4_qs.bin    u8  (V*1024,)     q4_0_gptq, u = q+8, Q4_0 nibble layout (byte j of each 32-block = u[j] | u[j+16]<<4)
  q4_d.bin     u16 (V, 64)       fp16 d (value = d*(u-8))
  q2_data.bin  u8  (V*512,)      q2_64_gptq codes 0..3, 4/byte LSB-first (same bit layout as packing "2bit")
  q2_d.bin, q2_m.bin  u16 (V, 32)  fp16 d, m (value = d*c + m)
  tern_data.bin u8 (V*512,)      tern_gptq, packing.pack(T, "2bit")["data"];  tern_s.bin u16 (V, 32) fp16 alpha
  y_<q8|q4|q2|tern|f32>.bin  f64 (n_x, V)  float64 reference logits of each head (f32 = the BF16 head)
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "pipeline"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import packing  # noqa: E402

HD = os.path.join(ROOT, "calib", "head")
OUT = os.path.join(ROOT, "trit-rs", "testdata", "head")
V, D = 151936, 2048


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-x", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    files = {}

    def wr(fn, arr):
        arr = np.ascontiguousarray(arr)
        arr.tofile(os.path.join(OUT, fn))
        files[fn] = [str(arr.dtype), list(arr.shape)]

    x = np.load(os.path.join(HD, "test_h.npy"))[0, :a.n_x].astype(np.float32)
    wr("x.bin", x)
    xd = x.astype(np.float64)

    def ref(name, deq):  # deq(r0, r1) -> float64 rows
        y = np.zeros((a.n_x, V))
        for r0 in range(0, V, 8192):
            y[:, r0:r0 + 8192] = xd @ deq(r0, min(V, r0 + 8192)).T
        wr(f"y_{name}.bin", y)

    import head_eval
    W = head_eval.load_head().numpy()
    ref("f32", lambda r0, r1: W[r0:r1].astype(np.float64))
    del W

    z = np.load(os.path.join(HD, "q_q8_0.npz"))
    c, d = z["codes"], z["d"].astype(np.float32)
    wr("q8_w.bin", c)
    wr("q8_d.bin", d)
    ref("q8", lambda r0, r1: (c[r0:r1].reshape(r1 - r0, -1, 32) * d[r0:r1, :, None].astype(np.float64)).reshape(r1 - r0, D))

    z = np.load(os.path.join(HD, "q_q4_0_gptq.npz"))
    c, d = z["codes"], z["d"]
    u = (c.astype(np.int16) + 8).astype(np.uint8).reshape(-1, 32)
    wr("q4_qs.bin", (u[:, :16] & 15) | ((u[:, 16:] & 15) << 4))
    wr("q4_d.bin", d.view(np.uint16))
    ref("q4", lambda r0, r1: (c[r0:r1].reshape(r1 - r0, -1, 32) * d[r0:r1, :, None].astype(np.float64)).reshape(r1 - r0, D))

    z = np.load(os.path.join(HD, "q_q2_64_gptq.npz"))
    c, d, m = z["codes"], z["d"], z["m"]
    cc = c.astype(np.uint8).reshape(-1, 4)
    wr("q2_data.bin", cc[:, 0] | (cc[:, 1] << 2) | (cc[:, 2] << 4) | (cc[:, 3] << 6))
    wr("q2_d.bin", d.view(np.uint16))
    wr("q2_m.bin", m.view(np.uint16))
    ref("q2", lambda r0, r1: (c[r0:r1].reshape(r1 - r0, -1, 64) * d[r0:r1, :, None].astype(np.float64)
                              + m[r0:r1, :, None].astype(np.float64)).reshape(r1 - r0, D))

    z = np.load(os.path.join(HD, "q_tern_gptq.npz"))
    T, s = z["codes"], z["d"]
    p = packing.pack(T, "2bit", group=64)
    assert np.array_equal(packing.unpack(p), T)
    wr("tern_data.bin", p["data"])
    wr("tern_s.bin", s.view(np.uint16))
    ref("tern", lambda r0, r1: (T[r0:r1].reshape(r1 - r0, -1, 64) * s[r0:r1, :, None].astype(np.float64)).reshape(r1 - r0, D))

    json.dump({"rows": V, "cols": D, "n_x": a.n_x, "files": files}, open(os.path.join(OUT, "header.json"), "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
