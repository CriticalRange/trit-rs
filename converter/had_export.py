"""Export the ffn_down online-Hadamard spec (converter/pipeline/had_down.py) for trit-rs.

python converter/had_export.py
Writes engine/trit-rs/testdata/had/ (raw little-endian, shapes in header.json):
  h12.bin    int8   (12, 12)   Paley-I Hadamard H12 (had_down.paley12())
  signs.bin  int8   (6144,)    s = +-1 from numpy default_rng(1234) (had_down.signs())
  u.bin      f32    (n, 6144)  test inputs: 2 x N(0,1), 1 SwiGLU-like heavy-tailed, 1 with a few huge outliers
  ref.bin    f64    (n, 6144)  had_down.transform_T(u) = u @ Hd  (float64)
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "pipeline"))
import had_down  # noqa: E402

OUT = os.path.join(ROOT, "trit-rs", "testdata", "had")


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(7)
    N = had_down.N
    g, up = rng.standard_normal(N), rng.standard_normal(N)
    swiglu = g / (1 + np.exp(-g)) * up
    outl = rng.standard_normal(N) * 0.1
    outl[rng.choice(N, 6, replace=False)] = [40, -35, 60, -80, 25, 100]
    u = np.stack([rng.standard_normal(N), rng.standard_normal(N) * 3, swiglu, outl]).astype(np.float32)
    ref = had_down.transform_T(u.astype(np.float64))
    assert np.allclose(ref, u.astype(np.float64) @ had_down.matrix(), atol=1e-9)
    files = {}
    for fn, a in [("h12.bin", had_down.paley12().astype(np.int8)), ("signs.bin", had_down.signs().astype(np.int8)),
                  ("u.bin", u), ("ref.bin", ref.astype(np.float64))]:
        a = np.ascontiguousarray(a)
        a.tofile(os.path.join(OUT, fn))
        files[fn] = [str(a.dtype), list(a.shape)]
    json.dump({"n": int(u.shape[0]), "dim": N, "seed": had_down.SEED, "files": files},
              open(os.path.join(OUT, "header.json"), "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
