"""Tests + report for converter/pipeline/packing.py.  Run from root:  python converter/pipeline/test_packing.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import packing as P  # noqa: E402

MODEL = "models/Qwen3-1.7B-BF16.gguf"


def random_T(rows, cols, p0, rng):
    u = rng.random((rows, cols))
    s = np.where(rng.random((rows, cols)) < 0.5, -1, 1)
    return np.where(u < p0, 0, s).astype(np.int8)


def check_all(name, T, rows_out):
    e = P.entropy_bits(T)
    row = {"name": name, "shape": T.shape, "p0": e["p0"], "H": e["entropy"]}
    ok_all = True
    for fmt in P.FORMATS:
        p = P.pack(T, fmt, 64)
        ok = np.array_equal(P.unpack(p), T)
        ok_all &= ok
        row[fmt] = P.bpw(p)
        if fmt == "adaptive":
            row["bm_blocks"] = p["n_bitmap_blocks"] / p["n_blocks"]
    # random-access block decode for bitmap
    pb = P.pack(T, "bitmap", 64)
    flat = P._to_blocks(T)[0]
    for b in np.random.default_rng(1).integers(0, flat.shape[0], 50):
        ok_all &= np.array_equal(P.unpack_bitmap_block(pb, int(b)), flat[b])
    row["ok"] = bool(ok_all)
    rows_out.append(row)
    assert ok_all, f"round-trip failed for {name}"


def print_table(rows):
    hdr = f"{'matrix':<24}{'p0':>7}{'H(bound)':>9}{'2bit':>7}{'trit5':>7}{'bitmap':>8}{'adapt':>7}{'bm%':>6}  ok"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['name']:<24}{r['p0']:7.3f}{r['H']:9.4f}{r['2bit']:7.3f}{r['trit5']:7.4f}{r['bitmap']:8.4f}"
              f"{r['adaptive']:7.4f}{100 * r['bm_blocks']:6.1f}  {r['ok']}")


def load_bf16(names):
    from gguf import GGUFReader
    rd = GGUFReader(MODEL)
    out = {}
    for t in rd.tensors:
        if t.name in names:
            u = np.asarray(t.data).view(np.uint16)
            w = (u.astype(np.uint32) << 16).view(np.float32)
            out[t.name] = w.reshape(int(t.shape[1]), int(t.shape[0])) if w.ndim == 1 else w
    return out


def main():
    rng = np.random.default_rng(0)
    rows = []
    # edge cases: odd shapes (padding), all-zero, all-nonzero
    for name, T in [("rand 7x300 p0=.4", random_T(7, 300, 0.4, rng)),
                    ("all zero 4x256", np.zeros((4, 256), np.int8)),
                    ("no zero 4x512", random_T(4, 512, 0.0, rng))]:
        check_all(name, T, rows)
    for p0 in (0.1, 0.3, 0.5, 0.7):
        check_all(f"rand 1024x2048 p0={p0}", random_T(1024, 2048, p0, rng), rows)

    real = {}
    if os.path.exists(MODEL):
        W = load_bf16({"blk.10.ffn_down.weight", "blk.10.attn_q.weight"})
        for k, w in W.items():
            T, _ = P.ternarize_twn(w, 64, 0.7)
            real[k] = (w, T)
            check_all(f"{k.replace('.weight', '')} {w.shape[0]}x{w.shape[1]}", T, rows)
    else:
        print(f"[skip] {MODEL} not found")
    print("\n== Round-trip / bits-per-weight (codes only; bm% = adaptive blocks using bitmap) ==")
    print_table(rows)

    if real:
        for k, (w, _) in real.items():
            print(f"\n== TWN threshold sweep, group 64: {k} ==")
            print(f"{'r':>5}{'rel_err':>9}{'p0':>7}{'H':>8}{'bitmap':>8}{'adapt':>8}")
            for r in P.rate_distortion_threshold(w, group=64):
                print(f"{r['r']:5.2f}{r['rel_err']:9.4f}{r['p0']:7.3f}{r['entropy']:8.4f}"
                      f"{r['bitmap_bpw']:8.4f}{r['adaptive_bpw']:8.4f}")

    print("\n== numpy unpack throughput, 6144x2048 ==")
    if real and "blk.10.ffn_down.weight" in real:
        T = real["blk.10.ffn_down.weight"][1]
        T = T.T.copy() if T.shape != (6144, 2048) else T
    else:
        T = random_T(6144, 2048, 0.45, rng)
    print(f"p0={P.entropy_bits(T)['p0']:.3f}, shape {T.shape}")
    for fmt in P.FORMATS:
        r = P.unpack_throughput(T, fmt)
        print(f"{fmt:<9} {r['seconds'] * 1e3:8.1f} ms  {r['Mweights_per_s']:8.0f} Mw/s  "
              f"{r['GB_per_s_packed']:6.3f} GB/s packed-in")
    print("\nALL OK")


if __name__ == "__main__":
    main()
