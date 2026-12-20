"""Losslessly repack an existing .trit file (no original weights needed): ternary groups <-> 5 trits per byte.

python converter/pipeline/repack_t5.py IN.trit OUT.trit [--unpack] [--strip-head-q4]

OUT must not exist. After writing, every array of OUT (mixed2 codes expanded) is compared byte for byte with IN.
--strip-head-q4 (gemma4 files) drops the stored Q4_0 head screen; the engine builds it at load.
Format: engine/trit-rs/FORMAT.md, "pack t5".
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import export_trit as et


def plain(info, arr):
    """(info, arrays) with mixed2 codes in the two-bit form."""
    if info.get("pack") != "t5":
        return info, arr
    out = {("codes" if k == "codes_t5" else k): (et.unpack_t5(info, arr) if k == "codes_t5" else v) for k, v in arr.items()}
    return {k: v for k, v in info.items() if k != "pack"}, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--unpack", action="store_true", help="write the plain two-bit form")
    ap.add_argument("--strip-head-q4", action="store_true", help="gemma4: drop lm_head.weight.q4 (built at load)")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; choose a new file name")
    header, _, arrays = et.read_trit(a.src)
    drop = set()
    if a.strip_head_q4:
        if header.get("arch") != "gemma4":
            raise SystemExit("--strip-head-q4: only the gemma4 loader can rebuild the head screen")
        drop = {"lm_head.weight.q4"}
    keep = {n: i for n, i in header["tensors"].items() if n not in drop}
    w = et.Writer(a.out, pack5=not a.unpack)
    for name, info in keep.items():
        i, arr = plain(info, arrays(name)) if a.unpack else (info, arrays(name))
        w.add(name, i, arr)
    top = {k: v for k, v in header.items() if k != "tensors"}
    if drop and "flags" in top:
        top["flags"] = {**top["flags"], "head": "q8_0 (embed_tokens); q4_0 screen built at load"}
    w.close(top)

    h2, _, arrays2 = et.read_trit(a.out)
    assert list(h2["tensors"]) == list(keep)
    packed = 0
    for name, info in keep.items():
        i0, a0 = plain(info, arrays(name))
        i1, a1 = plain(h2["tensors"][name], arrays2(name))
        packed += h2["tensors"][name].get("pack") == "t5"
        strip = lambda i: {k: v for k, v in i.items() if k != "arrays"}
        assert strip(i0) == strip(i1) and a0.keys() == a1.keys(), name
        for k in a0:
            assert np.array_equal(a0[k], a1[k]), (name, k)
    s0, s1 = os.path.getsize(a.src), os.path.getsize(a.out)
    print(f"{a.out}: {s0} -> {s1} bytes ({(s1 - s0) / 2**20:+.1f} MiB), {packed} tensors packed, {len(header['tensors']) - len(keep)} dropped, all kept arrays identical")


if __name__ == "__main__":
    main()
