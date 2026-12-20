"""Lazy GGUF tensor access and a streaming GGUF writer (one tensor in RAM at a time).

GGUFSource(path)
  .meta   {"arch", "kv", "order"}  -- same format as gguf_io.load's meta (so gguf_io.config(meta) works)
  .cfg    gguf_io.config(meta) + calib-style keys (n_kv_head, eps) and "tied" (no output.weight)
  .names, .shape(name) (numpy (out, in) order), .qtype(name)
  .raw(name)          raw tensor data as stored (uint16 for BF16, float32, float16, uint8 bytes for quant types)
  .get(name)          float32 ndarray (BF16/F16/F32 only)
  .rows(name, idx)    float32 rows idx of a 2D tensor, read in chunks (e.g. embedding gather without loading it all)
  Data is read with plain seek+read at GGUFReader's offsets (not via the memmap), so it is private memory that is
  freed when the array dies and the process working set is not inflated by mapped file pages.

StreamWriter(path, meta, specs)       specs: list of (name, shape, kind), kind "BF16" | "F32" | GGMLQuantizationType
  writes header + KV + all tensor infos immediately, then .write(name, array) must be called in spec order
  (float arrays are converted: BF16 round-to-nearest-even like gguf_io.save; raw uint16/uint8 data passed through
  when its dtype already matches). .close() checks that every tensor was written.

copy(src, dst)     stream-copy a GGUF (verification of the writer); peak_mem() -> dict of process peak memory (GB).
"""
import os, sys
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as QT, GGUFValueType

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gguf_io  # noqa: E402  (read-only use: bf16 helpers, config)

bf16_to_f32 = gguf_io.bf16_to_f32
f32_to_bf16 = gguf_io.f32_to_bf16
_SKIP_KEYS = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}
_NP = {QT.BF16: np.uint16, QT.F32: np.float32, QT.F16: np.float16}


def peak_mem():
    import psutil
    m = psutil.Process().memory_info()
    return {"rss_gb": round(m.rss / 2**30, 2), "peak_wset_gb": round(getattr(m, "peak_wset", 0) / 2**30, 2),
            "peak_private_gb": round(getattr(m, "peak_pagefile", 0) / 2**30, 2)}


class GGUFSource:
    def __init__(self, path):
        self.path = path
        r = GGUFReader(path)
        kv, arch = [], None
        for key, f in r.fields.items():
            if key == "general.architecture":
                arch = f.contents()
            if key in _SKIP_KEYS:
                continue
            vtype = f.types[0]
            sub = f.types[1] if vtype == GGUFValueType.ARRAY else None
            kv.append((key, f.contents(), vtype, sub))
        self.info = {}
        for t in r.tensors:
            self.info[t.name] = (t.tensor_type, tuple(int(x) for x in reversed(t.shape.tolist())),
                                 int(t.data_offset), int(t.n_bytes))
        self.meta = {"arch": arch, "kv": kv, "order": [t.name for t in r.tensors]}
        del r
        c = gguf_io.config(self.meta)
        c.update(n_kv_head=c["n_head_kv"], eps=c["rms_eps"], tied="output.weight" not in self.info)
        self.cfg = c

    @property
    def names(self):
        return self.meta["order"]

    def shape(self, name):
        return self.info[name][1]

    def qtype(self, name):
        return self.info[name][0]

    def kv(self, key, default=None):
        for k, v, _, _ in self.meta["kv"]:
            if k == key:
                return v
        return default

    def _read(self, off, nbytes, dtype=np.uint8):
        with open(self.path, "rb") as f:
            f.seek(off)
            return np.fromfile(f, dtype=dtype, count=nbytes // np.dtype(dtype).itemsize)

    def raw(self, name):
        qt, shape, off, nb = self.info[name]
        if qt in _NP:
            return self._read(off, nb, _NP[qt]).reshape(shape)
        return self._read(off, nb)

    @staticmethod
    def _to_f32(a, qt):
        if qt == QT.BF16:
            return bf16_to_f32(a)
        return np.asarray(a, dtype=np.float32)

    def get(self, name):
        qt = self.info[name][0]
        if qt not in _NP:
            raise ValueError(f"{name}: unsupported tensor type {qt.name}")
        return np.ascontiguousarray(self._to_f32(self.raw(name), qt))

    def rows(self, name, idx, chunk=8192):
        """float32 rows idx (any order, repeats allowed) of a 2D BF16/F16/F32 tensor."""
        qt, (R, C), off, nb = self.info[name]
        dt = _NP[qt]
        isz = np.dtype(dt).itemsize
        idx = np.asarray(idx)
        out = np.empty((len(idx), C), np.float32)
        order = np.argsort(idx, kind="stable")
        s = idx[order]
        for r0 in range(0, R, chunk):
            r1 = min(R, r0 + chunk)
            lo, hi = np.searchsorted(s, r0), np.searchsorted(s, r1)
            if lo == hi:
                continue
            blk = self._read(off + r0 * C * isz, (r1 - r0) * C * isz, dt).reshape(r1 - r0, C)
            out[order[lo:hi]] = self._to_f32(blk[s[lo:hi] - r0], qt)
        return out


class StreamWriter:
    def __init__(self, path, meta, specs):
        self.w = w = GGUFWriter(str(path), meta["arch"])
        for key, val, vtype, sub in meta["kv"]:
            w.add_key_value(key, val, vtype, sub_type=sub)
        self.kinds = {}
        self.pending = []
        for name, shape, kind in specs:
            shape = tuple(int(x) for x in shape)
            n = int(np.prod(shape))
            if kind == "BF16":
                w.add_tensor_info(name, shape, np.dtype(np.uint16), 2 * n, raw_dtype=QT.BF16)
            elif kind == "F32":
                w.add_tensor_info(name, shape, np.dtype(np.float32), 4 * n)
            elif kind == "F16":
                w.add_tensor_info(name, shape, np.dtype(np.float16), 2 * n)
            else:  # quantized raw bytes: shape is the logical numpy shape, nbytes from type size
                bs, ts = gguf_io.gguf.GGML_QUANT_SIZES[kind]
                nb = n // bs * ts
                w.add_tensor_info(name, shape, np.dtype(np.float32), nb, raw_dtype=kind)  # float32 dtype: keep shape
            self.kinds[name] = kind
            self.pending.append(name)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        self.i = 0

    @property
    def next_name(self):
        return self.pending[self.i] if self.i < len(self.pending) else None

    def write(self, name, a):
        if name != self.next_name:
            raise ValueError(f"expected tensor {self.next_name!r}, got {name!r}")
        kind = self.kinds[name]
        a = np.asarray(a)
        if kind == "BF16":
            data = a if a.dtype == np.uint16 else f32_to_bf16(a)
        elif kind == "F32":
            data = np.ascontiguousarray(a, dtype=np.float32)
        elif kind == "F16":
            data = a if a.dtype == np.float16 else np.ascontiguousarray(a, dtype=np.float16)
        else:
            data = np.ascontiguousarray(a).view(np.uint8)
        self.w.write_tensor_data(np.ascontiguousarray(data))
        self.i += 1

    def close(self):
        if self.i != len(self.pending):
            raise RuntimeError(f"only {self.i}/{len(self.pending)} tensors written; next {self.next_name}")
        self.w.close()


def _kind(qt):
    return {QT.BF16: "BF16", QT.F32: "F32", QT.F16: "F16"}.get(qt, qt)


def copy(src, dst):
    S = GGUFSource(src)
    W = StreamWriter(dst, S.meta, [(n, S.shape(n), _kind(S.qtype(n))) for n in S.names])
    for n in S.names:
        W.write(n, S.raw(n))
    W.close()
    return S


def compare(a_path, b_path, verbose=False):
    """Tensor-by-tensor raw equality of two GGUFs (names compared as sets). Returns dict."""
    A, B = GGUFSource(a_path), GGUFSource(b_path)
    res = {"only_a": sorted(set(A.names) - set(B.names)), "only_b": sorted(set(B.names) - set(A.names)),
           "mismatch": {}, "n_equal": 0}
    for n in A.names:
        if n not in B.info:
            continue
        x, y = A.raw(n), B.raw(n)
        if A.qtype(n) != B.qtype(n) or x.shape != y.shape:
            res["mismatch"][n] = "type/shape"
            continue
        d = int(np.count_nonzero(x != y))
        if d:
            res["mismatch"][n] = d
        else:
            res["n_equal"] += 1
        if verbose and d:
            print(n, d, flush=True)
    kva = {k: v for k, v, _, _ in A.meta["kv"]}
    kvb = {k: v for k, v, _, _ in B.meta["kv"]}
    res["kv_equal"] = kva.keys() == kvb.keys() and all(_eq(kva[k], kvb[k]) for k in kva)
    return res


def _eq(a, b):
    try:
        return bool(np.all(np.asarray(a) == np.asarray(b))) if not isinstance(a, str) else a == b
    except Exception:
        return a == b


if __name__ == "__main__":
    import argparse, json, filecmp, time
    ap = argparse.ArgumentParser(description="stream-copy a GGUF and verify")
    ap.add_argument("src"); ap.add_argument("dst")
    a = ap.parse_args()
    t = time.time()
    copy(a.src, a.dst)
    print(f"copied in {time.time() - t:.0f}s", peak_mem(), flush=True)
    print("byte-identical file:", filecmp.cmp(a.src, a.dst, shallow=False))
    r = compare(a.src, a.dst)
    print(json.dumps({k: (v if k != "mismatch" else len(v)) for k, v in r.items()}))
