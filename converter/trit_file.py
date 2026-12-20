"""Read safetensors (NumPy only, no PyTorch) and read / write .trit files."""
import glob
import json
import os
import struct

import numpy as np

MAGIC = b"TRITMDL1"
ALIGN = 64
HF_DTYPE = {"BF16": "bfloat16", "F32": "float32", "F16": "float16"}
_NP = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "U8": np.uint8, "I8": np.int8}


class HFSrc:
    """Lazy (memory-mapped) reader of a model folder with one or several .safetensors files."""

    def __init__(self, d):
        self.dir = d
        self.config = self.json("config.json")
        self.entries = {}
        files = sorted(glob.glob(os.path.join(glob.escape(d), "*.safetensors")))
        if not files:
            raise SystemExit(f"no .safetensors file in {d}")
        for fn in files:
            with open(fn, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            for k, v in header.items():
                if k != "__metadata__":
                    self.entries[k] = (fn, 8 + n + v["data_offsets"][0], v["dtype"], tuple(v["shape"]))

    def json(self, name, default=None):
        p = os.path.join(self.dir, name)
        if not os.path.exists(p):
            return default
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    def shape(self, name):
        return self.entries[name][3]

    def dtype(self, name):
        return self.entries[name][2]

    def raw(self, name):
        """The tensor as stored (BF16 as uint16 bit patterns), memory-mapped."""
        fn, off, dtype, shape = self.entries[name]
        return np.memmap(fn, dtype=_NP[dtype], mode="r", offset=off, shape=shape or (1,))

    def tensor(self, name):
        """A floating point tensor as float32 (exact for BF16 and F16)."""
        a = self.raw(name)
        if self.dtype(name) == "BF16":
            return (np.asarray(a).astype(np.uint32) << 16).view(np.float32)
        return np.ascontiguousarray(a, np.float32)


def enc_f32(w):
    w = np.ascontiguousarray(w, np.float32)
    return {"type": "f32", "shape": list(w.shape)}, {"data": w.reshape(-1)}


def enc_bf16(w):
    u = np.ascontiguousarray(w, np.float32).view(np.uint32)
    b = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)      # round to nearest even
    return {"type": "bf16", "shape": list(np.shape(w))}, {"data": b.reshape(-1)}


class Writer:
    """Arrays are streamed to a temporary data file; the JSON header is written in front at the end."""

    def __init__(self, path):
        self.path = path
        self.tmp = open(path + ".data.tmp", "wb")
        self.off = 0
        self.tensors = {}

    def _align(self):
        pad = (-self.off) % ALIGN
        self.tmp.write(b"\0" * pad)
        self.off += pad

    def add(self, name, info, arrays):
        info = dict(info, arrays={})
        for k, a in arrays.items():
            b = np.ascontiguousarray(a).tobytes()
            self._align()
            info["arrays"][k] = [self.off, len(b)]
            self.tmp.write(b)
            self.off += len(b)
        self.tensors[name] = info

    def add_chunked(self, name, info, chunks):
        """Like add() for a big tensor that comes in pieces (dicts with the same keys)."""
        info = dict(info, arrays={})
        self._align()
        first, start = None, self.off
        for ch in chunks:
            first = first or next(iter(ch))
            b = np.ascontiguousarray(ch[first]).tobytes()
            self.tmp.write(b)
            self.off += len(b)
        info["arrays"][first] = [start, self.off - start]
        self.tensors[name] = info

    def close(self, header):
        self.tmp.close()
        header = dict(header, tensors=self.tensors)
        hj = json.dumps(header, separators=(",", ":")).encode()
        pad = (-(len(MAGIC) + 8 + len(hj))) % ALIGN
        with open(self.path, "wb") as f:
            f.write(MAGIC)
            f.write(struct.pack("<Q", len(hj) + pad))
            f.write(hj + b" " * pad)
            with open(self.path + ".data.tmp", "rb") as d:
                while True:
                    blk = d.read(1 << 24)
                    if not blk:
                        break
                    f.write(blk)
        os.remove(self.path + ".data.tmp")


def read_trit(path):
    """-> (header dict, data memmap, fn(name) -> dict of raw uint8 arrays)."""
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise SystemExit(f"{path} is not a .trit file")
        hl = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hl))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=16 + hl)

    def arrays(name):
        return {k: data[o:o + n] for k, (o, n) in header["tensors"][name]["arrays"].items()}

    return header, data, arrays
