"""Export a Trit model to a single packed `models/<name>.trit` file for trit-rs (format: engine/trit-rs/FORMAT.md).

python converter/pipeline/export_trit.py --name full --codes models/codes_full --base models/trit_full.gguf [--verify]
python converter/pipeline/export_trit.py --name dbg --base models/rot_r.gguf --fallback f32        # unquantized debug
python converter/pipeline/export_trit.py --name hyb --codes models/codes_test --base models/rot_r.gguf --fallback q8_0

  --codes DIR   models/codes_<run>/<tensor>.npz from convert.py --save-codes (codes, theta, types, grids, had_down,
                W_eff).  Block linears with an npz are written as `mixed2` (2-bit codes + fp16 theta + type bitmask).
  --base GGUF   source of everything else (token_embd, output head, norms) and of block linears without an npz
                (written as --fallback: f32 | q8_0).  For a rotated run use rot_r.gguf or the fake-quant
                trit_<run>.gguf (same non-linear tensors).  `rotated` is detected from an explicit output.weight with
                all-ones norms.
  --head-q4 rtn  the Q4_0 screen of the two-stage head is plain RTN (the GPTQ head study was done on the unrotated
                tied head; a GPTQ Q4 head for the rotated untied head is future work).
  --verify      re-read the written file, dequantize every mixed2 matrix and require bit-exact equality with the
                npz W_eff (fp16), check Q8/Q4/f32 tensors against the source, and report.
Peak RAM ~3 GB (tensors are read one at a time from a memory-mapped GGUF).

Architecture: selected from the --base metadata (GGUF general.architecture, or HF config.json model_type), or
--arch.  Model-family knowledge (tensor lists, norms, config keys) lives in converter/pipeline/arch/.

Gemma 4 (arch "gemma4", format version 2, see FORMAT.md "gemma4"):
python converter/pipeline/export_trit.py --name gemma4_e2b --codes <out_dir>/codes --base <hf_model_dir> [--verify]
       [--ple q8_0|q4_0|bf16|f32] [--embd q8_0|f32|bf16] [--small auto|bf16|f16|f32|q8_0]
  --codes DIR   colab/gemma4_v1/trit_gemma.py output (codes/<hf_name>.npz with codes/theta/types/grids/group and the
                per-matrix online-Hadamard fields had/had_n/had_seed/had_kind; W_eff optional).
  --base DIR    the original HF checkpoint (config.json, *.safetensors [+ index], tokenizer.json); read lazily tensor by
                tensor (big tables in row chunks), vision/audio towers are skipped.
  --verify      mixed2 bit-exact vs W_eff (or vs an independent decode of the npz codes when W_eff was not saved),
                Hadamard metadata and signs round-trip, f32/bf16 tensors exact, q8_0/q4_0 within rounding.
Peak RAM ~1 GB beyond one decoder matrix (the 262144 x 8960 PLE table is streamed in row chunks).
"""
import argparse, glob, json, os, struct, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import gguf_io
import arch as archs
from gguf import GGUFReader

MAGIC = b"TRITMDL1"
ALIGN = 64
GROUP = 64
GRID_AFFINE = {"sym": (1.0, -1.0), "u4": (2.0, -3.0)}   # level(code c) = theta * (A*c + B)
BLK_LINEARS = archs.QWEN3.BLK_LINEARS      # kept for importers


# ------------------------------------------------------------------------------------------------ GGUF access
class Src:
    def __init__(self, path):
        self.path = path
        self.r = GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}

    def field(self, k, default=None):
        f = self.r.fields.get(k)
        return default if f is None else f.contents()

    def tensor(self, name):
        t = self.t[name]
        tt = t.tensor_type.name
        if tt == "BF16":
            a = gguf_io.bf16_to_f32(np.asarray(t.data).view(np.uint16))
        elif tt == "F32":
            a = np.array(t.data, dtype=np.float32)
        elif tt == "F16":
            a = np.asarray(t.data).view(np.float16).astype(np.float32)
        else:
            raise ValueError(f"{name}: unsupported type {tt}")
        return np.ascontiguousarray(a.reshape(tuple(int(x) for x in reversed(t.shape.tolist()))))

    def adapter(self):
        return archs.from_gguf_arch(self.field("general.architecture", "qwen3"))

    def config(self, ad=None):
        ad = ad or self.adapter()
        return ad.engine_config(self.field, len(self.r.fields["tokenizer.ggml.tokens"].data))

    def vocab(self):
        return [str(s) for s in self.r.fields["tokenizer.ggml.tokens"].contents()]


# ------------------------------------------------------------------------------------------------ HF safetensors access
class HFSrc:
    """Lazy reader of an HF checkpoint directory (single or sharded safetensors). Tensors as float32 numpy."""

    def __init__(self, d):
        from safetensors import safe_open
        self.dir = d
        self.config = self.json("config.json")
        idx = os.path.join(d, "model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx, encoding="utf-8") as f:
                wm = json.load(f)["weight_map"]
        else:
            files = sorted(glob.glob(os.path.join(d, "*.safetensors")))
            assert files, f"no safetensors in {d}"
            wm = {}
            for fn in files:
                with safe_open(fn, framework="pt") as h:
                    wm.update({k: os.path.basename(fn) for k in h.keys()})
        self.where = wm
        self._open = {}
        self._safe_open = safe_open

    def json(self, name, default=None):
        p = os.path.join(self.dir, name)
        if not os.path.exists(p):
            return default
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    def _h(self, name):
        fn = self.where[name]
        if fn not in self._open:
            self._open[fn] = self._safe_open(os.path.join(self.dir, fn), framework="pt")
        return self._open[fn]

    def has(self, name):
        return name in self.where

    def shape(self, name):
        return tuple(int(x) for x in self._h(name).get_slice(name).get_shape())

    def dtype(self, name):
        return str(self._h(name).get_slice(name).get_dtype())          # "BF16", "F32", "F16"

    def tensor(self, name):
        return np.ascontiguousarray(self._h(name).get_tensor(name).float().numpy())

    def rows(self, name, r0, r1):
        return np.ascontiguousarray(self._h(name).get_slice(name)[r0:r1].float().numpy())


# ------------------------------------------------------------------------------------------------ encoders
def f16_bits(a):
    return np.ascontiguousarray(np.asarray(a, np.float16)).view(np.uint16)


def pack2(codes):
    """codes uint8 (rows, cols) in 0..3 -> bytes, byte i = weights 4i..4i+3 at bits 0-1,2-3,4-5,6-7 (row-major)."""
    c = np.ascontiguousarray(codes, np.uint8).reshape(-1, 4)
    return (c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)).astype(np.uint8)


def unpack2(b, rows, cols):
    b = np.asarray(b, np.uint8)
    return np.stack([(b >> s) & 3 for s in (0, 2, 4, 6)], 1).reshape(rows, cols)


def enc_mixed2(npz, strict=True):
    """strict: the trit-rs CPU kernel layout needs cols % 256 == 0 (Qwen, all real Gemma 4 E2B matrices); the format
    itself only needs cols % 64 == 0 (non-strict: tiny test models)."""
    codes = np.asarray(npz["codes"]).astype(np.int16)
    theta = np.asarray(npz["theta"], np.float16)
    types = np.asarray(npz["types"]).astype(np.uint8)
    grids = [str(g) for g in np.asarray(npz["grids"]).tolist()]
    group = int(npz["group"])
    rows, cols = codes.shape
    G = cols // group
    assert group == GROUP and cols % (256 if strict else GROUP) == 0, (group, cols)
    assert theta.shape[:2] == (rows, G) and theta.shape[2] >= 1
    assert all(g in GRID_AFFINE for g in grids), f"unsupported grids {grids} (engine supports sym/u4 affine grids)"
    assert theta.shape[2] == 1 or not np.any(theta[:, :, 1:].astype(np.float32)), "only 1-parameter grids"
    assert types.max(initial=0) < len(grids)
    # sym groups use codes 0..2 (code 3 would be the duplicated padding level = +a; map it to 2 for safety)
    tcol = np.repeat(types, group, axis=1)
    n_bad = int(((tcol == 0) & (codes == 3)).sum()) if grids[0] == "sym" else 0
    if n_bad:
        codes = np.where((tcol == 0) & (codes == 3), 2, codes)
    assert codes.min() >= 0 and codes.max() <= 3
    if len(grids) == 1:
        grids = grids + ["u4"]                                     # type bit always 0
    tbits = np.packbits(types.reshape(-1).astype(np.uint8), bitorder="little")
    arrays = {"codes": pack2(codes.astype(np.uint8)), "theta": f16_bits(theta[:, :, 0]), "types": tbits}
    info = {"type": "mixed2", "shape": [rows, cols], "grids": grids, "group": group,
            "frac4": float(types.mean()), "sym_code3_fixed": n_bad}
    return info, arrays


# Lossless 5-trits-per-byte storage of 3-level groups (FORMAT.md "pack t5"). Group stream in row-major group order: a
# `sym` group is 13 bytes (byte k = sum_i code[5k+i] 3^i; the last byte holds codes 60..63), any other group keeps its
# 16 two-bit bytes.
POW3 = np.array([1, 3, 9, 27, 81], np.uint16)


def _t5_layout(info, types):
    rows, cols = info["shape"]
    n = rows * cols // GROUP
    ty = np.unpackbits(np.asarray(types, np.uint8), bitorder="little")[:n]
    sym = np.array([g == "sym" for g in info["grids"]])[ty]
    size = np.where(sym, 13, 16)
    return n, sym, np.cumsum(size) - size, int(size.sum())


def pack_t5(info, arr):
    """(info, arrays) of a mixed2 tensor -> packed form; unchanged if there is no 3-level group to gain from (or a
    sym group holds the padding code 3, which a trit cannot store)."""
    n, sym, off, total = _t5_layout(info, arr["types"])
    if info.get("pack") or not sym.any():
        return info, arr
    raw = np.asarray(arr["codes"], np.uint8).reshape(n, GROUP // 4)
    out = np.empty(total, np.uint8)
    out[off[~sym][:, None] + np.arange(16)] = raw[~sym]
    idx = np.flatnonzero(sym)
    for i in range(0, len(idx), 1 << 16):
        j = idx[i:i + (1 << 16)]
        r = raw[j]
        c = np.stack([(r >> s) & 3 for s in (0, 2, 4, 6)], 2).reshape(len(j), GROUP)
        if c.max() > 2:
            return info, arr
        c = np.concatenate([c, np.zeros((len(j), 1), np.uint8)], 1).reshape(len(j), 13, 5)
        out[off[j][:, None] + np.arange(13)] = (c * POW3).sum(2).astype(np.uint8)
    arrays = {("codes_t5" if k == "codes" else k): (out if k == "codes" else v) for k, v in arr.items()}
    return {**info, "pack": "t5"}, arrays


def unpack_t5(info, arr):
    """-> the plain two-bit `codes` array of a packed mixed2 tensor."""
    n, sym, off, total = _t5_layout(info, arr["types"])
    b = np.asarray(arr["codes_t5"], np.uint8)
    assert b.size == total, "codes_t5: wrong length"
    raw = np.empty((n, GROUP // 4), np.uint8)
    raw[~sym] = b[off[~sym][:, None] + np.arange(16)]
    idx = np.flatnonzero(sym)
    for i in range(0, len(idx), 1 << 16):
        j = idx[i:i + (1 << 16)]
        x = b[off[j][:, None] + np.arange(13)]
        c = ((x[:, :, None] // POW3) % 3).astype(np.uint8).reshape(len(j), 65)[:, :GROUP].reshape(len(j), 16, 4)
        raw[j] = c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)
    return raw.reshape(-1)


def dec_mixed2(info, arr):
    rows, cols = info["shape"]
    G = cols // GROUP
    c = unpack2(unpack_t5(info, arr) if info.get("pack") == "t5" else arr["codes"], rows, cols).astype(np.float32)
    th = np.asarray(arr["theta"]).view(np.float16).astype(np.float32).reshape(rows, G)
    ty = np.unpackbits(np.asarray(arr["types"], np.uint8), bitorder="little")[:rows * G].reshape(rows, G)
    A = np.array([GRID_AFFINE[g][0] for g in info["grids"]], np.float32)[ty]
    B = np.array([GRID_AFFINE[g][1] for g in info["grids"]], np.float32)[ty]
    lev = c.reshape(rows, G, GROUP) * A[:, :, None] + B[:, :, None]          # small exact integers
    return (lev * th[:, :, None]).reshape(rows, cols)                         # one f32 product = exact as npz W


def hi_grid(npz):
    """"q4" / "q8" for the codes npz of a `hi_kinds` matrix (converter grid q4: theta*{-8..7} -> `q4_0`; q8: theta*{-127..127}
    -> `q8_0`, group 32), else None."""
    g = [str(x) for x in np.asarray(npz["grids"]).tolist()]
    return g[0] if g in (["q4"], ["q8"]) else None


def is_hi_npz(npz):
    return hi_grid(npz) is not None


def enc_hi(npz):
    return enc_q4_hi(npz) if hi_grid(npz) == "q4" else enc_q8_hi(npz)


def enc_q8_hi(npz):
    """GPTQ-calibrated q8_0 linear (hi_kinds, hi_bits=8): .trit q8_0 layout (int8 q, fp16 d per 32, w = d * q) with q = code - 127
    from the converter's codes (0..254) and d = theta.  `hi` as for q4_0."""
    codes = np.asarray(npz["codes"]).astype(np.int16)
    theta = np.asarray(npz["theta"], np.float16)
    group = int(npz["group"])
    rows, cols = codes.shape
    assert group == 32 and cols % 32 == 0, (group, cols)
    assert theta.shape == (rows, cols // 32, 1), theta.shape
    assert codes.min() >= 0 and codes.max() <= 254, "q8 codes must be 0..254"
    assert not np.any(np.asarray(npz["types"])), "q8 grid has a single type"
    q = (codes - 127).astype(np.int8)
    info = {"type": "q8_0", "shape": [rows, cols], "hi": {"bits": 8, "grid": "q8", "group": 32}}
    return info, {"qs": q.reshape(-1), "d": f16_bits(theta.reshape(-1))}


def enc_q4_hi(npz):
    """GPTQ-calibrated q4_0 linear (hi_kinds): same bytes as enc_q4_0 (llama.cpp Q4_0 layout, w = d * (u - 8), nibble
    byte j = u[j] | u[j+16] << 4 per 32 weights), but d and u come from the converter's codes instead of RTN.
    `hi` marks it as a converter-quantized (Hadamard basis) matrix, not an RTN copy of a checkpoint tensor."""
    codes = np.asarray(npz["codes"]).astype(np.int16)
    theta = np.asarray(npz["theta"], np.float16)
    group = int(npz["group"])
    rows, cols = codes.shape
    assert group == 32 and cols % 32 == 0, (group, cols)
    assert theta.shape == (rows, cols // 32, 1), theta.shape
    assert codes.min() >= 0 and codes.max() <= 15, "q4 codes must be 0..15"
    assert not np.any(np.asarray(npz["types"])), "q4 grid has a single type"
    u = codes.reshape(-1, 32).astype(np.uint8)
    qs = (u[:, :16] | (u[:, 16:] << 4)).astype(np.uint8)
    info = {"type": "q4_0", "shape": [rows, cols], "hi": {"bits": 4, "grid": "q4", "group": 32}}
    return info, {"qs": qs.reshape(-1), "d": f16_bits(theta.reshape(-1))}


def rtn_mixed2_npz(W):
    """Data-free stand-in (speed tests only): per-group TWN ternary (threshold 0.7 mean|w|), all groups `sym`."""
    rows, cols = W.shape
    X = W.reshape(rows, cols // GROUP, GROUP)
    thr = 0.7 * np.abs(X).mean(2, keepdims=True)
    T = np.where(X > thr, 1, np.where(X < -thr, -1, 0))
    a = (np.abs(X) * (T != 0)).sum(2) / np.maximum((T != 0).sum(2), 1)
    a16 = a.astype(np.float16)
    Weff = (T * a16.astype(np.float32)[:, :, None]).reshape(rows, cols)
    return {"codes": (T + 1).reshape(rows, cols).astype(np.int8), "theta": a16[:, :, None],
            "types": np.zeros((rows, cols // GROUP), np.int8), "grids": np.array(["sym", "u4"]), "group": GROUP,
            "had_down": False, "W_eff": Weff.astype(np.float16)}


def enc_q8_0(W):
    W = np.asarray(W, np.float32)
    rows, cols = W.shape
    X = W.reshape(-1, 32)
    d = (np.abs(X).max(1) / 127.0).astype(np.float16)
    df = d.astype(np.float32)
    inv = np.where(df > 0, 1.0 / np.where(df > 0, df, 1), 0.0)
    q = np.clip(np.round(X * inv[:, None]), -127, 127).astype(np.int8)
    return {"type": "q8_0", "shape": [rows, cols]}, {"qs": q.reshape(-1), "d": f16_bits(d)}


def dec_q8_0(info, arr):
    rows, cols = info["shape"]
    q = np.asarray(arr["qs"]).view(np.int8).astype(np.float32).reshape(-1, 32)
    d = np.asarray(arr["d"]).view(np.float16).astype(np.float32)
    return (q * d[:, None]).reshape(rows, cols)


def enc_q4_0(W):
    """llama.cpp Q4_0 RTN: d = max_signed / -8, u = clamp(round(x/d) + 8, 0, 15); nibbles byte j = u[j] | u[j+16]<<4."""
    W = np.asarray(W, np.float32)
    rows, cols = W.shape
    X = W.reshape(-1, 32)
    idx = np.abs(X).argmax(1)
    mx = X[np.arange(X.shape[0]), idx]
    d = (mx / -8.0).astype(np.float16)
    df = d.astype(np.float32)
    inv = np.where(df != 0, 1.0 / np.where(df != 0, df, 1), 0.0)
    u = np.clip(np.floor(X * inv[:, None] + 8.5), 0, 15).astype(np.uint8)
    qs = (u[:, :16] | (u[:, 16:] << 4)).astype(np.uint8)
    return {"type": "q4_0", "shape": [rows, cols]}, {"qs": qs.reshape(-1), "d": f16_bits(d)}


def dec_q4_0(info, arr):
    rows, cols = info["shape"]
    qs = np.asarray(arr["qs"], np.uint8).reshape(-1, 16)
    u = np.concatenate([qs & 15, qs >> 4], 1).astype(np.float32)
    d = np.asarray(arr["d"]).view(np.float16).astype(np.float32)
    return ((u - 8.0) * d[:, None]).reshape(rows, cols)


def enc_f32(W):
    W = np.ascontiguousarray(W, np.float32)
    return {"type": "f32", "shape": list(W.shape)}, {"data": W.reshape(-1)}


def enc_bf16(W):
    W = np.ascontiguousarray(W, np.float32)
    return {"type": "bf16", "shape": list(W.shape)}, {"data": gguf_io.f32_to_bf16(W).reshape(-1)}


def enc_f16(W):
    W = np.ascontiguousarray(W, np.float32)
    return {"type": "f16", "shape": list(W.shape)}, {"data": f16_bits(W).reshape(-1)}


ENC = {"q8_0": enc_q8_0, "q4_0": enc_q4_0, "f32": enc_f32, "bf16": enc_bf16, "f16": enc_f16}

DEC = {"mixed2": dec_mixed2, "q8_0": dec_q8_0, "q4_0": dec_q4_0, "f32": lambda i, a: np.asarray(a["data"]).view(
    np.float32).reshape(i["shape"]),
       "bf16": lambda i, a: gguf_io.bf16_to_f32(np.asarray(a["data"]).view(np.uint16)).reshape(i["shape"]),
       "f16": lambda i, a: np.asarray(a["data"]).view(np.float16).astype(np.float32).reshape(i["shape"])}


# ------------------------------------------------------------------------------------------------ writer / reader
class Writer:
    """Arrays are streamed to a temp data file; the header (JSON) is written in front at the end."""

    def __init__(self, path, pack5=False):
        self.path = path
        self.pack5 = pack5            # store mixed2 codes as 5 trits per byte where possible
        self.tmp = open(path + ".data.tmp", "wb")
        self.off = 0
        self.tensors = {}

    def add(self, name, info, arrays):
        if self.pack5 and info["type"] == "mixed2":
            info, arrays = pack_t5(info, arrays)
        info = dict(info)
        info["arrays"] = {}
        for k, a in arrays.items():
            b = np.ascontiguousarray(a).tobytes()
            pad = (-self.off) % ALIGN
            self.tmp.write(b"\0" * pad)
            self.off += pad
            info["arrays"][k] = [self.off, len(b)]
            self.tmp.write(b)
            self.off += len(b)
        self.tensors[name] = info

    def _align(self):
        pad = (-self.off) % ALIGN
        self.tmp.write(b"\0" * pad)
        self.off += pad

    def add_chunked(self, name, info, chunks):
        """Like add() for a big tensor encoded in row chunks (iterator of array dicts with the same keys). The first
        array of each chunk is streamed to disk; the others (small: scales) are concatenated in memory."""
        info = dict(info)
        info["arrays"] = {}
        self._align()
        first, start, rest = None, self.off, {}
        for ch in chunks:
            first = first or next(iter(ch))
            b = np.ascontiguousarray(ch[first]).tobytes()
            self.tmp.write(b)
            self.off += len(b)
            for k, v in ch.items():
                if k != first:
                    rest.setdefault(k, []).append(np.ascontiguousarray(v))
        info["arrays"][first] = [start, self.off - start]
        for k, parts in rest.items():
            self._align()
            b = np.concatenate(parts).tobytes()
            info["arrays"][k] = [self.off, len(b)]
            self.tmp.write(b)
            self.off += len(b)
        self.tensors[name] = info

    def close(self, header):
        self.tmp.close()
        header = dict(header)
        header["tensors"] = self.tensors
        hj = json.dumps(header, separators=(",", ":")).encode()
        pre = len(MAGIC) + 8
        pad = (-(pre + len(hj))) % ALIGN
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
        assert f.read(8) == MAGIC
        hl = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hl))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=16 + hl)

    def arrays(name):
        return {k: data[o:o + n] for k, (o, n) in header["tensors"][name]["arrays"].items()}

    return header, data, arrays


def dequant(header, arrays, name):
    info = header["tensors"][name]
    return DEC[info["type"]](info, arrays(name))


def dequant_rows(header, arrays, name, r0, r1):
    """Rows r0:r1 of a q8_0 / q4_0 / f32 / bf16 / f16 tensor without touching the rest (big tables)."""
    info = header["tensors"][name]
    rows, cols = info["shape"]
    a = arrays(name)
    t = info["type"]
    sub = {"shape": [r1 - r0, cols], "type": t}
    if t in ("q8_0", "q4_0"):
        qb = cols if t == "q8_0" else cols // 2
        nb = cols // 32
        return DEC[t](sub, {"qs": a["qs"][r0 * qb:r1 * qb], "d": a["d"][r0 * nb * 2:r1 * nb * 2]})
    eb = {"f32": 4, "bf16": 2, "f16": 2}[t]
    return DEC[t](sub, {"data": a["data"][r0 * cols * eb:r1 * cols * eb]})


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--codes", default=None)
    ap.add_argument("--base", required=True, help="GGUF (qwen3) or HF model directory (gemma4)")
    ap.add_argument("--arch", default="auto", help="auto (from --base metadata) | " + " | ".join(archs.ADAPTERS))
    ap.add_argument("--fallback", default="q8_0", choices=["q8_0", "f32", "rtn", "bf16"])
    ap.add_argument("--embd", default="q8_0", choices=["q8_0", "f32", "bf16"])
    ap.add_argument("--no-head-q4", action="store_true", help="qwen3: omit the Q4_0 screen (single-stage Q8 head); gemma4 never stores it (built at load)")
    ap.add_argument("--tokenizer-gguf", default=None, help="GGUF for llama-tokenize (default: --base)")
    ap.add_argument("--ple", default="q8_0", choices=["q8_0", "q4_0", "bf16", "f32"],
                    help="gemma4: Per-Layer-Embedding table format")
    ap.add_argument("--small", default="auto", choices=["auto", "bf16", "f16", "f32", "q8_0"],
                    help="gemma4: PLE projection/gate matrices (auto = the checkpoint dtype, lossless)")
    ap.add_argument("--no-pack5", action="store_true",
                    help="store ternary codes as 2 bits instead of the lossless 5-trits-per-byte packing")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ad = archs.detect(a.base) if a.arch == "auto" else archs.get(a.arch)
    if ad.name == "gemma4":
        return export_gemma4(a, ad)
    if a.fallback == "bf16" or a.embd == "bf16":
        raise SystemExit("bf16 tensors are gemma4-only (format version 2)")
    return export_qwen3(a, ad)


def export_qwen3(a, ad):
    t0 = time.time()
    src = Src(a.base)
    cfg = src.config(ad)
    out = a.out or f"models/{a.name}.trit"
    npzs = {}
    if a.codes:
        for p in glob.glob(os.path.join(a.codes, "*.npz")):
            npzs[os.path.basename(p)[:-4]] = p
    import had_down as hdm
    downs = {bool(np.load(p)["had_down"]) for k, p in npzs.items() if k.endswith("ffn_down.weight")}
    assert len(downs) <= 1, "had_down must be used for all or no ffn_down"
    had = downs.pop() if downs else None
    Hd = hdm.matrix() if had else None
    OUT, ONORM, EMB = ad.OUTPUT, ad.OUTPUT_NORM, ad.TOKEN_EMBD
    rotated = OUT in src.t and bool(np.all(src.tensor(ONORM) == 1.0))
    w = Writer(out, pack5=not a.no_pack5)
    counts = {"mixed2": 0, "fallback": 0}
    stats = {"frac4": [], "code_bytes": 0, "param_count_linear": 0}
    for i in range(cfg["n_layer"]):
        for nm in ad.block_norms(cfg, i):
            w.add(nm, *enc_f32(src.tensor(nm)))
        for m, nm in ad.block_linears(cfg, i):
            if nm in npzs:
                z = np.load(npzs[nm])
                info, arr = enc_mixed2(z)
                assert bool(z["had_down"]) == (m == "ffn_down" and bool(had))
                info["had_down"] = bool(z["had_down"])
                counts["mixed2"] += 1
                stats["frac4"].append(info["frac4"])
                stats["code_bytes"] += sum(x.nbytes for x in arr.values())
                stats["param_count_linear"] += info["shape"][0] * info["shape"][1]
            else:
                W = src.tensor(nm)
                hd_on = m == "ffn_down" and bool(had)
                if hd_on:                      # engine applies Hd online to every ffn_down input: store W Hd
                    W = hdm.rotate_weight(W, Hd)
                if a.fallback == "rtn":
                    info, arr = enc_mixed2(rtn_mixed2_npz(W))
                    info["note"] = "data-free TWN ternary fill (speed tests only)"
                else:
                    info, arr = (enc_q8_0 if a.fallback == "q8_0" else enc_f32)(W)
                info["had_down"] = hd_on
                counts["fallback"] += 1
            w.add(nm, info, arr)
        print(f"layer {i:2d}  {time.time() - t0:5.0f}s", flush=True)
    w.add(ONORM, *enc_f32(src.tensor(ONORM)))
    E = src.tensor(EMB)
    w.add(EMB, *(enc_q8_0 if a.embd == "q8_0" else enc_f32)(E))
    tied = OUT not in src.t
    Hw = E if tied else src.tensor(OUT)
    del E
    w.add(OUT, *enc_q8_0(Hw))
    if not a.no_head_q4:
        info, arr = enc_q4_0(Hw)
        info["note"] = "RTN Q4_0 screen of the two-stage head"
        w.add(OUT + ".q4", info, arr)
    del Hw
    if had:
        w.add("had_down.signs", {"type": "i8", "shape": [hdm.N], "seed": hdm.SEED},
              {"data": hdm.signs().astype(np.int8)})
    voc = src.vocab()
    vb = [s.encode("utf-8", "surrogatepass") for s in voc]
    offs = np.zeros(len(vb) + 1, np.uint32)
    offs[1:] = np.cumsum([len(b) for b in vb])
    w.add("vocab", {"type": "vocab", "shape": [len(vb)]}, {"offsets": offs, "bytes": np.frombuffer(b"".join(vb), np.uint8)})
    header = {"format": "trit", "version": 1, "arch": ad.name, "config": cfg,
              "flags": {"rotated": rotated, "had_down": bool(had), "tied_source": tied,
                        "head": "q8_0 + q4_0 RTN screen" if not a.no_head_q4 else "q8_0"},
              "source": {"base": a.base, "codes": a.codes, "fallback": a.fallback},
              "tokenizer_gguf": a.tokenizer_gguf or a.base}
    w.close(header)
    sz = os.path.getsize(out)
    lin_bpw = 8 * stats["code_bytes"] / max(1, stats["param_count_linear"])
    print(f"wrote {out}: {sz / 2**20:.1f} MiB, {counts['mixed2']} mixed2 + {counts['fallback']} {a.fallback} linears, "
          f"mixed2 storage {lin_bpw:.3f} bpw, frac4 {np.mean(stats['frac4']) if stats['frac4'] else 0:.3f}, "
          f"had_down={bool(had)} rotated={rotated}  {time.time() - t0:.0f}s")
    if a.verify:
        verify(out, npzs, src)


def verify(path, npzs, src):
    t0 = time.time()
    header, _, arrays = read_trit(path)
    n_exact = 0
    nzero_sign = 0
    worst = 0.0
    for name, info in header["tensors"].items():
        if info["type"] == "mixed2":
            W = dequant(header, arrays, name)
            ref = np.load(npzs[name])["W_eff"]
            W16 = W.astype(np.float16)
            ref16 = np.asarray(ref, np.float16)
            # value-exact (bitwise except the sign of zero: theta<0 times level 0 gives -0.0 in one of the two)
            same = np.isfinite(W16).all() and np.array_equal(W16, ref16)
            nzero_sign += int((W16.view(np.uint16) != ref16.view(np.uint16)).sum())
            if not same:
                diff = np.abs(W16.astype(np.float32) - ref.astype(np.float32)).max()
                raise SystemExit(f"VERIFY FAIL {name}: max |diff| {diff}")
            n_exact += 1
        elif info.get("had_down"):
            continue                                   # fallback W Hd: not comparable to the source tensor
        elif info["type"] in ("q8_0", "q4_0", "f32") and name in src.t or name == "output.weight.q4":
            ref = src.tensor("output.weight" if name == "output.weight.q4" else name)
            if name == "output.weight.q4" and "output.weight" not in src.t:
                ref = src.tensor("token_embd.weight")
            W = dequant(header, arrays, name)
            rel = float(np.linalg.norm(W - ref) / max(np.linalg.norm(ref), 1e-30))
            tol = {"f32": 0.0, "q8_0": 0.01, "q4_0": 0.2}[info["type"]]
            if rel > tol:
                raise SystemExit(f"VERIFY FAIL {name}: rel err {rel}")
            worst = max(worst, rel) if info["type"] == "q8_0" else worst
            if info["type"] == "q4_0":
                print(f"  {name}: q4_0 rel err {rel:.4f}")
    print(f"verify OK: {n_exact} mixed2 matrices bit-exact vs W_eff (fp16) up to {nzero_sign} signed zeros; worst q8_0 rel err {worst:.5f}; "
          f"{time.time() - t0:.0f}s")



# ================================================================================================ gemma4 (version 2)
GRID_LEVELS = {"sym": np.array([-1.0, 0.0, 1.0, 1.0], np.float32),      # code 3 of sym = padding level (+1)
               "u4": np.array([-3.0, -1.0, 1.0, 3.0], np.float32),
               "q4": np.arange(-8, 8, dtype=np.float32),                # hi_kinds: q4_0 levels d * (u - 8)
               "q8": np.arange(-127, 128, dtype=np.float32)}            # hi_kinds + hi_bits 8: q8_0 levels d * (code - 127)
HF_DTYPE = {"BF16": "bfloat16", "F32": "float32", "F16": "float16"}


def had_kind(n):
    """Same rule as colab/gemma4_v1/trit_gemma.had_kind."""
    p2 = lambda k: k >= 1 and (k & (k - 1)) == 0
    if n % 12 == 0 and p2(n // 12):
        return "paley12xsylvester"
    return "sylvester" if p2(n) else None


def had_signs(n, seed):
    """The +-1 diagonal of trit_gemma.had_matrix(n, seed) (numpy default_rng(seed).choice([-1, 1], n))."""
    return np.random.default_rng(seed).choice([-1.0, 1.0], size=n)


def decode_npz(z):
    """Independent decode of a codes npz (theta * grid level, f32): the quantized-basis weight Q (= W_eff)."""
    codes = np.asarray(z["codes"]).astype(np.int64)
    theta = np.asarray(z["theta"], np.float16).astype(np.float32)
    types = np.asarray(z["types"]).astype(np.int64)
    grids = [str(g) for g in np.asarray(z["grids"]).tolist()]
    group = int(z["group"])
    rows, cols = codes.shape
    G = cols // group
    lev = np.stack([GRID_LEVELS[g] for g in grids])[types[:, :, None], codes.reshape(rows, G, group)]
    return (lev * theta[:, :, :1]).reshape(rows, cols)


def _small_fmt(a, dtype):
    return {"BF16": "bf16", "F32": "f32", "F16": "f16"}[dtype] if a.small == "auto" else a.small


def _add_rows(w, name, src, key, fmt, extra=None):
    """Stream a big 2-D source tensor into the file in row chunks (~64 MB of f32 per chunk)."""
    R, C = src.shape(key)
    step = max(32, (1 << 26) // (C * 4))

    def chunks():
        for r0 in range(0, R, step):
            yield ENC[fmt](src.rows(key, r0, min(R, r0 + step)))[1]

    info = {"type": fmt, "shape": [R, C], "hf_name": key, **(extra or {})}
    w.add_chunked(name, info, chunks())


def export_gemma4(a, ad):
    from arch import gemma4 as g4
    t0 = time.time()
    src = HFSrc(a.base)
    tc = g4.text_config(src.config)
    pre = next((p for p in g4.HF_PREFIXES if src.has(p + g4.GLOBAL["embed"])), None)
    assert pre is not None, f"{a.base}: no embed_tokens under {g4.HF_PREFIXES}"
    emb_key = pre + g4.GLOBAL["embed"]
    cfg = ad.engine_config(tc, HF_DTYPE[src.dtype(emb_key)], src.json("generation_config.json"))
    tokc = src.json("tokenizer_config.json", {}) or {}
    if "add_bos_token" in tokc:
        cfg["add_bos"] = bool(tokc["add_bos_token"])
    out = a.out or f"models/{a.name}.trit"
    npzs = {}
    if a.codes:
        for p in sorted(glob.glob(os.path.join(a.codes, "*.npz"))):
            npzs[os.path.basename(p)[:-4] + ".weight"] = p
        assert npzs, f"no npz in {a.codes}"
    used, signs = set(), {}
    counts = {"mixed2": 0, "fallback": 0, "q4_0": 0, "q8_0": 0}
    stats = {"frac4": [], "code_bytes": 0, "param_count_linear": 0, "unaligned256": 0, "hi_bytes": 0, "hi_params": 0}
    w = Writer(out, pack5=not a.no_pack5)
    for i in range(cfg["n_layer"]):
        for nm in ad.block_norms(tc, i):
            info, arr = enc_f32(src.tensor(pre + nm))
            w.add(nm, {**info, "hf_name": pre + nm}, arr)
        for path, nm in ad.block_linears(tc, i):
            key = pre + nm
            shp = src.shape(key)
            assert shp == ad.linear_shape(tc, i, path), (key, shp, ad.linear_shape(tc, i, path))
            if key in npzs:
                used.add(key)
                z = np.load(npzs[key])
                hi = is_hi_npz(z)
                info, arr = enc_hi(z) if hi else enc_mixed2(z, strict=False)
                assert tuple(info["shape"]) == shp, (key, info["shape"], shp)
                if "hf_name" in z.files:
                    assert str(z["hf_name"]) + ".weight" == key, (z["hf_name"], key)
                if "had" in z.files and bool(z["had"]):
                    n, seed, kind = int(z["had_n"]), int(z["had_seed"]), str(z["had_kind"])
                    assert n == shp[1] and kind == had_kind(n), (key, n, kind)
                    sn = f"had.signs.{n}.{seed}"
                    signs[sn] = (n, seed, kind)
                    info["had"] = {"n": n, "seed": seed, "kind": kind, "signs": sn}
                else:
                    info["had"] = None
                if hi:
                    counts[info["type"]] += 1
                    stats["hi_bytes"] += sum(x.nbytes for x in arr.values())
                    stats["hi_params"] += shp[0] * shp[1]
                else:
                    counts["mixed2"] += 1
                    stats["frac4"].append(info["frac4"])
                    stats["code_bytes"] += sum(x.nbytes for x in arr.values())
                    stats["param_count_linear"] += shp[0] * shp[1]
                stats["unaligned256"] += shp[1] % 256 != 0
            else:
                W = src.tensor(key)
                if a.fallback == "rtn":
                    info, arr = enc_mixed2(rtn_mixed2_npz(W), strict=False)
                    info["note"] = "data-free TWN ternary fill (speed tests only)"
                else:
                    info, arr = ENC[a.fallback](W)
                info["had"] = None
                counts["fallback"] += 1
            info["hf_name"] = key
            w.add(nm, info, arr)
        for nm in ad.block_small(tc, i):
            key = pre + nm
            T = src.tensor(key)
            info, arr = enc_f32(T) if T.ndim == 1 else ENC[_small_fmt(a, src.dtype(key))](T)
            info["hf_name"] = key
            w.add(nm, info, arr)
        print(f"layer {i:2d}  {time.time() - t0:5.0f}s", flush=True)
    unused = sorted(set(npzs) - used)
    if unused:
        raise SystemExit(f"{len(unused)} npz files do not match any target matrix, e.g. {unused[:3]}")
    for nm in (g4.GLOBAL["norm"], g4.GLOBAL["ple_norm"]):
        info, arr = enc_f32(src.tensor(pre + nm))
        w.add(nm, {**info, "hf_name": pre + nm}, arr)
    k = pre + g4.GLOBAL["ple_proj"]
    info, arr = ENC[_small_fmt(a, src.dtype(k))](src.tensor(k))
    w.add(g4.GLOBAL["ple_proj"], {**info, "hf_name": k}, arr)
    _add_rows(w, g4.GLOBAL["embed"], src, emb_key, a.embd,
              {"note": "token embedding (row lookup, times embed_scale) and, if tied, the output head"})
    tied = cfg["tie_word_embeddings"] or not src.has(g4.GLOBAL["head"])
    head_key = emb_key if tied else g4.GLOBAL["head"]
    if not tied:
        _add_rows(w, g4.GLOBAL["head"], src, head_key, "q8_0")
    print(f"embedding / head done  {time.time() - t0:5.0f}s", flush=True)
    _add_rows(w, g4.GLOBAL["ple"], src, pre + g4.GLOBAL["ple"], a.ple,
              {"note": "Per-Layer-Embedding table, row = token, columns layer-major (L, P); keep in system RAM"})
    print(f"PLE table done  {time.time() - t0:5.0f}s", flush=True)
    for sn, (n, seed, kind) in sorted(signs.items()):
        w.add(sn, {"type": "i8", "shape": [n], "n": n, "seed": seed, "kind": kind},
              {"data": had_signs(n, seed).astype(np.int8)})
    tok = src.json("tokenizer.json")
    tok_info = {"kind": None}
    if tok is not None:
        voc = [""] * cfg["vocab"]
        mv = tok["model"]["vocab"]
        items = mv.items() if isinstance(mv, dict) else ((t[0], j) for j, t in enumerate(mv))
        for t_, j in items:
            if j < len(voc):
                voc[j] = t_
        for at in tok.get("added_tokens", []):
            if at["id"] < len(voc):
                voc[at["id"]] = at["content"]
        vb = [x.encode("utf-8", "surrogatepass") for x in voc]
        offs = np.zeros(len(vb) + 1, np.uint32)
        offs[1:] = np.cumsum([len(b) for b in vb])
        w.add("vocab", {"type": "vocab", "shape": [len(vb)], "form": "HF tokenizer.json token strings"},
              {"offsets": offs, "bytes": np.frombuffer(b"".join(vb), np.uint8)})
        tok_info = {"kind": "hf_tokenizer_json", "tensor": "tokenizer.json", "model": tok["model"]["type"]}
        for fn in ("tokenizer.json", "chat_template.jinja"):
            p = os.path.join(a.base, fn)
            if os.path.exists(p):
                with open(p, "rb") as f:
                    b = np.frombuffer(f.read(), np.uint8)
                w.add(fn, {"type": "bytes", "shape": [len(b)]}, {"data": b})
                if fn == "chat_template.jinja":
                    tok_info["chat_template"] = fn
    hi_kinds = sorted({n.rsplit(".", 2)[-2] for n, t_ in w.tensors.items() if t_["type"] in ("q4_0", "q8_0") and t_.get("hi")})
    n_hi = counts["q4_0"] + counts["q8_0"]
    hi_types = [t_ for t_ in ("q4_0", "q8_0") if counts[t_]]
    header = {"format": "trit", "version": 2, "arch": "gemma4", "config": cfg, "hf_prefix": pre,
              "hf_text_config": tc,
              "flags": {"rotated": False, "had": "per-tensor", "had_down": False, "tied_source": bool(tied),
                        **({"hi_linears": {"type": hi_types[0] if len(hi_types) == 1 else hi_types, "kinds": hi_kinds,
                                           "count": n_hi,
                                           "note": "converter-quantized (Hadamard basis) 4/8-bit linears; an engine without "
                                                   "q4_0 / q8_0 linears must refuse"}}
                           if n_hi else {}),
                        "head": "q8_0 (embed_tokens); q4_0 screen built at load",
                        "embd": a.embd, "ple": a.ple, "small": a.small},
              "source": {"base": a.base, "codes": a.codes, "fallback": a.fallback},
              "tokenizer": tok_info}
    w.close(header)
    sz = os.path.getsize(out)
    lin_bpw = 8 * stats["code_bytes"] / max(1, stats["param_count_linear"])
    hi_txt = (f", {counts['q4_0']} q4_0 + {counts['q8_0']} q8_0 (hi) linears at "
              f"{8 * stats['hi_bytes'] / max(1, stats['hi_params']):.3f} bpw ({stats['hi_params'] / 1e6:.1f} M params)") if n_hi else ""
    print(f"wrote {out}: {sz / 2**20:.1f} MiB, {counts['mixed2']} mixed2 + {counts['fallback']} {a.fallback} linears{hi_txt}, "
          f"mixed2 storage {lin_bpw:.3f} bpw, frac4 {np.mean(stats['frac4']) if stats['frac4'] else 0:.3f}, "
          f"{len(signs)} Hadamard sizes, {stats['unaligned256']} matrices with cols % 256 != 0  "
          f"{time.time() - t0:.0f}s")
    if a.verify:
        verify_gemma4(out, npzs, src)


def verify_gemma4(path, npzs, src):
    t0 = time.time()
    header, _, arrays = read_trit(path)
    if "lm_head.weight.q4" in header["tensors"]:
        raise SystemExit("VERIFY FAIL: lm_head.weight.q4 is stored (the engine builds the head screen at load)")
    T = header["tensors"]
    n_exact = n_weff = n_had = n_src = 0
    worst = {}
    for name, info in T.items():
        t = info["type"]
        if t == "mixed2" or (t in ("q4_0", "q8_0") and info.get("hi")):
            key = info["hf_name"]
            W = dequant(header, arrays, name)
            if key not in npzs:
                continue
            z = np.load(npzs[key])
            if "W_eff" in z.files:
                W16, ref16 = W.astype(np.float16), np.asarray(z["W_eff"], np.float16)
                ok = np.isfinite(W16).all() and np.array_equal(W16, ref16)
                n_weff += 1
            else:
                ok = np.array_equal(W, decode_npz(z))
            if not ok:
                raise SystemExit(f"VERIFY FAIL {name}: {t} != codes")
            hz = bool(z["had"]) if "had" in z.files else False
            h = info.get("had")
            if hz != (h is not None):
                raise SystemExit(f"VERIFY FAIL {name}: had flag")
            if h:
                if (h["n"], h["seed"], h["kind"]) != (int(z["had_n"]), int(z["had_seed"]), str(z["had_kind"])):
                    raise SystemExit(f"VERIFY FAIL {name}: had metadata")
                s = np.asarray(arrays(h["signs"])["data"]).view(np.int8)
                si = T[h["signs"]]
                if not (np.array_equal(s, had_signs(h["n"], h["seed"]).astype(np.int8)) and si["kind"] == h["kind"]
                        and si["n"] == h["n"] and si["seed"] == h["seed"]):
                    raise SystemExit(f"VERIFY FAIL {name}: Hadamard signs")
                n_had += 1
            n_exact += 1
        elif "hf_name" in info and t in ("f32", "bf16", "f16", "q8_0", "q4_0"):
            key = info["hf_name"]
            shp = info["shape"]
            if len(shp) == 1 or shp[0] * shp[1] < (1 << 24):
                W, ref = dequant(header, arrays, name).reshape(-1), src.tensor(key).reshape(-1)
                num, den, mx = float(np.sum((W - ref) ** 2.0)), float(np.sum(ref ** 2.0)), float(np.abs(W - ref).max())
            else:
                num = den = mx = 0.0
                step = max(32, (1 << 26) // (shp[1] * 4))
                for r0 in range(0, shp[0], step):
                    r1 = min(shp[0], r0 + step)
                    W, ref = dequant_rows(header, arrays, name, r0, r1), src.rows(key, r0, r1)
                    num += float(np.sum((W.astype(np.float64) - ref) ** 2))
                    den += float(np.sum(ref.astype(np.float64) ** 2))
                    mx = max(mx, float(np.abs(W - ref).max()))
            rel = (num / max(den, 1e-30)) ** 0.5
            exact = t == "f32" or (t == "bf16" and src.dtype(key) == "BF16")
            tol = 0.0 if exact else {"bf16": 2 ** -8, "f16": 1e-3, "q8_0": 0.01, "q4_0": 0.2}[t]
            if (exact and mx != 0.0) or rel > tol:
                raise SystemExit(f"VERIFY FAIL {name}: rel err {rel} max {mx} ({t})")
            worst[t] = max(worst.get(t, 0.0), rel)
            n_src += 1
    print(f"verify OK: {n_exact} mixed2/q4_0-hi/q8_0-hi matrices exact ({n_weff} vs W_eff fp16, the rest vs decoded codes), "
          f"{n_had} Hadamard metadata/signs round-trips, {n_src} other tensors vs source "
          f"(worst rel err {', '.join(f'{k} {v:.5f}' for k, v in sorted(worst.items()))}); {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
