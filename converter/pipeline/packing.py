"""Lossless packing formats for ternary code matrices T (int8 in {-1,0,1}, shape (rows, cols)).

Bit costs here are for the CODES only (scales/patches are accounted elsewhere).
Each `pack_*` returns a dict of numpy arrays + metadata; `unpack(packed) -> T` round-trips exactly;
`packed_bits(packed)` gives the exact storage in bits (all arrays incl. index/offset overhead).

Layout: T is padded per row with zeros up to a multiple of BLOCK (=256) columns, then flattened row-major,
so block b covers weights [b*256, (b+1)*256) and never straddles rows (cols 2048/6144 are multiples of 256).
`group` (quantization group, e.g. 64) must divide BLOCK so scale groups never straddle a block; it is
recorded for the consumer but does not change the code layout.

Formats
- "2bit"   : 4 codes/byte, code = t+1 (0,1,2). 2.0 bpw. Random access trivial.
- "trit5"  : 5 trits/byte base-3 (3^5=243<=256). Each 256-block -> 52 bytes (260 trit slots, last 4 pad),
             so random access per block is a multiply. 416/256 = 1.625 bpw.
- "bitmap" : BITCOS-style. presence bitmap (32 B/block) + globally bit-packed sign stream (1 bit per nonzero,
             1 = negative) + uint32 sign-bit offset per superblock of SB blocks (default 16). The offset of
             block b inside its superblock is popcount of the preceding (<=SB-1) bitmaps, which is cheap.
             bpw = 1 + (1-p0) + 32/(256*SB) (+ final byte pad).
- "adaptive": per block, the cheaper of trit5 (416 bits) and bitmap (256 + nnz bits) in one bit-level stream.
             1 flag bit per block + uint32 bit offset per superblock of SB blocks; offset inside a superblock =
             sum of the <=SB-1 preceding block lengths (416, or 256 + popcount of that block's bitmap).
             bpw = mean_b min(1.625, 1 + nnz_b/256) + 1/256 + 32/(256*SB).
"""
from __future__ import annotations

import math
import time

import numpy as np

BLOCK = 256
TRIT5_BLOCK_BYTES = 52  # ceil(256/5)
_POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint8)
FORMATS = ("2bit", "trit5", "bitmap", "adaptive")

# popcount lookup for bytes
_POPCNT8 = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint16)
# byte -> 5 trits (values 0..2) lookup, for trit5 decode
_TRIT_LUT = ((np.arange(256)[:, None] // np.array([1, 3, 9, 27, 81])) % 3).astype(np.int8)  # (256,5)


# ----------------------------------------------------------------------------- statistics
def entropy_bits(T: np.ndarray) -> dict:
    """Empirical zeroth-order entropy (bits/weight) of the ternary symbols = lossless lower bound for a
    memoryless coder, plus symbol frequencies. Returns {"entropy","p0","p_pos","p_neg","n"}."""
    T = np.asarray(T)
    n = T.size
    c_neg = int(np.count_nonzero(T < 0))
    c_pos = int(np.count_nonzero(T > 0))
    c0 = n - c_neg - c_pos
    h = 0.0
    for c in (c_neg, c0, c_pos):
        if c:
            p = c / n
            h -= p * math.log2(p)
    return {"entropy": h, "p0": c0 / n, "p_pos": c_pos / n, "p_neg": c_neg / n, "n": n}


def bitmap_bpw_formula(p0: float, sb: int = 16) -> float:
    """Analytic bitmap bpw for zero fraction p0 (ignores final byte pad)."""
    return 1.0 + (1.0 - p0) + 32.0 / (BLOCK * sb)


# ----------------------------------------------------------------------------- helpers
def _check(T):
    T = np.asarray(T)
    if T.ndim != 2:
        raise ValueError("T must be 2D")
    if T.dtype != np.int8:
        T = T.astype(np.int8)
    return T


def _to_blocks(T: np.ndarray) -> tuple[np.ndarray, int]:
    """Pad rows to a multiple of BLOCK and return (nblocks, BLOCK) int8 view, padded cols."""
    rows, cols = T.shape
    pc = -(-cols // BLOCK) * BLOCK
    if pc != cols:
        P = np.zeros((rows, pc), np.int8)
        P[:, :cols] = T
        T = P
    return np.ascontiguousarray(T).reshape(-1, BLOCK), pc


def _from_flat(flat: np.ndarray, shape, pc) -> np.ndarray:
    rows, cols = shape
    return flat.reshape(rows, pc)[:, :cols].copy() if pc != cols else flat.reshape(rows, cols)


def _meta(fmt, T, group, pc):
    if group and BLOCK % group:
        raise ValueError(f"group {group} must divide BLOCK {BLOCK}")
    return {"format": fmt, "shape": tuple(T.shape), "group": group, "pc": pc}


def _block_popcounts(bm_bytes: np.ndarray) -> np.ndarray:
    """bm_bytes (nblocks, 32) uint8 -> (nblocks,) int64 popcounts."""
    return _POPCNT8[bm_bytes].sum(1, dtype=np.int64)


# ----------------------------------------------------------------------------- 2bit
def pack_2bit(T, group=64):
    T = _check(T)
    B, pc = _to_blocks(T)
    c = (B.reshape(-1, 4) + 1).astype(np.uint8)
    data = c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)
    return {**_meta("2bit", T, group, pc), "data": data}


def unpack_2bit(p):
    d = p["data"]
    c = np.stack([d & 3, (d >> 2) & 3, (d >> 4) & 3, d >> 6], 1).astype(np.int8) - 1
    return _from_flat(c.reshape(-1), p["shape"], p["pc"])


# ----------------------------------------------------------------------------- trit5
def _trit5_encode_blocks(B: np.ndarray) -> np.ndarray:
    """(nb,256) int8 -> (nb,52) uint8."""
    nb = B.shape[0]
    u = np.zeros((nb, TRIT5_BLOCK_BYTES * 5), np.uint8)
    u[:, :BLOCK] = (B + 1).astype(np.uint8)
    u = u.reshape(nb, TRIT5_BLOCK_BYTES, 5)
    return (u * _POW3).sum(2, dtype=np.uint16).astype(np.uint8)


def _trit5_decode_blocks(D: np.ndarray) -> np.ndarray:
    """(nb,52) uint8 -> (nb,256) int8."""
    nb = D.shape[0]
    return (_TRIT_LUT[D].reshape(nb, -1)[:, :BLOCK] - 1).astype(np.int8)


def pack_trit5(T, group=64):
    T = _check(T)
    B, pc = _to_blocks(T)
    return {**_meta("trit5", T, group, pc), "data": _trit5_encode_blocks(B).reshape(-1)}


def unpack_trit5(p):
    D = p["data"].reshape(-1, TRIT5_BLOCK_BYTES)
    return _from_flat(_trit5_decode_blocks(D).reshape(-1), p["shape"], p["pc"])


# ----------------------------------------------------------------------------- bitmap (BITCOS-style)
def pack_bitmap(T, group=64, sb=16):
    T = _check(T)
    B, pc = _to_blocks(T)
    nz = B != 0
    bitmap = np.packbits(nz, axis=1)                    # (nb, 32), MSB-first within byte
    signs = np.packbits(B[nz] < 0)                       # global stream, row-major order of nonzeros
    cnt = nz.sum(1, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])  # sign-bit offset of each block
    sb_off = starts[::sb].astype(np.uint32)              # one uint32 per superblock
    if cnt.sum() >= 2**32:
        raise ValueError("tensor too large for uint32 offsets")
    return {**_meta("bitmap", T, group, pc), "sb": sb, "bitmap": bitmap.reshape(-1), "signs": signs,
            "sb_off": sb_off, "nnz": int(cnt.sum())}


def unpack_bitmap(p):
    """Fully vectorised: unpack presence bits, scatter decoded signs into the nonzero positions."""
    mask = np.unpackbits(p["bitmap"]).view(np.bool_)
    s = np.unpackbits(p["signs"], count=p["nnz"])
    out = np.zeros(mask.size, np.int8)
    out[mask] = (1 - 2 * s.view(np.int8))
    return _from_flat(out, p["shape"], p["pc"])


def unpack_bitmap_block(p, b: int) -> np.ndarray:
    """Random access decode of one 256-weight block (demonstrates the index works)."""
    sb = p["sb"]
    bm = p["bitmap"].reshape(-1, 32)
    s0 = b - b % sb
    off = int(p["sb_off"][b // sb]) + int(_block_popcounts(bm[s0:b]).sum())
    mask = np.unpackbits(bm[b]).view(np.bool_)
    k = int(mask.sum())
    byte0, bit0 = divmod(off, 8)
    nbytes = -(-(bit0 + k) // 8)
    bits = np.unpackbits(p["signs"][byte0:byte0 + nbytes])[bit0:bit0 + k]
    out = np.zeros(BLOCK, np.int8)
    out[mask] = 1 - 2 * bits.view(np.int8)
    return out


# ----------------------------------------------------------------------------- adaptive
def pack_adaptive(T, group=64, sb=16):
    """Bit-level stream. Block payload = trit5 (416 bits) if flag=1, else bitmap (256 bits) + nnz sign bits.
    Flag=1 iff 256+nnz >= 416 (ties -> trit5). Index: 1 flag bit/block + uint32 bit offset per superblock;
    a block's offset inside its superblock = sum of preceding block lengths (416 or 256+popcount)."""
    T = _check(T)
    B, pc = _to_blocks(T)
    nb = B.shape[0]
    nz = B != 0
    cnt = nz.sum(1, dtype=np.int64)
    use_t = BLOCK + cnt >= TRIT5_BLOCK_BYTES * 8
    length = np.where(use_t, TRIT5_BLOCK_BYTES * 8, BLOCK + cnt)
    ends = np.cumsum(length)
    starts = ends - length
    bits = np.zeros(int(ends[-1]) if nb else 0, np.uint8)
    ti = np.nonzero(use_t)[0]
    if ti.size:
        tb = np.unpackbits(_trit5_encode_blocks(B[ti]), axis=1)           # (k,416)
        bits[(starts[ti, None] + np.arange(tb.shape[1])).reshape(-1)] = tb.reshape(-1)
    bi = np.nonzero(~use_t)[0]
    if bi.size:
        nzb = nz[bi]
        order = np.argsort(~nzb, axis=1, kind="stable")                    # nonzeros first, in order
        comp = np.take_along_axis((B[bi] < 0) & nzb, order, axis=1)
        full = np.concatenate([nzb, comp], 1).view(np.uint8)              # (k,512)
        keep = np.arange(2 * BLOCK)[None, :] < length[bi, None]
        idx = starts[bi, None] + np.arange(2 * BLOCK)
        bits[idx[keep]] = full[keep]
    if nb and ends[-1] >= 2**32:
        raise ValueError("tensor too large for uint32 offsets")
    return {**_meta("adaptive", T, group, pc), "sb": sb, "flags": np.packbits(use_t),
            "payload": np.packbits(bits), "sb_off": starts[::sb].astype(np.uint32),
            "nbits": int(ends[-1]) if nb else 0, "n_bitmap_blocks": int(bi.size), "n_blocks": nb}


def unpack_adaptive(p):
    nb = p["n_blocks"]
    use_t = np.unpackbits(p["flags"], count=nb).view(np.bool_)
    bits = np.concatenate([np.unpackbits(p["payload"], count=p["nbits"]), np.zeros(2 * BLOCK, np.uint8)])
    out = np.zeros((nb, BLOCK), np.int8)
    # block lengths: trit5 known; bitmap = 256 + popcount(its bitmap). Lengths must be resolved sequentially
    # in a real decoder (within a superblock); here: first locate bitmap popcounts via a pass over the stream.
    # Vectorised trick: compute starts per superblock from sb_off, then walk <= sb-1 blocks in a loop over
    # the *intra-superblock index* (sb iterations, each vectorised across all superblocks).
    sb = p["sb"]
    nsb = -(-nb // sb)
    starts = np.zeros(nb, np.int64)
    cur = p["sb_off"].astype(np.int64)
    for j in range(sb):
        blk = np.arange(nsb) * sb + j
        valid = blk < nb
        blk, c = blk[valid], cur[valid]
        starts[blk] = c
        bmpop = bits[c[:, None] + np.arange(BLOCK)].sum(1, dtype=np.int64)
        ln = np.where(use_t[blk], TRIT5_BLOCK_BYTES * 8, BLOCK + bmpop)
        cur = cur.copy()
        cur[valid] = c + ln
    ti = np.nonzero(use_t)[0]
    if ti.size:
        D = np.packbits(bits[starts[ti, None] + np.arange(TRIT5_BLOCK_BYTES * 8)], axis=1)
        out[ti] = _trit5_decode_blocks(D)
    bi = np.nonzero(~use_t)[0]
    if bi.size:
        full = bits[starts[bi, None] + np.arange(2 * BLOCK)]
        mask = full[:, :BLOCK].view(np.bool_)
        rank = np.cumsum(mask, axis=1) - 1
        neg = np.take_along_axis(full[:, BLOCK:], np.clip(rank, 0, BLOCK - 1), axis=1).view(np.bool_)
        out[bi] = np.where(mask, np.where(neg, -1, 1), 0).astype(np.int8)
    return _from_flat(out.reshape(-1), p["shape"], p["pc"])


# ----------------------------------------------------------------------------- dispatch
_PACK = {"2bit": pack_2bit, "trit5": pack_trit5, "bitmap": pack_bitmap, "adaptive": pack_adaptive}
_UNPACK = {"2bit": unpack_2bit, "trit5": unpack_trit5, "bitmap": unpack_bitmap, "adaptive": unpack_adaptive}
_ARRAYS = {"2bit": ("data",), "trit5": ("data",), "bitmap": ("bitmap", "signs", "sb_off"),
           "adaptive": ("flags", "payload", "sb_off")}


def pack(T, fmt="bitmap", group=64, **kw):
    return _PACK[fmt](T, group, **kw)


def unpack(p):
    return _UNPACK[p["format"]](p)


def packed_bits(p) -> int:
    """Exact storage in bits of all arrays of a packed tensor (codes + index overhead)."""
    return int(sum(p[k].nbytes for k in _ARRAYS[p["format"]]) * 8)


def bpw(p) -> float:
    """Bits per *real* weight (padding counted as overhead)."""
    r, c = p["shape"]
    return packed_bits(p) / (r * c)


# ----------------------------------------------------------------------------- rate/distortion
def _default_alpha(a, mask):
    cnt = np.maximum(mask.sum(1, keepdims=True), 1)
    return (a * mask).sum(1, keepdims=True) / cnt


def ternarize_twn(W, group=64, r=0.7, alpha_fn=None):
    """TWN ternarization (keep |w| > r*mean|w| per group). Returns (T int8, alpha (rows, cols//group))."""
    rows, cols = W.shape
    x = np.asarray(W, np.float32).reshape(-1, group)
    a = np.abs(x)
    mask = a > r * a.mean(1, keepdims=True)
    al = (alpha_fn or _default_alpha)(a, mask)
    T = (np.sign(x) * mask).astype(np.int8)
    return T.reshape(rows, cols), al.reshape(rows, cols // group).astype(np.float32)


def rate_distortion_threshold(W, alpha_fn=None, group=64, ratios=None, sb=16, H_diag=None):
    """Sweep the TWN threshold ratio r. For each r report weight relative error ||W-aT||^2/||W||^2,
    zero fraction, entropy bound, exact bitmap/adaptive bpw, and (if H_diag (cols,) is given) a
    Hessian-diagonal-weighted relative error as a cheap proxy for output error.
    alpha_fn(a_abs (n,group), mask (n,group)) -> (n,1) scales; default = mean of kept |w| (TWN optimum)."""
    if ratios is None:
        ratios = np.round(np.arange(0.4, 1.2001, 0.1), 2)
    W = np.asarray(W, np.float32)
    rows, cols = W.shape
    nrm = float((W.astype(np.float64) ** 2).sum())
    if H_diag is not None:
        hd = np.asarray(H_diag, np.float64)[None, :]
        hnrm = float(((W.astype(np.float64) ** 2) * hd).sum())
    res = []
    for r in ratios:
        T, al = ternarize_twn(W, group, float(r), alpha_fn)
        Wq = (T.reshape(-1, group) * al.reshape(-1, 1)).reshape(rows, cols)
        d = (W - Wq).astype(np.float64) ** 2
        e = entropy_bits(T)
        row = {"r": float(r), "rel_err": float(d.sum()) / nrm, "p0": e["p0"], "entropy": e["entropy"],
               "bitmap_bpw": bpw(pack_bitmap(T, group, sb)), "adaptive_bpw": bpw(pack_adaptive(T, group, sb))}
        if H_diag is not None:
            row["h_rel_err"] = float((d * hd).sum()) / hnrm
        res.append(row)
    return res


# ----------------------------------------------------------------------------- throughput
def unpack_throughput(T, fmt="bitmap", reps=5, **kw) -> dict:
    """Median unpack time and Mweights/s for numpy decode of tensor T."""
    p = pack(T, fmt, **kw)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        unpack(p)
        ts.append(time.perf_counter() - t0)
    t = float(np.median(ts))
    n = T.size
    return {"format": fmt, "seconds": t, "Mweights_per_s": n / t / 1e6,
            "GB_per_s_packed": packed_bits(p) / 8 / t / 1e9, "GB_per_s_int8_out": n / t / 1e9}
