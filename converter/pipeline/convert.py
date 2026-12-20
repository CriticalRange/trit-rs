"""Trit converter: Qwen3 BF16 GGUF -> ternary-family weights (fake-quant GGUF) + evaluation.

python converter/pipeline/convert.py --name NAME [--rotated] [--method twn|grid|gptq] [--grid sym|asym|offset|adaptive]
       [--frac4 0.1] [--group 64] [--rank 0] [--act-order] [--keep-files]

Writes models/trit_NAME.gguf (effective weights as BF16), repacks to Q8_0, runs llama-perplexity (40x512 test chunks)
and appends a JSON line to runs/trit_runs.jsonl with PPL, bits/weight and per-matrix output errors.
Only transformer-block linear weights are quantized; token_embd / output head / norms stay as they are.
Hessians come from calib/orig (original-model activations). For --rotated they are transformed exactly into the
rotated basis (same function => activations transform by the same orthogonal maps), so no re-collection is needed.
"""
import argparse, json, os, re, subprocess, sys, time
import numpy as np

# --device cuda: run the quantizers on the GPU. quantizers.py reads TRIT_DEVICE at import, so set it first.
# Needs a CUDA build of torch, e.g. C:\Users\zeytu\trit-venv\Scripts\python.exe.
if "--device" in sys.argv:
    os.environ["TRIT_DEVICE"] = sys.argv[sys.argv.index("--device") + 1]
sys.path.insert(0, os.path.dirname(__file__))
import gguf_io, quantizers as qz, packing, had_down
import arch as archs
from rotate import random_hadamard
from gguf import GGUFReader

SRC = "models/Qwen3-1.7B-BF16.gguf"
ROT = "models/rot_r.gguf"          # rotate(seed=0, rotate_vo=True) of SRC, made by rotate.py
B = os.path.abspath("tools/llama/bin")
TEST = "data/wikitext-2-raw/wiki.test.raw"
# Architecture knowledge (matrix list, Hessian keys, norms, rotation support) lives in arch/<name>.py; this GGUF
# pipeline is selected by the source's general.architecture (only adapters with source "gguf" are supported here).
ARCH = archs.QWEN3
MATS = ARCH.MATS                    # [(GGUF short name, Hessian key)], kept here for importers (make_test_codes.py)


def gguf_adapter(meta):
    a = archs.from_gguf_arch(meta["arch"] or "qwen3")
    if a.source != "gguf" or not hasattr(a, "MATS"):
        raise SystemExit(f"convert.py: architecture {a.name} is not supported by the GGUF pipeline "
                         f"(Gemma 4 is converted with colab/gemma4_v1/trit_gemma.py)")
    return a


def norm_gains():
    r = GGUFReader(SRC)
    return {t.name: np.array(t.data, dtype=np.float64) for t in r.tensors if t.name.endswith("_norm.weight")
            and t.name.startswith("blk.")}


class RotatedHessians:
    """Map original-basis Hessians into the rotated model's basis (must mirror rotate.py's RNG order)."""

    def __init__(self, cfg, seed=0, adapter=None):
        self.ad = adapter or ARCH
        assert self.ad.supports_rotation, f"{self.ad.name}: rotation not supported"
        rng = np.random.default_rng(seed)
        d, hd, nh, nkv = cfg["d_model"], cfg["head_dim"], cfg["n_head"], cfg["n_head_kv"]
        self.Q = random_hadamard(d, rng)
        self.Hk = [[random_hadamard(hd, rng) for _ in range(nkv)] for _ in range(cfg["n_layer"])]
        self.g = norm_gains()
        self.hd, self.grp = hd, nh // nkv
        self.nh = nh

    def __call__(self, i, name, H):
        H = H.astype(np.float64)
        if name in self.ad.HESSIAN_NORM:                # X' = (X / g) Q   (H_attn_in, H_ffn_in)
            g = self.g[self.ad.norm_for_hessian(i, name)]
            H = H / g[:, None] / g[None, :]
            H = self.Q.T @ H @ self.Q
        elif name == "H_o_in":                          # X' = X blockdiag(Hk[h // grp])
            Bm = np.zeros_like(H)
            for h in range(self.nh):
                s = slice(h * self.hd, (h + 1) * self.hd)
                Bm[s, s] = self.Hk[i][h // self.grp]
            H = Bm.T @ H @ Bm
        return H.astype(np.float32)                      # H_down_in unchanged


def twn(W, group, r=0.8):
    T, alpha = packing.ternarize_twn(W, group=group, r=r)
    Wq = (T.reshape(W.shape[0], -1, group) * alpha[:, :, None]).reshape(W.shape).astype(np.float32)
    return {"W": Wq, "bpw": np.log2(3) + 16 / group, "codes": T + 1}


def packed_bpw(codes, group):
    """Real packed size of the ternary codes with the adaptive trit5/bitmap packer, plus fp16 scales."""
    T = codes.astype(np.int8) - 1
    return packing.bpw(packing.pack(T, "adaptive", group=group)) + 16 / group


def run(name, cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{name} failed:\n{r.stderr[-2000:]}")
    return r.stdout + r.stderr


def evaluate(path, chunks=40):
    q8 = path.replace(".gguf", "_q8.gguf")
    run("quantize", [f"{B}/llama-quantize.exe", path, q8, "Q8_0"])
    out = run("perplexity", [f"{B}/llama-perplexity.exe", "-m", q8, "-f", TEST, "-c", "512", "--chunks", str(chunks),
                             "-ngl", "99"])
    return float(re.search(r"Final estimate: PPL = ([\d.]+)", out).group(1)), q8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--rotated", action="store_true")
    ap.add_argument("--method", default="gptq", choices=["twn", "grid", "gptq"])
    ap.add_argument("--grid", default="sym")
    ap.add_argument("--frac4", type=float, default=0.1)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--act-order", action="store_true")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--keep-files", action="store_true")
    ap.add_argument("--had-down", action="store_true", help="online Hadamard on the ffn_down input (had_down.py)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (quantizers run there; needs CUDA torch)")
    ap.add_argument("--calib-dir", default="calib/orig", help="Hessians from calib.py collect_hessians (original model)")
    ap.add_argument("--save-codes", action="store_true",
                    help="also save the real quantized representation (codes, per-group params, group types) to "
                         "models/codes_NAME/<tensor>.npz for exporters/engines (gptq method only)")
    a = ap.parse_args()
    codes_dir = f"models/codes_{a.name}" if a.save_codes else None
    if codes_dir:
        os.makedirs(codes_dir, exist_ok=True)
    Hd = had_down.matrix() if a.had_down else None

    t0 = time.time()
    meta, Wd = gguf_io.load(ROT if a.rotated else SRC)
    ad = gguf_adapter(meta)
    cfg = gguf_io.config(meta)
    hmap = RotatedHessians(cfg, adapter=ad) if a.rotated else (lambda i, n, H: H)
    tot_bits = tot_n = pk_bits = 0.0
    errs = {}
    for i in range(cfg["n_layer"]):
        Hs, preps, hf = {}, {}, {}
        for (m, hn), (_, key) in zip(ad.MATS, ad.block_linears(cfg, i)):
            W = Wd[key]
            had = Hd is not None and m == "ffn_down"
            if had:
                W = had_down.rotate_weight(W, Hd)
            if a.method != "twn" and hn not in Hs:
                Hs[hn] = hmap(i, hn, np.load(f"{a.calib_dir}/blk{i}_{hn}.npy"))
                if had:
                    Hs[hn] = had_down.rotate_hessian(Hs[hn], Hd)
            H = Hs.get(hn)
            if a.method == "twn":
                res = twn(W, a.group)
            elif a.method == "grid":
                res = qz.quantize_grid(W, group=a.group, grid=a.grid, frac4=a.frac4, H=H)
            else:
                if hn not in preps:
                    preps[hn] = qz.gptq_prepare(H, a.damp)
                kw = dict(group=a.group, grid=a.grid, frac4=a.frac4, damp=a.damp, act_order=a.act_order)
                if a.rank:
                    if hn not in hf:
                        hf[hn] = qz.h_factor(H, a.damp)
                    res = qz.gptq_lowrank(W, H, rank=a.rank, hfac=hf[hn], prep=preps[hn], **kw)
                else:
                    res = qz.gptq(W, H, prep=preps[hn], **kw)
            bpw = res.get("bpw_total", res["bpw"])
            tot_bits += bpw * W.size; tot_n += W.size
            if "codes" in res and a.grid == "sym" and not a.rank:
                pk_bits += packed_bpw(np.asarray(res["codes"]), a.group) * W.size
            if H is not None:
                errs[key] = float(qz.output_error(W, res["W"], H))
            Wq = np.asarray(res["W"], dtype=np.float32)
            if codes_dir and "codes" in res:
                # codes: int8 level index per weight (original column order, contiguous groups of `group`);
                # theta: (rows, G, P) fp16 per-group params; types: (rows, G) 0 = base grid, 1 = 4-level grid;
                # W_eff: dequantized effective weights in the quantized basis (W' = W Hd if had_down) for checks.
                np.savez(f"{codes_dir}/{key}.npz", codes=np.asarray(res["codes"], np.int8),
                         theta=np.asarray(res["theta"], np.float16), types=np.asarray(res["types"], np.int8),
                         grids=np.array(res["grids"]), group=a.group, had_down=had, W_eff=Wq.astype(np.float16))
            Wd[key] = had_down.unrotate_weight(Wq, Hd) if had else Wq
        print(f"layer {i:2d} done  {time.time() - t0:6.0f}s  mean out.err so far "
              f"{np.mean(list(errs.values())) if errs else float('nan'):.4f}", flush=True)
    out = f"models/trit_{a.name}.gguf"
    gguf_io.save(out, meta, Wd)
    del Wd
    ppl, q8 = evaluate(out)
    rec = {"name": a.name, **{k: v for k, v in vars(a).items() if k not in ("name", "keep_files")},
           "ppl": ppl, "bpw_linear": tot_bits / tot_n, "bpw_packed": (pk_bits / tot_n) if pk_bits else None,
           "mean_out_err": float(np.mean(list(errs.values()))) if errs else None,
           "out_err_by_type": {m: float(np.mean([v for k, v in errs.items() if f".{m}." in k])) for m, _ in ad.MATS}
           if errs else None, "seconds": round(time.time() - t0)}
    os.makedirs("results", exist_ok=True)
    with open("runs/trit_runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))
    if not a.keep_files:
        os.remove(out); os.remove(q8)


if __name__ == "__main__":
    main()
