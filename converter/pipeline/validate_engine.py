"""Compare trit-rs logits with calib.py's torch forward.

python converter/pipeline/validate_engine.py --trit models/X.trit [--ref-gguf models/trit_full.gguf] [--chunk 0]
        [--positions 512] [--engine-head 2stage|q8] [--threads 14] [--keep]

Reference weights: by default the exact dequantized tensors of the .trit file (mixed2 / Q8 / Q4 / f32;
ffn_down of had_down models mapped back with Hd^T), so differences are only the engine's numerics
(int8 activations, f32 accumulation order, two-stage head).  With --ref-gguf the reference is that GGUF
(e.g. the fake-quant trit_full.gguf with BF16 W_eff and BF16 embedding/head).
Runs trit-eval --dump-logits first (engine), then torch; peak RAM ~9 GB (f32 model in torch).
"""
import argparse, os, subprocess, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import calib, export_trit, had_down

EXE = "C:/Users/zeytu/Documents/tritrs/build/trit-rs/release/trit-eval.exe"


def weights_from_trit(path):
    header, _, arrays = export_trit.read_trit(path)
    c = header["config"]
    cfg = dict(n_layer=c["n_layer"], d_model=c["d_model"], d_ff=c["d_ff"], n_head=c["n_head"], n_kv_head=c["n_head_kv"],
               head_dim=c["head_dim"], eps=c["rms_eps"], rope_base=c["rope_base"], add_bos=False, bos_id=None,
               vocab=c["vocab"])
    Hd = had_down.matrix() if header["flags"].get("had_down") else None
    w = {}
    for name, info in header["tensors"].items():
        if info["type"] not in export_trit.DEC or name == "output.weight.q4":
            continue
        W = export_trit.dequant(header, arrays, name).astype(np.float32)
        if info.get("had_down"):
            W = had_down.unrotate_weight(W, Hd)
        w[name] = W
    return cfg, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trit", required=True)
    ap.add_argument("--ref-gguf", default=None)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--engine-head", default="2stage")
    ap.add_argument("--threads", default="14")
    ap.add_argument("--dump", default=None)
    a = ap.parse_args()
    dump = a.dump or os.path.join(os.environ.get("TEMP", "."), f"trit_logits_{os.getpid()}.f32")
    ids = np.load("calib/test_ids.npy")
    toks = ids[a.chunk * a.ctx:(a.chunk + 1) * a.ctx].astype(np.int64)
    t0 = time.time()
    r = subprocess.run([EXE, "--model", a.trit, "--dump-logits", dump, "--chunk", str(a.chunk), "--ctx", str(a.ctx),
                        "--head", a.engine_head, "--threads", a.threads], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    print(r.stderr.strip().splitlines()[-1], f"({time.time() - t0:.0f}s)", flush=True)
    if a.ref_gguf:
        cfg, w = calib.load_gguf(a.ref_gguf)
    else:
        cfg, w = weights_from_trit(a.trit)
    t0 = time.time()
    ref = calib.forward_logits(w, cfg, toks[None])[0].numpy()
    del w
    print(f"torch forward {time.time() - t0:.0f}s", flush=True)
    V = ref.shape[1]
    eng = np.fromfile(dump, dtype=np.float32).reshape(a.ctx, V)
    am = np.fromfile(dump + ".argmax", dtype=np.uint32)
    d = eng - ref
    rel_l2 = np.linalg.norm(d, axis=1) / np.linalg.norm(ref, axis=1)
    rel_max = np.abs(d).max(1) / np.abs(ref).max(1)
    top1_ref = ref.argmax(1)
    agree = float((am == top1_ref).mean())
    # log-prob of the next token (scoring quantity)
    lp = lambda L: L[np.arange(a.ctx - 1), toks[1:]] - np.log(np.exp(L[:-1] - L[:-1].max(1, keepdims=True)).sum(1)) - L[:-1].max(1)
    dlp = np.abs(lp(eng) - lp(ref))
    first = a.ctx // 2
    nll = lambda L: -lp(L)[first:].mean()
    print(f"positions {a.ctx}: max rel L2 logit err {rel_l2.max():.4e} (mean {rel_l2.mean():.4e}); "
          f"max |dlogit|/max|logit| {rel_max.max():.4e}; top-1 agreement {agree:.4f} "
          f"({int((am != top1_ref).sum())} mismatches); |d logprob(next)| mean {dlp.mean():.4e} max {dlp.max():.4e}; "
          f"chunk PPL engine {np.exp(nll(eng)):.4f} vs torch {np.exp(nll(ref)):.4f}")
    os.remove(dump); os.remove(dump + ".argmax")


if __name__ == "__main__":
    main()
