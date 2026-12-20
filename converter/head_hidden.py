"""Cache final normed hidden states h (after output_norm, before the head) of Qwen3-1.7B-BF16 for head studies.

python converter/head_hidden.py [--n-train 32] [--n-test 8] [--threads 6]
Writes calib/head/:
  train_h.npy  float32 (n_train*512, 2048)  all positions of n_train consecutive 512-token chunks of calib/train_ids.npy
  test_h.npy   float32 (n_test, 255, 2048)  positions 256..510 of the first n_test 512-chunks of calib/test_ids.npy
  test_tgt.npy int64   (n_test, 255)        tokens 257..511 (what those positions predict; llama-perplexity scoring)
  meta.json
"""
import argparse, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "pipeline"))
import calib  # noqa: E402

N_CTX = 512


@torch.no_grad()
def hidden(weights, cfg, layers, toks):
    ids = torch.as_tensor(toks, dtype=torch.long)
    x = calib._T(weights["token_embd.weight"])[ids]
    cos, sin = calib._rope_cache(cfg, ids.shape[1])
    for L in layers:
        x = calib._block(L, cfg, x, cos, sin)
    return calib._rms(x, calib._T(weights["output_norm.weight"]), cfg["eps"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=32)
    ap.add_argument("--n-test", type=int, default=8)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = os.path.join(ROOT, "calib", "head")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    cfg, w = calib.load_gguf(os.path.join(ROOT, "models", "Qwen3-1.7B-BF16.gguf"))
    assert not cfg.get("add_bos")
    layers = [calib._Layer(w, cfg, i) for i in range(cfg["n_layer"])]
    tr = np.load(os.path.join(ROOT, "calib", "train_ids.npy"))
    te = np.load(os.path.join(ROOT, "calib", "test_ids.npy"))
    H = []
    for b in range(0, a.n_train, a.batch):
        toks = np.stack([tr[c * N_CTX:(c + 1) * N_CTX] for c in range(b, min(a.n_train, b + a.batch))]).astype(np.int64)
        H.append(hidden(w, cfg, layers, toks).reshape(-1, cfg["d_model"]).numpy())
        print(f"train {min(a.n_train, b + a.batch)}/{a.n_train}  {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(out, "train_h.npy"), np.concatenate(H))
    Ht, T = [], []
    first = N_CTX // 2
    for b in range(0, a.n_test, a.batch):
        cs = range(b, min(a.n_test, b + a.batch))
        toks = np.stack([te[c * N_CTX:(c + 1) * N_CTX] for c in cs]).astype(np.int64)
        Ht.append(hidden(w, cfg, layers, toks)[:, first:N_CTX - 1].numpy())
        T.append(toks[:, first + 1:N_CTX])
        print(f"test {cs[-1] + 1}/{a.n_test}  {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(out, "test_h.npy"), np.concatenate(Ht))
    np.save(os.path.join(out, "test_tgt.npy"), np.concatenate(T))
    json.dump({"n_train": a.n_train, "n_test": a.n_test, "n_ctx": N_CTX, "seconds": round(time.time() - t0, 1),
               "model": "models/Qwen3-1.7B-BF16.gguf", "score": "positions 256..510 predict 257..511"},
              open(os.path.join(out, "meta.json"), "w"), indent=1)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
