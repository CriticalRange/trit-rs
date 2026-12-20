"""Replace the RTN Q4_0 head screen of a rotated .trit model with a GPTQ Q4_0 screen.

python converter/head_gptq_rot.py --src models/full.trit --out models/full_hq.trit

The two-stage head screens all 151936 vocab rows with Q4_0, then rescores the top-64 with Q8_0; logits outside the
top-64 keep their Q4 values, so a better screen improves PPL. GPTQ needs the head-input Hessian. calib/head/train_h.npy
holds the original (unrotated, tied) model's final hidden states h = rms(x) * g (g = output_norm weight). In the rotated
model the head input is rms(x) Q (norm weights are 1, g is fused into output.weight), so
    h_rot = (h / g) Q   =>   H_rot = Q^T diag(1/g) H diag(1/g) Q
with Q the same residual rotation rotate.py drew first from default_rng(0). The target matrix is the rotated head itself
(dequantized from the file's Q8_0 output.weight would add Q8 error, so it is read from the rotated BF16 source).
"""
import argparse, os, shutil, struct, sys, time
import numpy as np
import torch

sys.path.insert(0, "scripts"); sys.path.insert(0, "converter/pipeline")
import head_eval as he
import export_trit as et
from rotate import random_hadamard
from gguf import GGUFReader
import gguf_io


def tensor(path, name):
    t = next(t for t in GGUFReader(path).tensors if t.name == name)
    a = np.array(t.data)
    return gguf_io.bf16_to_f32(a.view(np.uint16)) if t.tensor_type.name == "BF16" else a.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="models/full.trit")
    ap.add_argument("--out", default="models/full_hq.trit")
    ap.add_argument("--rot-gguf", default="models/rot_r.gguf")
    ap.add_argument("--orig-gguf", default="models/Qwen3-1.7B-BF16.gguf")
    ap.add_argument("--damp", type=float, default=0.01)
    a = ap.parse_args()
    t0 = time.time()
    h = np.load("calib/head/train_h.npy").astype(np.float64)          # (n, 2048), unrotated incl. gain
    g = tensor(a.orig_gguf, "output_norm.weight").astype(np.float64)
    Q = random_hadamard(2048, np.random.default_rng(0))
    hr = (h / g[None, :]) @ Q
    H = torch.from_numpy((hr.T @ hr / hr.shape[0]).astype(np.float32))
    del h, hr
    W = torch.from_numpy(tensor(a.rot_gguf, "output.weight"))           # rotated, untied head (151936, 2048)
    print(f"H {tuple(H.shape)}  W {tuple(W.shape)}  {time.time() - t0:.0f}s", flush=True)

    # sanity: the rotated head on rotated inputs must give the same logits as the original tied head
    E = tensor(a.orig_gguf, "token_embd.weight")[:2000].astype(np.float64)
    h0 = np.load("calib/head/train_h.npy", mmap_mode="r")[:64].astype(np.float64)
    ref = h0 @ E.T
    got = ((h0 / g) @ Q) @ W[:2000].double().numpy().T
    print(f"rotation check: max rel err {np.abs(got - ref).max() / np.abs(ref).max():.2e}", flush=True)

    Wq_rtn, _ = he.rtn(W.clone(), "q4_0")
    Wq, (C, D, _) = he.gptq_int(W.clone(), H, "q4_0", damp=a.damp)
    def quad(A, chunk=8192):                       # tr(A H A^T), chunked to keep memory low
        return sum(float(((A[r:r + chunk] @ H) * A[r:r + chunk]).double().sum()) for r in range(0, A.shape[0], chunk))
    den = quad(W)
    oe = lambda X: quad(W - X) / den
    print(f"head output error: RTN {oe(Wq_rtn):.5f}  GPTQ {oe(Wq):.5f}  ({time.time() - t0:.0f}s)", flush=True)

    # pack Q4_0 exactly like export_trit.enc_q4_0: per 32 weights, byte j = u[j] | u[j+16] << 4, u = c + 8
    u = (C.numpy().astype(np.int16) + 8).astype(np.uint8).reshape(-1, 32)
    qs = (u[:, :16] | (u[:, 16:] << 4)).reshape(-1)
    d = D.numpy().astype(np.float16).reshape(-1)

    shutil.copyfile(a.src, a.out)
    header, _, arrays = et.read_trit(a.out)
    info = header["tensors"]["output.weight.q4"]
    assert info["type"] == "q4_0"
    with open(a.out, "rb") as f:
        hl = struct.unpack("<Q", f.read(16)[8:16])[0]
    mm = np.memmap(a.out, dtype=np.uint8, mode="r+", offset=16 + hl)
    (oq, nq), (od, nd) = info["arrays"]["qs"], info["arrays"]["d"]
    assert nq == qs.nbytes and nd == d.nbytes, (nq, qs.nbytes, nd, d.nbytes)
    mm[oq:oq + nq] = qs
    mm[od:od + nd] = d.view(np.uint8)
    mm.flush()
    # verify: dequantize the patched screen and compare with GPTQ's own dequantized weights
    header2, _, arrays2 = et.read_trit(a.out)
    deq = et.dequant(header2, arrays2, "output.weight.q4")
    print(f"patched screen matches GPTQ result: max abs diff {np.abs(deq - Wq.numpy()).max():.2e}", flush=True)
    print(f"wrote {a.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
