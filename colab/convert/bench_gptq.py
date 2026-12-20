"""Old (colab/gemma4_v1: quantizers.gptq_prepare + quantizers.gptq) vs new (gptq_fast) GPTQ timing on Gemma-shaped
random matrices, recipe settings (adaptive sym/u4, frac4 0.25, group 64, act_order, damp 0.01).

python colab/convert/bench_gptq.py [ROWSxCOLS ...]      (default 1536x6144 = Gemma 4 E2B down_proj, non-shared layers)
"""
import os
import sys
import time

os.environ["TRIT_DEVICE"] = "cuda"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402
import quantizers as qz  # noqa: E402  (global default device cuda: the old code path)
import gptq_fast as gf  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False


def make(rows, cols, n=4096):
    g = torch.Generator(device="cuda").manual_seed(0)
    W = torch.randn(rows, cols, generator=g, device="cuda") / cols ** 0.5
    X = torch.randn(n, cols, generator=g, device="cuda") * (torch.rand(cols, generator=g, device="cuda") * 3 + 0.1)
    X[:, :8] *= 20
    return W, (X.T @ X).double() / n


def sync():
    torch.cuda.synchronize()
    return time.time()


def main():
    shapes = [tuple(map(int, s.split("x"))) for s in sys.argv[1:]] or [(1536, 6144)]
    kw = dict(group=64, grid="adaptive", frac4=0.25)
    for rows, cols in shapes:
        W, H = make(rows, cols)
        res = {}
        try:
            t0 = sync()
            prep = qz.gptq_prepare(H, 0.01)
            r = qz.gptq(W, H.float(), damp=0.01, act_order=True, prep=prep, **kw)
            res["old (fp64)"] = (sync() - t0, qz.output_error(W, r["W"], H.float()), r["codes"])
            del prep, r
        except torch.OutOfMemoryError:
            res["old (fp64)"] = None
        torch.cuda.empty_cache()
        for fd in (torch.float64, torch.float32):
            torch.cuda.reset_peak_memory_stats()
            t0 = sync()
            prep = gf.prepare(H, 0.01, fd)
            r = gf.gptq_multi([W.clone()], H, prep, **kw)[0]
            dt = sync() - t0
            res[f"new ({str(fd)[6:]})"] = (dt, qz.output_error(W, r["W"], H.float()), r["codes"].cpu().numpy(),
                                          torch.cuda.max_memory_allocated() / 2 ** 30)
            del prep, r
            torch.cuda.empty_cache()
        print(f"--- {rows}x{cols}")
        ref = res["old (fp64)"]
        for k, v in res.items():
            if v is None:
                print(f"  {k:12s} CUDA OOM")
                continue
            extra = ""
            if ref is not None and k != "old (fp64)":
                extra = f"  speedup x{ref[0] / v[0]:.1f}, codes equal to old {100 * (v[2] == ref[2]).mean():.3f}%"
            print(f"  {k:12s} {v[0]:7.2f}s  out_err {v[1]:.6f}" + (f"  peak {v[3]:.2f} GB" if len(v) > 3 else "")
                  + extra)


if __name__ == "__main__":
    main()
