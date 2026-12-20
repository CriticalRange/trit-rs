"""Speculative-decoding benchmark with llama.cpp's server (CUDA; batched draft verification uses tensor cores).

python converter/spec_bench.py  -> runs/spec_bench.json
For each target model: plain decoding vs. a Qwen3-0.6B Q8_0 draft proposing up to N tokens per step.
Greedy (temperature 0), so outputs are identical with and without the draft; only speed changes.
"""
import json, os, subprocess, time, urllib.request

B = os.path.abspath("tools/llama/bin")
DRAFT = "models/Qwen3-0.6B-Q8_0.gguf"
PORT = 8099
PROMPTS = [
    "The history of the Roman Empire can be divided into several periods. The first period",
    "def quicksort(arr):\n    \"\"\"Sort a list using the quicksort algorithm.\"\"\"\n",
    "Photosynthesis is the process by which plants convert light energy into chemical energy. In this process,",
]


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def wait_ready(proc):
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError("server exited")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("server not ready")


def run(target, draft_n=None, spec="draft-simple"):
    cmd = [f"{B}/llama-server.exe", "-m", target, "-ngl", "99", "-c", "2048", "--port", str(PORT), "-np", "1"]
    if draft_n and spec == "draft-simple":
        cmd += ["--spec-type", spec, "-md", DRAFT, "-ngld", "99", "--spec-draft-n-max", str(draft_n),
                "--spec-draft-n-min", "0"]
    elif draft_n:
        cmd += ["--spec-type", spec, "--spec-draft-n-max", str(draft_n)]
    log = open("runs/spec_server.log", "a")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_ready(proc)
        post("/completion", {"prompt": "Hello", "n_predict": 8, "temperature": 0})  # warm-up
        out = []
        for p in PROMPTS:
            r = post("/completion", {"prompt": p, "n_predict": 256, "temperature": 0, "cache_prompt": False})
            t = r["timings"]
            out.append({"tok_s": t["predicted_per_second"], "n": t["predicted_n"],
                        "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
                        "text_head": r["content"][:80]})
        return out
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def main():
    targets = {"Q4_K_M 1.7B": "models/uni_q4_k.gguf",
               "Trit 1.7B (8-bit stand-in)": "models/trit_rot_actorder_adapt25_q8.gguf"}
    res = {}
    for name, path in targets.items():
        for dn, spec in ((None, None), (4, "draft-simple"), (8, "draft-simple"), (8, "ngram-simple")):
            key = f"{name} | {spec or 'plain'} {dn or ''}"
            runs = run(path, dn, spec)
            tps = sum(r["tok_s"] for r in runs) / len(runs)
            acc = [r["draft_accepted"] / r["draft_n"] for r in runs if r.get("draft_n")]
            res[key] = {"avg_tok_s": round(tps, 1),
                        "acceptance": round(sum(acc) / len(acc), 3) if acc else None, "runs": runs}
            print(f"{key:45s} {tps:7.1f} tok/s  acceptance {res[key]['acceptance']}", flush=True)
    json.dump(res, open("runs/spec_bench.json", "w"), indent=1)


if __name__ == "__main__":
    main()
