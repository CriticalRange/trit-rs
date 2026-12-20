"""Download Google's QAT mobile Gemma 4 models from Hugging Face (standard library only; resumes, checks SHA-256)."""
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request

MODELS = {
    "e2b": ("google/gemma-4-E2B-it-qat-mobile-transformers", "gemma-4-e2b-qat-mobile"),
    "e4b": ("google/gemma-4-E4B-it-qat-mobile-transformers", "gemma-4-e4b-qat-mobile"),
}
FILES = ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja",
         "model.safetensors")


def _open(url, start=0):
    headers = {"User-Agent": "trit-converter"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = "Bearer " + token
    if start:
        headers["Range"] = f"bytes={start}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def download(repo, folder, files=FILES):
    os.makedirs(folder, exist_ok=True)
    with _open(f"https://huggingface.co/api/models/{repo}/tree/main") as r:
        listing = {e["path"]: e for e in json.load(r)}
    for name in files:
        e = listing[name]
        size, sha = e["size"], e.get("lfs", {}).get("oid")
        path = os.path.join(folder, name)
        if os.path.exists(path) and os.path.getsize(path) == size:
            continue
        part = path + ".part"
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > size:
            have = 0
        if have < size:
            r = _open(f"https://huggingface.co/{repo}/resolve/main/{name}", have)
            if have and r.status != 206:        # the server ignored the range: start over
                have = 0
            with r, open(part, "ab" if have else "wb") as f:
                while True:
                    blk = r.read(1 << 20)
                    if not blk:
                        break
                    f.write(blk)
                    have += len(blk)
                    if size > 50e6:
                        sys.stdout.write(f"\r{name}: {have / 1e9:.2f} / {size / 1e9:.2f} GB")
                        sys.stdout.flush()
            if size > 50e6:
                print()
        if os.path.getsize(part) != size:
            raise SystemExit(f"{name}: download incomplete, run again to continue")
        if sha:
            h = hashlib.sha256()
            with open(part, "rb") as f:
                for blk in iter(lambda: f.read(1 << 22), b""):
                    h.update(blk)
            if h.hexdigest() != sha:
                os.remove(part)
                raise SystemExit(f"{name}: download is damaged, run again")
        os.replace(part, path)
        print(f"{name}: ok")
