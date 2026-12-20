"""Reference logits for a gemma4 .trit via converter/pipeline/trit_ref_gemma4.py (HF Gemma4ForCausalLM).

  python engine/trit-rs/tools/g4_ref_logits.py MODEL.trit OUTDIR [--dtype f32|bf16] [--prompts "a" "b" ...] [--len 160]

Writes OUTDIR/ids.npy (int32, B x T) and OUTDIR/logits.bin (f32, B x T x vocab) and prints the shapes; then
  trit-g4check --model MODEL.trit --ref OUTDIR [--backend cpu|cuda]   (TRIT_EXACT=1 for f32 activations)
compares the engine. Without --prompts a fixed token pattern is used (works for random tiny models); with
--prompts the texts are tokenized by the file's own tokenizer.json (BOS + text), cut / padded to one length.
Memory: the reference dequantizes everything, incl. the PLE table (E2B: 9.4 GB f32; use a big-RAM machine).
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "converter", "pipeline"))
import trit_ref_gemma4 as ref  # noqa: E402
import export_trit as et  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--dtype", default="f32")
ap.add_argument("--prompts", nargs="*")
ap.add_argument("--len", type=int, default=160)
a = ap.parse_args()
import torch  # noqa: E402

os.makedirs(a.out, exist_ok=True)
header, sd = ref.load(a.model)
if a.prompts:
    from tokenizers import Tokenizer
    _, _, arrays = et.read_trit(a.model)
    tk = Tokenizer.from_str(bytes(np.asarray(arrays("tokenizer.json")["data"]).view(np.uint8)).decode("utf-8"))
    bos = header["config"]["bos_id"]
    seqs = [[bos] + tk.encode(p, add_special_tokens=False).ids for p in a.prompts]
    L = min(len(s) for s in seqs)
    ids = np.array([s[:L] for s in seqs], np.int32)
else:
    V = header["config"]["vocab"]
    ids = np.array([[2] + [(1000 + i * 7919 + b * 104729) % (V - 1000) + 500 for i in range(a.len - 1)] for b in range(2)], np.int32)
dt = torch.bfloat16 if a.dtype == "bf16" else None
m = ref.build_hf_model(header, sd, dtype=dt)
with torch.no_grad():
    lg = m(input_ids=torch.from_numpy(ids).long(), use_cache=False).logits.float().numpy()
np.save(os.path.join(a.out, "ids.npy"), ids)
lg.astype(np.float32).tofile(os.path.join(a.out, "logits.bin"))
json.dump({"shape": list(lg.shape)}, open(os.path.join(a.out, "shape.json"), "w"))
print("ids", ids.shape, "logits", lg.shape)
