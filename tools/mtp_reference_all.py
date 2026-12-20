"""Replay the drafter in Hugging Face on every position dumped by `mtp_check` (MTP_DUMP_ALL=<prefix> MTP_STEPS=200).

    python tools/mtp_reference_all.py <prefix> models/gemma4_e2b_assistant
"""
import json
import sys

import numpy as np
import torch
from transformers import Gemma4AssistantForCausalLM

prefix, model_dir = sys.argv[1], sys.argv[2]
info = json.load(open(prefix + ".info.json"))
meta = json.load(open(prefix + ".json"))
hs, hf, ctx_max = meta["hs"], meta["hf"], meta["ctx"]
toks = np.fromfile(prefix + ".tokens.bin", dtype=np.uint32)
embs = np.fromfile(prefix + ".embs.bin", dtype=np.float32).reshape(-1, 1536)
hids = np.fromfile(prefix + ".hids.bin", dtype=np.float32).reshape(-1, 1536)
rust = np.fromfile(prefix + ".drafts.bin", dtype=np.uint32).reshape(-1, 4)
kv = lambda n, hd: torch.from_numpy(np.fromfile(prefix + n, dtype=np.float16).reshape(-1, hd).astype(np.float32))
ks, vs, kf, vf = kv(".ks.bin", hs), kv(".vs.bin", hs), kv(".kf.bin", hf), kv(".vf.bin", hf)
model = Gemma4AssistantForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
p0 = info["prompt_len"]
agree, right1, n = 0, 0, 0
for i in range(0, len(rust), 3):  # every third position
    ctx = p0 + i
    sh = {"sliding_attention": (ks[None, None, :ctx], vs[None, None, :ctx]), "full_attention": (kf[None, None, :ctx], vf[None, None, :ctx])}
    x = torch.cat([torch.from_numpy(embs[i]), torch.from_numpy(hids[i])])[None, None]
    with torch.no_grad():
        out = model(inputs_embeds=x, position_ids=torch.tensor([[ctx]]), shared_kv_states=sh, use_cache=False)
    t = out.logits.argmax(-1).item()
    n += 1
    agree += int(t == rust[i, 0])
    right1 += int(t == toks[ctx + 1])
print(f"{n} positions: reference first draft == rust first draft in {100 * agree / n:.0f}%; reference right in {100 * right1 / n:.0f}%")
