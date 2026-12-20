"""Replay the Gemma 4 drafter in Hugging Face transformers on inputs dumped by `mtp_check` (TRIT_MTP_DUMP).

    python tools/mtp_reference.py <dump prefix> models/gemma4_e2b_assistant

Prints the draft tokens of the reference next to those the Rust/CUDA drafter produced, and with --layers the hidden
state after each layer of the first step (to find where two implementations part).
"""
import json
import sys

import numpy as np
import torch
from transformers import Gemma4AssistantForCausalLM

prefix, model_dir = sys.argv[1], sys.argv[2]
meta = json.load(open(prefix + ".json"))
ctx, hs, hf = meta["ctx"], meta["hs"], meta["hf"]


def kv(name, hd):
    a = np.fromfile(prefix + name, dtype=np.float16).reshape(ctx, hd).astype(np.float32)
    return torch.from_numpy(a)[None, None]  # (1, 1, ctx, hd)


shared = {
    "sliding_attention": (kv(".ks.bin", hs), kv(".vs.bin", hs)),
    "full_attention": (kv(".kf.bin", hf), kv(".vf.bin", hf)),
}
model = Gemma4AssistantForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()

emb = torch.tensor(meta["emb"], dtype=torch.float32)[None, None]
hidden = torch.tensor(meta["hidden"], dtype=torch.float32)[None, None]
embed_target = None  # only the first step's embedding is dumped; later steps need the target's table


def step(emb, hidden, position):
    inputs = torch.cat([emb, hidden], dim=-1)
    with torch.no_grad():
        out = model(inputs_embeds=inputs, position_ids=torch.tensor([[position]]), shared_kv_states=shared, use_cache=False)
    return out.logits.argmax(-1).item(), out.last_hidden_state, out.logits


tok, nxt_hidden, logits = step(emb, hidden, ctx)
print("reference first draft token:", tok)
print("rust drafter chain:         ", meta["draft"])
top = torch.topk(logits[0, 0], 5)
print("reference top-5 logits:", [(int(i), round(float(v), 3)) for v, i in zip(top.values, top.indices)])
