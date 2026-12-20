"""Automatic calibration data: chat-template feature detection, special-token coverage, batched generation by the
ORIGINAL model (multi-turn, system prompt, thinking, tools), wikitext chunks with BOS, everything cached incrementally.

    feats = detect_features(tok)
    ids, mask, info = build_calibration(model, groups, tok, cfg, io, log)       # torch tensors (n, seq_len)
"""
import hashlib
import json
import os
import re
import time

import numpy as np
import torch

import trit_data as D
from trit_core import STATE, resident_all, release_all, model_device

KNOWN_END = ["<turn|>", "<|im_end|>", "<end_of_turn>", "<|eot_id|>", "<|endoftext|>", "<|end|>", "</s>"]


# ================================================================================================ template features
def render(tok, messages, tools=None, thinking=None, gen_prompt=True):
    kw = {}
    if tools:
        kw["tools"] = tools
    if thinking is not None:
        kw["enable_thinking"] = thinking
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen_prompt, **kw)


def encode(tok, text):
    return tok(text, add_special_tokens=False).input_ids


def detect_features(tok, log=print):
    """What the chat template supports: system role, multi-turn, thinking switch (enable_thinking), tools, BOS."""
    if not getattr(tok, "chat_template", None):
        raise ValueError("this tokenizer has no chat template; only instruction-tuned (chat) models are supported by the "
                         "automatic calibration")
    u = {"role": "user", "content": "Hi there"}
    f = {}

    def attempt(fn):
        try:
            return bool(fn())
        except Exception:
            return False

    f["system"] = attempt(lambda: "SYSMARK" in render(tok, [{"role": "system", "content": "SYSMARK"}, u]))
    f["multiturn"] = attempt(lambda: "ANSMARK" in render(tok, [u, {"role": "assistant", "content": "ANSMARK"},
                                                               {"role": "user", "content": "And?"}]))
    f["thinking"] = attempt(lambda: render(tok, [u], thinking=True) != render(tok, [u], thinking=False))
    f["tools"] = attempt(lambda: "get_weather" in render(tok, [u], tools=D.TOOLS))
    s = render(tok, [u])
    ids = encode(tok, s)
    bos = tok.bos_token_id
    f["bos"] = bos is not None and ((bool(ids) and ids[0] == bos) or (tok("x").input_ids[:1] == [bos]))
    f["bos_in_template"] = bos is not None and bool(ids) and ids[0] == bos
    f["bos_id"] = bos if f["bos"] else None
    log("chat template features: " + ", ".join(f"{k}={v}" for k, v in f.items()))
    return f


def eos_ids(model, tok):
    e = set()
    g = getattr(model, "generation_config", None)
    ge = getattr(g, "eos_token_id", None)
    if ge is not None:
        e |= set(ge) if isinstance(ge, (list, tuple)) else {ge}
    if tok.eos_token_id is not None:
        e.add(tok.eos_token_id)
    unk = getattr(tok, "unk_token_id", None)
    for t in KNOWN_END:
        i = tok.convert_tokens_to_ids(t)
        if i is not None and i != unk and i >= 0 and tok.convert_ids_to_tokens(i) == t:
            e.add(i)
    return sorted(int(x) for x in e)


def special_ids(tok):
    s = set(int(i) for i in tok.all_special_ids)
    try:
        for i, t in tok.added_tokens_decoder.items():
            if getattr(t, "special", False):
                s.add(int(i))
    except Exception:
        pass
    return s


def rich_renders(tok, feats):
    """Chat-template renderings that exercise every part of the template (system, turns, thinking, tools, tool calls)."""
    u1, u2 = {"role": "user", "content": "What is the weather in Paris?"}, {"role": "user", "content": "Thanks! And in Rome?"}
    a1 = {"role": "assistant", "content": "It is sunny in Paris."}
    sysm = {"role": "system", "content": "You are a helpful assistant."}
    out = []

    def add(fn):
        try:
            s = fn()
            if s:
                out.append(s)
        except Exception:
            pass

    add(lambda: render(tok, [sysm, u1, a1, u2], gen_prompt=True) if feats["system"] else None)
    add(lambda: render(tok, [u1, a1, u2, {"role": "assistant", "content": "Sunny as well."}], gen_prompt=False))
    if feats["thinking"]:
        add(lambda: render(tok, [u1], thinking=True))
        add(lambda: render(tok, [u1, {"role": "assistant", "content": "It is sunny.", "reasoning_content": "Think."},
                                 u2], thinking=True))
    if feats["tools"]:
        call = {"role": "assistant", "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]}
        tool = {"role": "tool", "name": "get_weather", "content": "22 C, sunny"}
        add(lambda: render(tok, [u1, call, tool, a1], tools=D.TOOLS, gen_prompt=False))
        add(lambda: render(tok, [u1, call, tool], tools=D.TOOLS, gen_prompt=True))
        add(lambda: render(tok, [sysm, u1], tools=D.TOOLS, gen_prompt=True))
    return out


def structural_ids(model, tok, feats):
    """Special tokens the template / generation can produce: they MUST occur in the calibration data."""
    sp = special_ids(tok)
    need = set()
    for s in rich_renders(tok, feats):
        need |= {i for i in encode(tok, s) if i in sp}
    if feats["bos_id"] is not None:
        need.add(feats["bos_id"])
    pad = tok.pad_token_id
    if pad is not None:
        need.discard(pad)
    return need


# ================================================================================================ wikitext
def wikitext(split, max_chars=0):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "".join(ds["text"])
    return text[:max_chars] if max_chars else text


_DETOK = [(" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), (" ' s", "'s"), (" 's", "'s"), (" n't", "n't"), (" , ", ", "),
          (" . ", ". "), (" ; ", "; "), (" : ", ": "), (" ) ", ") "), (" ( ", " ("), (" ! ", "! "), (" ? ", "? "),
          ('" ', '"')]


def wikitext_detok(text):
    """Undo the wikitext tokenization artefacts ( @-@ , ' s, spaces before punctuation ...)."""
    for a, b in _DETOK:
        text = text.replace(a, b)
    return text


def wiki_ids(tok, split, cfg, io=None, log=print, detok=False):
    """Token ids of a wikitext-2 split (cached as .npy in the work dir)."""
    key = hashlib.sha1(f"{tok.name_or_path}|{len(tok)}|{split}|{detok}|{cfg.wiki_max_chars}".encode()).hexdigest()[:8]
    rel = f"cache/wiki_{split}_{key}.npy"
    if io is not None and os.path.exists(io.path(rel)):
        return np.load(io.path(rel))
    t0 = time.time()
    text = wikitext(split, cfg.wiki_max_chars)
    if detok:
        text = wikitext_detok(text)
    ids = np.array(tok(text, add_special_tokens=False).input_ids, dtype=np.int64)
    log(f"wikitext-2 {split}: {len(text) / 1e6:.1f} M chars -> {len(ids)} tokens ({time.time() - t0:.0f}s)")
    if io is not None:
        io.put(rel, lambda p: np.save(p, ids))
    return ids


def wiki_paragraphs(cfg, k_min=700):
    try:
        t = wikitext("train", cfg.wiki_max_chars or 400000)
        ps = [wikitext_detok(p.strip()) for p in t.split("\n") if len(p.strip()) >= k_min and not p.strip().startswith("=")]
    except Exception:
        ps = []
    return ps or list(D.FALLBACK_PASSAGES)


def chunks_with_bos(ids, n, T, bos, rng=None):
    """n chunks of T tokens; token 0 replaced by BOS when the tokenizer uses one (llama-perplexity convention)."""
    nmax = len(ids) // T
    n = min(n, nmax)
    starts = (np.sort(rng.choice(nmax, n, replace=False)) if rng is not None else np.arange(n)) * T
    X = np.stack([ids[s:s + T] for s in starts]).copy()
    if bos is not None:
        X[:, 0] = bos
    return X


# ================================================================================================ conversations
def make_conv(domain, spec, feats, passages):
    """Normalize a bank / held-out spec into {key, domain, messages (history), pending (user turns), sys, tools, thinking}."""
    if isinstance(spec, str):
        spec = {"turns": [spec]}
    spec = dict(spec)
    if "summarize" in spec:
        p = passages[spec["summarize"] % len(passages)]
        spec["turns"] = ["Summarize the following text in three sentences.\n\n" + p[:1800]]
    msgs = []
    if "messages" in spec:
        msgs = [dict(m) for m in spec["messages"][:-1]]
        pending = [spec["messages"][-1]["content"]]
    else:
        pending = list(spec["turns"])
    if spec.get("sys") and feats["system"]:
        msgs = [{"role": "system", "content": spec["sys"]}] + msgs
    key = hashlib.sha1(json.dumps([domain, spec, bool(spec.get("tools")), bool(spec.get("thinking"))],
                                  sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
    return {"key": key, "domain": domain, "messages": msgs, "pending": pending, "tools": bool(spec.get("tools")),
            "thinking": bool(spec.get("thinking")), "label": pending[0] if pending else ""}


def eligible(spec, feats):
    if isinstance(spec, dict):
        if spec.get("thinking") and not feats["thinking"]:
            return False
        if spec.get("tools") and not feats["tools"]:
            return False
        if spec.get("sys") and not feats["system"]:
            return False
        if len(spec.get("turns", [])) > 1 and not feats["multiturn"]:
            return False
        if "messages" in spec and not feats["multiturn"]:
            return False
    return True


def prompt_ids(tok, conv, thinking_flag=None):
    s = render(tok, conv["messages"], tools=D.TOOLS if conv["tools"] else None,
               thinking=True if conv["thinking"] else thinking_flag)
    return encode(tok, s)


def first_prompt_ids(tok, conv):
    """Prompt for the FIRST pending user turn (history + that turn + generation prompt) - used by the evaluation."""
    c = dict(conv, messages=list(conv["messages"]) + [{"role": "user", "content": conv["pending"][0]}])
    return prompt_ids(tok, c)


def _strip_ids(row, eos):
    out = []
    for t in row:
        out.append(t)
        if t in eos:
            break
    return out


@torch.no_grad()
def generate_ids(model, tok, prompts, max_new, temperature, seed, eos):
    """Left-padded batch generation. prompts: list of id lists. Returns list of generated id lists (incl. the eos)."""
    dev = model_device(model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else (eos[0] if eos else 0)
    L = max(len(p) for p in prompts)
    ids = torch.tensor([[pad] * (L - len(p)) + p for p in prompts], device=dev)
    am = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in prompts], device=dev)
    torch.manual_seed(seed)
    kw = dict(do_sample=True, temperature=temperature, top_p=0.95, top_k=64) if temperature else \
        dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    g = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=max_new, pad_token_id=pad, eos_token_id=eos,
                       use_cache=True, **kw)
    return [_strip_ids(r, set(eos)) for r in g[:, L:].tolist()]


def decode_answer(tok, gen, eos):
    return tok.decode([t for t in gen if t not in eos], skip_special_tokens=True).strip()


def run_convs(model, tok, convs, cfg, feats, io, tag, temperature, log=print, max_new=None, cache=True):
    """Generate the answer(s) of the ORIGINAL model for every conversation (all user turns, one after the other).
    Returns items in input order: {key, domain, label, prompt_ids, gen_ids, answer, n_turns}.  Cached on disk after
    every batch (a stop loses at most one batch)."""
    max_new = max_new or cfg.chat_max_new
    eos = eos_ids(model, tok)
    h = hashlib.sha1(json.dumps([cfg.model_id, max_new, temperature, cfg.seed, cfg.dtype]).encode()).hexdigest()[:8]
    rel = f"cache/chat_{tag}_{h}.json"
    have = {}
    if cache and os.path.exists(io.path(rel)):
        try:
            with open(io.path(rel), encoding="utf-8") as f:
                have = {it["key"]: it for it in json.load(f)["items"]}
        except (OSError, ValueError):
            have = {}
    todo = [c for c in convs if c["key"] not in have]
    log(f"chat data '{tag}': {len(convs) - len(todo)} cached, generating {len(todo)} with the ORIGINAL model "
        f"(<= {max_new} new tokens, temperature {temperature}, batch {cfg.gen_batch})")
    STATE.mode = "orig"
    t0 = time.time()
    order = sorted(todo, key=lambda c: (c["thinking"], sum(len(m["content"]) for m in c["messages"])
                                        + sum(len(t) for t in c["pending"])))
    done = 0
    for b in range(0, len(order), cfg.gen_batch):
        chunk = [dict(c, messages=[dict(m) for m in c["messages"]]) for c in order[b:b + cfg.gen_batch]]
        mx = max_new * (2 if all(c["thinking"] for c in chunk) else 1)
        final = {}
        for r in range(max(len(c["pending"]) for c in chunk)):
            act = [c for c in chunk if len(c["pending"]) > r]
            for c in act:
                c["messages"].append({"role": "user", "content": c["pending"][r]})
            P = [prompt_ids(tok, c) for c in act]
            G = generate_ids(model, tok, P, mx, temperature, cfg.seed + b + r, eos)
            for c, p, g in zip(act, P, G):
                ans = decode_answer(tok, g, eos)
                c["messages"].append({"role": "assistant", "content": ans})
                final[c["key"]] = {"key": c["key"], "domain": c["domain"], "label": c["label"], "prompt_ids": p,
                                   "gen_ids": g, "answer": ans, "n_turns": len(c["pending"])}
        have.update(final)
        done += len(chunk)
        if cache:
            io.put_json(rel, {"model_id": cfg.model_id, "temperature": temperature, "max_new": max_new,
                              "items": list(have.values())})
        log(f"  generated {done}/{len(todo)}  ({time.time() - t0:.0f}s)")
    out = [have[c["key"]] for c in convs]
    trunc = [it for it in out if not (it["gen_ids"] and it["gen_ids"][-1] in set(eos))]
    if trunc:
        byd = {}
        for it in trunc:
            byd[it["domain"]] = byd.get(it["domain"], 0) + 1
        log(f"  '{tag}': {len(trunc)}/{len(out)} answers hit the {max_new}-token limit before an end token {byd}"
            + ("  -> raise chat_max_new if many (the model never learns its stop point from them)"
               if len(trunc) > 0.1 * len(out) else ""))
    return out


def pick_bank(feats, n, seed):
    """Stratified: round-robin over the domains (random order within / between), only specs the template supports."""
    rng = np.random.default_rng(seed)
    by = {}
    for dom, spec in D.BANK:
        if eligible(spec, feats):
            by.setdefault(dom, []).append(spec)
    doms = sorted(by)
    for d in doms:
        rng.shuffle(by[d])
    # round-robin over the domains; a domain with weight w is visited w times per cycle (D.DOMAIN_WEIGHT: multilingual 4,
    # code 2, multi-turn 2).  When a domain is exhausted the others continue.
    order, k = [], 0
    mx = max(D.DOMAIN_WEIGHT.get(d, 1) for d in doms) if doms else 1
    for r in range(mx):                       # interleave: the r-th visit of every domain that has weight > r
        order += [d for d in doms if D.DOMAIN_WEIGHT.get(d, 1) > r]
    picked = []
    while len(picked) < n and any(by.values()):
        d = order[k % len(order)]
        k += 1
        if by[d]:
            picked.append((d, by[d].pop()))
    return picked


def chat_sequences(items, T, pad):
    ids = np.full((len(items), T), pad, dtype=np.int64)
    mask = np.zeros((len(items), T), dtype=bool)
    for r, it in enumerate(items):
        s = (it["prompt_ids"] + it["gen_ids"])[:T]
        ids[r, :len(s)] = s
        mask[r, :len(s)] = True
    return ids, mask


# ================================================================================================ build
def build_calibration(model, groups, tok, cfg, io, log=print):
    """Returns (ids (n, T) long, mask (n, T) bool, info dict).  n == cfg.n_seq: wiki_frac wikitext chunks, the rest chat
    (+ template-coverage sequences if some special token would otherwise be missing)."""
    T = cfg.calib_len
    feats = detect_features(tok, log)
    n_wiki = int(round(cfg.n_seq * cfg.wiki_frac))
    n_chat = cfg.n_seq - n_wiki
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    passages = wiki_paragraphs(cfg)
    bank = pick_bank(feats, n_chat, cfg.seed)
    if len(bank) < n_chat:
        log(f"only {len(bank)} chat prompts available for this template (n_seq wants {n_chat}); the rest becomes wikitext")
        n_wiki += n_chat - len(bank)
        n_chat = len(bank)
    convs = [make_conv(d, s, feats, passages) for d, s in bank]
    dom_count = {}
    for c in convs:
        dom_count[c["domain"]] = dom_count.get(c["domain"], 0) + 1
    log(f"calibration plan: {n_wiki} wikitext chunks + {n_chat} chat sequences {dom_count}")
    parts_ids, parts_mask = [], []
    if n_wiki > 0:
        wt = wiki_ids(tok, "train", cfg, io, log, detok=cfg.wiki_detok)          # same text normalization as the evaluation
        w = chunks_with_bos(wt, n_wiki, cfg.seq_len, feats["bos_id"], np.random.default_rng(cfg.seed))
        wm = np.ones_like(w, dtype=bool)
        if T > cfg.seq_len:                                                       # pad to the chat length (masked out)
            w = np.concatenate([w, np.full((len(w), T - cfg.seq_len), pad, dtype=np.int64)], 1)
            wm = np.concatenate([wm, np.zeros((len(w), T - cfg.seq_len), dtype=bool)], 1)
        parts_ids.append(w)
        parts_mask.append(wm)
    if n_chat > 0:
        resident_all(model, groups, "orig")
        try:
            items = run_convs(model, tok, convs, cfg, feats, io, "calib", cfg.chat_temperature, log)
        finally:
            release_all(groups)
        ci, cm = chat_sequences(items, T, pad)
        parts_ids.append(ci)
        parts_mask.append(cm)
        log(f"chat sequences: mean {cm.sum(1).mean():.0f} real tokens, {int((cm.sum(1) >= T).sum())} cut at {T}; "
            f"{sum(1 for it in items if it['gen_ids'] and it['gen_ids'][-1] in eos_ids(model, tok))} ended with an end token")
    # ---- special-token coverage
    need = structural_ids(model, tok, feats)
    have_ids = set()
    for a, m in zip(parts_ids, parts_mask):
        have_ids |= set(np.unique(a[m]).tolist())
    missing = need - have_ids
    extra = []
    if missing:
        names = [tok.convert_ids_to_tokens(i) for i in sorted(missing)]
        log(f"special tokens missing from the calibration data: {names} -> adding template-render sequences")
        cands = [(s, set(encode(tok, s))) for s in rich_renders(tok, feats)]
        while missing and cands:
            s, st = max(cands, key=lambda c: len(c[1] & missing))
            if not (st & missing):
                break
            cands.remove((s, st))
            ids_ = encode(tok, s)
            if feats["bos_id"] is not None and not feats["bos_in_template"]:
                ids_ = [feats["bos_id"]] + ids_
            extra.append(ids_[:T])
            missing -= st
        if extra:
            ei = np.full((len(extra), T), pad, dtype=np.int64)
            em = np.zeros((len(extra), T), dtype=bool)
            for r, s in enumerate(extra):
                ei[r, :len(s)] = s
                em[r, :len(s)] = True
            parts_ids.append(ei)
            parts_mask.append(em)
    if missing:
        log(f"WARNING: special tokens still not covered: {[tok.convert_ids_to_tokens(i) for i in sorted(missing)]}")
    else:
        log(f"all {len(need)} template-structural special tokens occur in the calibration data"
            + (f" (+{len(extra)} template-render sequences)" if extra else ""))
    ids = np.concatenate(parts_ids)
    mask = np.concatenate(parts_mask)
    log(f"calibration total: {len(ids)} sequences, {int(mask.sum())} tokens")
    info = {"features": feats, "domains": dom_count, "n_wiki": int(n_wiki), "n_chat": int(n_chat),
            "extra_template_seqs": len(extra), "missing_special": sorted(int(i) for i in missing),
            "structural_ids": sorted(int(i) for i in need)}
    return torch.from_numpy(ids), torch.from_numpy(mask), info
