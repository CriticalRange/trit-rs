"""Evaluation of the ternary model against the original, in one pass per weight set (one weight upload each):

  * wikitext-2 test perplexity (BOS first, optional wikitext detokenization; first token ids printed as a diagnostic)
  * per-domain KL(original || ternary) on held-out chat answers (teacher-forced on the ORIGINAL model's answers; the
    original's top-256 log-probs + the remaining mass are stored, so the original is only run once)
  * chat perplexity of the same held-out answers
  * stops-by-itself rate (greedy, <= eval_max_new tokens: does the model emit its end token?)
  * auto-scored quiz (accepted substrings) and side-by-side answers
  * PASS / WARN gates (heuristic, never abort the run).  PRIMARY gates: chat PPL ratio, mean KL, quiz drop, stop drop
    (they measure what the model is used for).  The wikitext PPL ratio is INFORMATIONAL only: it passed (1.95) on a
    model that was unusable in chat (chat PPL ratio 73, KL 4.3 nats), and the original's own wikitext PPL can be broken
    (76 for Gemma 4 E2B-it; > 30 is flagged as an unreliable baseline).
"""
import json
import math
import re
import time

import numpy as np
import torch

import trit_data as D
import trit_calib as C
from trit_core import STATE, STOP_HINT, resident_all, release_all, model_device

TOPK = 256
# (name, description): thresholds are heuristics from the runs so far (Qwen3-1.7B: PPL ratio 2.0, Gemma 4 E2B: 1.6)
GATES = {"ppl_ratio": 2.2, "chat_ppl_ratio": 1.8, "kl_mean": 0.35, "stop_drop": 0.10, "quiz_drop": 0.20}
WIKI_BASELINE_MAX = 30.0          # an instruction-tuned model's wikitext PPL above this: baseline unreliable


# ================================================================================================ perplexity
def _lp_at(logits, targets):
    return torch.log_softmax(logits.float(), -1).gather(-1, targets[..., None]).squeeze(-1)


@torch.no_grad()
def ppl_wiki(model, chunks, batch=2):
    """llama-perplexity style: the second half of every chunk is scored (positions T/2 .. T-2 predict the next token)."""
    dev = model_device(model)
    T = chunks.shape[1]
    first = T // 2
    nll, cnt = 0.0, 0
    for b in range(0, len(chunks), batch):
        x = chunks[b:b + batch].to(dev)
        lg = model(input_ids=x, use_cache=False, logits_to_keep=T - first).logits
        if not bool(torch.isfinite(lg).all()):
            raise FloatingPointError(STOP_HINT.format(dtype=lg.dtype))
        lp = _lp_at(lg[:, :-1], x[:, first + 1:])
        nll -= float(lp.double().sum())
        cnt += lp.numel()
        del lg, lp
    return math.exp(nll / cnt)


# ================================================================================================ teacher forcing
@torch.no_grad()
def answer_logprobs(model, items, T=1024, ref=None, max_ans=None):
    """Per item: log-probs of the answer tokens.  ref=None (original model): returns top-k (idx, lp) + the actual token's
    lp.  ref=<that output> (ternary model): returns (token nll list, per-position KL(orig||quant) list)."""
    dev = model_device(model)
    out = []
    for n, it in enumerate(items):
        s = (it["prompt_ids"] + (it["gen_ids"] if max_ans is None else it["gen_ids"][:max_ans]))[:T]
        p = len(it["prompt_ids"])
        if len(s) <= p:
            out.append(None)
            continue
        x = torch.tensor([s], device=dev)
        lg = model(input_ids=x, use_cache=False, logits_to_keep=len(s) - p + 1).logits[0, :-1].float()
        if not bool(torch.isfinite(lg).all()):
            raise FloatingPointError(STOP_HINT.format(dtype=lg.dtype))
        lp = torch.log_softmax(lg, -1)
        tgt = x[0, p:]
        tok_lp = lp.gather(-1, tgt[:, None]).squeeze(-1)
        if ref is None:
            k = min(TOPK, lp.shape[-1])
            v, i = lp.topk(k, -1)
            out.append({"idx": i.cpu(), "lp": v.cpu(), "tok_lp": tok_lp.cpu()})
        else:
            r = ref[n]
            idx, lo = r["idx"].to(dev), r["lp"].to(dev)
            lq = lp.gather(-1, idx)
            po = lo.exp()
            rest_o = (1 - po.sum(-1)).clamp_min(1e-9)
            rest_q = (1 - lq.exp().sum(-1)).clamp_min(1e-9)
            kl = (po * (lo - lq)).sum(-1) + rest_o * (rest_o.log() - rest_q.log())
            out.append({"tok_lp": tok_lp.cpu(), "kl": kl.cpu()})
        del lg, lp
    return out


# ================================================================================================ quiz
def quiz_hit(answer, accepted):
    a = answer.lower()
    for s in accepted:
        s = s.lower()
        if len(s) <= 3 and re.fullmatch(r"[\w.]+", s):
            if re.search(r"(?<![\w.])" + re.escape(s) + r"(?![\w])", a) or re.search(r"(?<![\w.])" + re.escape(s) + r"(?=\.(\s|$))", a):
                return True
        elif s in a:
            return True
    return False


def single_turn(tok, text, feats):
    return C.make_conv("quiz", text, feats, [])


@torch.no_grad()
def greedy_answers(model, tok, convs, max_new, batch):
    """Greedy answers for conversations (single user turn). Returns [{gen_ids, answer, stopped}]."""
    eos = C.eos_ids(model, tok)
    P = [C.first_prompt_ids(tok, c) for c in convs]
    order = sorted(range(len(P)), key=lambda i: len(P[i]))
    res = [None] * len(P)
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        G = C.generate_ids(model, tok, [P[i] for i in idx], max_new, None, 0, eos)
        for i, g in zip(idx, G):
            res[i] = {"gen_ids": g, "answer": C.decode_answer(tok, g, eos), "stopped": bool(g and g[-1] in eos)}
    return res


# ================================================================================================ gates
def compute_gates(o, q, gates=None):
    """o / q: metric dicts of the original / ternary model (ppl_wiki, ppl_chat, kl_mean, stop_rate, quiz, [kl_domain]).
    Returns (rows, warnings, verdict).  PRIMARY rows are PASS / WARN; the wikitext ratio is INFO.  verdict = PASS when
    every primary gate passes (finite metrics included), else WARN."""
    gates = dict(GATES, **(gates or {}))
    rows, warns = [], []

    def gate(name, value, ok, limit, primary=True):
        rows.append({"gate": name, "value": value, "limit": limit, "primary": primary,
                     "status": ("PASS" if ok else "WARN") if primary else "INFO"})

    vals = (o.get("ppl_wiki"), q.get("ppl_wiki"), o.get("ppl_chat"), q.get("ppl_chat"), q.get("kl_mean"))
    fin = all(v is not None and np.isfinite(v) for v in vals)
    gate("finite metrics", fin, fin, "all finite")
    if not fin:
        return rows, ["non-finite metrics"], "WARN"
    r = q["ppl_chat"] / o["ppl_chat"]
    gate("chat PPL ratio ternary/orig", round(r, 3), r <= gates["chat_ppl_ratio"], f"<= {gates['chat_ppl_ratio']}")
    gate("mean KL (nats/token)", round(q["kl_mean"], 3), q["kl_mean"] <= gates["kl_mean"], f"<= {gates['kl_mean']}")
    gate("quiz accuracy (drop vs orig)", round(o["quiz"] - q["quiz"], 3), o["quiz"] - q["quiz"] <= gates["quiz_drop"],
         f"<= {gates['quiz_drop']}")
    gate("stops by itself (drop vs orig)", round(o["stop_rate"] - q["stop_rate"], 3),
         o["stop_rate"] - q["stop_rate"] <= gates["stop_drop"], f"<= {gates['stop_drop']}")
    r = q["ppl_wiki"] / o["ppl_wiki"]
    gate("wikitext PPL ratio (informational)", round(r, 3), r <= gates["ppl_ratio"], f"(<= {gates['ppl_ratio']})", primary=False)
    if o["ppl_wiki"] > WIKI_BASELINE_MAX:
        warns.append(f"the ORIGINAL model's wikitext PPL is {o['ppl_wiki']:.1f} (> {WIKI_BASELINE_MAX:.0f}): the wikitext "
                     f"baseline is unreliable for this chat model, ignore the wikitext ratio")
    bad = sorted((d, v) for d, v in (q.get("kl_domain") or {}).items() if v > 3 * gates["kl_mean"])
    if bad:
        warns.append("domains with KL > 3x the limit: " + ", ".join(f"{d} {v:.2f}" for d, v in bad))
    verdict = "PASS" if all(x["status"] == "PASS" for x in rows if x["primary"]) else "WARN"
    return rows, warns, verdict


def heldout_convs(cfg, feats):
    """The held-out conversations (round-robin over the domains, cfg.n_heldout of them)."""
    per_dom = {}
    for d, s in D.HELDOUT:
        if C.eligible(s, feats):
            per_dom.setdefault(d, []).append(s)
    held_specs = []
    while len(held_specs) < cfg.n_heldout and any(per_dom.values()):      # round-robin over the domains
        for d in list(per_dom):
            if per_dom[d] and len(held_specs) < cfg.n_heldout:
                held_specs.append((d, per_dom[d].pop(0)))
    return [C.make_conv(d, s, feats, []) for d, s in held_specs]


# ================================================================================================ main
def evaluate(model, groups, tok, cfg, io, feats=None, log=print, gates=None):
    gates = dict(GATES, **(gates or {}))
    feats = feats or C.detect_features(tok, log)
    res = {"orig": {}, "quant": {}}
    t_all = time.time()
    # ---- data
    detok = getattr(cfg, "wiki_detok", True)
    wt = C.wiki_ids(tok, "test", cfg, io, log, detok=detok)
    chunks = torch.from_numpy(C.chunks_with_bos(wt, cfg.eval_chunks, cfg.seq_len, feats["bos_id"]))
    first = chunks[0, :16].tolist()
    log(f"eval chunk 0: first token ids {first}  -> {tok.decode(first)!r}  (BOS={feats['bos_id']}, detok={detok})")
    held_convs = heldout_convs(cfg, feats)
    quiz_convs = [C.make_conv("quiz", q, feats, []) for q, _ in D.QUIZ]
    sbs_convs = [C.make_conv("sbs", q, feats, []) for q in D.SBS]
    # ---- held-out answers of the original model
    resident_all(model, groups, "orig")
    held = C.run_convs(model, tok, held_convs, cfg, feats, io, "heldout", cfg.chat_temperature, log)
    ref_lp = None
    for mode in ("orig", "quant"):
        t0 = time.time()
        resident_all(model, groups, mode)
        R = res[mode]
        R["ppl_wiki"] = ppl_wiki(model, chunks, cfg.eval_batch)
        log(f"[{mode:5s}] wikitext-2 test PPL ({len(chunks)}x{chunks.shape[1]}): {R['ppl_wiki']:.3f}")
        if mode == "orig":
            raw = torch.from_numpy(C.chunks_with_bos(C.wiki_ids(tok, "test", cfg, io, log, detok=not detok),
                                                     min(8, cfg.eval_chunks), cfg.seq_len, feats["bos_id"]))
            R["ppl_wiki_other_detok"] = ppl_wiki(model, raw, cfg.eval_batch)
            log(f"[orig ] diagnostic: PPL with detok={not detok} on {len(raw)} chunks: {R['ppl_wiki_other_detok']:.3f}")
        lps = answer_logprobs(model, held, ref=ref_lp)
        if mode == "orig":
            ref_lp = lps
        ok = [(it, lp) for it, lp in zip(held, lps) if lp is not None]
        R["ppl_chat"] = math.exp(-sum(float(lp["tok_lp"].double().sum()) for _, lp in ok)
                                 / max(sum(len(lp["tok_lp"]) for _, lp in ok), 1))
        log(f"[{mode:5s}] chat PPL on {len(ok)} held-out answers of the original: {R['ppl_chat']:.3f}")
        if mode == "quant":
            dom = {}
            for it, lp in ok:
                dom.setdefault(it["domain"], []).append(lp["kl"])
            R["kl_domain"] = {d: float(torch.cat(v).mean()) for d, v in dom.items()}
            R["kl_mean"] = float(torch.cat([lp["kl"] for _, lp in ok]).mean())
            log("[quant] KL(orig || ternary) per token, per domain: "
                + ", ".join(f"{d} {v:.3f}" for d, v in sorted(R["kl_domain"].items())) + f"  | mean {R['kl_mean']:.3f}")
        # greedy answers: stops-by-itself, quiz, side by side
        gen_convs = held_convs + quiz_convs + sbs_convs
        g = greedy_answers(model, tok, gen_convs, cfg.eval_max_new, cfg.gen_batch)
        nh, nq = len(held_convs), len(quiz_convs)
        R["stop_rate"] = float(np.mean([x["stopped"] for x in g]))
        R["quiz"] = float(np.mean([quiz_hit(x["answer"], acc) for x, (_, acc) in zip(g[nh:nh + nq], D.QUIZ)]))
        R["quiz_correct"] = [bool(quiz_hit(x["answer"], acc)) for x, (_, acc) in zip(g[nh:nh + nq], D.QUIZ)]
        R["sbs"] = [x["answer"] for x in g[nh + nq:]]
        R["stop_rate_domain"] = {}
        for c, x in zip(held_convs, g[:nh]):
            R["stop_rate_domain"].setdefault(c["domain"], []).append(x["stopped"])
        R["stop_rate_domain"] = {d: float(np.mean(v)) for d, v in R["stop_rate_domain"].items()}
        log(f"[{mode:5s}] stops by itself {100 * R['stop_rate']:.0f}% of {len(g)} greedy answers (<= {cfg.eval_max_new} tok), "
            f"quiz {100 * R['quiz']:.0f}% of {nq}   ({time.time() - t0:.0f}s)")
    release_all(groups)
    STATE.mode = "orig"
    o, q = res["orig"], res["quant"]
    # ---- gates (primary: chat-based; wikitext ratio informational)
    rows, warns, verdict = compute_gates(o, q, gates)
    log("\nQUALITY GATES (heuristic thresholds; WARN does not stop the run; the wikitext ratio is informational only)")
    for r_ in rows:
        log(f"  [{r_['status']}] {r_['gate']:36s} {r_['value']!s:>8}   (limit {r_['limit']})")
    for w in warns:
        log("  WARNING: " + w)
    log(f"  OVERALL (primary gates): {verdict}")
    log("\nSIDE-BY-SIDE (greedy)")
    for p, a, b in zip(D.SBS, o["sbs"], q["sbs"]):
        log("=" * 90 + f"\nPROMPT: {p}\n--- original ---\n{a[:600]}\n--- ternary ---\n{b[:600]}")
    out = {"orig": {k: v for k, v in o.items()}, "quant": {k: v for k, v in q.items()}, "gates": rows,
           "warnings": warns, "verdict": verdict, "n_wiki_chunks": len(chunks), "heldout": len(held), "seconds": round(time.time() - t_all)}
    io.put_json("eval.json", out)
    log(f"evaluation done in {time.time() - t_all:.0f}s")
    return out
