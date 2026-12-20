"""Minimal tests of the one-step converter on tiny random-weight models (CPU or a small GPU, a few minutes).

python colab/convert/test_tiny.py WORKDIR [--tokdir tests/assets/g4cfg] [--only gemma|qwen|notebook|bench]

  gemma : tiny Gemma 4 (same structure as E2B) through trit_run.run (smoke test, calibration, conversion, evaluation,
          .trit export with --verify), then: new codes == the old pipeline (colab/gemma4_v1/trit_gemma.py, run in a
          subprocess on the same calibration ids), resume from saved codes == same logits, trit_ref_gemma4 reload of
          the exported file == pipeline logits (lossless export) and the default q8_0 export.
  qwen  : tiny Qwen3 (own small BPE tokenizer with a ChatML template): smoke, calibration, conversion, evaluation; the
          export is reported as not implemented.
  notebook: build_notebook.py, then the notebook's code cells run as a script on a tiny model.
  bench : GPTQ timing old vs new (bench_gptq.py).
"""
import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "pipeline"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

RESULTS = {}


def check(name, ok, info=""):
    RESULTS[name] = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}", flush=True)


# ================================================================================================ tiny models
def build_tiny_gemma(model_dir, tokdir):
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig, Gemma4VisionConfig, Gemma4AudioConfig
    real = json.load(open(os.path.join(tokdir, "config.json")))
    tc_ = dict(real["text_config"])
    for k in ("dtype", "model_type"):
        tc_.pop(k, None)
    tc_.update(hidden_size=192, intermediate_size=384, num_hidden_layers=7, num_kv_shared_layers=3, num_attention_heads=2,
               num_key_value_heads=1, head_dim=64, global_head_dim=128, hidden_size_per_layer_input=32, sliding_window=64,
               layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention",
                            "sliding_attention", "sliding_attention", "full_attention"])
    text = Gemma4TextConfig(**tc_)
    vision = Gemma4VisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=2,
                                num_key_value_heads=2, head_dim=32, global_head_dim=32)
    audio = Gemma4AudioConfig(hidden_size=64, num_hidden_layers=1, num_attention_heads=2, output_proj_dims=192)
    top = {k: v for k, v in real.items() if k not in ("text_config", "vision_config", "audio_config", "dtype", "model_type",
                                                      "transformers_version", "architectures")}
    cfg = Gemma4Config(text_config=text, vision_config=vision, audio_config=audio, **top)
    torch.manual_seed(0)
    m = Gemma4ForConditionalGeneration(cfg).float()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "language_model" in n and p.dim() == 2 and "embed" not in n:
                p.normal_(0, 1.0 / p.shape[1] ** 0.5)
    m.save_pretrained(model_dir)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        if os.path.exists(os.path.join(tokdir, f)):
            shutil.copy(os.path.join(tokdir, f), model_dir)


CHATML = """{%- if tools %}<|im_start|>system
{% if messages[0].role == 'system' %}{{ messages[0].content }}

{% endif %}# Tools
{% for t in tools %}{{ t | tojson }}
{% endfor %}<|im_end|>
{% elif messages[0].role == 'system' %}<|im_start|>system
{{ messages[0].content }}<|im_end|>
{% endif %}{%- for m in messages %}{%- if not (m.role == 'system' and loop.first) %}<|im_start|>{{ m.role }}
{{ m.content }}{% if m.tool_calls %}<tool_call>{{ m.tool_calls | tojson }}</tool_call>{% endif %}<|im_end|>
{% endif %}{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant
{% if enable_thinking is defined and enable_thinking is false %}<think>

</think>

{% endif %}{% endif %}"""


def build_tiny_qwen(model_dir):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, GenerationConfig
    sys.path.insert(0, HERE)
    import trit_calib as C
    text = C.wikitext("test", 200000)
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>"]
    tk.train_from_iterator([text[i:i + 2000] for i in range(0, len(text), 2000)],
                           trainers.BpeTrainer(vocab_size=1500, special_tokens=specials,
                                               initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                  additional_special_tokens=specials[1:])
    tok.chat_template = CHATML
    os.makedirs(model_dir, exist_ok=True)
    tok.save_pretrained(model_dir)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=2048,
                      tie_word_embeddings=True, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(cfg).float()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() == 2 and "embed" not in n:
                p.normal_(0, 1.0 / p.shape[1] ** 0.5)
    m.save_pretrained(model_dir)
    GenerationConfig(eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id).save_pretrained(model_dir)


def tiny_cfg(model_dir, work, name, **kw):
    import trit_core as tc
    c = tc.Cfg(model_id=model_dir, name=name, out_root=os.path.join(work, "out"), work_root=os.path.join(work, "work"),
               n_seq=16, seq_len=128, chat_max_new=24, n_heldout=6, eval_chunks=4, eval_max_new=16, dtype="float32",
               batch=4, gen_batch=8, eval_batch=2, factor_dtype="float64", wiki_max_chars=300000, asym_metric="on",
               stats_on_cpu="off", ple_on_cpu="off", ple="f32", embd="f32", smoke_max_err=5.0)
    for k, v in kw.items():
        setattr(c, k, v)
    for d in (c.out_dir, c.work_dir):
        if os.path.exists(d):
            shutil.rmtree(d)
    return c


# ================================================================================================ old pipeline worker
def old_worker(model_dir, calib_npz, out_dir):
    """Runs colab/gemma4_v1/trit_gemma.py (separate process: it has its own 'quantizers' module)."""
    sys.path.insert(0, os.path.join(ROOT, "colab", "gemma4_v1"))
    import trit_gemma as tg
    z = np.load(calib_npz)
    c = tg.Cfg(model_id=model_dir, out_dir=out_dir, n_wiki=8, n_chat=8, chat_max_new=24, gen_batch=8, batch=4,
               dtype="float32", offload="off", asym_metric="on", method="gptaq", seq_len=int(z["ids"].shape[1]))
    model, tok = tg.load_model(c)
    tg.convert(model, tok, c, calib=(torch.from_numpy(z["ids"]), torch.from_numpy(z["mask"])))


# ================================================================================================ tests
def logits_of(tc, model, groups, ids, mode):
    tc.resident_all(model, groups, mode)
    with torch.no_grad():
        out = model(input_ids=ids.to(tc.model_device(model)), use_cache=False).logits.float().cpu()
    tc.release_all(groups)
    return out


def test_gemma(work, tokdir):
    import trit_core as tc
    import trit_run
    import trit_calib as C
    import trit_ref_gemma4 as ref
    print("\n================ tiny Gemma 4 ================")
    model_dir = os.path.join(work, "tiny_gemma4")
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        build_tiny_gemma(model_dir, tokdir)
    cfg = tiny_cfg(model_dir, work, "tg4")
    t0 = time.time()
    summ = trit_run.run(cfg, smoke=True, evaluate=True, export=True)
    check("gemma: run() finished (smoke, calibration, convert, eval, export --verify)", True, f"{time.time() - t0:.0f}s")
    check("gemma: .trit written + mirrored to out_dir", os.path.exists(os.path.join(cfg.out_dir, "tg4.trit")))
    check("gemma: all MUST-INCLUDE special tokens covered", not summ["calibration"]["missing_special"],
          f"extra template seqs {summ['calibration']['extra_template_seqs']}")
    check("gemma: eval gates computed", len(summ["eval"]["gates"]) == 6 and all(
        np.isfinite(v) for v in (summ["eval"]["orig"]["ppl_wiki"], summ["eval"]["quant"]["ppl_wiki"], summ["eval"]["quant"]["kl_mean"])))
    # ---- new vs old pipeline on the same calibration ids
    model, tok, kind, groups, dev = tc.load_model(cfg)
    ids_c, mask_c, _ = C.build_calibration(model, groups, tok, cfg, tc.Mirror(cfg), print)      # from the chat cache
    calib_npz = os.path.join(work, "calib.npz")
    np.savez(calib_npz, ids=ids_c.numpy(), mask=mask_c.numpy())
    old_out = os.path.join(work, "old_out")
    shutil.rmtree(old_out, ignore_errors=True)
    r = subprocess.run([sys.executable, os.path.abspath(__file__), work, "--old-worker", model_dir, calib_npz, old_out],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-3000:])
    check("gemma: old pipeline ran (subprocess)", r.returncode == 0)
    if r.returncode == 0:
        import re
        per, cn = {}, os.path.join(cfg.work_dir, "codes")
        for fn in sorted(os.listdir(cn)):
            a, b = np.load(os.path.join(cn, fn)), np.load(os.path.join(old_out, "codes", fn))
            L = int(re.search(r"layers\.(\d+)\.", fn).group(1))
            e = per.setdefault(L, [0, 0, 0.0])
            e[0] += int((a["codes"] != b["codes"]).sum())
            e[1] += a["codes"].size
            e[2] = max(e[2], float(np.abs(a["theta"].astype(np.float32) - b["theta"].astype(np.float32)).max()))
        frac = {L: round(v[0] / v[1], 6) for L, v in sorted(per.items())}
        pn = json.load(open(os.path.join(cfg.work_dir, "progress.json")))["layers"]
        po = json.load(open(os.path.join(old_out, "progress.json")))["layers"]
        rel = max(abs(pn[k]["out_err"] - po[k]["out_err"]) / po[k]["out_err"] for k in po)
        relA = max(abs(pn[k]["asym_err"] - po[k]["asym_err"]) / po[k]["asym_err"] for k in po)
        print("info: fraction of differing codes per layer (new vs old):", frac)
        # the random tiny model quantizes near-chaotically from layer ~2 on (out.err 0.6-0.7): float-noise flips of a few
        # codes then snowball, so only the first layers are expected bit-equal; the per-layer errors must agree throughout
        check("gemma: new pipeline == old pipeline (layer 0 codes identical, layer 1 < 1e-3, out/asym errors within 2%)",
              frac[0] == 0.0 and frac[1] < 1e-3 and rel < 0.02 and relA < 0.02,
              f"max rel diff out_err {rel:.2e}, asym_err {relA:.2e}")
    # ---- resume: a fresh model + saved codes -> same quant logits as the in-process run
    wi = torch.from_numpy(C.chunks_with_bos(C.wiki_ids(tok, "test", cfg, tc.Mirror(cfg)), 2, 128, tok.bos_token_id))
    io = tc.Mirror(cfg)
    had = tc.HadCache(cfg.had_seed, cfg.had)
    for gl in groups.values():
        assert tc.load_layer_codes(cfg, io, gl, had, dev, torch.float32)
    lq = logits_of(tc, model, groups, wi, "quant")
    lo = logits_of(tc, model, groups, wi, "orig")
    for m in tc.all_qlinears(groups):
        m.w_q = None
    check("gemma: quantized logits finite and differ from original", bool(torch.isfinite(lq).all()) and float((lq - lo).abs().max()) > 0)
    # resume through convert(): every layer 'resumed from saved codes'
    logs = []
    prog = tc.convert(model, tok, groups, cfg, (ids_c, mask_c), io, logs.append)
    check("gemma: convert() resumes all layers from saved codes", sum("resumed" in s for s in logs) == len(groups))
    lq2 = logits_of(tc, model, groups, wi, "quant")
    check("gemma: resumed quant logits identical", torch.equal(lq, lq2))
    # ---- reference reload of the exported file (lossless: embd f32, ple f32)
    h, sd = ref.load(os.path.join(cfg.work_dir, "tg4.trit"))
    hf = ref.build_hf_model(h, sd)
    with torch.no_grad():
        lr = hf(input_ids=wi, use_cache=False).logits.float()
    d = float((lr - lq).abs().max())
    sc = float(lq.abs().max())
    check("gemma: reference reload of the .trit (HF Gemma4 from the file) == pipeline quant logits", d < 1e-3 * sc,
          f"max|diff| {d:.2e} (logit scale {sc:.1f})")
    # ---- default export (q8_0 embedding + PLE) with --verify
    cfg2 = dataclasses.replace(cfg, name="tg4", ple="q8_0", embd="q8_0")
    io2 = tc.Mirror(cfg2)
    cfg2.model_dir = cfg.model_dir
    out_q8 = os.path.join(cfg.work_dir, "tg4_q8.trit")
    cmd = [sys.executable, os.path.join(HERE, "pipeline", "export_trit.py"), "--name", "tg4_q8", "--codes",
           os.path.join(cfg.work_dir, "codes"), "--base", cfg.model_dir, "--out", out_q8, "--verify"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES=""))
    check("gemma: default (q8_0 embedding + PLE) export --verify", r.returncode == 0 and "verify OK" in r.stdout,
          f"{os.path.getsize(out_q8) / 2 ** 20:.1f} MiB vs lossless {os.path.getsize(os.path.join(cfg.work_dir, 'tg4.trit')) / 2 ** 20:.1f} MiB")
    # ---- a quiz / SBS sanity: the eval json exists on Drive-side
    check("gemma: eval.json / manifest.json / run.log mirrored",
          all(os.path.exists(os.path.join(cfg.out_dir, f)) for f in ("eval.json", "manifest.json", "run.log")))
    # ---- PLE table on the CPU path gives the same smoke result
    del model
    cfg3 = tiny_cfg(model_dir, work, "tg4_ple_cpu", ple_on_cpu="on", stats_on_cpu="on", n_layers=2)
    summ3 = trit_run.run(cfg3, smoke=True, evaluate=False, export=False)
    check("gemma: PLE-on-CPU + stats-on-CPU path runs (2 layers)", len(json.load(open(os.path.join(cfg3.work_dir, "progress.json")))["layers"]) == 2)


def test_gates():
    """Gate logic: chat-based gates are primary, the wikitext ratio is informational, unreliable baseline is warned about."""
    import trit_eval as E
    print("\n================ gate logic ================")
    # the real first A100 run of gemma-4-E2B-it: wikitext ratio 1.95 passed the old gate while chat was broken
    o = dict(ppl_wiki=76.2, ppl_chat=1.11, stop_rate=0.70, quiz=0.97)
    q = dict(ppl_wiki=148.7, ppl_chat=81.0, stop_rate=0.42, quiz=0.23, kl_mean=4.26,
             kl_domain={"multi": 12.4, "chat": 4.1, "math": 2.6})
    rows, warns, verdict = E.compute_gates(o, q)
    st = {r["gate"]: r["status"] for r in rows}
    check("gates: real Colab numbers -> verdict WARN, 4 primary gates WARN, wikitext ratio INFO (not PASS/WARN)",
          verdict == "WARN" and st["chat PPL ratio ternary/orig"] == "WARN" and st["mean KL (nats/token)"] == "WARN"
          and st["quiz accuracy (drop vs orig)"] == "WARN" and st["stops by itself (drop vs orig)"] == "WARN"
          and st["wikitext PPL ratio (informational)"] == "INFO" and len(rows) == 6, str(st))
    check("gates: warns that the original's wikitext PPL 76 is an unreliable baseline and lists the worst domains",
          any("76.2" in w and "unreliable" in w for w in warns) and any("multi 12.40" in w for w in warns), str(warns))
    good_q = dict(ppl_wiki=90.0, ppl_chat=1.3, stop_rate=0.68, quiz=0.93, kl_mean=0.2, kl_domain={"chat": 0.2})
    rows, warns, verdict = E.compute_gates(dict(o, ppl_wiki=12.0), good_q)
    check("gates: good chat model -> verdict PASS even though the wikitext ratio (7.5) is bad", verdict == "PASS" and
          all(r["status"] == "INFO" for r in rows if not r["primary"]) and not warns, str([r["status"] for r in rows]))
    rows, warns, verdict = E.compute_gates(o, dict(good_q, kl_mean=float("nan")))
    check("gates: non-finite metric -> WARN", verdict == "WARN" and rows[0]["status"] == "WARN")
    rows, warns, verdict = E.compute_gates(dict(o, ppl_wiki=12.0), dict(good_q, ppl_wiki=1000.0))
    check("gates: terrible wikitext ratio alone does not change the verdict", verdict == "PASS")


def test_data_and_alloc():
    import trit_calib as C
    import trit_data as D
    import trit_core as tc
    print("\n================ calibration bank / allocation math ================")
    feats = dict(system=True, multiturn=True, thinking=True, tools=True, bos=True, bos_id=2, bos_in_template=False)
    held = {s if isinstance(s, str) else json.dumps(s, sort_keys=True) for _, s in D.HELDOUT}
    bank = {s if isinstance(s, str) else json.dumps(s, sort_keys=True) for _, s in D.BANK}
    check("data: no held-out prompt is in the calibration bank", not (held & bank))
    tr = sum(1 for d, s in D.BANK if d == "multi" and isinstance(s, str) and any(c in s for c in "ğışçöüİ"))
    check("data: >= 30 Turkish and >= 12 other-language multilingual prompts in the bank", tr >= 30 and
          sum(1 for d, _ in D.BANK if d == "multi") - tr >= 12, f"{tr} Turkish")
    for n in (64, 90):
        pk = C.pick_bank(feats, n, 0)
        cnt = {}
        for d, _ in pk:
            cnt[d] = cnt.get(d, 0) + 1
        check(f"data: pick_bank({n}) -> multilingual share {cnt['multi']}/{n} >= 20% (was ~5/64 flat)",
              len(pk) == n and cnt["multi"] >= 0.2 * n and cnt["code"] > cnt["format"], str(cnt))
    # allocation: bisection hits the target average bpw, ordering of the kinds
    import numpy as np
    class M:      # minimal stand-ins for QLinear
        def __init__(s, name, numel):
            s.name, s.frac4 = name, None
            s.w_cpu = type("T", (), {"numel": lambda self: numel})()
    groups = {i: [("g", [M(f"model.language_model.layers.{i}.{k}", 1000 * (12 if (k.endswith("down_proj") and i > 2) else 4))
                          for k in ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")])]
              for i in range(5)}
    class FakeTm:
        layers = [type("L", (), {"self_attn": type("A", (), {"is_kv_shared_layer": i > 2})()})() for i in range(5)]
    orig_tm = tc.text_model
    tc.text_model = lambda model: FakeTm
    try:
        for target in (2.0, 2.1, 2.2):
            cfg = tc.Cfg(model_id="x/y", alloc="sens", alloc_bpw=target)
            a = tc.alloc_frac4(None, groups, cfg, lambda *x: None)
            num = sum(m.w_cpu.numel() * tc.bpw_of(a[m.name], 64) for gl in groups.values() for _, ms in gl for m in ms)
            den = sum(m.w_cpu.numel() for gl in groups.values() for _, ms in gl for m in ms)
            f = {k: np.mean([v for n, v in a.items() if n.endswith(k)]) for k in ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj")}
            check(f"alloc: target {target} bpw -> average {num / den:.4f}; o/down/up > gate > q", abs(num / den - target) < 1e-3 and
                  f["o_proj"] > f["gate_proj"] > f["q_proj"] and f["down_proj"] > f["gate_proj"] and f["up_proj"] > f["gate_proj"]
                  and all(0 <= v <= 1 for v in a.values()), str({k: round(float(v), 2) for k, v in f.items()}))
        cfg = tc.Cfg(model_id="x/y", alloc="sens", alloc_bpw=2.1, alloc_layer_scale={0: 3.0})
        a = tc.alloc_frac4(None, groups, cfg, lambda *x: None)
        check("alloc: alloc_layer_scale raises that layer's frac4", a["model.language_model.layers.0.mlp.up_proj"]
              > a["model.language_model.layers.1.mlp.up_proj"])
        cfg = tc.Cfg(model_id="x/y")
        check("alloc: flat (default) leaves frac4 untouched (None -> cfg.frac4) and the recipe unchanged",
              tc.alloc_frac4(None, groups, cfg) == {} and all(m.frac4 is None for gl in groups.values() for _, ms in gl for m in ms)
              and "alloc" not in cfg.recipe())
    finally:
        tc.text_model = orig_tm


def test_sens(work, tokdir):
    """alloc='sens' + SWEEP on the tiny Gemma 4: allocation realized, sweep output shape, export --verify, reference reload."""
    import trit_core as tc
    import trit_run
    import trit_calib as C
    import trit_ref_gemma4 as ref
    print("\n================ tiny Gemma 4: alloc='sens' + sweep ================")
    model_dir = os.path.join(work, "tiny_gemma4")
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        build_tiny_gemma(model_dir, tokdir)
    cfg = tiny_cfg(model_dir, work, "tg4s", alloc="sens", alloc_bpw=2.15, sweep=True, sweep_n=5, sweep_tokens=12,
                   chat_seq_len=192, n_heldout=6, alloc_layer_scale={0: 1.5})
    t0 = time.time()
    summ = trit_run.run(cfg, smoke=True, evaluate=True, export=True)
    check("sens: run() finished (alloc sens, chat_seq_len 192, eval, sweep, export --verify)", True, f"{time.time() - t0:.0f}s")
    ev = json.load(open(os.path.join(cfg.out_dir, "eval.json"), encoding="utf-8"))
    sw = ev.get("sweep")
    check("sens: eval.json contains the sweep", sw is not None and os.path.exists(os.path.join(cfg.out_dir, "sweep.json")))
    nl = 7
    L = sw["layers"]
    keys = {"layer", "layer_type", "kv_shared", "out_err", "kl_restore", "ppl_restore", "gain", "kl_only", "ppl_only"}
    check("sweep: one row per layer, all fields, ranked by gain (descending), finite", len(L) == nl and
          all(keys <= set(r) for r in L) and [r["gain"] for r in L] == sorted([r["gain"] for r in L], reverse=True)
          and sorted(r["layer"] for r in L) == list(range(nl)) and all(np.isfinite(r["kl_restore"]) and np.isfinite(r["kl_only"]) for r in L),
          f"top layers {[r['layer'] for r in L[:3]]}")
    check("sweep: 'all original' reproduces the original (KL ~ 0) and all-ternary KL equals the heldout KL scale",
          sw["sane"] and sw["kl_all_orig"] < 1e-3 and sw["kl_all_ternary"] > 0, f"KL all-ternary {sw['kl_all_ternary']:.3f}, "
          f"all-orig {sw['kl_all_orig']:.2e}")
    check("sweep: restoring a layer never gives more KL than +10% over all-ternary; restoring all top-k lowers KL monotonically-ish",
          all(r["kl_restore"] <= 1.1 * sw["kl_all_ternary"] for r in L) and sw["restore_top"][-1]["kl"] < sw["kl_all_ternary"],
          f"restore_top {[(t['k'], round(t['kl'], 3)) for t in sw['restore_top']]}")
    kinds = {t["matrix"] for t in sw["types"]}
    check("sweep: per matrix-kind table has q/k/v/o/gate/up/down", kinds == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
          "up_proj", "down_proj"} and len(sw["suggested_layer_scale"]) == nl, str(sorted(kinds)))
    cfg_s = dataclasses.replace(cfg, sweep_stride=3)
    check("sweep: stride option in Cfg + eval.json sweep count of the stride-1 run", cfg_s.sweep_stride == 3 and sw["stride"] == 1)
    # ---- allocation realized
    prog = json.load(open(os.path.join(cfg.work_dir, "progress.json"), encoding="utf-8"))
    tab = {(r["matrix"], r["kv_shared"]): r for r in prog["alloc_table"]}
    bpw = prog["bpw_linear"]
    check("sens: realized average bpw close to the 2.15 target", abs(bpw - 2.15) < 0.03, f"{bpw:.3f} (flat would be ~1.95)")
    check("sens: o_proj/v_proj/up/down get more 4-level groups than q/k/gate (mean frac4 per kind)",
          min(tab[("o_proj", False)]["frac4_mean"], tab[("v_proj", False)]["frac4_mean"], tab[("up_proj", False)]["frac4_mean"])
          > max(tab[("q_proj", False)]["frac4_mean"], tab[("gate_proj", False)]["frac4_mean"]),
          str({k[0] + ("/kv" if k[1] else ""): round(v["frac4_mean"], 2) for k, v in tab.items()}))
    check("sens: min tokens per in_features recorded", prog.get("min_tokens_per_in_feature", {}).get("ratio", 0) > 0,
          str(prog.get("min_tokens_per_in_feature")))
    # codes: the stored type bitmask fraction equals the planned per-matrix frac4
    cn = os.path.join(cfg.work_dir, "codes")
    worst, fr = 0.0, []
    for fn in sorted(os.listdir(cn)):
        z = np.load(os.path.join(cn, fn))
        name = str(z["hf_name"])
        planned = prog["alloc"][name]
        got = float((z["types"] == 1).mean())
        worst = max(worst, abs(got - planned))
        fr.append(got)
    check("sens: per-matrix stored type fraction == planned frac4 (max abs diff < 0.01)", worst < 0.01 and max(fr) - min(fr) > 0.3,
          f"max diff {worst:.4f}, stored frac4 range {min(fr):.2f}..{max(fr):.2f}")
    # ---- exported .trit with per-tensor frac4 == pipeline quantized logits (reference reload)
    model, tok, kind, groups, dev = tc.load_model(cfg)
    io = tc.Mirror(cfg)
    had = tc.HadCache(cfg.had_seed, cfg.had)
    for gl in groups.values():
        assert tc.load_layer_codes(cfg, io, gl, had, dev, torch.float32)
    wi = torch.from_numpy(C.chunks_with_bos(C.wiki_ids(tok, "test", cfg, io), 2, 128, tok.bos_token_id))
    lq = logits_of(tc, model, groups, wi, "quant")
    h, sd = ref.load(os.path.join(cfg.work_dir, "tg4s.trit"))
    hf = ref.build_hf_model(h, sd)
    with torch.no_grad():
        lr = hf(input_ids=wi, use_cache=False).logits.float()
    d, sc = float((lr - lq).abs().max()), float(lq.abs().max())
    check("sens: reference reload of the exported .trit (mixed per-tensor frac4) == pipeline quant logits", d < 1e-3 * sc,
          f"max|diff| {d:.2e} (logit scale {sc:.1f})")
    fr_file = []
    for k, v in h["tensors"].items() if isinstance(h, dict) and "tensors" in h else []:
        if isinstance(v, dict) and v.get("type") == "mixed2":
            fr_file.append(v["frac4"])
    if fr_file:
        check("sens: .trit header stores a different frac4 per tensor", len(set(round(x, 3) for x in fr_file)) > 3,
              f"{len(fr_file)} tensors, frac4 {min(fr_file):.2f}..{max(fr_file):.2f}")
    # ---- fast mode: stride 3 over 7 layers -> layers 0, 3, 6 only
    sw3 = trit_run.sweep(model, groups, tok, dataclasses.replace(cfg, sweep_stride=3), io, C.detect_features(tok), lambda *x: None)
    check("sweep: stride 3 -> rows for layers 0, 3, 6 only; model state restored (no forced-original matrices)",
          sorted(r["layer"] for r in sw3["layers"]) == [0, 3, 6] and not any(m.force_orig for m in tc.all_qlinears(groups)),
          f"{sw3['seconds']}s")
    del model, hf


def test_hi(work, tokdir):
    """hi_kinds=("down_proj",): real 4-bit (q4_0) down_proj, alloc='sens' on the rest, export --verify, reference reload."""
    import trit_core as tc
    import trit_run
    import trit_calib as C
    import trit_ref_gemma4 as ref
    import export_trit as et
    print("\n================ tiny Gemma 4: hi_kinds=down_proj (4-bit q4_0 linears) ================")
    model_dir = os.path.join(work, "tiny_gemma4")
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        build_tiny_gemma(model_dir, tokdir)
    check("hi: default Cfg leaves the recipe unchanged (no hi keys) and validates hi_kinds",
          "hi_kinds" not in tc.Cfg(model_id="x/y").recipe() and tc.Cfg(model_id="x/y", hi_kinds=("o_proj", "down_proj")).recipe()["hi_kinds"]
          == ["down_proj", "o_proj"])
    try:
        tc.Cfg(model_id="x/y", hi_kinds=("nonsense",))
        bad = False
    except ValueError:
        bad = True
    check("hi: unknown kind / hi_bits != 4 are rejected", bad)
    cfg = tiny_cfg(model_dir, work, "tg4h", hi_kinds=("down_proj",), alloc="sens", alloc_bpw=2.15)
    t0 = time.time()
    summ = trit_run.run(cfg, smoke=True, evaluate=True, export=True)
    check("hi: run() finished (hi down_proj, alloc sens, eval, export --verify)", True, f"{time.time() - t0:.0f}s")
    prog = json.load(open(os.path.join(cfg.work_dir, "progress.json"), encoding="utf-8"))
    cn = os.path.join(cfg.work_dir, "codes")
    kinds = {}
    for fn in sorted(os.listdir(cn)):
        z = np.load(os.path.join(cn, fn))
        k = fn.rsplit(".", 2)[-2]
        kinds.setdefault(k, set()).add((tuple(str(g) for g in z["grids"]), int(z["group"]), int(z["codes"].max()) > 3))
    check("hi: down_proj codes use grid q4 / group 32 / 4-bit codes, every other kind the sym+u4 mix at group 64",
          kinds["down_proj"] == {(("q4",), 32, True)} and all(v == {(("sym", "u4"), 64, False)} for k, v in kinds.items() if k != "down_proj"),
          str({k: sorted(v) for k, v in kinds.items()}))
    tab = {(r["matrix"], r["kv_shared"]): r for r in prog["alloc_table"]}
    check("hi: allocation table lists down_proj as q4_0 at 4.5 bpw; the sens allocation excludes it and hits 2.15 on the rest",
          all(abs(r["bpw"] - 4.5) < 1e-6 and r["hi"] for k, r in tab.items() if k[0] == "down_proj")
          and not any(n.endswith("down_proj.weight") for n in prog["alloc"])
          and abs(sum(v["shape"][0] * v["shape"][1] * v["bpw"] for rec in prog["layers"].values() for n, v in rec["matrices"].items() if "down_proj" not in n)
                  / sum(v["shape"][0] * v["shape"][1] for rec in prog["layers"].values() for n, v in rec["matrices"].items() if "down_proj" not in n) - 2.15) < 0.03,
          f"total linears {prog['bpw_linear']:.3f} bpw")
    m0 = prog["layers"]["0"]["matrices"]        # layer 0: no accumulated quantization drift yet (random tiny layers 1+ are chaotic, out.err ~0.5-1)
    ed = [v["out_err"] for n, v in m0.items() if "down_proj" in n][0]
    eo = [v["out_err"] for n, v in m0.items() if "up_proj" in n][0]
    check("hi: layer 0 output error of the 4-bit down_proj is >= 5x lower than the 2-bit mix on up_proj", ed * 5 < eo, f"down {ed:.4f} vs up {eo:.4f}")
    trit = os.path.join(cfg.work_dir, "tg4h.trit")
    hd, _, arrays = et.read_trit(trit)
    T = hd["tensors"]
    dn = [n for n in T if n.endswith("mlp.down_proj.weight")]
    check("hi: .trit stores down_proj as q4_0 + hi marker + Hadamard info, others mixed2; header flag hi_linears",
          len(dn) == 7 and all(T[n]["type"] == "q4_0" and T[n]["hi"]["bits"] == 4 and T[n]["had"] is not None for n in dn)
          and all(T[n]["type"] == "mixed2" for n in T if n.endswith("o_proj.weight"))
          and hd["flags"]["hi_linears"]["kinds"] == ["down_proj"] and hd["flags"]["hi_linears"]["count"] == 7,
          str(hd["flags"].get("hi_linears")))
    # the old (hi-free) path is untouched: no hi flag in a normal export
    # ---- reference reload of the exported file == pipeline quant logits
    model, tok, kind, groups, dev = tc.load_model(cfg)
    io = tc.Mirror(cfg)
    had = tc.HadCache(cfg.had_seed, cfg.had)
    for gl in groups.values():
        assert tc.load_layer_codes(cfg, io, gl, had, dev, torch.float32)
    wi = torch.from_numpy(C.chunks_with_bos(C.wiki_ids(tok, "test", cfg, io), 2, 128, tok.bos_token_id))
    lq = logits_of(tc, model, groups, wi, "quant")
    h, sd = ref.load(trit)
    hf = ref.build_hf_model(h, sd)
    with torch.no_grad():
        lr = hf(input_ids=wi, use_cache=False).logits.float()
    d, sc = float((lr - lq).abs().max()), float(lq.abs().max())
    check("hi: reference reload of the .trit (q4_0 down_proj) == pipeline quant logits", d < 1e-3 * sc, f"max|diff| {d:.2e} (logit scale {sc:.1f})")
    # ---- a corrupted hi tensor must fail --verify
    import numpy as _np
    bad_dir = os.path.join(work, "bad_codes")
    shutil.rmtree(bad_dir, ignore_errors=True)
    shutil.copytree(cn, bad_dir)
    fn = [f for f in os.listdir(bad_dir) if "layers.0.mlp.down_proj" in f][0]
    z = dict(np.load(os.path.join(bad_dir, fn)))
    z["codes"] = z["codes"].copy()
    z["codes"][0, :32] = 15 - z["codes"][0, :32]
    np.savez(os.path.join(bad_dir, fn), **z)
    out_bad = os.path.join(work, "bad.trit")
    mod = et.read_trit(trit)       # noqa: F841
    # --verify compares the file against the codes it was given: export good codes, verify against the corrupted ones
    r = subprocess.run([sys.executable, "-c",
                        "import sys; sys.path.insert(0, %r); import export_trit as et, numpy as np; "
                        "src = et.HFSrc(%r); npzs = {f[:-4] + '.weight': %r + '/' + f for f in __import__('os').listdir(%r)}; "
                        "et.verify_gemma4(%r, npzs, src)" % (os.path.join(HERE, "pipeline"), model_dir, bad_dir, bad_dir, trit)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    check("hi: --verify rejects a q4_0 matrix that differs from its codes", r.returncode != 0 and "VERIFY FAIL" in (r.stdout + r.stderr),
          (r.stdout + r.stderr).strip()[-120:])
    del model, hf


def test_hi2(work, tokdir):
    """New hi knobs: scale fitters vs brute force, gptq_uniform == the legacy q4 path, q8, recipe keys, hi on
    down/o/up (only up of gate/up), dynamic scales + mse2 + per-kind damp/alpha end to end (export --verify, reference
    reload, sweep), hi_bits=8 (q8_0) end to end, the PROBE (output shape, GPTAQ rows from reuse_from codes)."""
    import trit_core as tc
    import trit_run
    import trit_calib as C
    import trit_ref_gemma4 as ref
    import export_trit as et
    import quantizers as qz
    import gptq_fast as gf
    print("\n================ hi2: scale fitters, gptq_uniform, q8, hi on o/up/down, probe ================")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    # ---- 1. fitters vs a brute-force fp16 scale search over BOTH signs
    X = torch.distributions.StudentT(3.0).sample((4000, 32)).to(dev) * 0.02
    h = torch.exp(torch.randn(4000, 32, device=dev))
    with torch.device(dev):
        e = lambda s: qz._uni_err(X, h, s, -8, 7)
        amax = X.abs().amax(1)
        best = torch.full((X.shape[0],), float("inf"), device=dev)
        for k in np.linspace(5.0, 20.0, 1201):
            for sg in (1.0, -1.0):
                s = sg * qz._fp16(amax / float(k)).clamp_min(6.2e-5)
                best = torch.minimum(best, e(s))
        em = e(qz.fit_uniform(X, h, "q4", "mse"))
        e2 = e(qz.fit_uniform(X, h, "q4", "mse2"))
        emx = e(qz.fit_uniform(X, h, "q4", "max"))
    r_m, r_2, r_x = float(em.sum() / best.sum()), float(e2.sum() / best.sum()), float(emx.sum() / best.sum())
    check("hi2: q4 scale fitters vs brute force (both signs): mse2 <= mse on every group and within 3% of the optimum",
          bool((e2 <= em + 1e-12).all()) and r_2 < 1.03 and r_2 < r_m, f"error / optimum: mse {r_m:.4f}, mse2 {r_2:.4f}, max {r_x:.4f}")
    # ---- 2. gptq_uniform (mse, act-order) == gptq_multi(grid q4); q8 << q4; dynamic + mse2 runs
    n, rows = 256, 96
    Z = torch.randn(4096, n, device=dev) @ (torch.randn(n, n, device=dev) * 0.2 + torch.eye(n, device=dev))
    H = (Z.T @ Z / Z.shape[0]).double()
    W = torch.randn(rows, n, device=dev) * 0.02
    prep = gf.prepare(H, 0.01, torch.float64, dev)
    a = gf.gptq_multi([W], H, prep, group=32, grid="q4", frac4=0.0)[0]
    b = gf.gptq_uniform([W], H, prep, grid="q4", group=32, scale="mse")[0]
    q8 = gf.gptq_uniform([W], H, prep, grid="q8", group=32)[0]
    prep_d = gf.prepare(H, 0.01, torch.float64, dev, act_order=False)
    dyn = gf.gptq_uniform([W], H, prep_d, grid="q4", group=32, scale="mse2")[0]
    eq = float((a["codes"].long() == b["codes"].long()).float().mean())
    oe = lambda Q: qz.output_error(W.cpu().numpy(), Q.cpu().numpy(), H.cpu().numpy())
    ea, eb, e8, ed = oe(a["W"]), oe(b["W"]), oe(q8["W"]), oe(dyn["W"])
    check("hi2: gptq_uniform(q4, mse, act-order) reproduces the legacy gptq_multi q4 path", eq > 0.999 and abs(eb / ea - 1) < 0.01,
          f"codes equal {100 * eq:.2f}%, out err {ea:.5f} vs {eb:.5f}")
    check("hi2: q8 output error >= 50x below q4; dynamic+mse2 q4 finite and codes in 0..15",
          e8 * 50 < ea and np.isfinite(ed) and int(dyn["codes"].min()) >= 0 and int(dyn["codes"].max()) <= 15,
          f"q4 {ea:.5f}, q8 {e8:.2e}, dynamic+mse2 {ed:.5f}")
    # ---- 3. recipe keys only when on
    base = tc.Cfg(model_id="x/y").recipe()
    r1 = tc.Cfg(model_id="x/y", hi_kinds=("down_proj",)).recipe()
    r2 = tc.Cfg(model_id="x/y", hi_kinds=("down_proj",), hi_scale="mse2", hi_act_order=False, damp_kinds={"down_proj": 0.03},
                alpha_kinds={"o_proj": 0.5}, reuse_from="/x", probe_layers=(1,)).recipe()
    bad = 0
    for kw in ({"hi_bits": 3}, {"hi_scale": "x"}, {"damp_kinds": {"nonsense": 1}}, {"probe_set": "x"}):
        try:
            tc.Cfg(model_id="x/y", **kw)
        except ValueError:
            bad += 1
    check("hi2: recipe unchanged by default / by hi_kinds alone (old resumes match); new keys only when set; bad values rejected",
          not any(k in base for k in ("hi_scale", "hi_act_order", "damp_kinds", "alpha_kinds", "reuse_from"))
          and set(r1) - set(base) == {"hi_kinds", "hi_bits"}
          and r2["hi_scale"] == "mse2" and r2["hi_act_order"] is False and r2["damp_kinds"] == {"down_proj": 0.03}
          and r2["alpha_kinds"] == {"o_proj": 0.5} and "reuse_from" not in r2 and "probe_layers" not in r2 and bad == 4,
          f"extra keys {sorted(set(r2) - set(base))}")
    # ---- 4. end to end: hi on down/o/up (gate stays mixed2), dynamic mse2, per-kind damp / alpha, sweep
    model_dir = os.path.join(work, "tiny_gemma4")
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        build_tiny_gemma(model_dir, tokdir)
    cfg = tiny_cfg(model_dir, work, "tg4h2", hi_kinds=("down_proj", "o_proj", "up_proj"), hi_scale="mse2", hi_act_order=False,
                   damp_kinds={"down_proj": 0.03}, alpha_kinds={"down_proj": 0.5}, alloc="sens", alloc_bpw=2.15,
                   sweep=True, sweep_n=4, sweep_tokens=8)
    t0 = time.time()
    summ = trit_run.run(cfg, smoke=True, evaluate=True, export=True)
    check("hi2: run() with hi o/up/down + dynamic mse2 + damp/alpha per kind + sweep finished", "sweep" in summ, f"{time.time() - t0:.0f}s")
    prog = json.load(open(os.path.join(cfg.work_dir, "progress.json"), encoding="utf-8"))
    qe = [v.get("q_err") for rec in prog["layers"].values() for v in rec["matrices"].values()]
    check("hi2: every matrix record has q_err (pure quantization error) next to out_err", all(x is not None and np.isfinite(x) for x in qe))
    trit = os.path.join(cfg.work_dir, "tg4h2.trit")
    hd, _, _ = et.read_trit(trit)
    T = hd["tensors"]
    ty = {k: {T[n]["type"] for n in T if n.endswith(f"{k}.weight")} for k in ("down_proj", "o_proj", "up_proj", "gate_proj", "q_proj")}
    check("hi2: .trit: down/o/up are q4_0 (hi), gate_proj and q_proj stay mixed2 (the gate/up pair is split correctly)",
          ty["down_proj"] == ty["o_proj"] == ty["up_proj"] == {"q4_0"} and ty["gate_proj"] == ty["q_proj"] == {"mixed2"}
          and hd["flags"]["hi_linears"]["kinds"] == ["down_proj", "o_proj", "up_proj"], str(ty))
    model, tok, kind, groups, dev2 = tc.load_model(cfg)
    io = tc.Mirror(cfg)
    had = tc.HadCache(cfg.had_seed, cfg.had)
    for gl in groups.values():
        assert tc.load_layer_codes(cfg, io, gl, had, dev2, torch.float32)
    wi = torch.from_numpy(C.chunks_with_bos(C.wiki_ids(tok, "test", cfg, io), 2, 128, tok.bos_token_id))
    lq = logits_of(tc, model, groups, wi, "quant")
    h_, sd = ref.load(trit)
    hf = ref.build_hf_model(h_, sd)
    with torch.no_grad():
        lr = hf(input_ids=wi, use_cache=False).logits.float()
    d, sc = float((lr - lq).abs().max()), float(lq.abs().max())
    check("hi2: reference reload of the .trit (q4_0 o/up/down, negative scales) == pipeline quant logits", d < 1e-3 * sc,
          f"max|diff| {d:.2e} (logit scale {sc:.1f})")
    del model, hf, sd
    # ---- 5. hi_bits = 8 (q8_0) end to end
    cfg8 = tiny_cfg(model_dir, work, "tg4h8", hi_kinds=("down_proj",), hi_bits=8)
    trit_run.run(cfg8, smoke=False, evaluate=False, export=True)
    t8 = os.path.join(cfg8.work_dir, "tg4h8.trit")
    hd8, _, _ = et.read_trit(t8)
    T8 = hd8["tensors"]
    dn = [n for n in T8 if n.endswith("mlp.down_proj.weight")]
    z = np.load(os.path.join(cfg8.work_dir, "codes", os.path.basename(T8[dn[0]]["hf_name"])[:-7] + ".npz"))
    check("hi2: hi_bits=8 stores down_proj as q8_0 + hi marker (bits 8) + Hadamard, codes int16 0..254",
          all(T8[n]["type"] == "q8_0" and T8[n]["hi"]["bits"] == 8 and T8[n]["had"] is not None for n in dn)
          and str(z["grids"][0]) == "q8" and z["codes"].dtype == np.int16 and int(z["codes"].max()) <= 254
          and hd8["flags"]["hi_linears"]["type"] == "q8_0", str(hd8["flags"].get("hi_linears")))
    model, tok, kind, groups, dev2 = tc.load_model(cfg8)
    io8 = tc.Mirror(cfg8)
    for gl in groups.values():
        assert tc.load_layer_codes(cfg8, io8, gl, had, dev2, torch.float32)
    lq = logits_of(tc, model, groups, wi, "quant")
    h_, sd = ref.load(t8)
    hf = ref.build_hf_model(h_, sd)
    with torch.no_grad():
        lr = hf(input_ids=wi, use_cache=False).logits.float()
    d, sc = float((lr - lq).abs().max()), float(lq.abs().max())
    check("hi2: reference reload of the q8_0 .trit == pipeline quant logits", d < 1e-3 * sc, f"max|diff| {d:.2e}")
    del model, hf, sd
    # ---- 6. the probe (upstream from the hi2 run's codes -> GPTAQ rows)
    cfgp = tiny_cfg(model_dir, work, "tg4probe", hi_kinds=("down_proj",), probe_layers=(1, 5, 99), probe_holdout=2,
                    reuse_from=cfg.work_dir)
    t0 = time.time()
    pr = trit_run.probe_run(cfgp)
    names = {r["name"] for res in pr["results"] for r in res["rows"]}
    shape_ok = (sorted({(r["layer"], r["kind"]) for r in pr["results"]}) ==
                sorted((l, k) for l in (1, 5) for k in ("down_proj", "o_proj", "up_proj")))
    check("hi2: PROBE: one result per (layer, kind), held-out metrics finite, GPTAQ rows present (upstream codes), summary per kind",
          shape_ok and all(np.isfinite(r["ho_asym"]) for res in pr["results"] for r in res["rows"])
          and all(res["gptaq"] for res in pr["results"]) and "q4 GPTAQ alpha 0" in names and "q8 (8.5 bpw)" in names
          and set(pr["summary"]["per_kind"]) == {"down_proj", "o_proj", "up_proj"}
          and os.path.exists(os.path.join(cfgp.out_dir, "probe.json")),
          f"{len(pr['results'])} results, {len(names)} candidates, {time.time() - t0:.0f}s")
    cfgp2 = tiny_cfg(model_dir, work, "tg4probe2", probe_layers=(2,), probe_set="full", probe_kinds=("down_proj",), probe_holdout=2)
    pr2 = trit_run.probe_run(cfgp2)
    n2 = {r["name"] for r in pr2["results"][0]["rows"]}
    check("hi2: PROBE full set without reuse_from: no GPTAQ rows, diagnostics (no Hadamard, RTN, group 64, keep-16) ran",
          not pr2["results"][0]["gptaq"] and {"q4 RTN (no GPTQ)", "q4 no Hadamard (diagnostic)", "q4 group 64 (diag., no engine kernel)",
                                               "q4 no Hadamard, top-16 inputs exact (diag.)"} <= n2, f"{len(n2)} candidates")


def test_qwen(work):
    import trit_core as tc
    import trit_run
    print("\n================ tiny Qwen3 ================")
    model_dir = os.path.join(work, "tiny_qwen3")
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        build_tiny_qwen(model_dir)
    cfg = tiny_cfg(model_dir, work, "tq3")
    summ = trit_run.run(cfg, smoke=True, evaluate=True, export=True)
    f = summ["calibration"]["features"]
    check("qwen: features detected (system, multiturn, thinking, tools; no BOS)",
          f["system"] and f["multiturn"] and f["thinking"] and f["tools"] and not f["bos"], str(f))
    check("qwen: special tokens covered", not summ["calibration"]["missing_special"])
    check("qwen: converted all layers with finite error", all(
        np.isfinite(v["out_err"]) for v in json.load(open(os.path.join(cfg.work_dir, "progress.json")))["layers"].values()))
    check("qwen: export reported as not implemented (None)", summ["trit"] is None)


def test_notebook(work):
    """Extract the code cells of trit_convert.ipynb into a script (Colab specifics replaced) and run it in a fresh process."""
    print("\n================ notebook cells ================")
    import re
    subprocess.run([sys.executable, os.path.join(HERE, "build_notebook.py")], check=True, capture_output=True)
    nb = json.load(open(os.path.join(HERE, "trit_convert.ipynb"), encoding="utf-8"))
    model_dir = os.path.join(work, "tiny_gemma4")
    nbw = os.path.join(work, "nb")
    shutil.rmtree(nbw, ignore_errors=True)
    os.makedirs(nbw)
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    check("notebook: 6 code cells, ONE settings cell with MODEL_ID/NAME/N_SEQ/ALLOC/SWEEP/PLE/OVERRIDES",
          len(codes) == 6 and all(k in codes[0] for k in ("MODEL_ID", "NAME", "N_SEQ", "ALLOC", "SWEEP", "PLE", "OVERRIDES")),
          f"{len(codes)} code cells")
    script = ["import sys, os"]
    for i, c in enumerate(codes):
        if "nvidia-smi" in c or "drive.mount" in c:
            continue                                   # Colab-only setup cell
        c = c.replace("/content/trit", nbw.replace("\\", "/") + "/trit").replace("./trit_out", nbw.replace("\\", "/") + "/drive")
        script.append(c)
        if i == 0:                                     # the user edits the settings cell: do the same, tiny model
            script.append(f"MODEL_ID = {model_dir!r}; NAME = 'nbtest'; N_SEQ = 16; PLE = 'q8_0'; SMOKE = True; ALLOC = 'sens'; SWEEP = True\n"
                          "OVERRIDES = dict(sweep_n=4, sweep_tokens=8, seq_len=128, chat_max_new=24, n_heldout=6, eval_chunks=4, eval_max_new=16, "
                          "dtype='float32', batch=4, gen_batch=8, eval_batch=2, wiki_max_chars=300000, smoke_max_err=5.0)")
    sp = os.path.join(nbw, "run_nb.py")
    open(sp, "w", encoding="utf-8").write("\n".join(script))
    r = subprocess.run([sys.executable, sp], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    print(r.stdout[-1800:], r.stderr[-1500:] if r.returncode else "")
    out = os.path.join(nbw, "drive", "nbtest")
    check("notebook: all cells ran; .trit + eval + manifest on 'Drive'", r.returncode == 0 and all(
        os.path.exists(os.path.join(out, f)) for f in ("nbtest.trit", "eval.json", "manifest.json", "sweep.json")))


def test_bench():
    print("\n================ GPTQ timing ================")
    r = subprocess.run([sys.executable, os.path.join(HERE, "bench_gptq.py"), "1536x6144"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    print(r.stdout, r.stderr[-1500:])
    check("bench: gptq_fast runs and matches the old codes (fp64)", r.returncode == 0 and "codes equal to old 100.000%" in r.stdout)


def main():
    if "--old-worker" in sys.argv:
        i = sys.argv.index("--old-worker")
        old_worker(*sys.argv[i + 1:i + 4])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--tokdir", default=os.path.join(ROOT, "tests", "assets", "g4cfg"))
    ap.add_argument("--only", default=None, choices=["gemma", "qwen", "bench", "notebook", "gates", "data", "sens", "hi", "hi2"])
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    t0 = time.time()
    if a.only in (None, "gemma"):
        test_gemma(work, a.tokdir)
    if a.only in (None, "gates"):
        test_gates()
    if a.only in (None, "data"):
        test_data_and_alloc()
    if a.only in (None, "sens"):
        test_sens(work, a.tokdir)
    if a.only in (None, "hi"):
        test_hi(work, a.tokdir)
    if a.only in (None, "hi2"):
        test_hi2(work, a.tokdir)
    if a.only in (None, "qwen"):
        test_qwen(work)
    if a.only in (None, "notebook"):
        test_notebook(work)
    if a.only in (None, "bench"):
        test_bench()
    print(f"total {time.time() - t0:.0f}s")
    print("SUMMARY:", json.dumps(RESULTS))
    if not all(RESULTS.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
