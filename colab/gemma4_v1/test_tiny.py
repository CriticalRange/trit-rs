"""Local end-to-end test of trit_gemma.py on a tiny random-weight Gemma 4 (same structure as E2B).

python colab/gemma4_v1/test_tiny.py WORKDIR TOKENIZER_DIR [REAL_CONFIG_DIR]
  WORKDIR        scratch folder (tiny model + outputs are written there)
  TOKENIZER_DIR  folder with google/gemma-4-E2B-it tokenizer files (tokenizer.json, tokenizer_config.json,
                 chat_template.jinja); REAL_CONFIG_DIR (optional) with its config.json -> module-name check on meta.
"""
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trit_gemma as tg  # noqa: E402

WORK, TOKDIR = sys.argv[1], sys.argv[2]
REALCFG = sys.argv[3] if len(sys.argv) > 3 else None
os.makedirs(WORK, exist_ok=True)
MODEL_DIR = os.path.join(WORK, "tiny_gemma4")
RESULTS = {}


def check(name, ok, info=""):
    RESULTS[name] = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}", flush=True)


def build_tiny():
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig, Gemma4VisionConfig, Gemma4AudioConfig
    real = json.load(open(os.path.join(REALCFG or TOKDIR, "config.json")))
    tc = dict(real["text_config"])
    for k in ("dtype", "model_type"):
        tc.pop(k, None)
    tc.update(hidden_size=192, intermediate_size=384, num_hidden_layers=7, num_kv_shared_layers=3,
              num_attention_heads=2, num_key_value_heads=1, head_dim=64, global_head_dim=128,
              hidden_size_per_layer_input=32, sliding_window=64,
              layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention",
                           "sliding_attention", "sliding_attention", "full_attention"])
    text = Gemma4TextConfig(**tc)
    try:
        vision = Gemma4VisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=2,
                                    num_key_value_heads=2, head_dim=32, global_head_dim=32)
        audio = Gemma4AudioConfig(hidden_size=64, num_hidden_layers=1, num_attention_heads=2, output_proj_dims=192)
    except Exception as e:
        print("tiny vision/audio config failed:", e)
        vision = audio = None
    top = {k: v for k, v in real.items() if k not in ("text_config", "vision_config", "audio_config", "dtype",
                                                       "model_type", "transformers_version", "architectures")}
    cfg = Gemma4Config(text_config=text, vision_config=vision, audio_config=audio, **top)
    torch.manual_seed(0)
    m = Gemma4ForConditionalGeneration(cfg).float()
    # random init is ~N(0, 0.02); make it a bit less degenerate so attention / MLP do something
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "language_model" in n and p.dim() == 2 and "embed" not in n:
                p.normal_(0, 1.0 / p.shape[1] ** 0.5)
    m.save_pretrained(MODEL_DIR)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        if os.path.exists(os.path.join(TOKDIR, f)):
            shutil.copy(os.path.join(TOKDIR, f), MODEL_DIR)
    print("tiny model saved:", MODEL_DIR, "vision/audio:", vision is not None)


def cfg_for(out, **kw):
    c = tg.Cfg(model_id=MODEL_DIR, out_dir=os.path.join(WORK, out), n_wiki=8, n_chat=8, chat_max_new=48,
               gen_batch=8, batch=4, dtype="float32", offload="off", asym_metric="on", eval_chunks=4, n_heldout=4,
               eval_max_new=16)
    for k, v in kw.items():
        setattr(c, k, v)
    if os.path.exists(c.out_dir) and kw.get("_keep") is None:
        shutil.rmtree(c.out_dir)
    return c


def logits(model, ids, mode="orig"):
    tg.STATE.mode = mode
    with torch.no_grad():
        out = model(input_ids=ids.to(tg.model_device(model)), use_cache=False).logits.float().cpu()
    tg.STATE.mode = "orig"
    return out


def main():
    t0 = time.time()
    # ---------------- Hadamard
    sizes = [192, 128, 256, 384, 768, 1536, 2048, 4096, 6144, 12288]
    hc = tg.HadCache(1234, "cpu")
    ok = all(hc.get(n) is not None for n in sizes)
    check("hadamard orthogonal for " + ",".join(map(str, sizes)), ok)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "pipeline"))
    try:
        import had_down
        check("hadamard 6144 == had_down.matrix()", np.allclose(tg.had_matrix(6144, 1234), had_down.matrix(), atol=1e-12))
    except ImportError as e:
        print("had_down not importable:", e)

    # ---------------- real config: module names on the meta device (no weights)
    if REALCFG:
        from transformers import AutoConfig, Gemma4ForConditionalGeneration
        rc = AutoConfig.from_pretrained(REALCFG)
        with torch.device("meta"):
            rm = Gemma4ForConditionalGeneration(rc)
        groups = tg.wrap_targets(rm)
        rep = tg.param_report(rm, groups)
        shapes = {}
        for i, gl in groups.items():
            for g, ms in gl:
                for m in ms:
                    shapes.setdefault(m.name.split(".")[-1], set()).add((m.out_features, m.in_features))
        print("real E2B target shapes:", {k: sorted(v) for k, v in shapes.items()})
        print("real E2B group layout layer 0:", [(g, [m.name for m in ms]) for g, ms in groups[0]])
        print("real E2B group layout layer 20:", [(g, [m.name for m in ms]) for g, ms in groups[20]])
        ins = sorted({m.in_features for gl in groups.values() for _, ms in gl for m in ms})
        check("real E2B: all target in_features Hadamard-able " + str(ins), all(tg.had_kind(n) for n in ins))
        check("real E2B: 35 layers, kv-shared layers have only q_proj in attn_in",
              len(groups) == 35 and all(len(groups[i][0][1]) == 1 for i in range(15, 35))
              and all(len(groups[i][0][1]) == 3 for i in range(15)))
        RESULTS["real_params"] = rep
        del rm

    if not os.path.exists(os.path.join(MODEL_DIR, "config.json")):
        build_tiny()

    # ---------------- load / offload / wrapping / no-quant exactness
    c = cfg_for("out_nq")
    model, tok = tg.load_model(c)
    check("vision/audio towers dropped", model.model.vision_tower is None and model.model.audio_tower is None)
    ids = torch.from_numpy(tg.chunks_with_bos(tg.wiki_tokens(tok, "test", 200000), 2, 512, tok.bos_token_id))
    ref = logits(model, ids)
    groups = tg.wrap_targets(model)
    check("wrapped model mode orig == unwrapped", torch.equal(logits(model, ids), ref))
    tg.no_quant_copy(model)
    check("no-quant: mode quant == mode orig (exact)", torch.equal(logits(model, ids, "quant"), ref))
    tm = tg.text_model(model)
    tm.embed_tokens_per_layer = tg.CpuScaledEmbedding(tm.embed_tokens_per_layer, tg.model_device(model))
    check("PLE table on CPU gives identical logits", torch.equal(logits(model, ids), ref))

    # ---------------- hook capture + early exit
    with torch.no_grad():
        hs = model.model(input_ids=ids.to(tg.model_device(model)), use_cache=False, output_hidden_states=True).hidden_states
    for i in (2, 5):
        gl = groups[i]
        cap, called_next = {}, []
        hk = [gl[0][1][0].register_forward_pre_hook(lambda m, a: cap.__setitem__("q", a[0])),
              gl[-1][1][0].register_forward_pre_hook(lambda m, a: (cap.__setitem__("down", a[0]), (_ for _ in ()).throw(tg.StopForward()))),
              groups[i + 1][0][1][0].register_forward_pre_hook(lambda m, a: called_next.append(1))]
        tg.run_until(model, ids, torch.ones_like(ids, dtype=torch.bool), None, cap, tg.model_device(model))
        for h in hk:
            h.remove()
        layer = tm.layers[i]
        with torch.no_grad():
            exp_q = layer.input_layernorm(hs[i])
        check(f"layer {i}: captured q_proj input == input_layernorm(hidden_states[{i}])",
              torch.allclose(cap["q"], exp_q, atol=1e-5), f"maxdiff {float((cap['q'] - exp_q).abs().max()):.2e}")
        check(f"layer {i}: early exit (layer {i + 1} not run)", not called_next)
    # cached streams: layer-by-layer replay of the original model == full forward (all layers incl. KV-shared)
    for gl in groups.values():
        for _, ms in gl:
            for m in ms:
                m.w_q = None
    cs = tg.Cfg(batch=2, offload="on")
    am = torch.ones_like(ids, dtype=torch.bool)
    S = tg.Streams(model, ids, am, cs)
    with torch.no_grad():     # reference: same batch and same explicit attention mask as the streams
        d_ = tg.model_device(model)
        hs = model.model(input_ids=ids.to(d_), attention_mask=am.long().to(d_), use_cache=False,
                         output_hidden_states=True).hidden_states
        ref = model(input_ids=ids.to(d_), attention_mask=am.long().to(d_), use_cache=False).logits.float().cpu()
    worst = 0.0
    for i in range(len(tm.layers)):
        got = torch.cat(S.X["orig"])
        worst = max(worst, float((got - hs[i]).abs().max()))
        S.advance(i)
    with torch.no_grad():
        h = tm.norm(torch.cat(S.X["orig"]))
        lg = model.lm_head(h).float().cpu()
        lg = torch.tanh(lg / 30.0) * 30.0
    check("streams: per-layer inputs == full-model hidden states (all layers)", worst == 0.0, f"maxdiff {worst:.2e}")
    check("streams: replayed logits == full forward", torch.allclose(lg, ref, atol=1e-5),
          f"maxdiff {float((lg - ref).abs().max()):.2e}")
    del model
    torch.cuda.empty_cache()

    # ---------------- full conversion: gptq vs gptaq (with Hadamard), resume, decode, eval, outputs
    res = {}
    calib = None
    for method in ("gptq", "gptaq"):
        c = cfg_for(f"out_{method}", method=method)
        model, tok = tg.load_model(c)
        if calib is None:
            calib = tg.build_calibration(model, tok, c)
        prog = tg.convert(model, tok, c, calib=calib)
        res[method] = float(np.mean([r["asym_err"] for r in prog["layers"].values()]))
        res[method + "_out"] = float(np.mean([r["out_err"] for r in prog["layers"].values()]))
        res[method + "_drift_logits"] = float((logits(model, ids, "quant") - logits(model, ids)).pow(2).mean()
                                              / logits(model, ids).pow(2).mean())
        if method == "gptaq":
            kept = model
    # old (re-run model per layer) vs new (cached streams) pipeline: same codes / weights
    c_old = cfg_for("out_gptaq_old", method="gptaq", cache_streams=False)
    model_old, tok = tg.load_model(c_old)
    prog_old = tg.convert(model_old, tok, c_old, calib=calib)
    g_new, g_old = tg.wrap_targets(kept), tg.wrap_targets(model_old)
    wd, cd, ntot = 0.0, 0, 0
    for i in g_new:
        for (_, mn), (_, mo) in zip(g_new[i], g_old[i]):
            for a, b in zip(mn, mo):
                wd = max(wd, float((a.w_q - b.w_q).abs().max()))
                za, zb = np.load(tg.codes_path(c, a.name)), np.load(tg.codes_path(c_old, b.name))
                cd += int((za["codes"] != zb["codes"]).sum()); ntot += za["codes"].size
    check("cached-stream pipeline == old pipeline (w_q, codes)", wd < 1e-5 and cd / ntot < 1e-4,
          f"w_q maxdiff {wd:.2e}, codes differing {cd}/{ntot}")
    st_new = sum(r["seconds_stats"] for r in prog["layers"].values())
    st_old = sum(r["seconds_stats"] for r in prog_old["layers"].values())
    print(f"info: stats time (7 layers, 16 seqs) old {st_old:.2f}s vs streams {st_new:.2f}s")
    del model_old
    print(json.dumps(res, indent=1))
    check("GPTAQ reduces mean asymmetric error vs plain GPTQ", res["gptaq"] < res["gptq"],
          f"{res['gptaq']:.4f} < {res['gptq']:.4f}")
    # info only: a random-weight tiny model is destroyed by ternary weights either way (relative logit MSE ~1.5)
    print(f"info: final-logit relative MSE gptaq {res['gptaq_drift_logits']:.4f} vs gptq {res['gptq_drift_logits']:.4f}")
    model = kept
    groups = tg.wrap_targets(model)
    # decode codes == w_q
    worst = 0.0
    for gl in groups.values():
        for _, ms in gl:
            for m in ms:
                z = np.load(tg.codes_path(c, m.name))
                Q = tg.decode_codes(z, "cpu")
                Hn = tg.had_matrix(m.in_features, int(z["had_seed"]))
                eff = Q.double() @ torch.from_numpy(Hn).T
                worst = max(worst, float((eff - m.w_q.double().cpu()).abs().max() / m.w_q.abs().max()))
    check("codes/theta/types decode (x Hn^T) == w_q", worst < 1e-5, f"rel maxdiff {worst:.2e}")
    z = np.load(tg.codes_path(c, groups[0][0][1][0].name))
    print("npz fields:", sorted(z.files))
    q_ref = logits(model, ids, "quant")
    # eval
    ev = tg.evaluate(model, tok, c)
    check("evaluation ran (finite PPLs)", all(np.isfinite(v) for k, v in ev.items() if k.startswith("ppl")),
          json.dumps({k: round(v, 2) for k, v in ev.items() if k.startswith("ppl")}))
    tg.write_manifest(model, c, json.load(open(os.path.join(c.out_dir, "progress.json"))), ev)
    p = tg.save_fakequant(model, c)
    del model
    torch.cuda.empty_cache()
    # resume: fresh model, all layers from codes
    c2 = cfg_for("out_gptaq", method="gptaq", _keep=True)
    model, tok = tg.load_model(c2)
    prog = tg.convert(model, tok, c2, calib=calib)
    check("resume: quant logits identical after decoding saved codes", torch.allclose(logits(model, ids, "quant"), q_ref, atol=1e-4),
          f"maxdiff {float((logits(model, ids, 'quant') - q_ref).abs().max()):.2e}")
    # fake-quant reload
    model2, _ = tg.load_model(c2)
    tg.load_fakequant(model2, p)
    check("fake-quant safetensors roundtrip", torch.equal(logits(model2, ids, "quant"), q_ref))
    print("outputs:", sorted(os.listdir(c.out_dir)), len(os.listdir(os.path.join(c.out_dir, "codes"))), "npz")
    # parking (model weights -> CPU and back) keeps everything identical
    pk = tg.Parker(model, tg.wrap_targets(model))
    pk.out()
    pk.back()
    check("parker out/back keeps quant logits", torch.equal(logits(model, ids, "quant"), q_ref))
    del model2
    # offload path (CPU stats + CPU PLE), with simulated CUDA OOMs: 1st -> park + retry, 2nd -> CPU fallback
    c3 = cfg_for("out_offload", offload="on", asym_metric="auto", n_layers=2)
    model3, tok = tg.load_model(c3)
    real = tg._gptq_on_device
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] in (1, 3, 4):
            raise torch.OutOfMemoryError("simulated")
        return real(*a, **k)

    tg._gptq_on_device = flaky
    try:
        tg.convert(model3, tok, c3, calib=calib)
    finally:
        tg._gptq_on_device = real
    check("offload mode + simulated OOM (park-retry, CPU fallback) runs", calls["n"] > 4)
    ref_c3 = cfg_for("out_offload_ref", offload="on", asym_metric="auto", n_layers=2)
    model4, tok = tg.load_model(ref_c3)
    tg.convert(model4, tok, ref_c3, calib=calib)
    d = float((logits(model3, ids, "quant") - logits(model4, ids, "quant")).abs().max())
    check("OOM-fallback result ~= normal result (GPU vs CPU GPTQ)", d < 1e-2 * float(logits(model4, ids).abs().max()),
          f"maxdiff {d:.2e}")
    # notebook smoke test path (random weights -> relaxed error bound)
    del model3, model4
    c5 = cfg_for("out_smoke")
    model5, tok = tg.load_model(c5)
    try:
        tg.smoke_test(model5, tok, c5, max_err=5.0)  # random weights
        check("smoke_test() passes on tiny model", True)
    except RuntimeError as e:
        check("smoke_test() passes on tiny model", False, str(e))
    print(f"total {time.time() - t0:.0f}s")
    print("SUMMARY:", json.dumps({k: v for k, v in RESULTS.items() if isinstance(v, bool)}))
    if not all(v for v in RESULTS.values() if isinstance(v, bool)):
        sys.exit(1)


if __name__ == "__main__":
    main()
