"""One-call driver: hardware plan -> load -> smoke test -> calibration -> GPTAQ conversion -> evaluation -> .trit export.

    import trit_run
    cfg = trit_run.Cfg(model_id="google/gemma-4-E2B-it")
    trit_run.run(cfg)
"""
import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

import trit_core as tc
from trit_core import Cfg, Logger, Mirror, STATE
import trit_calib as C
import trit_eval as E

HERE = os.path.dirname(os.path.abspath(__file__))


# ================================================================================================ smoke test
def smoke_test(model, tok, groups, cfg, io, log=print, max_err=None):
    """Minutes-free sanity check before the long run: inventory, 'nothing quantized' == original (exact), and a real
    quantization of three layers (first, second, first KV-shared) on 4 sequences with a time estimate."""
    max_err = cfg.smoke_max_err if max_err is None else max_err
    log("=== smoke test ===")
    tm = tc.text_model(model)
    rep = tc.param_report(model, groups, log)
    nl = len(groups)
    kvs = [i for i in range(nl) if tc.is_kv_shared(tm, i)]
    log(f"decoder layers {nl}, layer types {sorted(set(tc.layer_type(tm, i) for i in range(nl)))}, "
        f"kv-shared layers {kvs[:1]}..{kvs[-1:]}" if kvs else f"decoder layers {nl}, no KV sharing")
    dev = tc.model_device(model)
    ids = torch.from_numpy(C.chunks_with_bos(C.wiki_ids(tok, "test", cfg, io, log), 2, 128, tok.bos_token_id))
    # 1. nothing quantized: mode quant == mode orig, bit for bit
    for m in tc.all_qlinears(groups):
        m.w_q = m.w_cpu
    out = {}
    for mode in ("orig", "quant"):
        tc.resident_all(model, groups, mode)
        with torch.no_grad():
            out[mode] = model(input_ids=ids.to(dev), use_cache=False).logits.float().cpu()
    for m in tc.all_qlinears(groups):
        m.w_q = None
    tc.release_all(groups)
    if not bool(torch.isfinite(out["orig"]).all()):
        raise RuntimeError("original model gives non-finite logits in " + cfg.dtype + "\n" + tc.STOP_HINT.format(dtype=cfg.dtype))
    if not torch.equal(out["orig"], out["quant"]):
        raise RuntimeError("smoke test failed: with nothing quantized the 'quant' mode differs from the original")
    log("  [PASS] unquantized 'quant' mode == original (exact), logits finite")
    # 2. quantize a few layers
    pick = sorted({0, min(1, nl - 1)} | set(kvs[:1]))
    sc = dataclasses.replace(cfg, n_seq=4, resume=False, n_layers=None, batch=min(cfg.batch, 4), save_w_eff=False)
    t0 = time.time()
    wi = C.chunks_with_bos(C.wiki_ids(tok, "train", cfg, io, log), 4, min(cfg.seq_len, 256), tok.bos_token_id,
                           np.random.default_rng(1))
    calib = (torch.from_numpy(wi), torch.ones(wi.shape, dtype=torch.bool))
    prog = tc.convert(model, tok, groups, sc, calib, io, log, layers=pick, save=False)
    errs = {i: prog["layers"][str(i)]["out_err"] for i in pick}
    for m in tc.all_qlinears(groups):
        m.w_q = m.wq_dev = m.w_dev = None
        m.had = None
    ok = all(np.isfinite(v) and v < max_err for v in errs.values())
    log(f"  quantized layers {pick}: out.err {errs}  -> {'PASS' if ok else 'FAIL'} (limit {max_err})")
    if not ok:
        raise RuntimeError(f"smoke test failed: layer output error above {max_err}: {errs}")
    st = np.mean([prog["layers"][str(i)]["seconds_stats"] for i in pick])
    sec = np.mean([prog["layers"][str(i)]["seconds"] for i in pick])
    est = nl * ((sec - st) + st * cfg.n_seq / 4) / 60
    log(f"  estimated conversion time for {nl} layers x {cfg.n_seq} calibration sequences: ~{est:.0f} min "
        f"(first-order estimate; layer cost varies with width)")
    log(f"  smoke test passed in {time.time() - t0:.0f}s")
    return {"layers": pick, "out_err": errs, "est_minutes": est, "params": rep}


# ================================================================================================ layer swap test
def resident_both(model, groups):
    """Original AND ternary weights of every matrix on the GPU (the sweep flips single layers without any upload)."""
    dev = tc.model_device(model)
    need = 2 * tc.linear_bytes(groups) / 2 ** 30
    if dev.type == "cuda" and need > tc.free_gb(dev.index or 0) * 0.95 + sum(
            m.w_dev.numel() * m.w_dev.element_size() / 2 ** 30 for m in tc.all_qlinears(groups) if m.w_dev is not None):
        raise MemoryError(f"sweep needs both weight sets on the GPU ({need:.1f} GB) but only "
                          f"{tc.free_gb(dev.index or 0):.1f} GB are free")
    for m in tc.all_qlinears(groups):
        m.load(dev, orig=True, quant=True)
    if dev.type == "cuda":
        torch.cuda.synchronize()


def suggest_layer_scale(rows):
    """From sweep rows (gain = KL(all ternary) - KL(layer restored)): alloc_layer_scale multipliers in [0.6, 2.0],
    sqrt-damped around the mean gain (layers with no / negative gain get 0.6)."""
    g = np.array([max(r["gain"], 0.0) for r in rows])
    m = g.mean() if len(g) and g.mean() > 0 else 1.0
    return {int(r["layer"]): round(float(np.clip((gi / m) ** 0.5, 0.6, 2.0)), 2) for r, gi in zip(rows, g)}


def sweep(model, groups, tok, cfg, io, feats, log=print, prog=None):
    """Layer swap test.  Teacher-forced on the original model's held-out answers (first cfg.sweep_n items, first
    cfg.sweep_tokens answer tokens), measure mean KL(orig || mixed) and chat PPL of mixed models:
      restore layer i  : layer i has its ORIGINAL weights, every other layer is ternary  -> gain = KL(all ternary) - KL(this)
      only layer i     : only layer i is ternary, everything else original              -> that layer's stand-alone damage
    plus the same per matrix kind (q/k/v/o/gate/up/down in all layers) and 'restore the top-k layers' (combined).
    Returns a dict (also written to sweep.json and merged into eval.json)."""
    t0 = time.time()
    tm = tc.text_model(model)
    nl = len(groups)
    qls = tc.all_qlinears(groups)
    convs = E.heldout_convs(cfg, feats)[:cfg.sweep_n]
    tc.resident_all(model, groups, "orig")
    held = C.run_convs(model, tok, convs, cfg, feats, io, "heldout", cfg.chat_temperature, log)
    resident_both(model, groups)
    layer_of = {id(m): i for i, gl in groups.items() for m in tc.layer_qlinears(gl)}
    kind_of = {id(m): tc.matrix_kind(m.name) for m in qls}
    T = 4096
    ref = E.answer_logprobs(model, held, T=T, max_ans=cfg.sweep_tokens)
    ok = [(it, r) for it, r in zip(held, ref) if r is not None]
    ntok = sum(len(r["tok_lp"]) for _, r in ok)
    ppl_orig = math.exp(-sum(float(r["tok_lp"].double().sum()) for _, r in ok) / max(ntok, 1))
    held = [it for it, _ in ok]
    ref = [r for _, r in ok]

    def measure(orig_pred):
        """orig_pred(layer, kind) -> True when that matrix keeps its original weights."""
        for m in qls:
            m.force_orig = bool(orig_pred(layer_of[id(m)], kind_of[id(m)]))
        tc.STATE.mode = "quant"
        out = E.answer_logprobs(model, held, T=T, ref=ref, max_ans=cfg.sweep_tokens)
        kl = float(torch.cat([o["kl"] for o in out]).mean())
        ppl = math.exp(-sum(float(o["tok_lp"].double().sum()) for o in out) / max(ntok, 1))
        return kl, ppl

    try:
        kl_all, ppl_all = measure(lambda l, k: False)
        kl_none, ppl_none = measure(lambda l, k: True)
        log(f"=== layer swap test: {len(held)} held-out answers, {ntok} answer tokens (<= {cfg.sweep_tokens} per answer) ===")
        log(f"  all original: KL {kl_none:.4f} (must be ~0), chat PPL {ppl_none:.3f} (orig {ppl_orig:.3f})   "
            f"| all ternary: KL {kl_all:.3f}, chat PPL {ppl_all:.3f}")
        sane = kl_none < 1e-3 and abs(ppl_none - ppl_orig) < 1e-2 * ppl_orig
        if not sane:
            log("  WARNING: 'all original' does not reproduce the original model - sweep numbers are not trustworthy")
        rows = []
        for i in range(0, nl, max(1, cfg.sweep_stride)):
            kr, pr = measure(lambda l, k, i=i: l == i)
            ko, po = measure(lambda l, k, i=i: l != i)
            rec = (prog or {}).get("layers", {}).get(str(i), {})
            rows.append({"layer": i, "layer_type": tc.layer_type(tm, i), "kv_shared": tc.is_kv_shared(tm, i),
                         "out_err": rec.get("out_err"), "kl_restore": kr, "ppl_restore": pr, "gain": kl_all - kr,
                         "kl_only": ko, "ppl_only": po})
        rows.sort(key=lambda r: -r["gain"])
        log(f"  layers ranked by gain = KL(all ternary) {kl_all:.3f} - KL(layer restored):")
        log(f"  {'rank':>4s} {'layer':>5s} {'type':>9s} {'kv':>3s} {'out.err':>7s} {'KL restored':>11s} {'gain':>7s} "
            f"{'PPL restored':>12s} | {'KL only this layer ternary':>26s} {'PPL only':>9s}")
        for n, r in enumerate(rows, 1):
            log(f"  {n:4d} {r['layer']:5d} {r['layer_type'][:9]:>9s} {'y' if r['kv_shared'] else '-':>3s} "
                f"{(r['out_err'] if r['out_err'] is not None else float('nan')):7.4f} {r['kl_restore']:11.3f} "
                f"{r['gain']:7.3f} {r['ppl_restore']:12.3f} | {r['kl_only']:26.4f} {r['ppl_only']:9.3f}")
        # restore the k worst layers together
        top = []
        for k in (1, 2, 4, 8, 12, 16):
            if k > len(rows):
                break
            sel = {r["layer"] for r in rows[:k]}
            kl_, pp_ = measure(lambda l, kd, sel=sel: l in sel)
            top.append({"k": k, "layers": sorted(sel), "kl": kl_, "ppl": pp_})
        if top:
            log("  restoring the top-k layers together: " + "; ".join(f"k={t['k']}: KL {t['kl']:.3f} PPL {t['ppl']:.2f}" for t in top))
        # per matrix kind
        types = []
        for kd in sorted(set(kind_of.values())):
            kr, pr = measure(lambda l, k, kd=kd: k == kd)
            ko, po = measure(lambda l, k, kd=kd: k != kd)
            types.append({"matrix": kd, "kl_restore": kr, "ppl_restore": pr, "gain": kl_all - kr, "kl_only": ko, "ppl_only": po})
        types.sort(key=lambda r: -r["gain"])
        log("  per matrix kind (in ALL layers):")
        for r in types:
            log(f"    {r['matrix']:10s} restored: KL {r['kl_restore']:7.3f} (gain {r['gain']:6.3f}) PPL {r['ppl_restore']:9.3f}"
                f"   | only this kind ternary: KL {r['kl_only']:7.4f} PPL {r['ppl_only']:7.3f}")
        scale = suggest_layer_scale(rows)
        log("  suggested OVERRIDES for a re-run with ALLOC='sens':  alloc_layer_scale = " + json.dumps(scale))
    finally:
        for m in qls:
            m.force_orig = False
        tc.STATE.mode = "orig"
        tc.release_all(groups)
    res = {"n_items": len(held), "n_tokens": ntok, "answer_tokens": cfg.sweep_tokens, "stride": cfg.sweep_stride,
           "ppl_orig": ppl_orig, "kl_all_ternary": kl_all, "ppl_all_ternary": ppl_all, "kl_all_orig": kl_none,
           "ppl_all_orig": ppl_none, "sane": bool(sane), "layers": rows, "restore_top": top, "types": types,
           "suggested_layer_scale": scale, "seconds": round(time.time() - t0)}
    io.put_json("sweep.json", res)
    log(f"layer swap test done in {time.time() - t0:.0f}s")
    return res


# ================================================================================================ export
def export_trit(cfg, io, kind, log=print, verify=True):
    """Run pipeline/export_trit.py on the saved codes (subprocess, so its memory is freed afterwards)."""
    if kind != "gemma4":
        log("EXPORT: .trit export of Qwen3 from a HF checkpoint is not implemented yet (the Qwen3 exporter needs the "
            "rotated GGUF layout). The codes in " + io.path("codes") + " are saved.")
        return None
    io.flush()
    out_local = io.path(cfg.name + ".trit")
    cmd = [sys.executable, os.path.join(HERE, "pipeline", "export_trit.py"), "--name", cfg.name, "--codes", io.path("codes"),
           "--base", cfg.model_dir, "--out", out_local, "--ple", cfg.ple, "--embd", cfg.embd]
    if verify:
        cmd.append("--verify")
    log("exporting: " + " ".join(cmd[1:]))
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                         env=dict(os.environ, PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES=""))
    tail = []
    for line in p.stdout:
        line = line.rstrip()
        tail.append(line)
        if len(tail) < 400 or "verify" in line.lower() or "error" in line.lower():
            log("  | " + line)
    rc = p.wait()
    if rc != 0 or (verify and not any("verify OK" in t for t in tail)):
        raise RuntimeError("export failed (exit %d):\n%s" % (rc, "\n".join(tail[-30:])))
    size = os.path.getsize(out_local)
    dst = out_local if io.same else copy_export(out_local, cfg.out_dir, cfg.name, log)
    if dst:
        log(f"EXPORT written: {dst}  ({size} bytes = {size / 2 ** 30:.2f} GB, {time.time() - t0:.0f}s)"
            + ("  [--verify passed]" if verify else ""))
    return dst or out_local


def copy_export(src, out_dir, name, log=print):
    """Copy the .trit to the output folder (Drive) and check the size.  An existing file is never overwritten (an
    overwrite could leave the old version on Drive): the new one then gets a time-stamped name.  -> path or None."""
    size = os.path.getsize(src)
    dst = os.path.join(out_dir, name + ".trit")
    try:
        os.makedirs(out_dir, exist_ok=True)
        if os.path.exists(dst):
            old, dst = dst, os.path.join(out_dir, f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.trit")
            log(f"WARNING: {old} already exists ({os.path.getsize(old)} bytes, {time.ctime(os.path.getmtime(old))}); "
                f"it is left as it is, the NEW file is {os.path.basename(dst)}")
        free = shutil.disk_usage(out_dir).free
        if free < size:
            log(f"WARNING: only {free / 2 ** 30:.2f} GB free in {out_dir}, the .trit needs {size / 2 ** 30:.2f} GB")
        with open(src, "rb") as f, open(dst, "wb") as g:
            shutil.copyfileobj(f, g, 1 << 24)
            g.flush()
            os.fsync(g.fileno())
        if os.path.getsize(dst) != size:
            raise OSError(f"size after copy {os.path.getsize(dst)} != {size}")
    except OSError as e:
        log(f"WARNING: EXPORT NOT COPIED to {dst}: {e}")
        log(f"WARNING: the only good file is {src} - download it before the runtime ends")
        return None
    return dst


def sync_drive(path, size, log=print):
    """Colab: the Drive mount uploads in the background, and what is not uploaded is lost when the runtime ends.  Flush
    (unmount waits for the uploads), mount again and check the file.  False = not confirmed."""
    if not os.path.abspath(path).replace(os.sep, "/").startswith("/content/drive/"):
        return True                                # not a Drive mount: the size check of copy_export is all there is
    try:
        from google.colab import drive
        log("EXPORT: waiting for Google Drive to finish uploading (can take several minutes)")
        drive.flush_and_unmount()
        drive.mount("/content/drive")
        got = os.path.getsize(path)
        if got != size:
            raise OSError(f"Drive has {got} bytes, expected {size}")
    except Exception as e:                         # any failure here means: not confirmed
        log(f"WARNING: EXPORT NOT CONFIRMED on Drive ({path}): {e}")
        log("WARNING: keep this runtime alive and download the .trit from /content/trit_work")
        return False
    log(f"EXPORT OK: confirmed on Drive: {path} ({size} bytes)")
    return True


# ================================================================================================ probe
def probe_run(cfg, log=None):
    """PROBE = True in the notebook: load + calibration (cached; cfg.reuse_from copies an earlier run's cache) + the probe
    (trit_probe.py) on cfg.probe_layers.  Writes probe.json + probe.log into the output folder; converts nothing."""
    import trit_probe
    t0 = time.time()
    os.makedirs(cfg.work_dir, exist_ok=True)
    log = log or Logger(os.path.join(cfg.work_dir, "probe.log"))
    io = Mirror(cfg, log)
    io.restore()
    if cfg.reuse_from:
        n = io.seed_cache(cfg.reuse_from)
        log(f"reuse_from {cfg.reuse_from}: {n} calibration cache files copied")
    hw = tc.hw_profile()
    plan_for_model(cfg, hw, log)
    model, tok, kind, groups, dev = tc.load_model(cfg, hw, log)
    ids, mask, _ = C.build_calibration(model, groups, tok, cfg, io, log)
    out = trit_probe.probe(model, tok, groups, cfg, (ids, mask), io, log)
    io.put("probe.log", lambda p: __import__("shutil").copyfile(os.path.join(cfg.work_dir, "probe.log"), p)
           if os.path.abspath(p) != os.path.abspath(os.path.join(cfg.work_dir, "probe.log")) else None)
    io.flush()
    log(f"PROBE run finished in {(time.time() - t0) / 60:.1f} min -> {cfg.out_dir}/probe.json")
    return out


# ================================================================================================ run
def run(cfg, smoke=True, evaluate=True, export=True, log=None):
    t_start = time.time()
    os.makedirs(cfg.work_dir, exist_ok=True)
    log = log or Logger(os.path.join(cfg.work_dir, "run.log"))
    io = Mirror(cfg, log)
    n = io.restore()
    if n:
        log(f"restored {n} files of an earlier run from {cfg.out_dir}")
    if cfg.reuse_from:
        n = io.seed_cache(cfg.reuse_from)
        log(f"reuse_from {cfg.reuse_from}: {n} calibration cache files copied (used only where their settings hash matches)")
    hw = tc.hw_profile()
    log(f"python {sys.version.split()[0]}, torch {torch.__version__}, "
        f"gpus {[(g['name'], round(g['vram_gb'])) for g in hw['gpus']]}, ram {hw['ram_gb']:.0f} GB, cpus {hw['cpus']}")
    plan_for_model(cfg, hw, log)
    model, tok, kind, groups, dev = tc.load_model(cfg, hw, log)
    return _run_loaded(cfg, io, log, t_start, model, tok, kind, groups, smoke, evaluate, export, hw)


def plan_for_model(cfg, hw, log):
    """fetch the model + hardware plan with the model's sizes (shared by run and probe_run)."""
    from transformers import AutoConfig
    cfg.model_dir = None
    path = tc.fetch_model(cfg, log)
    hc = AutoConfig.from_pretrained(path)
    tcfg = getattr(hc, "text_config", hc)
    td = tcfg.to_dict()
    hid = td["hidden_size"]
    ff = td.get("intermediate_size") or 4 * hid
    ff = max(ff) if isinstance(ff, (list, tuple)) else ff
    widths = [ff * (2 if td.get("use_double_wide_mlp") else 1), hid]
    hd = max(td.get("head_dim") or 0, td.get("global_head_dim") or 0) or 128
    n_kv = td.get("num_key_value_heads") or 1
    n_kv = max(n_kv) if isinstance(n_kv, (list, tuple)) else n_kv
    kvb = 2 * 2 * td["num_hidden_layers"] * n_kv * hd              # K+V, 2 bytes, all layers (upper bound)
    tc.plan(cfg, hw, log, widths=widths, vocab=td.get("vocab_size"), kv_bytes_per_token=kvb)


def _run_loaded(cfg, io, log, t_start, model, tok, kind, groups, smoke, evaluate, export, hw):
    feats = C.detect_features(tok, log)
    summary = {"model_id": cfg.model_id, "kind": kind}
    if smoke:
        summary["smoke"] = smoke_test(model, tok, groups, cfg, io, log)
    ids, mask, cinfo = C.build_calibration(model, groups, tok, cfg, io, log)
    summary["calibration"] = cinfo
    prog = tc.convert(model, tok, groups, cfg, (ids, mask), io, log, hw)
    summary["bpw_linear"] = prog.get("bpw_linear")
    summary["alloc_table"] = prog.get("alloc_table")
    summary["min_tokens_per_in_feature"] = prog.get("min_tokens_per_in_feature")
    summary["seconds_convert"] = prog.get("seconds_total")
    io.flush()
    ev = None
    if evaluate:
        ev = E.evaluate(model, groups, tok, cfg, io, feats, log)
        summary["eval"] = {k: ev[k] for k in ("gates", "seconds", "verdict", "warnings")}
        summary["eval"]["orig"] = {k: v for k, v in ev["orig"].items() if k in ("ppl_wiki", "ppl_chat", "stop_rate", "quiz")}
        summary["eval"]["quant"] = {k: v for k, v in ev["quant"].items()
                                    if k in ("ppl_wiki", "ppl_chat", "stop_rate", "quiz", "kl_mean", "kl_domain")}
    if cfg.sweep:
        try:
            sw = sweep(model, groups, tok, cfg, io, feats, log, prog)
            summary["sweep"] = {k: v for k, v in sw.items() if k != "layers"}
            summary["sweep"]["ranking"] = [r["layer"] for r in sw["layers"]]
            if ev is not None:
                ev["sweep"] = sw
                io.put_json("eval.json", ev)
        except (MemoryError, torch.OutOfMemoryError) as e:
            log(f"layer swap test skipped: {e}")
            tc.release_all(groups)
    del model
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if export:
        summary["trit"] = export_trit(cfg, io, kind, log, verify=True)
    summary["settings"] = dataclasses.asdict(cfg)
    summary["minutes"] = round((time.time() - t_start) / 60, 1)
    io.put_json("manifest.json", summary)
    io.put("run.log", lambda p: __import__("shutil").copyfile(os.path.join(cfg.work_dir, "run.log"), p)
           if os.path.abspath(p) != os.path.abspath(os.path.join(cfg.work_dir, "run.log")) else None)
    io.flush()
    trit = summary.get("trit")
    if trit:                                       # last: everything else is written, so the unmount covers it all
        in_out = os.path.dirname(os.path.abspath(trit)) == os.path.abspath(cfg.out_dir)
        summary["trit_on_drive"] = in_out and sync_drive(trit, os.path.getsize(io.path(cfg.name + ".trit")), log)
    log(f"ALL DONE in {summary['minutes']} min -> {cfg.out_dir}")
    return summary
