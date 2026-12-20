"""End-to-end check of the gemma4 .trit export on a tiny random-weight Gemma 4 (same structure as E2B).

C:/Users/zeytu/trit-venv/Scripts/python.exe converter/pipeline/test_export_gemma4.py WORKDIR TOKENIZER_DIR [REAL_CONFIG_DIR]
(PYTHONIOENCODING=utf-8; needs transformers with Gemma 4, the cached wikitext-2 dataset; runs on the CPU.)

 1. tiny HF model (colab/gemma4_v1/test_tiny.build_tiny) + the Colab pipeline (trit_gemma.convert, GPTAQ + Hadamard,
    save_w_eff) -> codes/, and the pipeline's own logits in mode "quant" / "orig" on 2 wikitext chunks
 2. export A: --embd f32 --ple f32 (lossless non-quantized tensors) with --verify (mixed2 vs W_eff fp16)
    export B: defaults (q8_0 embedding + q4 screen + q8_0 PLE) from a copy of the codes WITHOUT W_eff (the real Colab
    case) with --verify (mixed2 vs decoded codes)
 3. header vs transformers (config, per-layer head_dim / kv heads / d_ff / kv sharing, RoPE inv_freq, scales)
 4. trit_ref_gemma4: dequantized effective weights == pipeline w_q, and HF logits from file A == pipeline "quant"
    logits (float noise); file B reported (q8 embedding/PLE rounding)
"""
import json
import os
import shutil
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"        # CPU: deterministic and comparable
os.environ.setdefault("TRIT_DEVICE", "cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
WORK, TOKDIR = os.path.abspath(sys.argv[1]), sys.argv[2]
REALCFG = sys.argv[3] if len(sys.argv) > 3 else None
sys.argv = [sys.argv[0], WORK, TOKDIR] + ([REALCFG] if REALCFG else [])
sys.path.insert(0, os.path.join(ROOT, "colab/gemma4_v1"))
sys.path.insert(1, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import test_tiny  # noqa: E402  (reads WORK / TOKDIR from sys.argv)
import trit_gemma as tg  # noqa: E402
import trit_ref_gemma4 as ref  # noqa: E402
import export_trit as et  # noqa: E402

RES = {}


def check(name, ok, info=""):
    RES[name] = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}", flush=True)


def pipeline():
    model_dir = test_tiny.MODEL_DIR
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        test_tiny.build_tiny()
    out = os.path.join(WORK, "pipe")
    refp = os.path.join(out, "ref_logits.npz")
    if os.path.exists(refp):
        return model_dir, out, dict(np.load(refp))
    if os.path.exists(out):
        shutil.rmtree(out)
    c = tg.Cfg(model_id=model_dir, out_dir=out, n_wiki=8, n_chat=8, chat_max_new=48, gen_batch=8, batch=4,
               dtype="float32", offload="off", asym_metric="on", method="gptaq", save_w_eff=True)
    model, tok = tg.load_model(c)
    tg.convert(model, tok, c)
    ids = torch.from_numpy(tg.chunks_with_bos(tg.wiki_tokens(tok, "test", 200000), 2, 256, tok.bos_token_id))
    lg = {}
    for mode in ("orig", "quant"):
        tg.STATE.mode = mode
        with torch.no_grad():
            lg[mode] = model(input_ids=ids.to(tg.model_device(model)), use_cache=False).logits.float().cpu().numpy()
    tg.STATE.mode = "orig"
    wq = {m.name + ".weight": m.w_q.detach().float().cpu().numpy() for gl in tg.wrap_targets(model).values()
          for _, ms in gl for m in ms}
    np.savez(os.path.join(out, "w_q.npz"), **wq)
    d = {"ids": ids.numpy(), "logits_orig": lg["orig"], "logits_quant": lg["quant"]}
    np.savez(refp, **d)
    return model_dir, out, d


def export(name, codes, base, *extra):
    out = os.path.join(WORK, name + ".trit")
    cmd = [sys.executable, os.path.join(HERE, "export_trit.py"), "--name", name, "--codes", codes, "--base", base,
           "--out", out, "--verify", *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout[-1500:], r.stderr[-3000:])
    check(f"export {name} + --verify", r.returncode == 0 and "verify OK" in r.stdout)
    return out


def header_checks(path, model_dir):
    from transformers import AutoConfig, Gemma4ForConditionalGeneration
    header, _, arrays = et.read_trit(path)
    c = header["config"]
    hc = AutoConfig.from_pretrained(model_dir)
    tcfg = hc.text_config
    with torch.device("meta"):
        m = Gemma4ForConditionalGeneration(hc)
    tm = m.model.language_model
    L = tcfg.num_hidden_layers
    check("header: version 2, arch gemma4", header["version"] == 2 and header["arch"] == "gemma4")
    exp = {"n_layer": L, "d_model": tcfg.hidden_size, "n_head": tcfg.num_attention_heads,
           "n_head_kv": tcfg.to_dict()["num_key_value_heads"], "head_dim": tcfg.to_dict()["head_dim"], "sliding_window": tcfg.sliding_window,
           "layer_types": list(tcfg.layer_types), "vocab": tcfg.vocab_size,
           "vocab_per_layer_input": tcfg.vocab_size_per_layer_input,
           "hidden_size_per_layer_input": tcfg.hidden_size_per_layer_input,
           "final_logit_softcapping": tcfg.final_logit_softcapping, "rms_eps": tcfg.rms_norm_eps,
           "activation": tcfg.hidden_activation, "num_kv_shared_layers": tcfg.num_kv_shared_layers,
           "first_kv_shared_layer": tm.first_kv_shared_layer_idx,
           "kv_sharing": [x or "own" for x in tcfg.kv_sharing_modes],
           "layer_head_dim": [tm.layers[i].self_attn.head_dim for i in range(L)],
           "layer_n_head_kv": [tm.layers[i].self_attn.q_proj.out_features // tm.layers[i].self_attn.head_dim
                               // tm.layers[i].self_attn.num_key_value_groups for i in range(L)],
           "layer_d_ff": [tm.layers[i].mlp.intermediate_size for i in range(L)],
           # HF multiplies by tensor(sqrt(dim)).to(weight dtype): f32 for this tiny model (bf16 for the real one)
           "embed_scale": float(np.float32(tm.embed_tokens.scalar_embed_scale)),
           "ple_embed_scale": float(np.float32(tm.embed_tokens_per_layer.scalar_embed_scale)),
           "ple_model_projection_scale": tm.per_layer_model_projection_scale,
           "ple_input_scale": tm.per_layer_input_scale}
    bad = {k: (c.get(k), v) for k, v in exp.items() if c.get(k) != v}
    check("header config == transformers (sizes, layer types, kv sharing, per-layer dims, scales, eps, softcap)",
          not bad, str(bad)[:500])
    # KV source layer: the 'store' layer of the same type (HF KVSharingDict keyed by layer type)
    st = {tcfg.layer_types[i]: i for i, x in enumerate(tcfg.kv_sharing_modes) if x == "store"}
    ks = [st[tcfg.layer_types[i]] if x == "reuse" else i for i, x in enumerate(tcfg.kv_sharing_modes)]
    check("header kv_source == HF store layer per type", c["kv_source"] == ks, str(c["kv_source"]))
    # RoPE: inv_freq from the header rule == HF buffers
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
    rot = Gemma4TextRotaryEmbedding(tcfg)
    ok, info = True, {}
    for t, r in c["rope"].items():
        hd, k = r["head_dim"], np.arange(r["head_dim"] // 2)
        inv = np.where(k < r["n_rot"], r["theta"] ** (-(2.0 * k) / hd), 0.0)
        hf = getattr(rot, f"{t}_inv_freq").double().numpy()
        info[t] = float(np.abs(inv - hf).max() / hf.max())
        ok &= info[t] < 1e-6 and getattr(rot, f"{t}_attention_scaling") == 1.0
    check("header RoPE rule (theta, head_dim, n_rot, zero tail) == HF inv_freq", ok, str(info))
    # inventory: every HF text tensor of the checkpoint is in the file (except vision/audio and nothing else)
    from safetensors import safe_open
    with safe_open(os.path.join(model_dir, "model.safetensors"), "pt") as f:
        keys = {k for k in f.keys() if k.startswith(header["hf_prefix"])}
    have = {i["hf_name"] for n, i in header["tensors"].items() if "hf_name" in i and not n.endswith(".q4")}
    check("every text tensor of the checkpoint exported once", keys == have,
          f"missing {sorted(keys - have)[:4]} extra {sorted(have - keys)[:4]} ({len(keys)} tensors)")
    nh = sum(1 for i in header["tensors"].values() if i.get("had"))
    check("all quantized matrices carry online-Hadamard info", nh == sum(1 for i in header["tensors"].values()
                                                                         if i["type"] == "mixed2"), f"{nh}")
    return header


def main():
    t0 = time.time()
    model_dir, pipe, R = pipeline()
    codes = os.path.join(pipe, "codes")
    codes_now = os.path.join(WORK, "codes_no_weff")          # the real Colab run does not save W_eff
    if not os.path.exists(codes_now):
        os.makedirs(codes_now)
        for fn in os.listdir(codes):
            z = np.load(os.path.join(codes, fn))
            np.savez_compressed(os.path.join(codes_now, fn), **{k: z[k] for k in z.files if k != "W_eff"})
    fa = export("tiny_exact", codes, model_dir, "--embd", "f32", "--ple", "f32")
    fb = export("tiny_default", codes_now, model_dir)
    header_checks(fa, model_dir)
    # reference reader
    ha, sda = ref.load(fa)
    wq = np.load(os.path.join(pipe, "w_q.npz"))
    worst = max(float(np.abs(sda[k].numpy() - wq[k]).max() / max(np.abs(wq[k]).max(), 1e-30)) for k in wq.files)
    check("reference effective weights Q Hn^T == pipeline w_q", worst < 1e-5, f"rel maxdiff {worst:.2e} "
                                                                                 f"({len(wq.files)} matrices)")
    ids = torch.from_numpy(R["ids"])
    m = ref.build_hf_model(ha, sda)
    with torch.no_grad():
        la = m(input_ids=ids, use_cache=False).logits.float().numpy()
    lq, lo = R["logits_quant"], R["logits_orig"]
    d = float(np.abs(la - lq).max())
    scale = float(np.abs(lq).max())
    check("logits(trit file A via HF Gemma4ForCausalLM) == pipeline mode quant", d < 1e-4 * scale,
          f"max |diff| {d:.2e} (logit scale {scale:.1f}); quant vs orig differ by {float(np.abs(lq - lo).max()):.2f}")
    hb, sdb = ref.load(fb)
    mb = ref.build_hf_model(hb, sdb)
    with torch.no_grad():
        lb = mb(input_ids=ids, use_cache=False).logits.float().numpy()
    rel = float(np.sqrt(((lb - lq) ** 2).mean() / (lq ** 2).mean()))
    agree = float((lb.argmax(-1) == lq.argmax(-1)).mean())
    print(f"info: file B (q8_0 embedding + PLE) vs pipeline quant logits: rel RMS {rel:.2e}, argmax agreement "
          f"{agree:.4f} (the random tiny model is chaotic: quant vs orig logits are unrelated)")
    # expected B = pipeline weights with embedding / PLE table passed through the q8_0 encoder (Python reference)
    pre = ha["hf_prefix"]
    sdx = dict(sda)
    for k in ("embed_tokens.weight", "embed_tokens_per_layer.weight"):
        W = sda[pre + k].numpy()
        sdx[pre + k] = torch.from_numpy(et.dec_q8_0(*et.enc_q8_0(W)).astype(np.float32))
        assert np.array_equal(sdx[pre + k].numpy(), sdb[pre + k].numpy()), k
    mx = ref.build_hf_model(ha, sdx)
    with torch.no_grad():
        lx = mx(input_ids=ids, use_cache=False).logits.float().numpy()
    d = float(np.abs(lb - lx).max())
    check("file B logits == pipeline weights with q8_0-rounded embedding/PLE", d < 1e-4 * scale, f"max |diff| {d:.2e}")
    others = [k for k in sdb if "embed_tokens" not in k]
    check("file B: all other tensors identical to file A", all(torch.equal(sda[k], sdb[k]) for k in others),
          f"{len(others)} tensors")
    # online Hadamard reference: fast transform == dense for every size in the file
    _, _, arr = et.read_trit(fa)
    ok = True
    for n, i in ha["tensors"].items():
        if n.startswith("had.signs."):
            s = np.asarray(arr(n)["data"]).view(np.int8).astype(np.float64)
            x = np.random.default_rng(1).standard_normal((3, i["n"]))
            H = ref.had_dense(i["n"], i["kind"], s)
            Ht = tg.had_matrix(i["n"], i["seed"])
            ok &= np.allclose(ref.had_apply(x, i["kind"], s), x @ H, atol=1e-10) and np.allclose(H, Ht, atol=1e-12)
            Q = np.random.default_rng(2).standard_normal((4, i["n"]))
            ok &= np.allclose(ref.had_unapply_rows(Q, i["kind"], s), Q @ H.T, atol=1e-10)
    check("reference had_apply / had_unapply_rows == dense == trit_gemma.had_matrix", ok)
    for f in (fa, fb):
        print(f"{os.path.basename(f)}: {os.path.getsize(f) / 2**20:.1f} MiB")
    print(f"total {time.time() - t0:.0f}s")
    print("SUMMARY:", json.dumps(RES))
    if not all(RES.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
