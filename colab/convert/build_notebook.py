"""Builds trit_convert.ipynb (self-contained: every module is embedded and written to /content/trit by one cell).
python colab/convert/build_notebook.py"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ["quantizers.py", "gptq_fast.py", "trit_core.py", "trit_data.py", "trit_calib.py", "trit_eval.py", "trit_run.py", "trit_probe.py",
         "pipeline/export_trit.py", "pipeline/gguf_io.py", "pipeline/had_down.py", "pipeline/trit_ref_gemma4.py",
         "pipeline/arch/__init__.py", "pipeline/arch/base.py", "pipeline/arch/gemma4.py", "pipeline/arch/qwen3.py"]


def src(text):
    lines = text.strip("\n").split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": src(text)}


def code(text, **meta):
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [], "source": src(text)}


def files_cell():
    d = {}
    for rel in FILES:
        with open(os.path.join(HERE, rel), encoding="utf-8") as f:
            d[rel] = f.read()
    body = "import os\nFILES = " + json.dumps(d, ensure_ascii=False, indent=0) + \
        "\nfor rel, text in FILES.items():\n    p = os.path.join('/content/trit', rel)\n" \
        "    os.makedirs(os.path.dirname(p), exist_ok=True)\n    open(p, 'w', encoding='utf-8').write(text)\n" \
        "print(f'wrote {len(FILES)} files to /content/trit')"
    return code(body, jupyter={"source_hidden": True}, cellView="form")


cells = [
    md("""# Trit converter: any supported chat model -> one `.trit` file (ternary weights, ~2 bit)

1. **Runtime -> Change runtime type -> A100 (best) / L4 / G4 GPU** (bfloat16). T4 may overflow in float16.
2. Edit the **settings cell** below (only `MODEL_ID` is required), then **Runtime -> Run all**.
3. The result is `MyDrive/trit/<NAME>/<NAME>.trit` (plus eval report, manifest, log). Download it and run it with `trit.ps1`.

Supported: Gemma 4 (full pipeline incl. `.trit` export), Qwen3 (conversion + evaluation; `.trit` export is TODO).
If the runtime disconnects: **Run all** again - the calibration answers and every finished layer are reloaded from Drive."""),
    code('''# ============================== SETTINGS (the only cell you need to edit) ==============================
MODEL_ID = "google/gemma-4-E2B-it"   # Hugging Face id of an instruction-tuned model
NAME     = "gemma-4-e2b-probe"        # output folder/name on Drive. STEP 2 (full run): use a NEW name, e.g. "gemma-4-e2b-hi5"
                                      #   (a name whose saved progress has a different recipe is refused; "" = derived from MODEL_ID)
N_SEQ    = 256                        # calibration sequences (30% wikitext, 70% chat answers by the original model).
                                      #   Guide: tokens per Hessian / widest in_features should be >= 8 (the log prints it;
                                      #   Gemma 4 E2B has in_features 12288 in the KV-shared layers: 128 seq ~ 4x, 256 ~ 8-10x).
                                      #   More = slower stats pass (roughly linear) and more answers to generate.
ALLOC    = "sens"                     # bit allocation: "flat" (frac4 0.25 everywhere, ~1.95 bpw, the old behaviour) or
                                      #   "sens" (more 4-level groups on o/v/down/up, fewer on q/k/gate; ~2.1 bpw, see ALLOC_BPW)
HI_KINDS = ("down_proj",)             # matrix kinds stored as REAL 4-bit weights (GPTQ-calibrated q4_0: 16 levels, fp16 scale per 32 = 4.5 bpw)
                                      #   instead of ternary / 4-level. The layer swap test of the first A100 run showed that restoring down_proj alone
                                      #   removes 44% of the damage (chat PPL 8.2 -> 3.4); down_proj is 28% of the weights, so the .trit grows by
                                      #   ~145 MB (3.79 -> ~3.93 GB; +0.5 bpw average). ("down_proj", "o_proj") adds another ~8% weights / ~+40 MB;
                                      #   () = off (the old all-ternary behaviour). With HI_KINDS, alloc_bpw (ALLOC="sens") applies to the OTHER matrices.
HI_BITS  = 4                          # 4 = q4_0 (4.5 bpw) | 8 = q8_0 (8.5 bpw, near lossless: ~250x lower matrix error on real Qwen weights;
                                      #   down_proj at 8-bit: .trit +~260 MB vs 4-bit)
HI_SCALE = "mse"                      # hi scale fit: "mse" (original) | "mse2" (free sign, as llama.cpp: -12% held-out error on real Qwen
                                      #   weights) | "max" (llama.cpp RTN scale). Pick with the PROBE.
HI_ACT_ORDER = True                   # False = dynamic scales (fitted on the error-compensated weights; with mse2: -15..18% on Qwen)
DAMP_KINDS  = {}                      # per-kind GPTQ damp, e.g. {"down_proj": 0.03} (default damp 0.01)
ALPHA_KINDS = {}                      # per-kind GPTAQ alpha, e.g. {"down_proj": 0.5} (default 1.0 = full upstream-error compensation)
PROBE    = True                       # STEP 1 (this setting): only the PROBE (~6-10 min on an A100): candidate settings for PROBE_KINDS on the real
                                      #   Hessians of PROBE_LAYERS, scored on held-out tokens; writes probe.json/probe.log, converts nothing.
                                      #   Paste the "PROBE SUMMARY" block at the end of probe.log. STEP 2: set PROBE = False and the winners below.
                                      #   Full-run starting point (agent's guess from Qwen, untested on Gemma; the probe decides):
                                      #   NAME="gemma-4-e2b-hi5", HI_KINDS=("down_proj","o_proj","up_proj"), HI_SCALE="mse2", HI_ACT_ORDER=False
                                      #   (+ DAMP_KINDS / ALPHA_KINDS / HI_BITS=8 only if the probe recommends them). ~22-26 min, .trit ~2.94 GB.
PROBE_LAYERS = (9, 11, 20, 32)
PROBE_KINDS  = ("down_proj", "o_proj", "up_proj")
REUSE_FROM = "/content/drive/MyDrive/trit/gemma-4-e2b-hi4"   # folder of an earlier run: its calibration cache is reused (no re-generation)
                                      #   and the PROBE uses its codes as the quantized upstream layers (keep it for the full run too)
SWEEP    = True                       # layer swap test after the evaluation (~1-3 min): which layers / matrices hurt most
PLE      = "q4_0"                     # Gemma 4 Per-Layer-Embedding table in the .trit: q4_0 (default: ~1.2 GB smaller, same speed,
                                      #   no visible quality loss in a 6-prompt A/B) | q8_0 | bf16 | f32
OVERRIDES = {}                        # anything else from trit_core.Cfg, e.g. {"alloc_bpw": 2.2, "sweep_stride": 2,
                                      #   "alloc_layer_scale": {11: 1.8, 12: 1.6}  (taken from the previous run's sweep),
                                      #   "seq_len": 512, "chat_seq_len": 1024, "wiki_frac": 0.3, "chat_max_new": 600,
                                      #   "batch": 4, "n_layers": 2, "group": 64, "frac4": 0.25, "gpus": [0]}; auto-chosen if absent
VERBOSE  = False                      # False = short screen output (the full log is still in run.log / probe.log on Drive)
SMOKE    = True                       # 1-3 minute check on the real model before the long run (raises on FAIL)
# ========================================================================================================''',
         cellView="form"),
    md("## Setup: GPU check, packages, Drive"),
    code("""import os, subprocess, sys
import torch
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
if not torch.cuda.is_available():
    raise SystemExit("No GPU: Runtime -> Change runtime type -> A100 / L4 / G4")
!pip -q install "transformers==5.27.1" "accelerate>=1.1" safetensors datasets psutil gguf
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    print("not in Colab: outputs go to ./trit_out")"""),
    md("Optional: Hugging Face login, only if the download fails with 401/403 (gated model) or rate limits."),
    code("""# from huggingface_hub import login
# login()"""),
    md("## Converter code (written to /content/trit; collapsed)"),
    files_cell(),
    md("## Run: plan -> load -> smoke test -> calibration -> GPTAQ conversion -> evaluation -> `.trit` export (verified)"),
    code("""import os, sys, importlib
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, "/content/trit")
os.environ["TRIT_QUIET"] = "0" if VERBOSE else "1"
if not VERBOSE:  # progress bars redraw constantly and load the browser
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = os.environ["TQDM_DISABLE"] = "1"
import trit_run
importlib.reload(trit_run)
out_root = "/content/drive/MyDrive/trit" if os.path.isdir("/content/drive/MyDrive") else "./trit_out"
kw = dict(model_id=MODEL_ID, name=NAME, n_seq=N_SEQ, ple=PLE, alloc=ALLOC, hi_kinds=tuple(HI_KINDS), hi_bits=HI_BITS, hi_scale=HI_SCALE,\n          hi_act_order=HI_ACT_ORDER, damp_kinds=dict(DAMP_KINDS) or None, alpha_kinds=dict(ALPHA_KINDS) or None, sweep=SWEEP,\n          probe_layers=tuple(PROBE_LAYERS), probe_kinds=tuple(PROBE_KINDS), reuse_from=REUSE_FROM, out_root=out_root)
kw.update(OVERRIDES)
cfg = trit_run.Cfg(**kw)
summary = trit_run.probe_run(cfg) if PROBE else trit_run.run(cfg, smoke=SMOKE)"""),
    md("## Result"),
    code("""import json
if PROBE:
    print(json.dumps(summary["summary"]["recommended"], indent=1))
    print("probe tables: " + cfg.out_dir + "/probe.log  (paste the PROBE SUMMARY block)")
    raise SystemExit("PROBE finished: set the winners in the settings cell, PROBE = False, and run again")
ev = summary.get("eval")
if ev:
    print("QUALITY GATES (primary = chat based; the wikitext ratio is informational)")
    for g in ev["gates"]:
        print(f"[{g['status']}] {g['gate']:36s} {g['value']}   (limit {g['limit']})")
    for w in ev.get("warnings", []):
        print("WARNING:", w)
    print("OVERALL:", ev.get("verdict"))
print(f"bpw (linears, theory) {summary['bpw_linear']:.3f}   alloc {cfg.alloc}   hi_kinds {list(cfg.hi_kinds)}   total {summary['minutes']} min")
mt = summary.get("min_tokens_per_in_feature")
if mt:
    print(f"calibration tokens per Hessian / in_features: min {mt['ratio']}x (layer {mt['layer']}, {mt['group']})  [want >= 8]")
sw = summary.get("sweep")
if sw:
    print("layer swap test: layers ranked by KL gain when restored:", sw["ranking"][:10], "...")
    print("suggested alloc_layer_scale:", sw["suggested_layer_scale"])
print("output folder:", cfg.out_dir)
print(".trit file:", summary.get("trit") or "(none: export not available for this architecture)")
if summary.get("trit") and not summary.get("trit_on_drive"):
    print("WARNING: the .trit is NOT confirmed on Drive - see the EXPORT lines above; do not end the runtime yet")
print("Download it from Google Drive, then:  trit.ps1 -model <file>.trit")"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(HERE, "trit_convert.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", out, f"({os.path.getsize(out) / 1024:.0f} KB)")
