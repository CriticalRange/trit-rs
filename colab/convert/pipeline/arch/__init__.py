"""Architecture adapters (see base.py).  Selection from model metadata:

    arch.get("qwen3")                    by name
    arch.from_gguf_arch("qwen3")         GGUF general.architecture
    arch.from_hf_model_type("gemma4")    HF config.json model_type (top level or text_config)
    arch.detect(path)                    GGUF file -> general.architecture; HF dir / config.json -> model_type
"""
import json
import os

from .base import Arch
from .qwen3 import ADAPTER as QWEN3
from .gemma4 import ADAPTER as GEMMA4

ADAPTERS = {a.name: a for a in (QWEN3, GEMMA4)}


def get(name):
    if name not in ADAPTERS:
        raise KeyError(f"unknown architecture {name!r} (known: {sorted(ADAPTERS)})")
    return ADAPTERS[name]


def from_gguf_arch(general_architecture):
    for a in ADAPTERS.values():
        if a.gguf_arch == general_architecture:
            return a
    raise KeyError(f"no adapter for GGUF architecture {general_architecture!r}")


def from_hf_model_type(model_type):
    for a in ADAPTERS.values():
        if model_type in a.hf_model_types:
            return a
    raise KeyError(f"no adapter for HF model_type {model_type!r}")


def hf_config(path):
    p = os.path.join(path, "config.json") if os.path.isdir(path) else path
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def detect(path):
    """Adapter for a GGUF file or an HF model directory (or its config.json)."""
    if os.path.isdir(path) or path.endswith(".json"):
        cfg = hf_config(path)
        mt = cfg.get("model_type") or cfg.get("text_config", {}).get("model_type")
        return from_hf_model_type(mt)
    from gguf import GGUFReader
    f = GGUFReader(path).fields.get("general.architecture")
    return from_gguf_arch(f.contents() if f is not None else "qwen3")
