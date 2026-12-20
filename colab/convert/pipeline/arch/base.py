"""Architecture adapter interface.

An adapter collects everything the converter / exporter needs to know about one model family, so the pipeline code
stays architecture-agnostic:

  name              "qwen3", "gemma4", ...  (also written to the .trit header as "arch")
  source            where the weights come from: "gguf" (llama.cpp GGUF, our Qwen pipeline) or "hf" (safetensors)
  supports_rotation residual-stream Hadamard rotation (rotate.py) is implemented for this family
  tied_embeddings   the source checkpoint ties the output head to the token embedding

  block_linears(cfg, i)  -> [(short, tensor_name)]  quantization targets of decoder layer i, in execution order
  block_norms(cfg, i)    -> [tensor_name]           norm gains (stored f32)
  hessian_groups(cfg, i) -> [(hessian_key, [short, ...])]  matrices sharing one input (one Hessian)
  engine_config(...)     -> dict                    the "config" object of the .trit header

`cfg` is the adapter's own config dict (from GGUF metadata or the HF config.json); see the adapters.
"""


class Arch:
    name = None
    source = None
    supports_rotation = False
    tied_embeddings = True

    def block_linears(self, cfg, i):
        raise NotImplementedError

    def block_norms(self, cfg, i):
        raise NotImplementedError

    def hessian_groups(self, cfg, i):
        raise NotImplementedError

    def engine_config(self, *a, **k):
        raise NotImplementedError

    def __repr__(self):
        return f"<arch {self.name} ({self.source})>"
