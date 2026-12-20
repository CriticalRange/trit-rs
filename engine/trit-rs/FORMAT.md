> Note: files for this repository are made by `converter/convert.py` ("QAT tensors" below). Other tensor types and
> the exporter scripts mentioned in this document belong to the author's ternary experiments, which are not included.

# `.trit` model file (version 1: qwen3, version 2: gemma4)

Written by `converter/pipeline/export_trit.py`, read by `trit::loader::load_trit` (Rust) and
`export_trit.read_trit` (Python). All integers are little-endian.

Versions: the container (below) is the same for all versions. `version` 1 = the Qwen3 layout (this section up to
"Debug / partial files"); `version` 2 = per-architecture layouts selected by the top-level `"arch"` field, currently
`"gemma4"` (section "Gemma 4" at the end). A missing `"arch"` means `"qwen3"`; Qwen files written since the
architecture refactor carry `"arch": "qwen3"` and are otherwise unchanged (version 1, bit-identical tensor data), so
existing readers keep working. A reader must refuse an `arch` / `version` it does not implement (the current
trit-rs loader predates version 2 and does not check yet).

```
offset 0   8 bytes   magic "TRITMDL1"
offset 8   u64       H = header length in bytes (JSON, space-padded so that 16 + H is a multiple of 64)
offset 16  H bytes   header JSON (UTF-8)
16 + H     ...       data section; every array starts at a 64-byte-aligned offset relative to the data start
```

## Header JSON

```jsonc
{
  "format": "trit", "version": 1, "arch": "qwen3",
  "config": {"arch": "qwen3", "n_layer": 28, "d_model": 2048, "n_head": 16, "n_head_kv": 8, "head_dim": 128,
             "d_ff": 6144, "vocab": 151936, "rms_eps": 1e-6, "rope_base": 1e6, "add_bos": false, "eos_id": 151645},
  "flags": {"rotated": true,          // residual-stream Hadamard rotation (rotate.py): norms are 1, head untied
            "had_down": true,         // engine applies the online Hadamard (had_down.py) to every ffn_down input
            "tied_source": false, "head": "q8_0 + q4_0 RTN screen"},
  "source": {"base": "...gguf", "codes": "models/codes_full", "fallback": "q8_0"},
  "tokenizer_gguf": "models/...gguf",  // any GGUF with the same tokenizer, used with llama-tokenize
  "tensors": {"<name>": {"type": "...", "shape": [rows, cols], "arrays": {"<array>": [offset, nbytes], ...}, ...}}
}
```

Tensor names follow GGUF (`blk.{i}.attn_q.weight`, ..., `token_embd.weight`, `output.weight`, `output_norm.weight`),
plus `output.weight.q4` (head screen), `had_down.signs` and `vocab`. Shapes are numpy `(out, in)`, y = x @ W^T.

## Tensor types

| type     | arrays                                   | meaning |
|----------|------------------------------------------|---------|
| `mixed2` | `codes` u8[rows*cols/4], `theta` fp16[rows*cols/64], `types` u8[ceil(rows*cols/64/8)] | converter's adaptive grid, below |
| `q8_0`   | `qs` i8[rows*cols], `d` fp16[rows*cols/32] | w = d[i/32] * qs[i] (llama.cpp Q8_0 values, de-interleaved) |
| `q4_0`   | `qs` u8[rows*cols/2], `d` fp16[rows*cols/32] | per 32 weights 16 bytes, byte j = u[j] \| u[j+16]<<4; w = d * (u - 8) (llama.cpp Q4_0 nibble order) |
| `f32`    | `data` f32[numel]                         | norms (always), debug linears |
| `i8`     | `data` i8[n]                              | `had_down.signs`: the +-1 vector s of had_down.py (seed in `seed`) |
| `vocab`  | `offsets` u32[n+1], `bytes` u8[]          | GGUF token strings (byte-level BPE form), token i = bytes[offsets[i]:offsets[i+1]] |

### `mixed2`

Every contiguous group of 64 columns of a row (group index g = r * cols/64 + c/64, row-major) has a type bit,
one fp16 parameter theta and 2-bit level indices c (codes in the **original column order**; act-order
permutations are already undone by the converter):

```
type 0 = grid "sym": levels theta * {-1, 0, +1}       code c in 0..2   w = theta * (1*c - 1)
type 1 = grid "u4" : levels theta * {-3, -1, +1, +3}  code c in 0..3   w = theta * (2*c - 3)
```
(the tensor's `grids` field names the two grids; `trit::mixed::grid_affine` lists supported names).
- `codes`: byte i holds weights 4i..4i+3 at bits 0-1, 2-3, 4-5, 6-7 of the row-major flattened matrix
  (the `TwoBit` layout of trit-rs, so the same activation permutation `act::prep_2bit` is used).
- `theta`: fp16 bits, one per group.
- `types`: bit g of the little-endian bitmask (byte g/8, bit g%8) is the type of group g. cols/64 is a multiple
  of 4, so the 4 groups of a 256-weight block form one aligned nibble (read once per block by the kernel).
- Exactness: dequantization is one f32 product theta * small integer, identical to the converter's
  `levels = M @ theta`; `export_trit.py --verify` checks the dequantized file bit-exactly against the npz W_eff (fp16).
- Storage 2 + 16/64 + 1/64 = 2.266 bits/weight. (2-bit was chosen over trit5 (1.6 b/w) because u4 groups
  need 4 levels anyway and the 2-bit kernel is the fastest one: ~43 GB/s cold vs ~28 GB/s for trit5.)
- Fields: `frac4` (fraction of u4 groups), `had_down` (true for ffn_down of had_down models: the matrix is
  W_down Hd and the engine applies u <- u Hd before the matvec).

Kernel math (int8 activations q with scale s per 64): y = sum_g theta_g s_g (A_g S_g + B_g sum(q_g)),
S_g = sum_j c_j q_j (exact integer, vpdpbusd), (A, B) = (1, -1) for sym and (2, -3) for u4.

#### `pack: "t5"` (optional, lossless): 5 trits per byte
A `mixed2` tensor with `"pack": "t5"` has the array `codes_t5` instead of `codes`; `theta` and `types` are unchanged.
`codes_t5` is the concatenation of all groups in row-major group order. A 3-level (`sym`) group is 13 bytes: byte k =
sum_{i<5} c[5k+i] * 3^i (k = 0..11), byte 12 holds c[60..63] the same way (fifth digit 0). Any other group (`u4`,
4 levels) is its 16 two-bit bytes as in `codes`. Offsets follow from `types`. The loader expands to `codes` in memory,
so kernels, RAM and VRAM use are unchanged; only the file shrinks (a sym group: 2.27 -> 1.89 bits/weight). The writer
keeps plain `codes` for a tensor without sym groups or with a code 3 in a sym group. Written by `export_trit.py`
(default; `--no-pack5` to disable); `converter/pipeline/repack_t5.py IN OUT` converts an existing file either way.

### Head and embedding
- `token_embd.weight`: `q8_0` (rows are looked up and dequantized), or `f32`.
- `output.weight`: `q8_0`, used for exact rescoring (two-stage) or as the full head.
- `output.weight.q4` (optional): `q4_0` RTN screen of the same matrix. Two-stage head: Q4 logits for all
  rows with a fused per-thread top-k (k = 64), then the k candidates recomputed with Q8; the argmax is
  over the rescored candidates and the other logits keep their Q4 values. The Q4 screen is plain RTN: the
  earlier GPTQ-head study was done on the unrotated tied head, and a GPTQ Q4 screen for the rotated, untied
  head is future work.

## Debug / partial files
`--fallback q8_0|f32` writes block linears that have no codes npz as `q8_0` or `f32` (for had_down models the
fallback ffn_down is W Hd, so the online transform stays uniform). `--fallback rtn` fills them with a data-free
TWN ternary `mixed2` (speed tests only).

## Gemma 4 (`"arch": "gemma4"`, `"version": 2`)

Written by `export_trit.py --codes <colab out_dir>/codes --base <HF checkpoint dir>` (architecture detected from
config.json `model_type`); reference reader: `converter/pipeline/trit_ref_gemma4.py` (dequantizes to an HF state dict
and runs transformers' Gemma4ForCausalLM; validated by `test_export_gemma4.py`). Model semantics (norm order, PLE,
KV sharing, ...) are summarized in `converter/pipeline/arch/gemma4.py`.

### Header
```jsonc
{
  "format": "trit", "version": 2, "arch": "gemma4",
  "config": {                     // everything the engine needs; values below are google/gemma-4-E2B-it
    "arch": "gemma4", "n_layer": 35, "d_model": 1536, "n_head": 8, "n_head_kv": 1,
    "head_dim": 256, "global_head_dim": 512,            // sliding / full attention layers
    "layer_types": ["sliding_attention", ... , "full_attention"],     // per layer (every 5th is full)
    "layer_head_dim": [256, ..., 512, ...], "layer_n_head_kv": [1, ...], "layer_d_ff": [6144 x15, 12288 x20],
    "d_ff": 6144, "use_double_wide_mlp": true,
    "sliding_window": 512, "sliding_window_rule": "key j visible to query i iff i - sliding_window < j <= i",
    "rope": {"sliding_attention": {"rope_type": "default", "theta": 1e4, "partial_rotary_factor": 1.0,
                                   "head_dim": 256, "n_rot": 128, "pairing": "neox"},
             "full_attention":    {"rope_type": "proportional", "theta": 1e6, "partial_rotary_factor": 0.25,
                                   "head_dim": 512, "n_rot": 64, "pairing": "neox"}},
    "num_kv_shared_layers": 20, "first_kv_shared_layer": 15,
    "kv_sharing": ["own" x13, "store", "store", "reuse" x20],    // HF kv_sharing_modes
    "kv_source": [0..14, 13, 13, 13, 13, 14, ...],           // layer whose K/V layer i attends to
    "attention_k_eq_v": false, "attn_scale": 1.0, "attn_softcap": null,
    "hidden_size_per_layer_input": 256, "vocab": 262144, "vocab_per_layer_input": 262144,
    "final_logit_softcapping": 30.0, "rms_eps": 1e-6,
    "norm": "rmsnorm x*w (weight as stored, no 1+w); v_norm without weight",
    "embed_scale": 39.25,               // sqrt(1536) rounded to the checkpoint dtype (bf16), as HF does
    "embed_scale_exact": 39.191835884530846, "ple_embed_scale": 16.0,
    "ple_model_projection_scale": 0.025515518153991442,  // d_model^-0.5 (python float in HF)
    "ple_input_scale": 0.7071067811865476,              // 2^-0.5
    "activation": "gelu_pytorch_tanh", "tie_word_embeddings": true, "max_position_embeddings": 131072,
    "bos_id": 2, "eos_ids": [1, 50, 106], "pad_id": 0, "add_bos": true, "source_dtype": "bfloat16"
  },
  "hf_prefix": "model.language_model.",  // HF name of tensor X = hf_prefix + X (also stored per tensor: hf_name)
  "hf_text_config": {...},               // the checkpoint's text_config verbatim (reference reader builds HF from it)
  "flags": {"rotated": false, "had": "per-tensor", "had_down": false, "tied_source": true,
            "head": "q8_0 (embed_tokens); q4_0 screen built at load", "embd": "q8_0", "ple": "q8_0", "small": "auto"},
  "source": {...}, "tokenizer": {"kind": "hf_tokenizer_json", "tensor": "tokenizer.json", "model": "BPE",
                                 "chat_template": "chat_template.jinja"},
  "tensors": {...}
}
```
RoPE: `inv_freq[k] = theta^(-2k / head_dim)` for `k < n_rot`, `0` for `n_rot <= k < head_dim/2` (those pairs are
not rotated: cos 1, sin 0); NEOX pairing (k, k + head_dim/2) (`rotate_half`), applied to q and k after q_norm/k_norm,
cos/sin scaling 1. Note the exponent's denominator is the full head_dim also for the partial (proportional) type.

Forward (per token; all RMSNorm `x / sqrt(mean(x^2) + eps) * w`, float32):
```
h   = embed_tokens[id] * embed_scale
tok = embed_tokens_per_layer[id] * ple_embed_scale                       (n_layer, P)  row = layer-major
ctx = per_layer_projection_norm( (per_layer_model_projection @ h) * ple_model_projection_scale )   (norm over P)
ple = (ctx + tok) * ple_input_scale
layer i:   a = input_layernorm(h)
           q = q_norm(Wq a) (per head) -> RoPE;  if kv_sharing[i] != "reuse": k = k_norm(Wk a) -> RoPE,
           v = rmsnorm_noweight(Wv a); cache them; else use the cache of layer kv_source[i]
           o = Wo softmax(q k^T * 1.0 + mask) v;  h = h + post_attention_layernorm(o)
           m = pre_feedforward_layernorm(h);  h = h + post_feedforward_layernorm(Wdown(gelu_tanh(Wgate m) * Wup m))
           g = gelu_tanh(per_layer_input_gate @ h) * ple[i];  h = h + post_per_layer_input_norm(per_layer_projection @ g)
           h = h * layer_scalar[i]
logits = cap * tanh((embed_tokens @ norm(h)) / cap),  cap = final_logit_softcapping
```
Layers with kv_sharing "reuse" have neither k/v projections nor k_norm; the engine keeps K/V caches only for the
`kv_source` layers (E2B: 15 of 35).

### Tensors (names = HF names without `hf_prefix`; every tensor taken from the checkpoint has `hf_name`)
| tensor | type | E2B size | note |
|---|---|---|---|
| `layers.{i}.self_attn.{q,k,v,o}_proj.weight`, `layers.{i}.mlp.{gate,up,down}_proj.weight` | `mixed2` + `had` (or `q4_0` + `had` + `hi` for the converter's `hi_kinds`, below) | 205 matrices, 1.836 G params, 520 MB | k/v absent in KV-shared layers |
| `layers.{i}.{input_layernorm, post_attention_layernorm, pre_feedforward_layernorm, post_feedforward_layernorm, post_per_layer_input_norm, self_attn.q_norm, self_attn.k_norm}.weight` | `f32` | | k_norm absent in KV-shared layers |
| `layers.{i}.layer_scalar` | `f32` [1] | | |
| `layers.{i}.per_layer_input_gate.weight` (256 x 1536), `layers.{i}.per_layer_projection.weight` (1536 x 256), `per_layer_model_projection.weight` (8960 x 1536) | `bf16` (`--small auto` = checkpoint dtype, lossless) | 41.3 M params, 83 MB | `--small f16|f32|q8_0` possible |
| `norm.weight`, `per_layer_projection_norm.weight` (256) | `f32` | | |
| `embed_tokens.weight` (262144 x 1536) | `q8_0` (`--embd f32|bf16`) | 428 MB | row lookup for the input AND the tied head |
| `lm_head.weight.q4` | `q4_0` | 226 MB | older files only, no longer written: the loader builds the RTN screen of the two-stage head from the Q8 head (`q4_from_q8`); a stored one is used as is. `repack_t5.py --strip-head-q4` removes it |
| `lm_head.weight` | `q8_0` | | only if the checkpoint is not tied |
| `embed_tokens_per_layer.weight` (262144 x 8960) | `q8_0` (`--ple q4_0|bf16|f32`) | 2.35 G params: q8_0 2.32 GiB, q4_0 1.23 GiB, bf16 4.38 GiB | PLE table; only 35 x 256 values per token are read, keep it in system RAM (mmap), never on the GPU |
| `had.signs.{n}.{seed}` | `i8` [n] + fields `n`, `seed`, `kind` | n = 1536, 2048, 4096, 6144, 12288 | Hadamard sign vectors |
| `vocab` | `vocab` | | tokenizer.json token strings by id (BPE, `▁` = space, `<0xNN>` byte tokens) |
| `tokenizer.json`, `chat_template.jinja` | `bytes` (`data` u8[n]) | 32 MB | the HF tokenizer / chat template verbatim |

New tensor types (version 2): `bf16` (`data` u16[numel], value = bits << 16 as f32), `f16` (`data` fp16[numel]),
`bytes` (`data` u8[n], opaque file). Big tables are written row-chunked but the arrays are ordinary contiguous arrays
(`q8_0`: all `qs` then all `d`); every row of `embed_tokens_per_layer` is 280 Q8_0 blocks and the 256 values of layer
i are blocks 8i..8i+7 of the row.

Size for E2B with defaults: ~3.6 GB (q8_0 PLE) or ~2.5 GB (`--ple q4_0`); without the PLE table ~1.3 GB.

### `mixed2` with online Hadamard
Same encoding as version 1 (`codes`, `theta`, `types`, grids sym/u4, group 64, cols % 64 == 0; all E2B matrices have
cols % 256 == 0, the kernel requirement — tiny test models may not). Every quantized Gemma matrix additionally has
```jsonc
"had": {"n": 1536, "seed": 1234, "kind": "paley12xsylvester", "signs": "had.signs.1536.1234"}   // or null
```
The stored matrix is Q ~ W Hn (quantized in the Hadamard basis); the engine computes `y = (x Hn) Q^T` on every such
linear input (q/k/v/gate/up share one transform of their common input). `Hn = B diag(s) / sqrt(n)`:
- `kind = "paley12xsylvester"` (n = 12 * 2^k: 1536, 6144, 12288): `B = P12 (x) Sylvester(n/12)`; for the row vector
  x view it as X (12, n/12) row-major: `x B = vec(P12^T X S)` (P12 = Paley-I order-12 Hadamard, not symmetric, see
  had_down.py / trit_ref_gemma4.paley12; S = Sylvester, symmetric -> fast WHT);
- `kind = "sylvester"` (n = 2^k: 2048, 4096): `B = Sylvester(n)` (plain fast WHT);
- then multiply elementwise by s (`had.signs.*`, = numpy default_rng(seed).choice([-1, 1], n)) and by 1/sqrt(n).
n = 6144 with seed 1234 is exactly `had_down.py` / version-1 `had_down`. HF-basis effective weight: `Q Hn^T`
(`trit_ref_gemma4.had_unapply_rows`).
`export_trit.py --verify` checks every mixed2 matrix bit-exactly against the npz `W_eff` (fp16) or, when the
converter did not save W_eff (the Colab default), against an independent decode of the npz codes (exact f32), plus
the Hadamard fields and signs, and every other tensor against the checkpoint (f32/bf16 exact, q8_0/q4_0 rel err).

### Higher-precision linears (`hi_kinds`, optional): `q4_0` linear with a Hadamard transform
A block linear (typically `mlp.down_proj`, optionally `self_attn.o_proj`) may be stored as type `q4_0` instead of `mixed2`:
`qs` / `d` exactly as the table above (w = d * (u - 8), fp16 d per 32, nibble byte j = u[j] | u[j+16] << 4), plus
`"hi": {"bits": 4, "grid": "q4", "group": 32}` (marker; a gemma4 `q4_0` linear without it is refused) and the same `had` field as a
`mixed2` matrix (the stored matrix is Q ~ W Hn, the engine applies x Hn first). d and u come from the converter's GPTQ (act-order,
shared Hessian), not RTN. 4.5 bpw. Header `flags.hi_linears = {"type": "q4_0", "kinds": [...], "count": n}` is informational.
cols % 32 == 0 (columns are zero-padded to 256 in the engine like q8_0). `export_trit.py --verify` checks the file against the codes
bit-exactly. Files without such tensors are unchanged (version stays 2); an engine without q4_0 linears refuses these files
("unsupported linear type"). Activations for these matmuls are quantized to int8 per 32 (q4_0 kernels); mixed2 uses per 64.

### Engine work still open (not implemented in trit-rs / trit-gpu)
gemma4 header/version dispatch; per-layer head_dim / d_ff; GQA with 1 kv head; proportional RoPE; sliding-window
mask; KV sharing; q/k/v norms; sandwich norms + layer_scalar; GELU-tanh; PLE path (Q8 row gather from RAM + bf16
projections); online Hadamard of sizes 1536/2048/4096/12288 (paley12 x 2^k and pure 2^k); logit softcap with the
two-stage head; HF tokenizer.json (BPE) + chat template.

## QAT tensors (`qat`): Google's QAT-mobile Gemma 4 (lossless repack)

Written by `converter/pipeline/repack_qat.py HF_DIR OUT.trit [--verify]` from a transformers `quant_method: "gemma"`
checkpoint (container and header as "Gemma 4" above, `flags.qat = "gemma"`; no Hadamard, no re-quantization).
Semantics follow `transformers/integrations/gemma_quant.py`. An engine without this type refuses the files;
older files are unchanged.

| tensor | fields | arrays |
|---|---|---|
| linear | `type: "qat"`, `bits` 2/4/8, `shape` [rows, cols], `act_in`, `act_out` | `w` u8 [rows*cols*bits/8], `scale` f32 [rows] |
| `embed_tokens.weight` (also the tied head) | `type: "qat"`, `bits: 2` | `w`, `scale` f32 [vocab] |
| `embed_tokens_per_layer.weight` | `type: "qat"`, `bits: 4`, `blocks` = n_layer | `w`, `scale` f32 [vocab*blocks] (one per cols/blocks = 256 values) |

`w` is the checkpoint's bytes: weight j sits in the low bits first (int2: 4 per byte, value = code - 2; int4: 2 per
byte, value = code - 8; int8: signed). cols % 64 == 0.

Linear: `q = clamp(round_half_even(x / act_in), -128, 127)`; `y_r = scale_r * act_in * sum_j w_rj q_j` (the integer sum
is exact); then `y = clamp(round_half_even(y / act_out), -128, 127) * act_out`. A scale of 0 skips that rounding. The
head has both at 0 (f32 activations). Norms are f32, `per_layer_model_projection` is bf16 (not quantized).

The engine computes in f32; transformers runs in the model dtype (scales and activations rounded to it), and because
of the activation rounding its own float32 and bfloat16 logits differ by about as much as the engine differs from
either (rel L2 ~0.2 on a 45-token prompt).

VRAM holds the `w` bytes as stored (CUDA kernels `src/cuda/qat.cu`; int4 activations are permuted to
[0,2,4,6 | 1,3,5,7] per 8 values for dp4a). The embedding stays in RAM, the PLE table in the file. wgpu runs the
linears on the host.
