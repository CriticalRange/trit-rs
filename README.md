# Trit: run Gemma 4 on a small GPU

A small engine (Rust + CUDA) that runs **Gemma 4 E2B** from a single `.trit` file. It fits comfortably on a 4 GB laptop GPU.

## Which graphics cards work

NVIDIA cards from the **GTX 10-series onward** (GTX 16xx, RTX 20xx, 30xx, 40xx, 50xx). The program picks its GPU code
for your card automatically. It has only been tested on an RTX 3050; the code paths used by older cards were checked by
forcing them on that card, and a GTX 1650 user reported that the underlying fix works. If the GPU cannot be used, a
`WARNING` with the reason is printed and it runs on the CPU, many times slower. `--backend cuda` makes it stop instead.

## Quick start (Windows)

You need: Windows 10/11 (64-bit), an NVIDIA GPU with a recent driver (without one it runs on the CPU, much slower),
and the model file `gemma-4-e2b-qat-mobile.trit` (about 2 GB): get it from whoever shared this project with you, or
[make it yourself](#make-the-model-file-yourself) from Google's official download.

1. **Get the project:** green **Code** button on GitHub, then **Download ZIP**, and unzip it.
2. **Double-click `setup.bat`.** It checks for Rust and the Microsoft C++ Build Tools and tells you what to install if
   something is missing. It downloads NVIDIA's runtime compiler (into the `nvrtc` folder) and builds the program.
3. **Copy the `.trit` file into the `models` folder.**
4. **Double-click `chat.bat`** and start typing. `/new` starts a new conversation, `/exit` quits.

Windows may warn about downloaded `.bat` files. Read them first if you like; they are only a few lines.

### Running `trit-gpu` directly

```powershell
.\build\release\trit-gpu.exe
```

With no options it finds the `.trit` file and opens the chat. One-off question:

```powershell
.\build\release\trit-gpu.exe --model models\gemma-4-e2b-qat-mobile.trit --chat --prompt "What is the capital of France?" -n 200
```

### Context limit

`--ctx` limits how many tokens a conversation can hold. Without it, it grows as far as GPU memory allows.

```powershell
.\build\release\trit-gpu.exe --ctx 16000
```

In the chat, the oldest messages are forgotten when the limit is reached; `-n` limits the length of one reply
(default 1024). The API server takes the same option (`.\serve.ps1 models\model.trit --ctx 16000`) and refuses a
prompt that is longer than the limit.

## Normal model vs. Trit

|                                   | Normal Gemma 4 E2B (full precision, run with llama.cpp) | Trit (`gemma-4-e2b-qat-mobile.trit`) |
|-----------------------------------|:---:|:---:|
| File size                         | 9.31 GB | **2.04 GB** |
| Short chat test (24 checkable questions) | 23 / 24 | 22 / 24 |
| Writing speed                     | about 18 tok/s (only partly on the GPU) | **about 74 tok/s** |
| Fits fully in a 4 GB GPU          | no | **yes** (about 2 GB even with a 30,000-token prompt) |

Measured on one laptop (RTX 3050 Laptop 4 GB, i7-13620H), one run each, with two different programs, so treat the
speed figures as rough. `tok/s` = tokens per second; a token is about three quarters of a word. The two misses of the Trit file were answers cut
off by the test's length limit. 24 questions is a small test: expect a small model, with a small model's mistakes.

### Bigger model: E4B

The engine also runs `gemma-4-e4b-qat-mobile.trit` (3.02 GB, from Google's E4B mobile model): put it in `models` or pass
it with `--model`. On the same laptop it passed 23 / 24 of the chat test at about 39 tok/s, using about 2.3 GB of GPU
memory when loaded, with room for roughly 16,000 tokens of context on a 4 GB card. If both `.trit` files are in
`models`, the first by name is picked (E2B).

### What is inside the `.trit` file

The weights are Google's official **quantization-aware trained "mobile" Gemma 4 E2B** (a mix of 2-bit, 4-bit and
8-bit numbers instead of 16-bit), repacked without changing them into the `.trit` format. Despite the project's name,
this file is **not ternary (1.58-bit)**: our own ternary conversions lost too much quality.

## Make the model file yourself

The `.trit` file can be rebuilt from Google's official "mobile" Gemma 4 download. You need
[Python](https://www.python.org/downloads/) 3.9 or newer (NumPy is installed if missing). No GPU is needed.

```powershell
.\convert.bat e2b
```

(or `e4b`; on other systems: `python converter/convert.py e2b`). It downloads the model from Hugging Face (E2B 2.5 GB,
E4B 3.6 GB; the download resumes if interrupted), writes `models/gemma-4-e2b-qat-mobile.trit` and compares every value
with the source. It takes a few minutes, mostly the download. You need about twice the model's size in free disk space;
`converter/downloads` can be deleted afterwards.

The converter repacks Google's already quantized weights without changing them. It does not quantize other models.

## API server (for other apps)

```powershell
$env:TRIT_API_KEY = "choose-your-own-secret"
```

```powershell
.\serve.ps1 models\gemma-4-e2b-qat-mobile.trit
```

OpenAI-compatible: `http://127.0.0.1:8080/v1/chat/completions` and `/v1/responses` (with or without streaming), `/v1/models`,
`/health`.
A request with `"stream": true` or `false` gets what it asks for. To stream also when a request says neither, start the
server with `--stream`: `.\serve.ps1 models\gemma-4-e2b-qat-mobile.trit --stream`.

```powershell
curl.exe http://127.0.0.1:8080/v1/chat/completions -H "Authorization: Bearer choose-your-own-secret" -H "Content-Type: application/json" -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'
```

### Thinking

Add `"chat_template_kwargs": {"enable_thinking": true}`. The reasoning comes back in `reasoning_content` (also when
streaming) and the answer in `content`. Thinking uses many tokens: allow a generous `max_tokens`.

### Constrained output

Use one of these; the reply is then forced to fit (with thinking on, only the answer is constrained):

| Request field | Reply |
|---|---|
| `"guided_choice": ["yes", "no"]` | exactly one of the strings |
| `"response_format": {"type": "json_object"}` | a JSON object |
| `"response_format": {"type": "json_schema", "json_schema": {"schema": {...}}}` | JSON matching the schema |
| `"grammar": "root ::= ..."` | text matching a GBNF grammar |

The schema support covers `type`, `properties` (every listed property is written), `items`, `enum`, `const`, `anyOf`
and `oneOf`; `$ref`, `pattern` and `allOf` are refused. A grammar makes the format right, not the content: name the
options in your question too. A reply cut off by `max_tokens` can be incomplete JSON.

It only listens on your own computer unless you add `-listen 0.0.0.0`. It uses plain HTTP, so on a network the key and
text are not encrypted. Text containing `<|turn>` is read as a chat control marker: remove it from untrusted input.
One request is answered at a time; no images.

### Tools and coding agents

Tool calling works on both endpoints: `tools`, `tool_choice`, `tool_calls` and `role: "tool"` results for Chat Completions;
function and free-form (`custom`) tools for the Responses API, which is what tools like the Codex CLI speak
(`codex-trit.ps1` shows how to point Codex at the server without touching its config). Start the server with
`--ctx 32768 --max-tokens 2048`, since such agents send long instructions. Small models make mistakes with tools: the
server turns the model's text-style calls into real ones and nudges it when it announces a command without making
the call, but expect weaker results than a large hosted model. `--think` turns thinking on by default; a request's
`reasoning_effort` overrides it.

### Faster generation (speculative decoding)

The server drafts a few tokens ahead and checks them in one batch, so the output is exactly what plain generation
would give. Drafts come from earlier text (repeats, copied code, file paths) and, for E2B, from Google's small
multi-token-prediction drafter:

```powershell
hf download google/gemma-4-E2B-it-assistant config.json model.safetensors --local-dir models\gemma4_e2b_assistant
```

If that folder exists next to an E2B model file the server uses it automatically (`--no-mtp` turns it off, `--mtp DIR`
names another folder). `--spec-k N` sets the longest draft (0 = no speculation). The gain depends on the text: about
+20 to +40 % on repetitive output, close to nothing on free prose. The log line of each request shows how many
drafted tokens were accepted.

### More

`DEVELOPMENT.md` describes the whole project (converter, other models, experiments); open work is in `TODO.md`.

## Problems

- **It says it runs on `cpu`:** update the NVIDIA driver, delete the `nvrtc` folder and run `setup.bat` again.
- **"No model file found":** the `.trit` file must be in the `models` folder (or drag it onto `chat.bat`).

## License

The code is released under the [MIT license](LICENSE). Model files have their own license (Gemma 4: Apache 2.0).

## Credits

- Gemma 4 by Google, released under the [Apache 2.0 license](https://ai.google.dev/gemma/apache_2). The `.trit` file is a
  repackaged copy of [google/gemma-4-E2B-it-qat-mobile-transformers](https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers).
- The GPU attention kernel was written with [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) as a reference.
- NVIDIA NVRTC is downloaded from NVIDIA's package by `setup.ps1` and is covered by NVIDIA's license.
