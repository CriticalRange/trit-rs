# Trit launcher: run ANY .trit model (Qwen3 or Gemma 4; the architecture is auto-detected from the file) on this laptop.
# Model: models/gptaq_full_hq.trit = GPTAQ conversion (PPL 31.2) + GPTQ Q4 head screen. Older: models/full_hq.trit (PPL 39.8).
#
#   .\trit.ps1 "Your prompt here"                     # CUDA, chat mode, greedy (anti-repetition only in -completion)
#   .\trit.ps1 "Your prompt" -n 256 -temp 0.7         # sampling
#   .\trit.ps1 "Your prompt" -lookup                  # + prompt-lookup speculative decoding
#   .\trit.ps1 "Your prompt" -backend wgpu            # cpu | cuda | wgpu | auto
#   .\trit.ps1 "Your prompt" -raw                     # turn the anti-repetition defaults off
#   .\trit.ps1 "Your prompt" -model oneshot           # older one-shot GPTQ model (PPL 39.8) instead of GPTAQ (31.2)
#   .\trit.ps1 "Your prompt" -model original          # the ORIGINAL Qwen3-1.7B at 8-bit (reference, not ternary)
#   .\trit.ps1 "Your prompt" -completion              # raw text continuation instead of chat
#   .\trit.ps1 "Hi" -model models\gemma4_e2b.trit    # any .trit path (relative to this folder, or absolute): Qwen3 or Gemma 4
#   .\trit.ps1 "Hi" -threads 8 -gpus 0 -batch 32     # CPU threads (default: auto, P/E-core aware), CUDA device, prompt chunk (default: auto from free VRAM)
#   .\trit.ps1 "Your question" -think                 # let Qwen3 "think" first (<think> ... </think>), then answer
#   .\trit.ps1 "Your question" -system "You are a concise assistant."
#
# Default is CHAT mode: the prompt is wrapped in Qwen3's chat template, the model answers as the assistant and
# stops by itself at the end of its turn (-n is then only an upper limit; default 512 in chat mode).
#
# Sampler knobs (defaults in brackets):
#   -repeatPenalty [1.15]  -repeatLastN [256]  -noRepeatNgram [3]  -frequencyPenalty [0]  -presencePenalty [0]
#   -temp [0 = greedy]  -topP [0.9 when temp > 0]  -topK [0 = off]  -minP [0 = off]  -seed [1]
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$prompt,
    [int]$n = 0,
    [switch]$completion,
    [switch]$think,
    [string]$system = "",
    [double]$temp = 0,
    [double]$topP = 0.9,
    [int]$topK = 0,
    [double]$minP = 0,
    [double]$repeatPenalty = 1.15,
    [int]$repeatLastN = 256,
    [int]$noRepeatNgram = 3,
    [double]$frequencyPenalty = 0,
    [double]$presencePenalty = 0,
    [int]$seed = 1,
    [string]$backend = "cuda",
    [switch]$lookup,
    [int]$k = 4,
    [switch]$raw,
    [string]$model = "gptaq",   # gptaq | oneshot | original | path to any .trit / .gguf
    [int]$threads = 0,           # 0 = auto (trit::default_threads: logical CPUs - 2, P/E-core aware; $env:TRIT_THREADS overrides)
    [string]$gpus = "",          # CUDA device ordinal(s), e.g. "0" (one device is used; "0,1" is a TODO)
    [int]$batch = 0              # prompt-processing chunk; 0 = auto from free VRAM
)
$short = @{ gptaq = "models/gptaq_full_hq.trit"; oneshot = "models/full_hq.trit"; original = "models/orig_q8.gguf" }
$file = if ($short.ContainsKey($model)) { $short[$model] } else { $model }
# the program is built to build\release (setup.bat) or, for development, to build\trit-gpu\release
function Find-Bin($name) {
    foreach ($d in "build/release", "build/trit-gpu/release") {
        $p = Join-Path $PSScriptRoot "$d/$name"
        if (Test-Path -LiteralPath $p) { return $p }
    }
    return $null
}
$exe = Find-Bin "trit-gpu.exe"
if (-not $exe) { Write-Error "run setup.bat first (or: cargo build --release --manifest-path engine/trit-gpu/Cargo.toml)"; exit 2 }
Set-Location $PSScriptRoot
if (-not (Test-Path -LiteralPath $file)) { Write-Error "model file not found: $file (short names: $($short.Keys -join ', '))"; exit 2 }
if ($n -le 0) { $n = $(if ($completion) { 128 } else { 512 }) }
$a = @("--model", $file, "--backend", $backend, "--prompt", $prompt, "-n", "$n", "--seed", "$seed")
if (-not $completion) {
    $a += "--chat"
    if ($think) { $a += "--think" }
    if ($system) { $a += @("--system", $system) }
}
if ($threads -gt 0) { $a += @("--threads", "$threads") }
if ($gpus) { $a += @("--gpus", $gpus) }
if ($batch -gt 0) { $a += @("--batch", "$batch") }
if ($temp -gt 0) { $a += @("--temp", "$temp", "--top-p", "$topP", "--top-k", "$topK", "--min-p", "$minP") }
# Anti-repetition: ON by default only in -completion mode (it stops raw-text loops). In CHAT mode it is OFF unless
# you pass one of the knobs explicitly: chat answers legitimately repeat names, numbers and code identifiers, and
# the n-gram ban forced the original model into garbled variants ("4或more", "2５％", "second_largestUnique").
$knobs = "repeatPenalty", "repeatLastN", "noRepeatNgram", "frequencyPenalty", "presencePenalty"
$explicit = @($knobs | Where-Object { $PSBoundParameters.ContainsKey($_) }).Count -gt 0
if (-not $raw -and ($completion -or $explicit)) {
    $a += @("--repeat-penalty", "$repeatPenalty", "--repeat-last-n", "$repeatLastN", "--no-repeat-ngram", "$noRepeatNgram",
            "--frequency-penalty", "$frequencyPenalty", "--presence-penalty", "$presencePenalty")
}
if ($lookup) { $a += @("--draft", "lookup", "-k", "$k") }
& $exe @a
