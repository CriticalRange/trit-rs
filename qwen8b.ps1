# Qwen3-8B (original model, standard llama.cpp quantization) on this laptop, via llama.cpp's llama-cli.
#
#   .\qwen8b.ps1 "Your question"              # one answer, then exit (Q4_K_M if downloaded, else Q2_K)
#   .\qwen8b.ps1                              # interactive chat; type /exit or press Ctrl+C to quit
#   .\qwen8b.ps1 "Your question" -quant q2    # q2 = Q2_K (3.3 GB, fits the GPU: fast, lower quality)
#                                             # q4 = Q4_K_M (5.0 GB, partly on CPU: slower, better quality)
#   .\qwen8b.ps1 "Your question" -think       # let Qwen3 reason first (<think> ... </think>)
#   .\qwen8b.ps1 "Your question" -system "Answer in plain text without Markdown or LaTeX."
#
# Notes: our own Trit engine can't load these llama.cpp K-quant files, so this uses llama.cpp directly.
# Context is 4096 tokens; -ngl = how many of the 36 layers go to the 4 GB GPU (the rest run on the CPU).
param(
    [Parameter(Position = 0)][string]$prompt = "",
    [ValidateSet("auto", "q2", "q4")][string]$quant = "auto",
    [switch]$think,
    [string]$system = "",
    [int]$n = 1024,
    [int]$ctx = 4096,
    [int]$ngl = -1
)
Set-Location $PSScriptRoot
$q2 = "models/Qwen3-8B-Q2_K.gguf"; $q4 = "models/Qwen3-8B-Q4_K_M.gguf"
if ($quant -eq "auto") { $quant = $(if ((Test-Path $q4) -and ((Get-Item $q4).Length -gt 5000000000)) { "q4" } else { "q2" }) }
$file = $(if ($quant -eq "q4") { $q4 } else { $q2 })
if ($ngl -lt 0) { $ngl = $(if ($quant -eq "q4") { 22 } else { 99 }) }
$a = @("-m", $file, "-ngl", "$ngl", "-c", "$ctx", "-n", "$n", "-fa", "on", "--reasoning", $(if ($think) { "on" } else { "off" }))
if ($system) { $a += @("-sys", $system) }
if ($prompt) { $a += @("-p", $prompt, "-st") }
Write-Host "[qwen8b] $file  (-ngl $ngl, ctx $ctx)" -ForegroundColor Cyan
& "tools/llama/bin/llama-cli.exe" @a
