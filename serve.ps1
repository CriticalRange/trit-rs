# OpenAI-compatible API server for a Gemma .trit model (details: engine/trit-gpu/README.md, "API server").
#   .\serve.ps1 path\to\model.trit                        # http://127.0.0.1:8080/v1, prints a random API key
#   $env:TRIT_API_KEY = "..."; .\serve.ps1 model.trit -port 9000
#   .\serve.ps1 model.trit -listen 0.0.0.0                 # reachable from the LAN: plain HTTP, unencrypted
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$model,
    [string]$listen = "127.0.0.1",
    [int]$port = 8080,
    [Parameter(ValueFromRemainingArguments = $true)]$rest
)
# the program is built to build\release (setup.bat) or, for development, to build\trit-gpu\release
function Find-Bin($name) {
    foreach ($d in "build/release", "build/trit-gpu/release") {
        $p = Join-Path $PSScriptRoot "$d/$name"
        if (Test-Path -LiteralPath $p) { return $p }
    }
    return $null
}
$exe = Find-Bin "trit-serve.exe"
if (-not $exe) { Write-Error "run setup.bat first (or: cargo build --release --manifest-path engine/trit-gpu/Cargo.toml)"; exit 2 }
& $exe --model $model --host $listen --port $port @rest
