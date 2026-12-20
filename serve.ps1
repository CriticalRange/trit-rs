# OpenAI-compatible API server (details in README.md).
#   .\serve.ps1 models\model.trit                       # http://127.0.0.1:8080/v1, prints a random API key
#   $env:TRIT_API_KEY = "..."; .\serve.ps1 models\model.trit -port 9000
#   .\serve.ps1 models\model.trit -listen 0.0.0.0       # reachable from your network: plain HTTP, unencrypted
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$model,
    [string]$listen = "127.0.0.1",
    [int]$port = 8080,
    [Parameter(ValueFromRemainingArguments = $true)]$rest
)
$exe = Join-Path $PSScriptRoot "build/release/trit-serve.exe"
if (-not (Test-Path -LiteralPath $exe)) { Write-Error "run setup.bat first"; exit 2 }
& $exe --model $model --host $listen --port $port @rest
