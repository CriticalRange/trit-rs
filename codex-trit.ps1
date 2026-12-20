# Run Codex CLI against a local trit-serve (Responses API). Does not touch ~/.codex/config.toml.
#   .\codex-trit.ps1 "your task"              # one-shot (codex exec), server must already be running
#   .\codex-trit.ps1 -serve "your task"       # start trit-serve first, stop it afterwards
# Server flags that matter for Codex: --ctx 32768 (its prompt alone is ~8k tokens) and --max-tokens 2048.
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$prompt,
    [switch]$serve,
    [string]$model = "models\gemma-4-e2b-qat-mobile.trit",
    [int]$port = 8080,
    [string]$key = "local-test",
    [string]$sandbox = "workspace-write"
)
$root = $PSScriptRoot
$cx = (Get-ChildItem "C:\Program Files\WindowsApps\OpenAI.Codex_*\app\resources\codex.exe" | Sort-Object FullName | Select-Object -Last 1).FullName
$name = [IO.Path]::GetFileNameWithoutExtension($model)
$srv = $null
if ($serve) {
    $env:TRIT_API_KEY = $key
    $srv = Start-Process $(foreach ($d in "build\release", "build\trit-gpu\release") { if (Test-Path "$root\$d\trit-serve.exe") { "$root\$d\trit-serve.exe"; break } }) -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -ArgumentList '--model', "$root\$model", '--ctx', '32768', '--max-tokens', '2048', '--port', $port `
        -RedirectStandardError "$root\runs\serve_codex.err" -RedirectStandardOutput "$root\runs\serve_codex.out"
    Start-Sleep 20
}
# CODEX_HOME must be outside %TEMP%; a separate one keeps this run away from your real Codex config and login
$env:CODEX_HOME = "$root\runs\codex_trit_home"
New-Item -ItemType Directory -Force $env:CODEX_HOME | Out-Null
$env:TRIT_KEY = $key
try {
    & $cx exec --skip-git-repo-check -s $sandbox -c 'approval_policy="never"' `
        -c 'model_provider="trit"' -c "model=`"$name`"" -c 'model_context_window=32768' `
        -c 'model_providers.trit.name="Trit"' -c "model_providers.trit.base_url=`"http://127.0.0.1:$port/v1`"" `
        -c 'model_providers.trit.env_key="TRIT_KEY"' -c 'model_providers.trit.wire_api="responses"' $prompt
} finally {
    if ($srv) { Stop-Process -Id $srv.Id -Force }
}
