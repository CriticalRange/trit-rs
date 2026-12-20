# One-time setup for Windows: checks the tools, fetches NVIDIA's runtime compiler, builds the program.
# Run it by double-clicking setup.bat.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
Set-Location $PSScriptRoot

# 1) Rust and the Microsoft C++ build tools (needed to compile)
$env:Path += ";$env:USERPROFILE\.cargo\bin"
$missing = @()
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    $missing += "Rust:`n    winget install Rustlang.Rustup"
}
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$msvc = (Test-Path $vswhere) -and (& $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
if (-not $msvc) {
    $missing += "Microsoft C++ Build Tools (large download):`n    winget install Microsoft.VisualStudio.2022.BuildTools --override `"--passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended`""
}
if ($missing) {
    Write-Host "`nPlease install the following first (copy each command into PowerShell), then run setup again:`n" -ForegroundColor Yellow
    $missing | ForEach-Object { Write-Host "- $_`n" }
    exit 1
}

# 2) NVIDIA runtime compiler (only for NVIDIA GPUs), from NVIDIA's official package on pypi.org
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Write-Host "No NVIDIA GPU driver found: the program will run on the CPU only (much slower)." -ForegroundColor Yellow
} elseif (-not (Test-Path "nvrtc\nvrtc64_*.dll")) {
    Write-Host "Downloading NVIDIA's runtime compiler (NVRTC) ..."
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $meta = Invoke-RestMethod "https://pypi.org/pypi/nvidia-cuda-nvrtc-cu12/json"
    $file = $meta.urls | Where-Object { $_.filename -like "*win_amd64.whl" } | Select-Object -First 1
    if (-not $file) { throw "no Windows package found on pypi.org" }
    $tmp = Join-Path $env:TEMP "trit_nvrtc"
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force $tmp, "nvrtc" | Out-Null
    Invoke-WebRequest $file.url -OutFile "$tmp\nvrtc.zip" -UseBasicParsing
    if ((Get-FileHash "$tmp\nvrtc.zip" -Algorithm SHA256).Hash -ne $file.digests.sha256) { throw "download is damaged, run setup again" }
    Expand-Archive "$tmp\nvrtc.zip" "$tmp\x" -Force
    Copy-Item "$tmp\x\nvidia\cuda_nvrtc\bin\*.dll" "nvrtc\"
    Remove-Item $tmp -Recurse -Force
}

# 3) build
Write-Host "Building (the first time takes a few minutes) ..."
cargo build --release --manifest-path engine\trit-gpu\Cargo.toml --bin trit-gpu --bin trit-serve
if ($LASTEXITCODE -ne 0) { throw "build failed" }
New-Item -ItemType Directory -Force "models" | Out-Null
Write-Host "`nDone. Put your .trit file into the 'models' folder, then double-click chat.bat." -ForegroundColor Green
