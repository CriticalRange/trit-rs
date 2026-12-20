# Run one or more .trit models over tests\chat_prompts.json, auto-score the checkable prompts, and log answers + tok/s.
#   .\tools\compare_trit.ps1 -models C:\path\a.trit,C:\path\b.trit
#   .\tools\compare_trit.ps1 -models a.trit -group v2 -n 200           # only the harder prompts
#   .\tools\compare_trit.ps1 -models a.trit -limit 3                   # quick smoke run
# Writes runs\compare_<timestamp>.md (readable) and .json (data). Models are run back to back per prompt (fair thermals).
param(
    [Parameter(Mandatory = $true)][string[]]$models,
    [string]$prompts = "",
    [ValidateSet("all", "v1", "v2")][string]$group = "all",
    [int]$n = 200,
    [int]$limit = 0,
    [string]$backend = ""
)
$root = Split-Path -Parent $PSScriptRoot
if (-not $prompts) { $prompts = Join-Path $root "tests\chat_prompts.json" }
$set = (Get-Content -LiteralPath $prompts -Raw -Encoding UTF8 | ConvertFrom-Json).prompts
if ($group -ne "all") { $set = @($set | Where-Object { $_.group -eq $group }) }
if ($limit -gt 0) { $set = @($set | Select-Object -First $limit) }
foreach ($m in $models) { if (-not (Test-Path -LiteralPath $m)) { throw "model not found: $m" } }

$noise = 'NativeCommandError|CategoryInfo|FullyQualifiedErrorId|trit-gpu.exe :|^At .*trit\.ps1|^\+|^\[load\]|^\[backend\]|^\[cuda\]|^\[perf\]|gemma4 \d+ layers|^ ?/ E \d|_0 262144|^\d+\.\.\d+|^\s*$|^> '
function Invoke-Trit($model, $text) {
    $a = @{ prompt = $text; model = $model; n = $n }
    if ($backend) { $a.backend = $backend }
    Push-Location $root
    try { $o = & .\trit.ps1 @a 2>&1 | ForEach-Object { "$_" } } finally { Pop-Location }
    $perf = $o | Where-Object { $_ -match '^\[perf\]' } | Select-Object -Last 1
    $gen = $null
    if ($perf -match 'gen (\d+) tok in ([\d.]+)s = ([\d.]+) tok/s') { $gen = [double]::Parse($matches[3], [Globalization.CultureInfo]::InvariantCulture) }
    $ans = (($o | Where-Object { $_ -notmatch $noise }) -join "`n").Trim()
    [pscustomobject]@{ answer = $ans; tps = $gen }
}
function Test-Answer($p, $ans) {
    if ($p.PSObject.Properties.Name -contains "expect") { return [bool]($ans -match "(?is)$($p.expect)") }
    if ($p.PSObject.Properties.Name -contains "lines") { return (@($ans -split "`n" | Where-Object { $_.Trim() }).Count -eq [int]$p.lines) }
    return $null
}

$results = @()
foreach ($p in $set) {
    foreach ($m in $models) {
        $r = Invoke-Trit $m $p.text
        $ok = if ($null -eq $r.tps) { $null } else { Test-Answer $p $r.answer }   # no [perf] line = the run itself failed
        $results += [pscustomobject]@{ prompt = $p.id; group = $p.group; model = (Split-Path -Leaf $m); pass = $ok; tps = $r.tps; answer = $r.answer; text = $p.text }
        $mark = if ($null -eq $r.tps) { "ERROR" } elseif ($null -eq $ok) { "  -  " } elseif ($ok) { " PASS" } else { " FAIL" }
        "{0,-12} {1,-34} {2} {3,5:N1} tok/s" -f $p.id, (Split-Path -Leaf $m), $mark, $r.tps
    }
}

"`n=== summary (auto-scored prompts only) ==="
foreach ($m in $models) {
    $leaf = Split-Path -Leaf $m
    $mine = @($results | Where-Object { $_.model -eq $leaf })
    $scored = @($mine | Where-Object { $null -ne $_.pass })
    $pass = @($scored | Where-Object { $_.pass }).Count
    $t = @($mine | Where-Object { $_.tps } | ForEach-Object { $_.tps } | Sort-Object)
    $med = if ($t.Count) { $t[[int][math]::Floor(($t.Count - 1) / 2)] } else { 0 }
    "{0,-34} {1}/{2} passed   median {3:N1} tok/s" -f $leaf, $pass, $scored.Count, $med
}

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$outDir = Join-Path $root "runs"
if (-not (Test-Path $outDir)) { New-Item -ItemType Directory -Path $outDir | Out-Null }
$results | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $outDir "compare_$stamp.json") -Encoding UTF8
$md = @("# compare_$stamp", "")
foreach ($p in $set) {
    $md += "## $($p.id) ($($p.group)): $($p.text)"
    foreach ($r in ($results | Where-Object { $_.prompt -eq $p.id })) {
        $md += "**$($r.model)** pass=$($r.pass) tps=$($r.tps)"; $md += '```'; $md += $r.answer; $md += '```'
    }
}
$md | Set-Content -LiteralPath (Join-Path $outDir "compare_$stamp.md") -Encoding UTF8
"`nlogged: runs\compare_$stamp.md / .json"
