#!/usr/bin/env pwsh
# qwen4_install.ps1 — Windows installer & disk probe for Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$Command = "download",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

$ErrorActionPreference = "Stop"

$Repo = "wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF"
$BaseRepo = "Qwen/Qwen4-35B-A3B"
$Gguf = "Qwen4-35B-A3B-1bit.gguf"
[int64]$GgufBytes = 12133591328
$Ple = "Qwen4-35B-A3B-ple-iq4nl128.engram4"
[int64]$PleBytes = 10560236576
$Vision = "Qwen4-35B-A3B-1bit.vision.gguf"
[int64]$VisionBytes = 893975008
$RsDir = "Qwen4-35B-A3B-1bit-restore-engine"

$Dir = Join-Path $env:USERPROFILE "youngai-qwen4"
$Endpoint = ""
$NoXet = $false

for ($i = 0; $i -lt $Rest.Count; $i++) {
    switch ($Rest[$i]) {
        "--dir" { $Dir = $Rest[++$i] }
        "--endpoint" { $Endpoint = $Rest[++$i] }
        "--no-xet" { $NoXet = $true }
        "--no-start" { }
        "--verify" { }
        "--no-cal" { }
        "--bare" { }
        "--host" { $null = $Rest[++$i] }
        "--port" { $null = $Rest[++$i] }
        "--pip-index" { $null = $Rest[++$i] }
        default { }
    }
}

$ModelDir = Join-Path $Dir "model"

function Get-FileSize64([string]$Path) {
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        return (Get-Item -LiteralPath $Path).Length
    }
    return [int64]0
}

function Get-IncompleteBytes([string]$Root) {
    if (-not (Test-Path -LiteralPath $Root)) { return [int64]0 }
    [int64]$sum = 0
    Get-ChildItem -LiteralPath $Root -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "*._____temp" -or $_.Name -like "*.tmp" -or $_.Name -like "*.incomplete" } |
        ForEach-Object { $sum += $_.Length }
    return $sum
}

function Invoke-Probe {
    Write-Output "repo $Repo"
    Write-Output "base $BaseRepo"
    $inc = Get-IncompleteBytes $ModelDir
    $gHave = Get-FileSize64 (Join-Path $ModelDir $Gguf)
    if ($gHave -ne $GgufBytes) { $gHave = Get-FileSize64 (Join-Path $ModelDir "$Gguf.partdownload") }
    $pHave = Get-FileSize64 (Join-Path $ModelDir $Ple)
    if ($pHave -ne $PleBytes) { $pHave = Get-FileSize64 (Join-Path $ModelDir "$Ple.partdownload") }
    $vHave = Get-FileSize64 (Join-Path $ModelDir $Vision)
    if ($vHave -ne $VisionBytes) { $vHave = Get-FileSize64 (Join-Path $ModelDir "$Vision.partdownload") }
    if ($inc -gt 0 -and $gHave -lt $GgufBytes) {
        $add = [Math]::Min($inc, $GgufBytes - $gHave)
        $gHave += $add; $inc -= $add
    }
    if ($inc -gt 0 -and $pHave -lt $PleBytes) {
        $add = [Math]::Min($inc, $PleBytes - $pHave)
        $pHave += $add; $inc -= $add
    }
    if ($inc -gt 0 -and $vHave -lt $VisionBytes) {
        $add = [Math]::Min($inc, $VisionBytes - $vHave)
        $vHave += $add; $inc -= $add
    }
    if ($gHave -gt $GgufBytes) { $gHave = $GgufBytes }
    if ($pHave -gt $PleBytes) { $pHave = $PleBytes }
    if ($vHave -gt $VisionBytes) { $vHave = $VisionBytes }
    Write-Output "gguf $Gguf $GgufBytes $gHave"
    Write-Output "engram $PleBytes $pHave"
    Write-Output "vision $Vision $VisionBytes $vHave"
    $rsPath = Join-Path $ModelDir $RsDir
    $scHave = if ((Test-Path -LiteralPath $rsPath) -and (Get-ChildItem -LiteralPath $rsPath -Filter "gr_L*.bin" -ErrorAction SilentlyContinue | Select-Object -First 1)) { 1 } else { 0 }
    Write-Output "sidecar restore $RsDir $scHave"
}

function Fetch-File([string]$RelPath, [string]$DestPath, [int64]$ExpectedBytes = 0) {
    if ($ExpectedBytes -gt 0 -and (Get-FileSize64 $DestPath) -eq $ExpectedBytes) { return }
    $parent = Split-Path -Parent $DestPath
    if ($parent -and -not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    $ep = if ($Endpoint) { $Endpoint.TrimEnd('/') } else { "https://huggingface.co" }
    $url = "$ep/$Repo/resolve/main/$RelPath"
    $tmp = "$DestPath.partdownload"
    if (Test-Path -LiteralPath $DestPath -PathType Leaf) { Remove-Item -LiteralPath $DestPath -Force }
    if ($ExpectedBytes -gt 0 -and (Test-Path -LiteralPath $tmp -PathType Leaf)) {
        $cur = Get-FileSize64 $tmp
        if ($cur -gt $ExpectedBytes) { Remove-Item -LiteralPath $tmp -Force }
        elseif ($cur -eq $ExpectedBytes) { Move-Item -LiteralPath $tmp -Destination $DestPath -Force; return }
    }
    $curl = Get-Command "curl.exe" -ErrorAction SilentlyContinue
    if ($curl) {
        & curl.exe -fL --retry 5 --retry-delay 2 -C - -o $tmp $url
        if ($LASTEXITCODE -ne 0) { throw "Failed to download $RelPath (curl exit $LASTEXITCODE)" }
    } else {
        Invoke-WebRequest -Uri $url -OutFile $tmp -UseBasicParsing
    }
    Move-Item -LiteralPath $tmp -Destination $DestPath -Force
}

function Verify-Sha([string]$SumFile, [string]$RelPath, [string]$FilePath) {
    if (-not (Test-Path -LiteralPath $SumFile)) { return }
    $want = $null
    foreach ($line in Get-Content -LiteralPath $SumFile) {
        if ($line -match '^([0-9a-fA-F]{64})\s+\*?\.?/?(.+)$') {
            if ($Matches[2].Trim() -eq $RelPath) { $want = $Matches[1].ToLowerInvariant(); break }
        }
    }
    if (-not $want) { return }
    $got = (Get-FileHash -LiteralPath $FilePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($got -ne $want) { throw "SHA-256 mismatch for $RelPath (got $got, expected $want)" }
}

function Invoke-Download {
    New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
    if ($Endpoint) {
        $env:HF_ENDPOINT = $Endpoint
        if ($Endpoint.TrimEnd('/') -ne "https://huggingface.co" -and -not $NoXet) { $env:HF_HUB_DISABLE_XET = "1" }
    }
    if ($NoXet) { $env:HF_HUB_DISABLE_XET = "1" }
    $env:PYTHONUNBUFFERED = "1"
    $env:HF_HUB_DISABLE_PROGRESS_BARS = "0"
    $env:TQDM_POSITION = "-1"
    $env:TQDM_MININTERVAL = "2"
    $hfCmd = Get-Command "hf" -ErrorAction SilentlyContinue
    if ($hfCmd) {
        & $hfCmd.Source download $Repo --local-dir $ModelDir --exclude "bin/*" "metal/*" $Gguf $Ple $Vision
        if ($LASTEXITCODE -ne 0) { throw "hf download failed ($LASTEXITCODE)" }
        Fetch-File $Gguf (Join-Path $ModelDir $Gguf) $GgufBytes
        Fetch-File $Ple (Join-Path $ModelDir $Ple) $PleBytes
        Fetch-File $Vision (Join-Path $ModelDir $Vision) $VisionBytes
        return
    }
    $sumFile = Join-Path $ModelDir "SHA256SUMS"
    Fetch-File "SHA256SUMS" $sumFile
    foreach ($line in Get-Content -LiteralPath $sumFile) {
        if ($line -match '^[0-9a-fA-F]{64}\s+\*?\.?/?(.+)$') {
            $rel = $Matches[1].Trim()
            if ($rel -like "bin/*" -or $rel -like "metal/*") { continue }
            $dst = Join-Path $ModelDir ($rel -replace '/', '\')
            if (Test-Path -LiteralPath $dst) {
                try { Verify-Sha $sumFile $rel $dst; continue } catch { }
            }
            Fetch-File $rel $dst
            Verify-Sha $sumFile $rel $dst
        }
    }
}

switch ($Command) {
    "probe"    { Invoke-Probe }
    "download" { Invoke-Download }
    "install"  { Invoke-Download }
    default    { throw "Unsupported command on Windows: $Command (use probe or download)" }
}
