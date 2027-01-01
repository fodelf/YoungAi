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
$MsRepo = "wuwuwenzhou/Qwen4-35B-A3B-1bit-VQ-GGUF"
$script:UseMs = $false
$BaseRepo = "Qwen/Qwen4-35B-A3B"
$Gguf = "Qwen4-35B-A3B-1bit.gguf"
$GgufRemote = "v2-base/Qwen4-35B-A3B-1bit.gguf"
[int64]$GgufBytes = 12133591328
$GgufSha256 = "123f00b6b20009cdc409c9d116990f062f4010e6178ca0da4086f2e66591c337"
$Q4rs = "Qwen4-35B-A3B-1bit-restore.q4rs.bin"
$Q4rsRemote = "v2-base/Qwen4-35B-A3B-1bit-q4rs-v31.q4rs.bin"
[int64]$Q4rsBytes = 38307816
$Q4rsSha256 = "c09291183e0b9001638f5137e9ba3e98c3fe21fa4a0b7d1453c37a12592e4a0c"
$Ple = "Qwen4-35B-A3B-ple-iq4nl128.engram4"
[int64]$PleBytes = 10560236576
$Vision = "Qwen4-35B-A3B-1bit.vision.gguf"
[int64]$VisionBytes = 893975008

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
    $q4rsPath = Join-Path $ModelDir $Q4rs
    $scHave = if ((Get-FileSize64 $q4rsPath) -eq $Q4rsBytes) { 1 } else { 0 }
    Write-Output "sidecar restore $Q4rs $scHave"
}

function Test-CnIp {
    try {
        $r = Invoke-WebRequest -Uri "https://myip.ipip.net" -TimeoutSec 3 -UseBasicParsing
        if ($r.Content -match "来自于：") {
            return ($r.Content -match "来自于：中国" -and $r.Content -notmatch "香港|澳门|台湾")
        }
    } catch { }
    try {
        $r = Invoke-WebRequest -Uri "https://www.cloudflare.com/cdn-cgi/trace" -TimeoutSec 3 -UseBasicParsing
        if ($r.Content -match "(?m)^loc=([A-Z]{2})\r?$") { return ($Matches[1] -eq "CN") }
    } catch { }
    try {
        $r = Invoke-WebRequest -Uri "https://ipinfo.io/country" -TimeoutSec 3 -UseBasicParsing
        $cc = $r.Content.Trim()
        if ($cc.Length -eq 2) { return ($cc -eq "CN") }
    } catch { }
    try {
        $null = Invoke-WebRequest -Uri "https://huggingface.co/api/models/$Repo" -TimeoutSec 4 -UseBasicParsing
        return $false
    } catch {
        try {
            $null = Invoke-WebRequest -Uri "https://modelscope.cn/api/v1/models/$MsRepo" -TimeoutSec 6 -UseBasicParsing
            return $true
        } catch { return $false }
    }
}

function Resolve-Source {
    if (-not [string]::IsNullOrWhiteSpace($Endpoint)) {
        if ($Endpoint -like "*modelscope.cn*") { $script:UseMs = $true; $script:Endpoint = "https://modelscope.cn" }
        else { $script:UseMs = $false }
        return
    }
    if (Test-CnIp) {
        try {
            $null = Invoke-WebRequest -Uri "https://modelscope.cn/api/v1/models/$MsRepo" -TimeoutSec 8 -UseBasicParsing
            $script:UseMs = $true; $script:Endpoint = "https://modelscope.cn"
            Write-Host "[youngai] China IP detected, using ModelScope ($MsRepo)"
            return
        } catch { }
    }
    try {
        $null = Invoke-WebRequest -Uri "https://huggingface.co/api/models/$Repo" -TimeoutSec 6 -UseBasicParsing
        $script:UseMs = $false; $script:Endpoint = "https://huggingface.co"
        return
    } catch { }
    try {
        $null = Invoke-WebRequest -Uri "https://modelscope.cn/api/v1/models/$MsRepo" -TimeoutSec 8 -UseBasicParsing
        $script:UseMs = $true; $script:Endpoint = "https://modelscope.cn"
        Write-Host "[youngai] huggingface.co unreachable, switching to ModelScope ($MsRepo)"
        return
    } catch { }
    $script:UseMs = $false; $script:Endpoint = "https://hf-mirror.com"
}

function Fetch-File([string]$RelPath, [string]$DestPath, [int64]$ExpectedBytes = 0) {
    if ($ExpectedBytes -gt 0 -and (Get-FileSize64 $DestPath) -eq $ExpectedBytes) { return }
    $parent = Split-Path -Parent $DestPath
    if ($parent -and -not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    $ep = if ($script:Endpoint) { $script:Endpoint.TrimEnd('/') } else { "https://huggingface.co" }
    $url = if ($script:UseMs) { "$ep/models/$MsRepo/resolve/master/$RelPath" } else { "$ep/$Repo/resolve/main/$RelPath" }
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
        if ($LASTEXITCODE -eq 33) {
            if (Test-Path -LiteralPath $tmp -PathType Leaf) { Remove-Item -LiteralPath $tmp -Force }
            & curl.exe -fL --retry 5 --retry-delay 2 -o $tmp $url
        }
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

function Ensure-Gate1Base {
    $ggufPath = Join-Path $ModelDir $Gguf
    $stampPath = Join-Path $ModelDir ".gguf_v2.sha256"
    if ((Get-FileSize64 $ggufPath) -eq $GgufBytes) {
        if ((Test-Path -LiteralPath $stampPath -PathType Leaf) -and ((Get-Content -LiteralPath $stampPath -Raw).Trim() -eq $GgufSha256)) {
            return
        }
        $got = (Get-FileHash -LiteralPath $ggufPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($got -eq $GgufSha256) {
            Set-Content -LiteralPath $stampPath -Value $GgufSha256 -NoNewline
            return
        }
        Remove-Item -LiteralPath $ggufPath -Force
        if (Test-Path -LiteralPath $stampPath) { Remove-Item -LiteralPath $stampPath -Force }
    }
    Fetch-File $GgufRemote $ggufPath $GgufBytes
    Set-Content -LiteralPath $stampPath -Value $GgufSha256 -NoNewline
}

function Ensure-Q4rsSidecar {
    $q4rsPath = Join-Path $ModelDir $Q4rs
    if ((Get-FileSize64 $q4rsPath) -eq $Q4rsBytes) {
        $got = (Get-FileHash -LiteralPath $q4rsPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($got -eq $Q4rsSha256) { return }
        Remove-Item -LiteralPath $q4rsPath -Force
    }
    Fetch-File $Q4rsRemote $q4rsPath $Q4rsBytes
    $got = (Get-FileHash -LiteralPath $q4rsPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($got -ne $Q4rsSha256) { throw "SHA-256 mismatch for $Q4rs (got $got, expected $Q4rsSha256)" }
}

function Invoke-Download {
    New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
    Resolve-Source
    if ($script:UseMs) {
        $tree = Invoke-RestMethod -Uri "https://modelscope.cn/api/v1/models/$MsRepo/repo/files?Revision=master&Recursive=True" -TimeoutSec 20
        foreach ($f in $tree.Data.Files) {
            if ($f.Type -eq "tree") { continue }
            $rel = [string]$f.Path
            if (-not $rel -or $rel -like "bin/*" -or $rel -like "metal/*" -or $rel -like "v2-base/*" -or $rel -like "Qwen4-35B-A3B-1bit-restore-engine/*" -or $rel -like "Qwen4-35B-A3B-1bit-posttrain-cal/*") { continue }
            if ($rel -eq $Gguf -or $rel -eq $Ple -or $rel -eq $Vision) { continue }
            $dst = Join-Path $ModelDir ($rel -replace '/', '\')
            if ((Get-FileSize64 $dst) -eq [int64]$f.Size -and [int64]$f.Size -gt 0) { continue }
            Fetch-File $rel $dst ([int64]$f.Size)
        }
        Ensure-Gate1Base
        Ensure-Q4rsSidecar
        Fetch-File $Ple (Join-Path $ModelDir $Ple) $PleBytes
        Fetch-File $Vision (Join-Path $ModelDir $Vision) $VisionBytes
        return
    }
    if ($script:Endpoint) {
        $env:HF_ENDPOINT = $script:Endpoint
        if ($script:Endpoint.TrimEnd('/') -ne "https://huggingface.co" -and -not $NoXet) { $env:HF_HUB_DISABLE_XET = "1" }
    }
    if ($NoXet) { $env:HF_HUB_DISABLE_XET = "1" }
    $env:PYTHONUNBUFFERED = "1"
    $env:HF_HUB_DISABLE_PROGRESS_BARS = "0"
    $env:TQDM_POSITION = "-1"
    $env:TQDM_MININTERVAL = "2"
    $hfCmd = Get-Command "hf" -ErrorAction SilentlyContinue
    if ($hfCmd) {
        & $hfCmd.Source download $Repo --local-dir $ModelDir --exclude "bin/*" "metal/*" "v2-base/*" "Qwen4-35B-A3B-1bit-restore-engine/*" "Qwen4-35B-A3B-1bit-posttrain-cal/*" $Gguf $Ple $Vision
        if ($LASTEXITCODE -ne 0) { throw "hf download failed ($LASTEXITCODE)" }
        Ensure-Gate1Base
        Ensure-Q4rsSidecar
        Fetch-File $Ple (Join-Path $ModelDir $Ple) $PleBytes
        Fetch-File $Vision (Join-Path $ModelDir $Vision) $VisionBytes
        return
    }
    $ep = if ($script:Endpoint) { $script:Endpoint.TrimEnd('/') } else { "https://huggingface.co" }
    $tree = Invoke-RestMethod -Uri "$ep/api/models/$Repo/tree/main?recursive=true" -TimeoutSec 20
    foreach ($f in $tree) {
        if ($f.type -ne "file") { continue }
        $rel = [string]$f.path
        if (-not $rel -or $rel -like "bin/*" -or $rel -like "metal/*" -or $rel -like "v2-base/*" -or $rel -like "Qwen4-35B-A3B-1bit-restore-engine/*" -or $rel -like "Qwen4-35B-A3B-1bit-posttrain-cal/*") { continue }
        if ($rel -eq $Gguf -or $rel -eq $Ple -or $rel -eq $Vision) { continue }
        $dst = Join-Path $ModelDir ($rel -replace '/', '\')
        if ((Get-FileSize64 $dst) -eq [int64]$f.size -and [int64]$f.size -gt 0) { continue }
        Fetch-File $rel $dst ([int64]$f.size)
    }
    Ensure-Gate1Base
    Ensure-Q4rsSidecar
    Fetch-File $Ple (Join-Path $ModelDir $Ple) $PleBytes
    Fetch-File $Vision (Join-Path $ModelDir $Vision) $VisionBytes
}

switch ($Command) {
    "probe"    { Invoke-Probe }
    "download" { Invoke-Download }
    "install"  { Invoke-Download }
    default    { throw "Unsupported command on Windows: $Command (use probe or download)" }
}
