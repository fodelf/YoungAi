#!/usr/bin/env pwsh
# hf_install.ps1 — Windows installer & disk probe for DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$Command = "download",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

$ErrorActionPreference = "Stop"

$Repo = "wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF"
$MsRepo = "wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF"
$script:UseMs = $false
$BaseRepo = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
$Gguf = "DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative.gguf"
[int64]$GgufBytes = 113556639424
$NPart = 40
[int64]$PartBase = 2838915985
[int64]$PartExtra = 24

$Vision = "DeepSeek-V4.1-Flash-1214.vision.gguf"
[int64]$VisionBytes = 971066016

$EngramNPart = 20
$EngramFiles = @("engram_0.engram4", "engram_1.engram4")
[int64[]]$EngramBytes = @(55296888224, 55298402240)
[int64[]]$EngramPartBase = @(2764844352, 2764920096)
[int64[]]$EngramPartExtra = @(8, 2)
[int64]$EngramRowBytes = 144
[int64]$EngramHdrBytes = 32

$Shards = @("model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors")
[int64[]]$ShardBytes = @(101535150936, 101537926640)

$SidecarMap = @{
    "restore" = "DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative-grrb-restore_fit_n15360-engine"
    "none"    = ""
}
$Posttrain = "posttrain-restore-20261215"
$PosttrainCal = "posttrain-cal-20261215"

$Dir = Join-Path $env:USERPROFILE "youngai-deepseek-v41"
$EngramSrc = ""
$Endpoint = $env:HF_ENDPOINT
$NoXet = $false
$Domain = "restore"
$DomainSet = $false
$WithPt = $true
$WithPtSet = $false
$WithCal = $true
$Bare = $false

for ($i = 0; $i -lt $Rest.Count; $i++) {
    switch ($Rest[$i]) {
        "--dir" { $Dir = $Rest[++$i] }
        "--engram-dir" { $EngramSrc = $Rest[++$i] }
        "--endpoint" { $Endpoint = $Rest[++$i] }
        "--domain" { $Domain = $Rest[++$i]; $DomainSet = $true }
        "--posttrain" { $WithPt = $true; $WithPtSet = $true }
        "--no-posttrain" { $WithPt = $false; $WithPtSet = $true }
        "--no-cal" { $WithCal = $false }
        "--no-xet" { $NoXet = $true }
        "--bare" { $Bare = $true }
        "--no-start" { }
        "--verify" { }
        "--host" { $null = $Rest[++$i] }
        "--port" { $null = $Rest[++$i] }
        "--pip-index" { $null = $Rest[++$i] }
        default { }
    }
}

if ($Bare) { $Domain = "none"; $WithPt = $false; $WithCal = $false }
if ($WithPt -and -not $DomainSet) { $Domain = "restore" }
if (-not $SidecarMap.ContainsKey($Domain)) { throw "unknown --domain '$Domain'" }
$Sidecar = $SidecarMap[$Domain]

$ModelDir = Join-Path $Dir "model"
$EngramDir = Join-Path $Dir "deepseek-engram"

function Get-FileSize64([string]$Path) {
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        return (Get-Item -LiteralPath $Path).Length
    }
    return [int64]0
}

function Get-PartsLen([int]$k) {
    $extra = if ($k -lt $PartExtra) { $k } else { [int]$PartExtra }
    return [int64]$k * $PartBase + $extra
}

function Get-EngramPartsLen([int]$idx, [int]$k) {
    if ($k -le 0) { return [int64]0 }
    $rem = [int]$EngramPartExtra[$idx]
    $extra = if ($k -lt $rem) { $k } else { $rem }
    return $EngramHdrBytes + [int64]$k * $EngramPartBase[$idx] + [int64]$extra * $EngramRowBytes
}

function Get-IncompleteBytes([string]$Root) {
    if (-not (Test-Path -LiteralPath $Root)) { return [int64]0 }
    [int64]$sum = 0
    Get-ChildItem -LiteralPath $Root -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "*._____temp" -or $_.Name -like "*.tmp" -or $_.Name -like "*.incomplete" -or $_.Name -like "*.partdownload" } |
        ForEach-Object { $sum += $_.Length }
    return $sum
}

function Invoke-Probe {
    Write-Output "repo $Repo"
    Write-Output "base $BaseRepo"
    Write-Output "shards $($Shards -join ' ')"
    [int64]$have = 0
    $ggufPath = Join-Path $ModelDir $Gguf
    if ((Get-FileSize64 $ggufPath) -eq $GgufBytes) {
        $have = $GgufBytes
    } else {
        $progPath = Join-Path $ModelDir ".merge-progress"
        $k = 0
        if (Test-Path -LiteralPath $progPath) { [int]::TryParse((Get-Content -LiteralPath $progPath -Raw).Trim(), [ref]$k) | Out-Null }
        $nextPart = "{0}.part{1:D2}-of-{2}" -f $Gguf, ($k + 1), $NPart
        $have = (Get-PartsLen $k) + (Get-FileSize64 (Join-Path $ModelDir $nextPart)) + (Get-IncompleteBytes $ModelDir)
    }
    Write-Output "gguf $Gguf $GgufBytes $have"

    $eTotal = $EngramBytes[0] + $EngramBytes[1]
    if (((Get-FileSize64 (Join-Path $EngramDir $Shards[0])) -eq $ShardBytes[0]) -and ((Get-FileSize64 (Join-Path $EngramDir $Shards[1])) -eq $ShardBytes[1])) {
        $sTot = $ShardBytes[0] + $ShardBytes[1]
        Write-Output "engram $sTot $sTot"
    } elseif (((Get-FileSize64 (Join-Path $EngramDir $EngramFiles[0])) -eq $EngramBytes[0]) -and ((Get-FileSize64 (Join-Path $EngramDir $EngramFiles[1])) -eq $EngramBytes[1])) {
        Write-Output "engram $eTotal $eTotal"
    } else {
        [int64]$ehave = Get-IncompleteBytes $EngramDir
        for ($idx = 0; $idx -lt 2; $idx++) {
            $ef = $EngramFiles[$idx]
            if ((Get-FileSize64 (Join-Path $EngramDir $ef)) -eq $EngramBytes[$idx]) {
                $ehave += $EngramBytes[$idx]
            } else {
                $progPath = Join-Path $EngramDir ".merge-progress-$idx"
                $k = 0
                if (Test-Path -LiteralPath $progPath) { [int]::TryParse((Get-Content -LiteralPath $progPath -Raw).Trim(), [ref]$k) | Out-Null }
                $ep = "{0}.part{1:D2}-of-{2}" -f $ef, ($k + 1), $EngramNPart
                $ehave += (Get-EngramPartsLen $idx $k) + (Get-FileSize64 (Join-Path $EngramDir $ep))
            }
        }
        Write-Output "engram $eTotal $ehave"
    }

    foreach ($d in @("restore")) {
        $sc = $SidecarMap[$d]
        $man = Join-Path (Join-Path $ModelDir $sc) "manifest.txt"
        $has = if ((Test-Path -LiteralPath $man) -and (Get-FileSize64 $man) -gt 0) { 1 } else { 0 }
        Write-Output "sidecar $d $sc $has"
    }
}

function Say([string]$Msg) {
    $ts = Get-Date -Format "HH:mm:ss"
    Write-Host "[youngai $ts] $Msg"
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

function Resolve-Endpoint {
    if (-not [string]::IsNullOrWhiteSpace($script:Endpoint)) {
        $script:Endpoint = $script:Endpoint.TrimEnd('/')
        $script:UseMs = ($script:Endpoint -like "*modelscope.cn*")
        return $script:Endpoint
    }
    if (Test-CnIp) {
        try {
            $null = Invoke-WebRequest -Uri "https://modelscope.cn/api/v1/models/$MsRepo" -TimeoutSec 8 -UseBasicParsing
            $script:UseMs = $true; $script:Endpoint = "https://modelscope.cn"
            Say "China IP detected, using ModelScope ($MsRepo)"
            return $script:Endpoint
        } catch { }
    }
    try {
        $null = Invoke-WebRequest -Uri "https://huggingface.co/api/models/$Repo" -TimeoutSec 6 -UseBasicParsing
        $script:UseMs = $false; $script:Endpoint = "https://huggingface.co"
        return $script:Endpoint
    } catch { }
    try {
        $null = Invoke-WebRequest -Uri "https://modelscope.cn/api/v1/models/$MsRepo" -TimeoutSec 8 -UseBasicParsing
        $script:UseMs = $true; $script:Endpoint = "https://modelscope.cn"
        Say "huggingface.co unreachable, switching to ModelScope ($MsRepo)"
        return $script:Endpoint
    } catch { }
    $script:UseMs = $false; $script:Endpoint = "https://hf-mirror.com"
    Say "huggingface.co unreachable, auto-switching to https://hf-mirror.com"
    return $script:Endpoint
}

function Fetch-File([string]$RelPath, [string]$DestPath) {
    $parent = Split-Path -Parent $DestPath
    if ($parent -and -not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    $ep = Resolve-Endpoint
    $url = if ($script:UseMs) { "$ep/models/$MsRepo/resolve/master/$RelPath" } else { "$ep/$Repo/resolve/main/$RelPath" }
    $tmp = "$DestPath.partdownload"
    if (Test-Path -LiteralPath $DestPath -PathType Leaf) { Remove-Item -LiteralPath $DestPath -Force }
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

function Append-File([string]$PartPath, [string]$OutPath) {
    $inFs = [System.IO.File]::OpenRead($PartPath)
    $outFs = [System.IO.File]::Open($OutPath, [System.IO.FileMode]::Append, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
    try {
        $buf = New-Object byte[] (4 * 1024 * 1024)
        while (($n = $inFs.Read($buf, 0, $buf.Length)) -gt 0) { $outFs.Write($buf, 0, $n) }
    } finally {
        $outFs.Dispose()
        $inFs.Dispose()
    }
}

function Set-FileLen([string]$Path, [int64]$Len) {
    $fs = [System.IO.File]::Open($Path, [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::Write)
    try { $fs.SetLength($Len) } finally { $fs.Dispose() }
}

function Invoke-Download {
    New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
    New-Item -ItemType Directory -Force -Path $EngramDir | Out-Null

    $ep = Resolve-Endpoint
    $env:HF_ENDPOINT = $ep
    if ($NoXet -or $ep -ne "https://huggingface.co") { $env:HF_HUB_DISABLE_XET = "1" }
    $env:PYTHONUNBUFFERED = "1"
    $env:HF_HUB_DISABLE_PROGRESS_BARS = "0"
    $env:TQDM_POSITION = "-1"
    $env:TQDM_MININTERVAL = "2"
    $hfCmd = Get-Command "hf" -ErrorAction SilentlyContinue
    Say "downloading metadata, vision sidecar, and Stage A/B/cal overlays -> $ModelDir"
    Fetch-File "SHA256SUMS" (Join-Path $ModelDir "SHA256SUMS")

    if ($hfCmd -and -not $script:UseMs) {
        & $hfCmd.Source download $Repo --local-dir $ModelDir --exclude "*.part*-of-*" "bin/*" "metal/*"
        if ($LASTEXITCODE -ne 0) { throw "hf download failed ($LASTEXITCODE)" }
    } elseif ($script:UseMs) {
        $tree = Invoke-RestMethod -Uri "https://modelscope.cn/api/v1/models/$MsRepo/repo/files?Revision=master&Recursive=True" -TimeoutSec 20
        foreach ($f in $tree.Data.Files) {
            if ($f.Type -eq "tree") { continue }
            $rel = [string]$f.Path
            if (-not $rel -or $rel -like "*.part*-of-*" -or $rel -like "bin/*" -or $rel -like "metal/*") { continue }
            $dst = Join-Path $ModelDir ($rel -replace '/', '\')
            if ((Get-FileSize64 $dst) -eq [int64]$f.Size -and [int64]$f.Size -gt 0) { continue }
            Fetch-File $rel $dst
        }
    } else {
        foreach ($line in Get-Content -LiteralPath (Join-Path $ModelDir "SHA256SUMS")) {
            if ($line -match '^[0-9a-fA-F]{64}\s+\*?\.?/?(.+)$') {
                $rel = $Matches[1].Trim()
                if ($rel -like "*.part*-of-*" -or $rel -like "bin/*" -or $rel -like "metal/*") { continue }
                $dst = Join-Path $ModelDir ($rel -replace '/', '\')
                if (Test-Path -LiteralPath $dst) {
                    try { Verify-Sha (Join-Path $ModelDir "SHA256SUMS") $rel $dst; continue } catch { }
                }
                Say "fetching $rel"
                Fetch-File $rel $dst
                Verify-Sha (Join-Path $ModelDir "SHA256SUMS") $rel $dst
            }
        }
    }

    $ggufPath = Join-Path $ModelDir $Gguf
    if ((Get-FileSize64 $ggufPath) -ne $GgufBytes) {
        $mergeOut = "$ggufPath.merging"
        $progPath = Join-Path $ModelDir ".merge-progress"
        $k = 0
        if (Test-Path -LiteralPath $progPath) { [int]::TryParse((Get-Content -LiteralPath $progPath -Raw).Trim(), [ref]$k) | Out-Null }
        $expectLen = Get-PartsLen $k
        if (Test-Path -LiteralPath $mergeOut) {
            if ((Get-FileSize64 $mergeOut) -lt $expectLen) { throw "$mergeOut shorter than $k parts" }
            Set-FileLen $mergeOut $expectLen
        }
        for ($i = $k + 1; $i -le $NPart; $i++) {
            $pName = "{0}.part{1:D2}-of-{2}" -f $Gguf, $i, $NPart
            $pPath = Join-Path $ModelDir $pName
            Say "base GGUF part $i/$NPart"
            Fetch-File $pName $pPath
            Verify-Sha (Join-Path $ModelDir "SHA256SUMS") $pName $pPath
            Append-File $pPath $mergeOut
            Set-Content -LiteralPath $progPath -Value "$i"
            Remove-Item -LiteralPath $pPath -Force
        }
        if ((Get-FileSize64 $mergeOut) -ne $GgufBytes) { throw "assembled $Gguf size mismatch" }
        Move-Item -LiteralPath $mergeOut -Destination $ggufPath -Force
        if (Test-Path -LiteralPath $progPath) { Remove-Item -LiteralPath $progPath -Force }
        Say "base GGUF assembled: $Gguf ($GgufBytes bytes)"
    } else {
        Say "base GGUF already assembled"
    }

    Fetch-File "SHA256SUMS.engram4" (Join-Path $EngramDir "SHA256SUMS.engram4")
    for ($idx = 0; $idx -lt 2; $idx++) {
        $ef = $EngramFiles[$idx]
        $efPath = Join-Path $EngramDir $ef
        if ((Get-FileSize64 $efPath) -eq $EngramBytes[$idx]) {
            Say "$ef already assembled"
            continue
        }
        $mergeOut = "$efPath.merging"
        $progPath = Join-Path $EngramDir ".merge-progress-$idx"
        $k = 0
        if (Test-Path -LiteralPath $progPath) { [int]::TryParse((Get-Content -LiteralPath $progPath -Raw).Trim(), [ref]$k) | Out-Null }
        $expectLen = Get-EngramPartsLen $idx $k
        if (Test-Path -LiteralPath $mergeOut) {
            if ((Get-FileSize64 $mergeOut) -lt $expectLen) { throw "$mergeOut shorter than $k parts" }
            Set-FileLen $mergeOut $expectLen
        }
        for ($i = $k + 1; $i -le $EngramNPart; $i++) {
            $pName = "{0}.part{1:D2}-of-{2}" -f $ef, $i, $EngramNPart
            $pPath = Join-Path $EngramDir $pName
            Say "$ef part $i/$EngramNPart"
            Fetch-File $pName $pPath
            Verify-Sha (Join-Path $EngramDir "SHA256SUMS.engram4") $pName $pPath
            Append-File $pPath $mergeOut
            Set-Content -LiteralPath $progPath -Value "$i"
            Remove-Item -LiteralPath $pPath -Force
        }
        if ((Get-FileSize64 $mergeOut) -ne $EngramBytes[$idx]) { throw "assembled $ef size mismatch" }
        Move-Item -LiteralPath $mergeOut -Destination $efPath -Force
        if (Test-Path -LiteralPath $progPath) { Remove-Item -LiteralPath $progPath -Force }
        Say "$ef assembled ($($EngramBytes[$idx]) bytes)"
    }
    Say "downloaded into $Dir"
}

switch ($Command) {
    "probe"    { Invoke-Probe }
    "download" { Invoke-Download }
    "install"  { Invoke-Download }
    default    { throw "Unsupported command on Windows: $Command (use probe or download)" }
}
