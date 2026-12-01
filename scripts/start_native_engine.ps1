param(
    [int]$Port = 27789,
    [string]$Weights = "",
    [int]$GuestPort = 26789,
    [switch]$SkipInstall
)

# native 引擎因版本 EOL 封存，勿再執行。
# Null's Royale 15.535.13 已於 2026-11-02 被 nulls.gg 強制升到 16.635.1，
# 內容更新 15.535.86 無法取得，probe 無法建立。上游若更新到 16.635.1 可再啟用。
# external/FirstLight_CR-yes-delay 與 training/native_self_play 保留不刪。
Write-Host "native 引擎因版本 EOL 封存，勿再執行。Null's Royale 15.535.13 已於 2026-11-02 被 nulls.gg 強制升到 16.635.1，內容更新 15.535.86 無法取得。上游若更新到 16.635.1 可再啟用。"
exit 1

# The yes-delay probe listens on 127.0.0.1:26789 inside the guest. That address
# is compiled into libcrprobe.so. This script only changes the host forward.
# Host port 26789 is already an adb forward and is not the engine.

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
$YesDelay = Join-Path $Repo "external\FirstLight_CR\external\FirstLight_CR-yes-delay"
$StartOffline = Join-Path $YesDelay "native_runner\start_offline.ps1"
$OriginalApk = Join-Path $YesDelay "user-provided\nulls-royale.apk"
$BuiltApk = Join-Path $YesDelay "build\cr-ai-offline.apk"

if (-not $Weights) {
    $Weights = Join-Path $Repo "models\firstlight\everlight.pt"
}
$Weights = [IO.Path]::GetFullPath($Weights)

if ($Port -eq 26789) {
    throw "Port 26789 is the existing adb forward. Pass a free -Port."
}
if ($Port -lt 1 -or $Port -gt 65535 -or $GuestPort -lt 1 -or $GuestPort -gt 65535) {
    throw "Ports must be in 1..65535."
}
if (-not (Test-Path -LiteralPath $StartOffline)) {
    throw "Missing yes-delay startup script: $StartOffline"
}
if (-not (Test-Path -LiteralPath $Weights -PathType Leaf)) {
    throw "Missing weights file: $Weights. The engine does not load it; train_headless.py does."
}

$busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($busy) {
    throw "Host port $Port is already listening."
}

. (Join-Path $YesDelay "native_runner\local_config.ps1")
$Adb = Get-LocalSetting "CR_ADB"
$Serial = Get-LocalSetting "CR_ADB_SERIAL"
$Python = Get-LocalSetting "CR_PYTHON" "py"

function Invoke-AdbQuiet {
    param([Parameter(Mandatory)][string[]]$Arguments)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = & $Adb @Arguments 2>&1
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    return [pscustomobject]@{ ExitCode = $code; Output = ($output -join "`n") }
}

function Test-ProbeInstalled {
    $found = Invoke-AdbQuiet -Arguments @("-s", $Serial, "shell", "find /data/app -name libcrprobe.so")
    return ($found.ExitCode -eq 0 -and $found.Output -match "libcrprobe\.so")
}

Write-Host "Weights checked (loaded later by train_headless, not by the engine): $Weights"

$fingerprint = Invoke-AdbQuiet -Arguments @(
    "-s", $Serial, "shell", "ls /data/user/0/nullsroyale.rel.free/update/fingerprint.json"
)
if ($fingerprint.ExitCode -ne 0 -or $fingerprint.Output -notmatch "fingerprint.json") {
    throw @"
The Android 12 VM has the base APK but no downloaded content update.
Open Null's Royale on that VM (index 0, Android Device), let it reach the normal lobby, then close it and run this script again.
The offline probe cannot be installed before /data/user/0/nullsroyale.rel.free/update/fingerprint.json exists.
"@
}

Write-Host "Preparing the Android 12 offline VM and forwarding 127.0.0.1:${Port} -> guest ${GuestPort}"

& $StartOffline -PrepareOnly -ControlPort $Port -GuestControlPort $GuestPort
if ($LASTEXITCODE -ne 0) {
    throw "Offline VM prepare failed."
}

if (-not $SkipInstall -and -not (Test-ProbeInstalled)) {
    if (-not (Test-Path -LiteralPath $BuiltApk -PathType Leaf)) {
        if (-not (Test-Path -LiteralPath $OriginalApk -PathType Leaf)) {
            throw "Missing original APK: $OriginalApk"
        }
        Write-Host "Offline APK is not built. Compiling the probe and packing $BuiltApk"
        & (Join-Path $YesDelay "build_offline_engine.ps1") -InputApk $OriginalApk -OutputApk $BuiltApk
        if ($LASTEXITCODE -ne 0) {
            throw "Offline engine build failed."
        }
    }
    Write-Host "Installing the offline APK. Existing game data is backed up on the device."
    Push-Location $YesDelay
    try {
        & $Python -m native_runner.offline_install --adb $Adb --serial $Serial --apk $BuiltApk
        if ($LASTEXITCODE -ne 0) {
            throw "Offline APK install failed."
        }
    } finally {
        Pop-Location
    }
}

Write-Host "Starting the game process. The control server stays inside that process."
& $StartOffline -ControlPort $Port -GuestControlPort $GuestPort
if ($LASTEXITCODE -ne 0) {
    throw "Native engine did not become ready on port $Port."
}
