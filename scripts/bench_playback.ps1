[CmdletBinding()]
param(
    [string]$Filter = "",
    [switch]$DebugProfile
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot

$Replays = @(
    @{
        Label = "MC 26.3 (seg_0003_main_manhat_01.zip)"
        Path  = "C:\Users\PC-Julian\AppData\Local\ModsUndBots\ModsUndBots\data\replays\raw\20261129_192152_job_129\seg_0003_main_manhat_01.zip"
    },
    @{
        Label = "MC 26.1.1 2.15 GB (2026-08-05T21_33.zip)"
        Path  = "F:\bestes_projekt_1.19\flashback\data\2026-08-05T21_33.zip"
    }
)

Write-Host "=== Stage Replay Playback Benchmark ===" -ForegroundColor Cyan
foreach ($r in $Replays) {
    if (Test-Path $r.Path) {
        $sizeMb = [math]::Round((Get-Item $r.Path).Length / 1MB, 2)
        Write-Host ("  [OK] {0}: {1} ({2} MB)" -f $r.Label, $r.Path, $sizeMb) -ForegroundColor Green
    }
    else {
        Write-Host ("  [MISSING] {0}: {1}" -f $r.Label, $r.Path) -ForegroundColor Yellow
    }
}

Push-Location $RepoRoot
try {
    $cargoArgs = @("test")
    if (-not $DebugProfile) {
        $cargoArgs += "--release"
    }
    $cargoArgs += @("-p", "stage-replay")
    if ($Filter) {
        $cargoArgs += $Filter
    }
    $cargoArgs += @("--", "--nocapture")

    Write-Host ">> cargo $($cargoArgs -join ' ')" -ForegroundColor Cyan
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $ErrorActionPreference = "Continue"
    $outputLines = & cargo @cargoArgs 2>&1 | ForEach-Object {
        $line = $_.ToString()
        Write-Host $line
        $line
    }
    $exitCode = $LASTEXITCODE
    $sw.Stop()

    if ($exitCode -ne 0) {
        throw "cargo test failed with exit code $exitCode"
    }

    Write-Host ""
    Write-Host "=== Benchmark Summary ===" -ForegroundColor Cyan
    Write-Host ("  Total command wall time: {0:N2} s" -f $sw.Elapsed.TotalSeconds) -ForegroundColor Green

    $summaryLines = $outputLines | Where-Object {
        $_ -match 'REAL REPLAY|BENCH|AsyncReplayStream|open=|tick0=|undo\(|steps=|ms\b|test .* \.\.\. ok|test result:'
    }
    foreach ($line in $summaryLines) {
        Write-Host "  $line"
    }
}
finally {
    Pop-Location
}
