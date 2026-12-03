[CmdletBinding()]
param(
    [string]$OutDir,
    [string]$Open,
    [string]$OpenDir,
    [switch]$IncludeMubModal,
    [switch]$Release,
    [switch]$SkipBuild
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $OutDir) {
    $OutDir = Join-Path $RepoRoot "captures"
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$ResolvedOutDir = (Resolve-Path $OutDir).Path

Push-Location $RepoRoot
try {
    $profileDir = if ($Release) { "release" } else { "debug" }
    if (-not $SkipBuild) {
        $buildArgs = @("build", "-p", "stage-gui", "--bin", "stage")
        if ($Release) {
            $buildArgs += "--release"
        }
        Write-Host ">> cargo $($buildArgs -join ' ')" -ForegroundColor Cyan
        & cargo @buildArgs
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build failed with exit code $LASTEXITCODE"
        }
    }

    $exePath = Join-Path $RepoRoot "target\$profileDir\stage.exe"
    if (-not (Test-Path $exePath)) {
        throw "Could not find built binary at $exePath"
    }

    $captures = @(
        @{ Name = "synth_terminal_main.png";   Theme = "synth_terminal";  Modal = $null },
        @{ Name = "synth_terminal_export.png"; Theme = "synth_terminal";  Modal = "export" },
        @{ Name = "tokyo_night_main.png";      Theme = "tokyo_night";     Modal = $null },
        @{ Name = "gruvbox_pixel_main.png";    Theme = "gruvbox_pixel";   Modal = $null },
        @{ Name = "drafting_paper_main.png";   Theme = "drafting_paper";  Modal = $null }
    )
    if ($IncludeMubModal) {
        $captures += @{ Name = "synth_terminal_mub.png"; Theme = "synth_terminal"; Modal = "mub" }
    }

    $openArgs = @()
    if ($Open) {
        $openArgs += @("--open", $Open)
    }
    if ($OpenDir) {
        $openArgs += @("--open-dir", $OpenDir)
    }

    foreach ($shot in $captures) {
        $outPath = Join-Path $ResolvedOutDir $shot.Name
        if (Test-Path $outPath) {
            Remove-Item -Force $outPath
        }

        $cliArgs = @("--screenshot", $outPath, "--theme", $shot.Theme) + $openArgs
        if ($shot.Modal) {
            $cliArgs += @("--modal", $shot.Modal)
        }

        Write-Host ">> Capturing $($shot.Name) ($($shot.Theme)$($(if ($shot.Modal) { " + modal:$($shot.Modal)" })))" -ForegroundColor Cyan
        & $exePath @cliArgs | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "$exePath exited with code $LASTEXITCODE while capturing $($shot.Name)"
        }
        if (-not (Test-Path $outPath) -or (Get-Item $outPath).Length -eq 0) {
            throw "Expected screenshot not produced or empty: $outPath"
        }
        $sizeKb = [math]::Round((Get-Item $outPath).Length / 1KB, 1)
        Write-Host "   Saved $outPath ($sizeKb KB)" -ForegroundColor Green
    }

    Write-Host "All $($captures.Count) UI screenshots captured to $ResolvedOutDir" -ForegroundColor Green
}
finally {
    Pop-Location
}
