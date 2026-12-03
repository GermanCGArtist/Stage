[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet("check", "test", "run", "clippy", "shots")]
    [string]$Action = "check",

    [string]$OutDir,
    [string]$Open,
    [string]$OpenDir,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot

function Invoke-Cargo {
    param([string[]]$CargoArgs)
    Write-Host ">> cargo $($CargoArgs -join ' ')" -ForegroundColor Cyan
    & cargo @CargoArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo $($CargoArgs[0]) failed with exit code $LASTEXITCODE"
    }
}

Push-Location $RepoRoot
try {
    switch ($Action) {
        "check" {
            Invoke-Cargo -CargoArgs @("check", "--workspace")
        }
        "test" {
            Invoke-Cargo -CargoArgs @("test", "--workspace")
        }
        "run" {
            $runArgs = @("run", "-p", "stage-gui", "--bin", "stage")
            if ($ExtraArgs -and $ExtraArgs.Count -gt 0) {
                $runArgs += "--"
                $runArgs += $ExtraArgs
            }
            Invoke-Cargo -CargoArgs $runArgs
        }
        "clippy" {
            Invoke-Cargo -CargoArgs @("clippy", "--workspace", "--all-targets", "--", "-D", "warnings")
        }
        "shots" {
            $shotScript = Join-Path $PSScriptRoot "capture_ui_shots.ps1"
            $shotParams = @{}
            if ($OutDir) {
                $shotParams["OutDir"] = $OutDir
            }
            if ($Open) {
                $shotParams["Open"] = $Open
            }
            if ($OpenDir) {
                $shotParams["OpenDir"] = $OpenDir
            }
            & $shotScript @shotParams
            if ($LASTEXITCODE -ne 0) {
                throw "capture_ui_shots.ps1 failed with exit code $LASTEXITCODE"
            }
        }
    }
}
finally {
    Pop-Location
}
