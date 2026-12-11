[CmdletBinding(DefaultParameterSetName = 'Generator')]
param(
    [Parameter(ParameterSetName = 'Probe')]
    [switch]$Probe,
    [Parameter(ParameterSetName = 'Generator')]
    [switch]$Package
)

$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$integration = Join-Path $repo 'integrations\resolve'
if ($Probe) {
    $name = 'StageGeneratorProbe'
    $output = Join-Path $repo 'target\resolve-probe'
    $sources = '"{0}"' -f (Join-Path $integration 'probe\StageGeneratorProbe.cpp')
} else {
    $name = 'Stage'
    $output = Join-Path $repo 'target\resolve-plugin'
    $sources = '"{0}" "{1}"' -f (Join-Path $integration 'StageGenerator.cpp'), (Join-Path $integration 'StageWorker.cpp')
}
$contents = Join-Path $output "$name.ofx.bundle\Contents"
$bundle = Join-Path $contents 'Win64'
$headers = Join-Path $env:ProgramData 'Blackmagic Design\DaVinci Resolve\Support\Developer\OpenFX\OpenFX-1.4\include'
if (!(Test-Path -LiteralPath (Join-Path $headers 'ofxImageEffect.h'))) {
    throw "Resolve's OpenFX SDK headers were not found in $headers"
}

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$visualStudio = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$visualStudio) {
    throw 'Install the Visual Studio C++ x64 build tools to compile the Stage Resolve plugin.'
}
$vcvars = Join-Path $visualStudio 'VC\Auxiliary\Build\vcvars64.bat'
$null = New-Item -ItemType Directory -Force -Path $bundle

Push-Location $output
try {
    $build = 'call "{0}" >nul && cl /nologo /DWIN32 /W4 /WX /EHsc /O2 /std:c++17 /LD /MT /I"{1}" /Fe"{2}\{3}.ofx" {4} /link /IMPLIB:{3}.lib Comdlg32.lib User32.lib Ole32.lib Uuid.lib' -f $vcvars, $headers, $bundle, $name, $sources
    & cmd.exe /d /c $build
    if ($LASTEXITCODE -ne 0) {
        throw "Resolve plugin build failed with exit code $LASTEXITCODE."
    }
} finally {
    Pop-Location
}

if (!$Probe) {
    & cargo build --manifest-path (Join-Path $repo 'Cargo.toml') --target-dir (Join-Path $repo 'target') --locked --release -p stage-gui --features resolve-worker --bin stage-resolve-worker
    if ($LASTEXITCODE -ne 0) {
        throw "Stage worker build failed with exit code $LASTEXITCODE."
    }
    $resources = Join-Path $contents 'Resources'
    $null = New-Item -ItemType Directory -Force -Path $resources
    Copy-Item -LiteralPath (Join-Path $repo 'target\release\stage-resolve-worker.exe') -Destination $resources
}

$plugin = Split-Path -Parent $contents
Write-Output "Built $plugin"

if ($Package) {
    $archive = Join-Path $output 'Stage-Resolve-Windows-x64.zip'
    Compress-Archive -LiteralPath @(
        $plugin
        (Join-Path $repo 'LICENSE')
        (Join-Path $integration 'README.md')
    ) -DestinationPath $archive -Force
    Write-Output "Packed $archive"

    $setup = Join-Path $output 'Install-Stage-for-Resolve.exe'
    $installer = Join-Path $integration 'installer'
    $compiler = Join-Path $env:SystemRoot 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
    $compilerArguments = @(
        '/nologo', '/target:winexe', '/platform:x64', '/optimize+', '/warnaserror+'
        '/reference:System.IO.Compression.dll', '/reference:System.IO.Compression.FileSystem.dll'
        "/resource:$archive,StageBundle.zip"
        "/win32manifest:$installer\Setup.manifest"
        "/out:$setup"
        "$installer\Setup.cs"
    )
    & $compiler @compilerArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Stage installer build failed with exit code $LASTEXITCODE."
    }
    Write-Output "Built $setup"
}
