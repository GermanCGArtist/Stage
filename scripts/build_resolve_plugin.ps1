[CmdletBinding(DefaultParameterSetName = 'Generator')]
param(
    [Parameter(ParameterSetName = 'Probe')]
    [switch]$Probe,
    [Parameter(ParameterSetName = 'Generator')]
    [switch]$Package,
    # A Stage Windows release ZIP to bundle as the editor. By default the newest release is downloaded.
    [Parameter(ParameterSetName = 'Generator')]
    [string]$EditorZip
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName System.IO.Compression.FileSystem

$repo = Split-Path -Parent $PSScriptRoot
$integration = Join-Path $repo 'integrations\resolve'
if ($Probe) {
    $name = 'StageGeneratorProbe'
    $output = Join-Path $repo 'target\resolve-probe'
    $sources = '"{0}"' -f (Join-Path $integration 'probe\StageGeneratorProbe.cpp')
} else {
    $name = 'Stage'
    $output = Join-Path $repo 'target\resolve-plugin'
    $sources = '"{0}" "{1}" "{2}"' -f (Join-Path $integration 'StageGenerator.cpp'), (Join-Path $integration 'StageWorker.cpp'), (Join-Path $integration 'StageUi.cpp')
}
$version = (Get-Content -LiteralPath (Join-Path $integration 'VERSION') -Raw).Trim()
if ($version -notmatch '^\d+\.\d+\.\d+$') {
    throw "integrations\resolve\VERSION must hold a version such as 1.2.3"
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
    $resources = ''
    if (!$Probe) {
        $resources = Join-Path $output 'StageResources.res'
        $compileResources = 'call "{0}" >nul 2>nul && rc /nologo /i "{1}" /fo "{2}" "{3}"' -f $vcvars, (Join-Path $repo 'crates\stage-gui\assets'), $resources, (Join-Path $integration 'StageResources.rc')
        & cmd.exe /d /c $compileResources
        if ($LASTEXITCODE -ne 0) {
            throw "Resolve plugin resources failed with exit code $LASTEXITCODE."
        }
        $resources = '"{0}"' -f $resources
    }
    $build = 'call "{0}" >nul 2>nul && cl /nologo /utf-8 /DWIN32 /DSTAGE_RESOLVE_VERSION=\"{5}\" /W4 /WX /EHsc /O2 /std:c++17 /LD /MT /I"{1}" /Fe"{2}\{3}.ofx" {4} /link /IMPLIB:{3}.lib Comdlg32.lib User32.lib Ole32.lib Uuid.lib Gdi32.lib Gdiplus.lib Dwmapi.lib Shell32.lib Advapi32.lib Shlwapi.lib {6}' -f $vcvars, $headers, $bundle, $name, $sources, $version, $resources
    & cmd.exe /d /c $build
    if ($LASTEXITCODE -ne 0) {
        throw "Resolve plugin build failed with exit code $LASTEXITCODE."
    }
} finally {
    Pop-Location
}

if (!$Probe) {
    $env:STAGE_RESOLVE_VERSION = $version
    # Windows PowerShell treats cargo's progress on stderr as an error record.
    $ErrorActionPreference = 'Continue'
    & cargo build --manifest-path (Join-Path $repo 'Cargo.toml') --target-dir (Join-Path $repo 'target') --locked --release -p stage-gui --features resolve-worker --bin stage-resolve-worker
    $ErrorActionPreference = 'Stop'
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

    if (!$EditorZip) {
        $EditorZip = Join-Path $output 'Stage-windows-x86_64.zip'
        $releases = Invoke-RestMethod -Uri 'https://api.github.com/repos/GermanCGArtist/Stage/releases?per_page=30' -Headers @{ 'User-Agent' = 'Stage-build' }
        $editorRelease = $releases | Where-Object { !$_.draft -and !$_.prerelease -and $_.tag_name -match '^v\d' } | Select-Object -First 1
        $asset = $editorRelease.assets | Where-Object name -eq 'Stage-windows-x86_64.zip'
        if (!$asset) {
            throw 'The newest Stage release has no Windows build to bundle as the editor.'
        }
        $expected = ($asset.digest -replace '^sha256:', '').ToLowerInvariant()
        $current = if (Test-Path -LiteralPath $EditorZip) { (Get-FileHash -Algorithm SHA256 -LiteralPath $EditorZip).Hash.ToLowerInvariant() }
        if ($current -ne $expected) {
            Write-Output "Downloading the Stage editor from $($editorRelease.tag_name)"
            Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $EditorZip -Headers @{ 'User-Agent' = 'Stage-build' }
            if ((Get-FileHash -Algorithm SHA256 -LiteralPath $EditorZip).Hash.ToLowerInvariant() -ne $expected) {
                throw 'The downloaded Stage editor failed its checksum.'
            }
        }
    }
    $editorEntries = [System.IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $EditorZip))
    try {
        if (!($editorEntries.Entries | Where-Object FullName -eq 'stage.exe')) {
            throw "$EditorZip does not contain stage.exe"
        }
    } finally {
        $editorEntries.Dispose()
    }

    $setup = Join-Path $output 'Install-Stage-for-Resolve.exe'
    $installer = Join-Path $integration 'installer'
    $versionFile = Join-Path $output 'Version.txt'
    [System.IO.File]::WriteAllText($versionFile, $version)
    $logo = Join-Path $repo 'crates\stage-gui\assets\icon.png'

    # A Windows icon that stores the 256 px logo as PNG.
    $icon = Join-Path $output 'Setup.ico'
    Add-Type -AssemblyName System.Drawing
    $source = [System.Drawing.Image]::FromFile($logo)
    try {
        $bitmap = New-Object System.Drawing.Bitmap 256, 256
        $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
        $graphics.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
        $graphics.DrawImage($source, 0, 0, 256, 256)
        $graphics.Dispose()
        $png = New-Object System.IO.MemoryStream
        $bitmap.Save($png, [System.Drawing.Imaging.ImageFormat]::Png)
        $bitmap.Dispose()
    } finally {
        $source.Dispose()
    }
    $bytes = $png.ToArray()
    $ico = New-Object System.IO.MemoryStream
    $writer = New-Object System.IO.BinaryWriter $ico
    $writer.Write([uint16]0); $writer.Write([uint16]1); $writer.Write([uint16]1)
    $writer.Write([byte]0); $writer.Write([byte]0); $writer.Write([byte]0); $writer.Write([byte]0)
    $writer.Write([uint16]1); $writer.Write([uint16]32); $writer.Write([uint32]$bytes.Length); $writer.Write([uint32]22)
    $writer.Write($bytes)
    $writer.Flush()
    [System.IO.File]::WriteAllBytes($icon, $ico.ToArray())

    $compiler = Join-Path $env:SystemRoot 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
    $compilerArguments = @(
        '/nologo', '/target:winexe', '/platform:x64', '/optimize+', '/warnaserror+'
        '/reference:System.IO.Compression.dll', '/reference:System.IO.Compression.FileSystem.dll'
        '/reference:System.Drawing.dll', '/reference:System.Windows.Forms.dll'
        "/resource:$archive,StageBundle.zip"
        "/resource:$EditorZip,StageEditor.zip"
        "/resource:$versionFile,Version.txt"
        "/resource:$logo,StageLogo.png"
        "/win32icon:$icon"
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
