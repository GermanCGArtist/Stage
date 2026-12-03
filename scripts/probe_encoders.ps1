<#
.SYNOPSIS
    Probes local GPU, FFmpeg installation, and video encoder capabilities for Stage.
.DESCRIPTION
    Detects GPU details via nvidia-smi (with OS fallback via CIM/WMI on Windows or sysctl/lspci on Unix),
    locates ffmpeg (or uses -FfmpegPath), parses `ffmpeg -version` and `ffmpeg -encoders`, and emits
    structured JSON describing platform, GPU, FFmpeg version (>= 7.0 check), and backend classification
    (nvenc / videotoolbox / software / unavailable) for H264, HEVC, AV1, ProRes422, ProRes4444, and HDR10_PQ.
.PARAMETER FfmpegPath
    Optional explicit path to the ffmpeg executable.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\probe_encoders.ps1
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$FfmpegPath
)

$ErrorActionPreference = 'Stop'

function Get-PlatformName {
    if ($env:OS -eq 'Windows_NT' -or $PSVersionTable.Platform -eq 'Win32NT') {
        return 'windows'
    }
    if ($IsMacOS) {
        return 'macos'
    }
    if ($IsLinux) {
        return 'linux'
    }
    return [System.Environment]::OSVersion.Platform.ToString().ToLowerInvariant()
}

function Get-GpuInfo {
    param([string]$Platform)

    $gpus = @()
    $probeSource = 'none'

    $nvidiaSmi = Get-Command 'nvidia-smi' -ErrorAction SilentlyContinue
    if ($nvidiaSmi) {
        try {
            $rawLines = & $nvidiaSmi.Source --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>$null
            if ($LASTEXITCODE -eq 0 -and $rawLines) {
                $probeSource = 'nvidia-smi'
                foreach ($line in $rawLines) {
                    $trimmed = $line.Trim()
                    if (-not $trimmed) { continue }
                    $parts = $trimmed -split ',\s*'
                    $name = if ($parts.Count -ge 1) { $parts[0].Trim() } else { 'Unknown NVIDIA GPU' }
                    $vramText = if ($parts.Count -ge 2) { $parts[1].Trim() } else { $null }
                    $driver = if ($parts.Count -ge 3) { $parts[2].Trim() } else { $null }

                    $vramMb = $null
                    if ($vramText -match '(\d+)\s*MiB') {
                        $vramMb = [int]$Matches[1]
                    } elseif ($vramText -match '(\d+)\s*GiB') {
                        $vramMb = [int]$Matches[1] * 1024
                    }

                    $isRtx30 = $name -match 'RTX\s*30\d{2}'
                    $isRtx40Plus = $name -match 'RTX\s*[45]\d{3}'
                    $gpus += [ordered]@{
                        name                  = $name
                        vendor                = 'nvidia'
                        vram_mb               = $vramMb
                        vram_display          = $vramText
                        driver_version        = $driver
                        supports_av1_nvenc_hw = (-not $isRtx30) -and $isRtx40Plus
                        is_rtx_30_series      = $isRtx30
                    }
                }
            }
        } catch {
            # Fall through to OS probe
        }
    }

    if ($gpus.Count -eq 0 -and $Platform -eq 'windows') {
        try {
            $controllers = Get-CimInstance -ClassName Win32_VideoController -ErrorAction SilentlyContinue
            if ($controllers) {
                $probeSource = 'wmi_cim'
                foreach ($c in $controllers) {
                    $name = [string]$c.Name
                    if (-not $name) { continue }
                    $vramMb = $null
                    if ($c.AdapterRAM -and $c.AdapterRAM -gt 0) {
                        $vramMb = [int][Math]::Round($c.AdapterRAM / 1MB)
                    }
                    $vendor = if ($name -match 'NVIDIA') { 'nvidia' }
                              elseif ($name -match 'AMD|Radeon') { 'amd' }
                              elseif ($name -match 'Intel') { 'intel' }
                              else { 'unknown' }
                    $isRtx30 = $name -match 'RTX\s*30\d{2}'
                    $isRtx40Plus = $name -match 'RTX\s*[45]\d{3}'
                    $gpus += [ordered]@{
                        name                  = $name
                        vendor                = $vendor
                        vram_mb               = $vramMb
                        vram_display          = if ($null -ne $vramMb) { "$vramMb MiB" } else { $null }
                        driver_version        = [string]$c.DriverVersion
                        supports_av1_nvenc_hw = ($vendor -eq 'nvidia') -and (-not $isRtx30) -and $isRtx40Plus
                        is_rtx_30_series      = $isRtx30
                    }
                }
            }
        } catch {
            # Ignore OS probe errors
        }
    }

    $primary = if ($gpus.Count -gt 0) { $gpus[0] } else {
        [ordered]@{
            name                  = $null
            vendor                = 'unknown'
            vram_mb               = $null
            vram_display          = $null
            driver_version        = $null
            supports_av1_nvenc_hw = $false
            is_rtx_30_series      = $false
        }
    }

    return [ordered]@{
        probe_source = $probeSource
        primary      = $primary
        devices      = $gpus
    }
}

function Resolve-FfmpegExecutable {
    param([string]$ExplicitPath)

    if ($ExplicitPath) {
        if (Test-Path -LiteralPath $ExplicitPath) {
            return (Resolve-Path -LiteralPath $ExplicitPath).Path
        }
        $cmd = Get-Command -Name $ExplicitPath -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
        return $null
    }

    $cmd = Get-Command 'ffmpeg' -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Parse-FfmpegVersion {
    param([string[]]$VersionLines)

    $firstLine = if ($VersionLines -and $VersionLines.Count -gt 0) { $VersionLines[0].Trim() } else { '' }
    $rawVersion = $null
    $major = $null
    $minor = $null
    $patch = $null
    $isGte7 = $false

    if ($firstLine -match 'ffmpeg version\s+([^\s]+)') {
        $rawVersion = $Matches[1]
        if ($rawVersion -match '^n?(\d+)\.(\d+)(?:\.(\d+))?') {
            $major = [int]$Matches[1]
            $minor = [int]$Matches[2]
            $patch = if ($Matches[3]) { [int]$Matches[3] } else { 0 }
            $isGte7 = ($major -ge 7)
        }
    }

    return [ordered]@{
        raw_banner   = $firstLine
        version      = $rawVersion
        major        = $major
        minor        = $minor
        patch        = $patch
        is_gte_7_0   = $isGte7
        meets_target = $isGte7
    }
}

function Get-EncoderSet {
    param([string]$ExePath)

    $set = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    $rawOutput = & $ExePath -hide_banner -encoders 2>$null
    foreach ($line in $rawOutput) {
        if ($line -match '^\s*[VAS\.][F\.][S\.][X\.][B\.][D\.]\s+([A-Za-z0-9_-]+)\s+') {
            [void]$set.Add($Matches[1])
        }
    }
    return $set
}

function Get-PixFmtSet {
    param([string]$ExePath)

    $set = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    $rawOutput = & $ExePath -hide_banner -pix_fmts 2>$null
    foreach ($line in $rawOutput) {
        if ($line -match '^\s*[IO\.][O\.][H\.][P\.][B\.]\s+([A-Za-z0-9_]+)\s+') {
            [void]$set.Add($Matches[1])
        }
    }
    return $set
}

function Pick-CodecCapability {
    param(
        [System.Collections.Generic.HashSet[string]]$Encoders,
        [string]$Platform,
        [bool]$HasNvidiaGpu,
        [string[]]$NvencCandidates,
        [string[]]$VideoToolboxCandidates,
        [string[]]$SoftwareCandidates,
        [string]$DefaultNote = $null
    )

    if ($HasNvidiaGpu) {
        foreach ($enc in $NvencCandidates) {
            if ($Encoders.Contains($enc)) {
                return [ordered]@{
                    available          = $true
                    backend            = 'nvenc'
                    preferred_encoder  = $enc
                    available_encoders = @($NvencCandidates + $VideoToolboxCandidates + $SoftwareCandidates | Where-Object { $Encoders.Contains($_) } | Select-Object -Unique)
                    note               = $DefaultNote
                }
            }
        }
    }

    if ($Platform -eq 'macos') {
        foreach ($enc in $VideoToolboxCandidates) {
            if ($Encoders.Contains($enc)) {
                return [ordered]@{
                    available          = $true
                    backend            = 'videotoolbox'
                    preferred_encoder  = $enc
                    available_encoders = @($NvencCandidates + $VideoToolboxCandidates + $SoftwareCandidates | Where-Object { $Encoders.Contains($_) } | Select-Object -Unique)
                    note               = $DefaultNote
                }
            }
        }
    }

    foreach ($enc in $SoftwareCandidates) {
        if ($Encoders.Contains($enc)) {
            return [ordered]@{
                available          = $true
                backend            = 'software'
                preferred_encoder  = $enc
                available_encoders = @($NvencCandidates + $VideoToolboxCandidates + $SoftwareCandidates | Where-Object { $Encoders.Contains($_) } | Select-Object -Unique)
                note               = $DefaultNote
            }
        }
    }

    return [ordered]@{
        available          = $false
        backend            = 'unavailable'
        preferred_encoder  = $null
        available_encoders = @()
        note               = $DefaultNote
    }
}

$platform = Get-PlatformName
$gpuInfo = Get-GpuInfo -Platform $platform
$primaryGpu = $gpuInfo.primary
$hasNvidia = ($primaryGpu.vendor -eq 'nvidia')
$isRtx30Series = [bool]$primaryGpu.is_rtx_30_series

$resolvedFfmpeg = Resolve-FfmpegExecutable -ExplicitPath $FfmpegPath

if (-not $resolvedFfmpeg) {
    $unavailableCodec = [ordered]@{
        available          = $false
        backend            = 'unavailable'
        preferred_encoder  = $null
        available_encoders = @()
        note               = 'ffmpeg executable not found'
    }
    $report = [ordered]@{
        platform = $platform
        os       = [System.Environment]::OSVersion.VersionString
        gpu      = $gpuInfo
        ffmpeg   = [ordered]@{
            found        = $false
            path         = $null
            version      = $null
            is_gte_7_0   = $false
            meets_target = $false
            raw_banner   = $null
        }
        codecs   = [ordered]@{
            H264       = $unavailableCodec
            HEVC       = $unavailableCodec
            AV1        = $unavailableCodec
            ProRes422  = $unavailableCodec
            ProRes4444 = $unavailableCodec
            HDR10_PQ   = $unavailableCodec
        }
        notes    = @(
            'FFmpeg was not found in PATH or via -FfmpegPath.'
            'RTX 30-series GPUs lack av1_nvenc hardware encode and fall back to software libsvtav1.'
        )
    }
    $report | ConvertTo-Json -Depth 6
    exit 0
}

$versionLines = & $resolvedFfmpeg -version 2>$null
$versionInfo = Parse-FfmpegVersion -VersionLines $versionLines
$encoders = Get-EncoderSet -ExePath $resolvedFfmpeg
$pixFmts = Get-PixFmtSet -ExePath $resolvedFfmpeg

$h264 = Pick-CodecCapability `
    -Encoders $encoders -Platform $platform -HasNvidiaGpu $hasNvidia `
    -NvencCandidates @('h264_nvenc') `
    -VideoToolboxCandidates @('h264_videotoolbox') `
    -SoftwareCandidates @('libx264', 'libopenh264')

$hevc = Pick-CodecCapability `
    -Encoders $encoders -Platform $platform -HasNvidiaGpu $hasNvidia `
    -NvencCandidates @('hevc_nvenc') `
    -VideoToolboxCandidates @('hevc_videotoolbox') `
    -SoftwareCandidates @('libx265')

# AV1: RTX 30-series (Ampere) supports AV1 decode only; it lacks av1_nvenc hardware encode
# and must fall back to software AV1 (preferring libsvtav1, or libaom-av1 if libsvtav1 is absent).
$av1NvencAllowed = $hasNvidia -and (-not $isRtx30Series) -and [bool]$primaryGpu.supports_av1_nvenc_hw
$av1Note = if ($isRtx30Series) {
    if ($encoders.Contains('libsvtav1')) {
        'RTX 30-series lacks av1_nvenc hardware encode; falling back to software libsvtav1.'
    } elseif ($encoders.Contains('libaom-av1')) {
        'RTX 30-series lacks av1_nvenc hardware encode and normally falls back to libsvtav1 (this FFmpeg build exposes libaom-av1 instead of libsvtav1).'
    } else {
        'RTX 30-series lacks av1_nvenc hardware encode and falls back to libsvtav1, which is unavailable in this FFmpeg build.'
    }
} elseif (-not $encoders.Contains('av1_nvenc')) {
    'av1_nvenc is not available; software fallback prefers libsvtav1.'
} else {
    $null
}

$av1 = Pick-CodecCapability `
    -Encoders $encoders -Platform $platform -HasNvidiaGpu $av1NvencAllowed `
    -NvencCandidates @('av1_nvenc') `
    -VideoToolboxCandidates @() `
    -SoftwareCandidates @('libsvtav1', 'libaom-av1', 'librav1e') `
    -DefaultNote $av1Note

$prores422 = Pick-CodecCapability `
    -Encoders $encoders -Platform $platform -HasNvidiaGpu $false `
    -NvencCandidates @() `
    -VideoToolboxCandidates @('prores_videotoolbox') `
    -SoftwareCandidates @('prores_ks', 'prores_aw', 'prores') `
    -DefaultNote 'Uses Apple ProRes 422 (profile 2 / standard).'

$prores4444 = Pick-CodecCapability `
    -Encoders $encoders -Platform $platform -HasNvidiaGpu $false `
    -NvencCandidates @() `
    -VideoToolboxCandidates @('prores_videotoolbox') `
    -SoftwareCandidates @('prores_ks') `
    -DefaultNote 'Requires prores_ks (profile 4 / 4444) or VideoToolbox for alpha/4:4:4:4.'

# HDR10 PQ requires 10-bit pixel format (p010le or yuv420p10le) and a 10-bit HDR-capable encoder
$has10BitPixFmt = $pixFmts.Contains('p010le') -or $pixFmts.Contains('yuv420p10le')
$hdr10Encoder = $null
$hdr10Backend = 'unavailable'
$hdr10AvailableList = @()

if ($hasNvidia -and $encoders.Contains('hevc_nvenc') -and $pixFmts.Contains('p010le')) {
    $hdr10AvailableList += 'hevc_nvenc'
}
if ($av1NvencAllowed -and $encoders.Contains('av1_nvenc') -and $pixFmts.Contains('p010le')) {
    $hdr10AvailableList += 'av1_nvenc'
}
if ($platform -eq 'macos' -and $encoders.Contains('hevc_videotoolbox') -and $has10BitPixFmt) {
    $hdr10AvailableList += 'hevc_videotoolbox'
}
foreach ($sw in @('libx265', 'libsvtav1', 'libaom-av1')) {
    if ($encoders.Contains($sw) -and $pixFmts.Contains('yuv420p10le')) {
        $hdr10AvailableList += $sw
    }
}

if ($hdr10AvailableList.Count -gt 0) {
    $hdr10Encoder = $hdr10AvailableList[0]
    if ($hdr10Encoder -like '*_nvenc') {
        $hdr10Backend = 'nvenc'
    } elseif ($hdr10Encoder -like '*_videotoolbox') {
        $hdr10Backend = 'videotoolbox'
    } else {
        $hdr10Backend = 'software'
    }
}

$hdr10Pq = [ordered]@{
    available          = ($hdr10AvailableList.Count -gt 0)
    backend            = $hdr10Backend
    preferred_encoder  = $hdr10Encoder
    available_encoders = $hdr10AvailableList
    transfer           = 'smpte2084'
    color_primaries    = 'bt2020'
    colorspace         = 'bt2020nc'
    supports_10bit_fmt = $has10BitPixFmt
    note               = if ($hdr10AvailableList.Count -gt 0) {
        'Supports 10-bit Main10 / SMPTE ST 2084 PQ BT.2020 signaling.'
    } else {
        'No 10-bit HDR10 PQ capable encoder/pixel format combination detected.'
    }
}

$notes = @()
if (-not $versionInfo.is_gte_7_0) {
    $notes += "Detected FFmpeg $($versionInfo.version) is older than recommended 7.0+ (upgrade FFmpeg for libsvtav1 and modern NVENC presets)."
}
if ($isRtx30Series) {
    $notes += "Detected $($primaryGpu.name) (RTX 30-series): lacks av1_nvenc hardware encode and falls back to libsvtav1 (software AV1)."
}

$report = [ordered]@{
    platform = $platform
    os       = [System.Environment]::OSVersion.VersionString
    gpu      = $gpuInfo
    ffmpeg   = [ordered]@{
        found        = $true
        path         = $resolvedFfmpeg
        version      = $versionInfo.version
        major        = $versionInfo.major
        minor        = $versionInfo.minor
        patch        = $versionInfo.patch
        is_gte_7_0   = $versionInfo.is_gte_7_0
        meets_target = $versionInfo.meets_target
        raw_banner   = $versionInfo.raw_banner
    }
    codecs   = [ordered]@{
        H264       = $h264
        HEVC       = $hevc
        AV1        = $av1
        ProRes422  = $prores422
        ProRes4444 = $prores4444
        HDR10_PQ   = $hdr10Pq
    }
    notes    = $notes
}

$report | ConvertTo-Json -Depth 6
