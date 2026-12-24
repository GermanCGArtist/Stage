//! Native Rust GPU + FFmpeg capability probe with multi-path modern FFmpeg auto-discovery
//! (NVENC, Apple VideoToolbox, and CPU software encoders).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use stage_types::{EncodeBackend, HdrMode, VideoCodec};

use crate::background_command;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResolvedBackend {
    Nvenc,
    VideoToolbox,
    Software,
    Unavailable,
}

impl ResolvedBackend {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Nvenc => "NVENC",
            Self::VideoToolbox => "VIDEOTOOLBOX",
            Self::Software => "SOFTWARE",
            Self::Unavailable => "UNAVAILABLE",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodecCapability {
    pub codec: VideoCodec,
    pub best_backend: ResolvedBackend,
    pub best_encoder: Option<String>,
    pub hw_encoder: Option<String>,
    pub sw_encoder: Option<String>,
    pub hdr10_supported: bool,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncoderCapabilityReport {
    pub platform: String,
    pub gpu_name: Option<String>,
    pub gpu_vram_mb: Option<u32>,
    pub has_nvidia_gpu: bool,
    pub has_nvenc_av1_hw: bool,
    pub ffmpeg_path: String,
    pub ffmpeg_found: bool,
    pub ffmpeg_version: Option<String>,
    pub ffmpeg_major: u32,
    pub ffmpeg_minor: u32,
    pub ffmpeg_gte_7: bool,
    pub available_encoders: Vec<String>,
    pub codecs: Vec<CodecCapability>,
}

impl EncoderCapabilityReport {
    pub fn has_encoder(&self, name: &str) -> bool {
        self.available_encoders.iter().any(|e| e == name)
    }

    pub fn capability_for(&self, codec: VideoCodec) -> Option<&CodecCapability> {
        self.codecs.iter().find(|c| c.codec == codec)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectedEncoder {
    pub ffmpeg_encoder: String,
    pub backend: ResolvedBackend,
    pub is_10bit_capable: bool,
}

/// Parses `(version_string, major, minor)` from the first line of `ffmpeg -version`.
/// Handles both semantic releases (`7.1.1`, `n7.0`, `5.0.1`) and git master builds (`N-112974-...`).
pub fn parse_ffmpeg_version(stdout: &str) -> (Option<String>, u32, u32) {
    let first = stdout.lines().next().unwrap_or("").trim();
    if first.is_empty() {
        return (None, 0, 0);
    }
    let mut parts = first.split_whitespace();
    let mut ver_token = None;
    while let Some(tok) = parts.next() {
        if tok == "version" {
            ver_token = parts.next().map(str::to_string);
            break;
        }
    }
    let Some(ver) = ver_token else {
        return (Some(first.to_string()), 0, 0);
    };

    // Git master build e.g. "N-112974-gd324415563"
    if let Some(rest) = ver.strip_prefix("N-").or_else(|| ver.strip_prefix("n-")) {
        let rev = rest
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let (maj, min) = if rev >= 114_000 {
            (7, 0)
        } else if rev >= 110_000 {
            (6, 1)
        } else if rev >= 105_000 {
            (5, 1)
        } else if rev >= 100_000 {
            (5, 0)
        } else {
            (4, 4)
        };
        return (Some(ver), maj, min);
    }

    // Date-stamped git build e.g. "2024-05-12-git-..."
    if ver.len() >= 4
        && ver.as_bytes()[0..4].iter().all(u8::is_ascii_digit)
        && ver.as_bytes().get(4) == Some(&b'-')
    {
        let year = ver[0..4].parse::<u32>().unwrap_or(0);
        let maj = match year {
            2024.. => 7,
            2023 => 6,
            2022 => 5,
            _ => 4,
        };
        return (Some(ver), maj, 0);
    }

    let clean = ver.trim_start_matches(['n', 'N']);
    let mut nums = clean
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty());
    let major = nums.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    let minor = nums.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    (Some(ver), major, minor)
}

/// Parses video encoder names from `ffmpeg -hide_banner -encoders`.
pub fn parse_ffmpeg_video_encoders(stdout: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut past_sep = false;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("------") {
            past_sep = true;
            continue;
        }
        if !past_sep || trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(flags) = parts.next() else {
            continue;
        };
        let Some(name) = parts.next() else {
            continue;
        };
        if flags.starts_with('V') {
            out.push(name.to_string());
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Returns true if an NVIDIA GPU model string supports hardware AV1 NVENC (Ada RTX 40xx / Blackwell RTX 50xx+).
pub fn nvidia_gpu_supports_av1_nvenc(gpu_name: &str) -> bool {
    let upper = gpu_name.to_ascii_uppercase();
    upper.contains("RTX 40")
        || upper.contains("RTX 50")
        || upper.contains("ADA")
        || upper.contains("L40")
        || upper.contains("L4 ")
}

fn probe_nvidia_smi() -> (Option<String>, Option<u32>) {
    let Ok(out) = background_command("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return (None, None);
    };
    if !out.status.success() {
        return (None, None);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(first) = text.lines().next() else {
        return (None, None);
    };
    let mut cols = first.split(',').map(str::trim);
    let name = cols.next().filter(|s| !s.is_empty()).map(str::to_string);
    let vram = cols.next().and_then(|s| s.parse::<u32>().ok());
    (name, vram)
}

#[cfg(target_os = "macos")]
fn probe_macos_gpu() -> Option<String> {
    let out = background_command("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()?;
    if out.status.success() {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !s.is_empty() {
            return Some(s);
        }
    }
    Some("Apple Silicon / macOS GPU".into())
}

fn probe_hw_encoder_usable(ffmpeg_path: &str, encoder: &str) -> bool {
    let Ok(out) = background_command(ffmpeg_path)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x144:d=0.04",
            "-frames:v",
            "1",
            "-c:v",
            encoder,
            "-f",
            "null",
            "-",
        ])
        .output()
    else {
        return false;
    };
    out.status.success()
}

/// Returns the prioritized list of candidate FFmpeg executables to probe.
pub fn discover_ffmpeg_candidates() -> Vec<String> {
    let mut candidates: Vec<String> = Vec::new();
    let mut seen: Vec<String> = Vec::new();

    let mut push_if_new = |path: String, must_exist: bool| {
        if must_exist && !PathBuf::from(&path).is_file() {
            return;
        }
        let norm = path.to_ascii_lowercase();
        if !seen.contains(&norm) {
            seen.push(norm);
            candidates.push(path);
        }
    };

    // 1. User-managed Stage bin directory
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        push_if_new(format!(r"{local_app}\Stage\bin\ffmpeg.exe"), true);
    }

    // 2. Common modern Windows FFmpeg installs (Hybrid, Topaz, KeyShot, Stacher)
    push_if_new(r"C:\Program Files\Hybrid\64bit\ffmpeg.exe".into(), true);
    push_if_new(
        r"C:\Program Files\Topaz Labs LLC\Topaz Video AI\ffmpeg.exe".into(),
        true,
    );
    push_if_new(r"C:\Program Files\KeyShot11\bin\ffmpeg.exe".into(), true);
    if let Ok(profile) = std::env::var("USERPROFILE") {
        push_if_new(format!(r"{profile}\.stacher\ffmpeg.exe"), true);
    }

    // 3. Common macOS / Linux Homebrew & system paths
    push_if_new("/opt/homebrew/bin/ffmpeg".into(), true);
    push_if_new("/usr/local/bin/ffmpeg".into(), true);

    // 4. Default PATH lookup
    push_if_new("ffmpeg".into(), false);

    candidates
}

fn probe_single_ffmpeg(
    ffmpeg_path: String,
    gpu_name: Option<String>,
    gpu_vram_mb: Option<u32>,
    has_nvidia_gpu: bool,
    has_nvenc_av1_hw: bool,
) -> EncoderCapabilityReport {
    let mut ffmpeg_found = false;
    let mut ffmpeg_version = None;
    let mut ffmpeg_major = 0;
    let mut ffmpeg_minor = 0;
    let mut available_encoders = Vec::new();

    if let Ok(ver_out) = background_command(&ffmpeg_path).arg("-version").output()
        && ver_out.status.success()
    {
        ffmpeg_found = true;
        let text = String::from_utf8_lossy(&ver_out.stdout);
        let (v, maj, min) = parse_ffmpeg_version(&text);
        ffmpeg_version = v;
        ffmpeg_major = maj;
        ffmpeg_minor = min;
    }

    if ffmpeg_found
        && let Ok(enc_out) = background_command(&ffmpeg_path)
            .args(["-hide_banner", "-encoders"])
            .output()
        && enc_out.status.success()
    {
        let text = String::from_utf8_lossy(&enc_out.stdout);
        available_encoders = parse_ffmpeg_video_encoders(&text);
    }

    let has = |enc: &str| available_encoders.iter().any(|e| e == enc);
    let is_macos = cfg!(target_os = "macos");

    let nvenc_h264_ok =
        has_nvidia_gpu && has("h264_nvenc") && probe_hw_encoder_usable(&ffmpeg_path, "h264_nvenc");
    let nvenc_hevc_ok =
        has_nvidia_gpu && has("hevc_nvenc") && probe_hw_encoder_usable(&ffmpeg_path, "hevc_nvenc");
    let nvenc_av1_ok = has_nvidia_gpu
        && has_nvenc_av1_hw
        && has("av1_nvenc")
        && probe_hw_encoder_usable(&ffmpeg_path, "av1_nvenc");
    let vt_h264_ok = is_macos
        && has("h264_videotoolbox")
        && probe_hw_encoder_usable(&ffmpeg_path, "h264_videotoolbox");
    let vt_hevc_ok = is_macos
        && has("hevc_videotoolbox")
        && probe_hw_encoder_usable(&ffmpeg_path, "hevc_videotoolbox");
    let vt_prores_ok = is_macos
        && has("prores_videotoolbox")
        && probe_hw_encoder_usable(&ffmpeg_path, "prores_videotoolbox");

    let mut codecs = Vec::with_capacity(VideoCodec::ALL.len());
    for codec in VideoCodec::ALL {
        let cap = match codec {
            VideoCodec::H264 => {
                let hw = if nvenc_h264_ok {
                    Some(("h264_nvenc".to_string(), ResolvedBackend::Nvenc))
                } else if vt_h264_ok {
                    Some((
                        "h264_videotoolbox".to_string(),
                        ResolvedBackend::VideoToolbox,
                    ))
                } else {
                    None
                };
                let sw = has("libx264").then(|| "libx264".to_string());
                let note = if nvenc_h264_ok {
                    "HW NVENC READY (8-bit H.264)"
                } else if has_nvidia_gpu && has("h264_nvenc") {
                    "NVENC rejected by driver (upgrade FFmpeg to 5.0+); using libx264 fallback"
                } else {
                    "8-bit SDR H.264"
                };
                build_cap(codec, hw, sw, false, note)
            }
            VideoCodec::Hevc => {
                let hw = if nvenc_hevc_ok {
                    Some(("hevc_nvenc".to_string(), ResolvedBackend::Nvenc))
                } else if vt_hevc_ok {
                    Some((
                        "hevc_videotoolbox".to_string(),
                        ResolvedBackend::VideoToolbox,
                    ))
                } else {
                    None
                };
                let sw = has("libx265").then(|| "libx265".to_string());
                let note = if nvenc_hevc_ok {
                    "HW NVENC READY (10-bit HEVC HDR10/HLG)"
                } else if has_nvidia_gpu && has("hevc_nvenc") {
                    "HEVC NVENC rejected by driver (upgrade FFmpeg to 5.0+); using libx265 fallback"
                } else {
                    "10-bit HEVC HDR10/HLG ready"
                };
                build_cap(codec, hw, sw, true, note)
            }
            VideoCodec::Av1 => {
                let hw = if nvenc_av1_ok {
                    Some(("av1_nvenc".to_string(), ResolvedBackend::Nvenc))
                } else {
                    None
                };
                let sw = if has("libsvtav1") {
                    Some("libsvtav1".to_string())
                } else if has("libaom-av1") {
                    Some("libaom-av1".to_string())
                } else {
                    None
                };
                let note = if nvenc_av1_ok {
                    "HW NVENC READY (10-bit AV1)"
                } else if has_nvidia_gpu && !has_nvenc_av1_hw {
                    "GPU lacks AV1 NVENC (requires RTX 40-series+); using CPU fallback"
                } else {
                    "10-bit AV1 HDR10/HLG ready"
                };
                build_cap(codec, hw, sw, true, note)
            }
            // Written without FFmpeg.
            VideoCodec::PngSequence | VideoCodec::ExrSequence => continue,
            VideoCodec::ProRes422 => {
                let hw = if vt_prores_ok {
                    Some((
                        "prores_videotoolbox".to_string(),
                        ResolvedBackend::VideoToolbox,
                    ))
                } else {
                    None
                };
                let sw = has("prores_ks").then(|| "prores_ks".to_string());
                build_cap(
                    codec,
                    hw,
                    sw,
                    true,
                    "10-bit 4:2:2 HQ mastering intermediate (.mov)",
                )
            }
            VideoCodec::ProRes4444 => {
                let hw = if vt_prores_ok {
                    Some((
                        "prores_videotoolbox".to_string(),
                        ResolvedBackend::VideoToolbox,
                    ))
                } else {
                    None
                };
                let sw = has("prores_ks").then(|| "prores_ks".to_string());
                build_cap(
                    codec,
                    hw,
                    sw,
                    true,
                    "12-bit 4:4:4:4 XQ mastering intermediate (.mov)",
                )
            }
        };
        codecs.push(cap);
    }

    EncoderCapabilityReport {
        platform: std::env::consts::OS.to_string(),
        gpu_name,
        gpu_vram_mb,
        has_nvidia_gpu,
        has_nvenc_av1_hw,
        ffmpeg_path,
        ffmpeg_found,
        ffmpeg_version,
        ffmpeg_major,
        ffmpeg_minor,
        ffmpeg_gte_7: ffmpeg_major >= 7,
        available_encoders,
        codecs,
    }
}

fn score_report(r: &EncoderCapabilityReport) -> (u32, u32, u32, u32) {
    if !r.ffmpeg_found {
        return (0, 0, 0, 0);
    }
    let hw_count = r
        .codecs
        .iter()
        .filter(|c| {
            matches!(
                c.best_backend,
                ResolvedBackend::Nvenc | ResolvedBackend::VideoToolbox
            )
        })
        .count() as u32;
    let sw_count = r.codecs.iter().filter(|c| c.sw_encoder.is_some()).count() as u32;
    (1 + hw_count * 10, r.ffmpeg_major, r.ffmpeg_minor, sw_count)
}

/// Cache key tying a probed FFmpeg report to the exact binary metadata and GPU model.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
struct ProbeCacheKey {
    path: String,
    mtime_secs: u64,
    size_bytes: u64,
    gpu_name: String,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct ProbeCacheFile {
    version: u32,
    entries: Vec<(ProbeCacheKey, EncoderCapabilityReport)>,
}

const PROBE_CACHE_VERSION: u32 = 1;

fn default_probe_cache_path() -> Option<PathBuf> {
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        return Some(
            PathBuf::from(local_app)
                .join("Stage")
                .join("cache")
                .join("ffmpeg_probe_v1.json"),
        );
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        return Some(
            PathBuf::from(xdg)
                .join("stage")
                .join("ffmpeg_probe_v1.json"),
        );
    }
    std::env::var("HOME").ok().map(|h| {
        PathBuf::from(h)
            .join(".cache")
            .join("stage")
            .join("ffmpeg_probe_v1.json")
    })
}

fn make_probe_cache_key(path: &str, gpu_name: Option<&str>) -> Option<ProbeCacheKey> {
    let meta = std::fs::metadata(path).ok()?;
    let mtime_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    Some(ProbeCacheKey {
        path: path.to_string(),
        mtime_secs,
        size_bytes: meta.len(),
        gpu_name: gpu_name.unwrap_or("").to_string(),
    })
}

fn load_probe_cache(cache_path: &Path) -> HashMap<ProbeCacheKey, EncoderCapabilityReport> {
    let Ok(bytes) = std::fs::read(cache_path) else {
        return HashMap::new();
    };
    let Ok(file) = serde_json::from_slice::<ProbeCacheFile>(&bytes) else {
        return HashMap::new();
    };
    if file.version != PROBE_CACHE_VERSION {
        return HashMap::new();
    }
    file.entries.into_iter().collect()
}

fn save_probe_cache(cache_path: &Path, map: &HashMap<ProbeCacheKey, EncoderCapabilityReport>) {
    if let Some(parent) = cache_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let file = ProbeCacheFile {
        version: PROBE_CACHE_VERSION,
        entries: map.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
    };
    if let Ok(json) = serde_json::to_vec(&file) {
        let _ = std::fs::write(cache_path, json);
    }
}

fn has_confirmed_hw_encoder(report: &EncoderCapabilityReport) -> bool {
    report.ffmpeg_gte_7
        && report.codecs.iter().any(|c| {
            matches!(
                c.best_backend,
                ResolvedBackend::Nvenc | ResolvedBackend::VideoToolbox
            )
        })
}

/// Probes local GPU hardware and auto-discovers the best working modern FFmpeg binary
/// (preferring working hardware NVENC/VideoToolbox + highest FFmpeg version).
/// Results are cached on disk keyed by `(path, mtime, size, gpu_name)`.
pub fn probe_capabilities(custom_ffmpeg_path: Option<&str>) -> EncoderCapabilityReport {
    let cache_path = default_probe_cache_path();
    probe_capabilities_with_cache(custom_ffmpeg_path, cache_path.as_deref())
}

/// Same as [`probe_capabilities`] using an explicit cache file path (useful for tests).
pub fn probe_capabilities_with_cache(
    custom_ffmpeg_path: Option<&str>,
    cache_path: Option<&Path>,
) -> EncoderCapabilityReport {
    #[allow(unused_mut)]
    let (mut gpu_name, gpu_vram_mb) = probe_nvidia_smi();
    let has_nvidia_gpu = gpu_name.is_some();
    let has_nvenc_av1_hw = gpu_name
        .as_deref()
        .map(nvidia_gpu_supports_av1_nvenc)
        .unwrap_or(false);

    #[cfg(target_os = "macos")]
    if gpu_name.is_none() {
        gpu_name = probe_macos_gpu();
    }

    let mut cache = cache_path.map(load_probe_cache).unwrap_or_default();
    let mut cache_dirty = false;

    let mut probe_or_cached = |cand: String| -> EncoderCapabilityReport {
        if let Some(key) = make_probe_cache_key(&cand, gpu_name.as_deref())
            && let Some(hit) = cache.get(&key)
        {
            return hit.clone();
        }
        let rep = probe_single_ffmpeg(
            cand.clone(),
            gpu_name.clone(),
            gpu_vram_mb,
            has_nvidia_gpu,
            has_nvenc_av1_hw,
        );
        if rep.ffmpeg_found
            && let Some(key) = make_probe_cache_key(&cand, gpu_name.as_deref())
        {
            cache.insert(key, rep.clone());
            cache_dirty = true;
        }
        rep
    };

    let result = if let Some(custom) = custom_ffmpeg_path.map(str::trim).filter(|s| !s.is_empty()) {
        probe_or_cached(custom.to_string())
    } else {
        let candidates = discover_ffmpeg_candidates();
        let mut best: Option<EncoderCapabilityReport> = None;

        for cand in candidates {
            let rep = probe_or_cached(cand);
            let short_circuit = has_confirmed_hw_encoder(&rep);
            if best
                .as_ref()
                .is_none_or(|b| score_report(&rep) > score_report(b))
            {
                best = Some(rep);
            }
            if short_circuit {
                break;
            }
        }

        best.unwrap_or_else(|| {
            probe_single_ffmpeg(
                "ffmpeg".into(),
                gpu_name,
                gpu_vram_mb,
                has_nvidia_gpu,
                has_nvenc_av1_hw,
            )
        })
    };

    if cache_dirty && let Some(path) = cache_path {
        save_probe_cache(path, &cache);
    }

    result
}

fn build_cap(
    codec: VideoCodec,
    hw: Option<(String, ResolvedBackend)>,
    sw: Option<String>,
    hdr10: bool,
    note: &str,
) -> CodecCapability {
    let (best_backend, best_encoder, hw_encoder) = if let Some((enc, be)) = hw {
        (be, Some(enc.clone()), Some(enc))
    } else if let Some(ref sw_enc) = sw {
        (ResolvedBackend::Software, Some(sw_enc.clone()), None)
    } else {
        (ResolvedBackend::Unavailable, None, None)
    };
    CodecCapability {
        codec,
        best_backend,
        best_encoder,
        hw_encoder,
        sw_encoder: sw,
        hdr10_supported: hdr10 && best_backend != ResolvedBackend::Unavailable,
        note: note.to_string(),
    }
}

/// Resolves the concrete FFmpeg encoder name & backend for the user's requested codec & backend preference.
/// Side-effect-free (no per-frame log spam).
pub fn select_encoder(
    codec: VideoCodec,
    preferred: EncodeBackend,
    hdr_mode: HdrMode,
    report: &EncoderCapabilityReport,
) -> Result<SelectedEncoder> {
    if !report.ffmpeg_found {
        bail!(
            "FFmpeg binary '{}' not found or failed to execute",
            report.ffmpeg_path
        );
    }
    if hdr_mode != HdrMode::SdrRec709 && !codec.supports_hdr10() {
        bail!(
            "Codec {} does not support HDR10/HLG; select HEVC, AV1, or ProRes",
            codec.label()
        );
    }

    let cap = report
        .capability_for(codec)
        .ok_or_else(|| anyhow::anyhow!("Missing capability entry for {:?}", codec))?;

    let pick_hw = || -> Option<SelectedEncoder> {
        let enc = cap.hw_encoder.as_ref()?;
        let backend = if enc.ends_with("_nvenc") {
            ResolvedBackend::Nvenc
        } else {
            ResolvedBackend::VideoToolbox
        };
        Some(SelectedEncoder {
            ffmpeg_encoder: enc.clone(),
            backend,
            is_10bit_capable: codec.supports_hdr10(),
        })
    };

    let pick_sw = || -> Option<SelectedEncoder> {
        let enc = cap.sw_encoder.as_ref()?;
        Some(SelectedEncoder {
            ffmpeg_encoder: enc.clone(),
            backend: ResolvedBackend::Software,
            is_10bit_capable: codec.supports_hdr10(),
        })
    };

    match preferred {
        EncodeBackend::Auto => pick_hw()
            .or_else(pick_sw)
            .ok_or_else(|| anyhow::anyhow!("No encoder available for {}", codec.label())),
        EncodeBackend::NvidiaNvenc => {
            if let Some(hw) = pick_hw().filter(|e| e.backend == ResolvedBackend::Nvenc) {
                Ok(hw)
            } else if let Some(sw) = pick_sw() {
                Ok(sw)
            } else {
                bail!(
                    "NVENC encoder unavailable for {} and no software fallback found",
                    codec.label()
                )
            }
        }
        EncodeBackend::AppleVideoToolbox => {
            if let Some(hw) = pick_hw().filter(|e| e.backend == ResolvedBackend::VideoToolbox) {
                Ok(hw)
            } else if let Some(sw) = pick_sw() {
                Ok(sw)
            } else {
                bail!(
                    "VideoToolbox unavailable for {} and no software fallback found",
                    codec.label()
                )
            }
        }
        EncodeBackend::Software => pick_sw()
            .ok_or_else(|| anyhow::anyhow!("Software encoder unavailable for {}", codec.label())),
    }
}
