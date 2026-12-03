//! ModsUndBots replay session discovery for 1-click Stage import.
//!
//! Scans `%LOCALAPPDATA%\ModsUndBots\ModsUndBots\data\replays` (including `raw/<session>/`
//! with `.manhattan-clip.json` sidecars and `spliced/*.zip`) and groups clips into
//! [`MubReplaySession`] summaries.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Deserializer, Serialize};
use stage_types::{ClipSourceKind, FlashbackClipRef, MubSessionSummary};

use crate::archive::FlashbackArchive;
use crate::types::Result;

const CLIP_SIDECAR_SUFFIX: &str = ".manhattan-clip.json";

fn de_null_string<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawClipSidecar {
    #[serde(default, deserialize_with = "de_null_string")]
    job_id: String,
    #[serde(default, deserialize_with = "de_null_string")]
    project_name: String,
    #[serde(default, deserialize_with = "de_null_string")]
    session_id: String,
    #[serde(default, deserialize_with = "de_null_string")]
    slot_id: String,
    #[serde(default)]
    segment_seq: u32,
    #[serde(default, deserialize_with = "de_null_string")]
    bot_name: String,
    #[serde(default, deserialize_with = "de_null_string")]
    dimension: String,
    #[serde(default, deserialize_with = "de_null_string")]
    mc_version: String,
    #[serde(default)]
    clip_file: Option<String>,
    #[serde(default)]
    start_utc_ms: i64,
    #[serde(default)]
    end_utc_ms: i64,
    #[serde(default)]
    duration_ticks: u64,
    #[serde(default)]
    file_size_bytes: Option<u64>,
}

/// Summary of one Flashback clip inside a ModsUndBots session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MubClipSummary {
    pub clip_id: String,
    pub zip_path: PathBuf,
    pub sidecar_path: Option<PathBuf>,
    pub segment_seq: u32,
    pub slot_id: String,
    pub bot_name: String,
    pub mc_version: String,
    pub data_version: u32,
    pub dimension: String,
    pub duration_ticks: u64,
    pub file_size_bytes: u64,
    pub start_utc_ms: i64,
    pub end_utc_ms: i64,
    pub zip_exists: bool,
}

/// Summary of a ModsUndBots replay session ready for 1-click import into Stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MubReplaySession {
    pub session_id: String,
    pub job_id: String,
    pub project_name: String,
    pub mc_version: String,
    pub dimension: String,
    pub is_spliced: bool,
    pub clips: Vec<MubClipSummary>,
    pub total_ticks: u64,
    pub total_bytes: u64,
    pub bots: Vec<String>,
    pub start_utc_ms: i64,
    pub end_utc_ms: i64,
    pub raw_dir: Option<PathBuf>,
}

impl MubReplaySession {
    /// Convert all existing clips in this session into Stage [`FlashbackClipRef`] entries.
    pub fn to_clip_refs(&self) -> Vec<FlashbackClipRef> {
        self.clips
            .iter()
            .filter(|c| c.zip_exists)
            .enumerate()
            .map(|(i, c)| FlashbackClipRef {
                id: format!("mub_{}_{:03}", self.session_id, i + 1),
                name: c.clip_id.clone(),
                path: c.zip_path.to_string_lossy().into_owned(),
                mc_version: if c.mc_version.is_empty() {
                    self.mc_version.clone()
                } else {
                    c.mc_version.clone()
                },
                data_version: c.data_version,
                bot_name: c.bot_name.clone(),
                total_ticks: c.duration_ticks,
                trim_in_ticks: 0,
                trim_out_ticks: c.duration_ticks,
                file_size_bytes: c.file_size_bytes,
                chunk_count: 0,
                color_slot: (i % 6) as u8,
                enabled: true,
                source_kind: if c.zip_path.is_dir() {
                    ClipSourceKind::FlashbackDir
                } else {
                    ClipSourceKind::FlashbackZip
                },
            })
            .collect()
    }

    /// Convert directly into a `stage_types::MubSessionSummary` for the GUI import modal.
    pub fn to_stage_summary(&self) -> MubSessionSummary {
        MubSessionSummary {
            session_id: self.session_id.clone(),
            project_name: self.project_name.clone(),
            job_id: self.job_id.clone(),
            session_dir: self
                .raw_dir
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default(),
            mc_version: self.mc_version.clone(),
            is_spliced: self.is_spliced,
            total_ticks: self.total_ticks,
            total_bytes: self.total_bytes,
            bots: self.bots.clone(),
            clips: self
                .clips
                .iter()
                .filter(|c| c.zip_exists)
                .map(|c| stage_types::MubClipSummary {
                    path: c.zip_path.to_string_lossy().into_owned(),
                    name: c.clip_id.clone(),
                    bot_name: c.bot_name.clone(),
                    mc_version: if c.mc_version.is_empty() {
                        self.mc_version.clone()
                    } else {
                        c.mc_version.clone()
                    },
                    data_version: c.data_version,
                    total_ticks: c.duration_ticks,
                    file_size_bytes: c.file_size_bytes,
                    source_kind: if c.zip_path.is_dir() {
                        ClipSourceKind::FlashbackDir
                    } else {
                        ClipSourceKind::FlashbackZip
                    },
                })
                .collect(),
        }
    }
}

/// Convenience helper returning `stage_types::MubSessionSummary` directly for the GUI modal.
pub fn scan_default_mub_summaries() -> Result<Vec<MubSessionSummary>> {
    Ok(scan_default_mub_replays()?
        .iter()
        .map(MubReplaySession::to_stage_summary)
        .collect())
}

/// Locate the default ModsUndBots `data/replays` directory on this machine.
pub fn default_mub_replays_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
            return Some(
                PathBuf::from(local)
                    .join("ModsUndBots")
                    .join("ModsUndBots")
                    .join("data")
                    .join("replays"),
            );
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            return Some(
                PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("ModsUndBots")
                    .join("data")
                    .join("replays"),
            );
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(xdg).join("ModsUndBots").join("data").join("replays"));
        }
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            return Some(
                PathBuf::from(home)
                    .join(".local")
                    .join("share")
                    .join("ModsUndBots")
                    .join("data")
                    .join("replays"),
            );
        }
    }
    None
}

/// Scan the default `%LOCALAPPDATA%\ModsUndBots\ModsUndBots\data\replays` directory.
///
/// Returns an empty `Vec` if the directory does not exist on this machine.
pub fn scan_default_mub_replays() -> Result<Vec<MubReplaySession>> {
    match default_mub_replays_dir() {
        Some(dir) if dir.is_dir() => scan_mub_replays_dir(&dir),
        _ => Ok(Vec::new()),
    }
}

/// Scan a ModsUndBots `replays` directory (`raw/*` with `.manhattan-clip.json` sidecars + `spliced/*.zip`).
pub fn scan_mub_replays_dir(replays_root: &Path) -> Result<Vec<MubReplaySession>> {
    if !replays_root.is_dir() {
        return Ok(Vec::new());
    }

    let mut sessions = Vec::new();

    // 1. Scan raw/ sessions via .manhattan-clip.json sidecars (and fallback raw .zip clips).
    let raw_dir = replays_root.join("raw");
    let mut raw_clips_by_session: HashMap<String, Vec<(MubClipSummary, String, String)>> =
        HashMap::new();
    let mut seen_zips: HashSet<PathBuf> = HashSet::new();

    if raw_dir.is_dir() {
        collect_sidecars(
            &raw_dir,
            0,
            2,
            &mut raw_clips_by_session,
            &mut seen_zips,
        );
        // Also pick up any standalone .zip inside raw/<session>/ without a sidecar
        collect_orphan_raw_zips(&raw_dir, &mut raw_clips_by_session, &mut seen_zips);
    } else {
        // Allow pointing directly at a single session folder containing .manhattan-clip.json / .zip files
        collect_sidecars(
            replays_root,
            0,
            1,
            &mut raw_clips_by_session,
            &mut seen_zips,
        );
    }

    for (session_id, mut items) in raw_clips_by_session {
        items.sort_by(|a, b| {
            a.0.segment_seq
                .cmp(&b.0.segment_seq)
                .then_with(|| a.0.start_utc_ms.cmp(&b.0.start_utc_ms))
                .then_with(|| a.0.clip_id.cmp(&b.0.clip_id))
        });

        let mut job_id = String::new();
        let mut project_name = String::new();
        let mut mc_version = String::new();
        let mut dimension = String::new();
        let mut total_ticks = 0u64;
        let mut total_bytes = 0u64;
        let mut start_utc_ms = i64::MAX;
        let mut end_utc_ms = 0i64;
        let mut bots = Vec::new();
        let mut bot_seen = HashSet::new();
        let mut first_dir = None;

        let mut clips = Vec::with_capacity(items.len());
        for (clip, c_job, c_proj) in items {
            if job_id.is_empty() && !c_job.is_empty() {
                job_id = c_job;
            }
            if project_name.is_empty() && !c_proj.is_empty() {
                project_name = c_proj;
            }
            if mc_version.is_empty() && !clip.mc_version.is_empty() {
                mc_version = clip.mc_version.clone();
            }
            if dimension.is_empty() && !clip.dimension.is_empty() {
                dimension = clip.dimension.clone();
            }
            if first_dir.is_none() {
                first_dir = clip.zip_path.parent().map(Path::to_path_buf);
            }
            if clip.zip_exists {
                total_ticks = total_ticks.saturating_add(clip.duration_ticks);
                total_bytes = total_bytes.saturating_add(clip.file_size_bytes);
            }
            if clip.start_utc_ms > 0 {
                start_utc_ms = start_utc_ms.min(clip.start_utc_ms);
            }
            if clip.end_utc_ms > 0 {
                end_utc_ms = end_utc_ms.max(clip.end_utc_ms);
            }
            if !clip.bot_name.is_empty() && bot_seen.insert(clip.bot_name.clone()) {
                bots.push(clip.bot_name.clone());
            }
            clips.push(clip);
        }

        if start_utc_ms == i64::MAX {
            start_utc_ms = 0;
        }
        if project_name.is_empty() {
            project_name = session_id.clone();
        }

        // Only keep sessions that have at least one existing clip file
        if clips.iter().any(|c| c.zip_exists) {
            sessions.push(MubReplaySession {
                session_id,
                job_id,
                project_name,
                mc_version,
                dimension,
                is_spliced: false,
                clips,
                total_ticks,
                total_bytes,
                bots,
                start_utc_ms,
                end_utc_ms,
                raw_dir: first_dir,
            });
        }
    }

    // 2. Scan spliced/*.zip
    let spliced_dir = replays_root.join("spliced");
    if spliced_dir.is_dir()
        && let Ok(entries) = std::fs::read_dir(&spliced_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let is_zip = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("zip"));
                if !is_zip {
                    continue;
                }
                if let Ok(archive) = FlashbackArchive::open(&path) {
                    let meta = archive.metadata();
                    let stem = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("spliced")
                        .to_string();
                    let name = if meta.name.is_empty() {
                        stem.clone()
                    } else {
                        meta.name.clone()
                    };
                    let clip = MubClipSummary {
                        clip_id: stem.clone(),
                        zip_path: path.clone(),
                        sidecar_path: None,
                        segment_seq: 1,
                        slot_id: "spliced".into(),
                        bot_name: "spliced".into(),
                        mc_version: meta.version_string.clone(),
                        data_version: meta.data_version.max(0) as u32,
                        dimension: String::new(),
                        duration_ticks: meta.total_ticks,
                        file_size_bytes: archive.file_size_bytes(),
                        start_utc_ms: 0,
                        end_utc_ms: 0,
                        zip_exists: true,
                    };
                    sessions.push(MubReplaySession {
                        session_id: format!("spliced:{stem}"),
                        job_id: String::new(),
                        project_name: name,
                        mc_version: meta.version_string.clone(),
                        dimension: String::new(),
                        is_spliced: true,
                        total_ticks: meta.total_ticks,
                        total_bytes: archive.file_size_bytes(),
                        bots: Vec::new(),
                        start_utc_ms: 0,
                        end_utc_ms: 0,
                        raw_dir: Some(spliced_dir.clone()),
                        clips: vec![clip],
                    });
                }
            }
        }

    // Newest sessions first
    sessions.sort_by(|a, b| {
        b.start_utc_ms
            .cmp(&a.start_utc_ms)
            .then_with(|| a.session_id.cmp(&b.session_id))
    });

    Ok(sessions)
}

fn collect_sidecars(
    dir: &Path,
    depth: usize,
    max_depth: usize,
    out: &mut HashMap<String, Vec<(MubClipSummary, String, String)>>,
    seen_zips: &mut HashSet<PathBuf>,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            if depth < max_depth {
                collect_sidecars(&path, depth + 1, max_depth, out, seen_zips);
            }
            continue;
        }
        if !ft.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !fname.ends_with(CLIP_SIDECAR_SUFFIX) {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(sc) = serde_json::from_str::<RawClipSidecar>(&raw) else {
            continue;
        };
        let stem = fname.strip_suffix(CLIP_SIDECAR_SUFFIX).unwrap_or(fname);
        let zip_path = sc
            .clip_file
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|cf| path.parent().unwrap_or(dir).join(cf))
            .unwrap_or_else(|| path.with_file_name(format!("{stem}.zip")));

        let zip_meta = std::fs::metadata(&zip_path).ok();
        let zip_exists = zip_meta.as_ref().is_some_and(|m| m.is_file());
        let file_size_bytes = zip_meta
            .map(|m| m.len())
            .or(sc.file_size_bytes)
            .unwrap_or(0);

        let canon = std::fs::canonicalize(&zip_path).unwrap_or_else(|_| zip_path.clone());
        seen_zips.insert(canon);

        let session_id = if sc.session_id.trim().is_empty() {
            dir.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string()
        } else {
            sc.session_id.clone()
        };

        let data_version = infer_data_version_from_mc(&sc.mc_version);

        let clip = MubClipSummary {
            clip_id: stem.to_string(),
            zip_path,
            sidecar_path: Some(path),
            segment_seq: sc.segment_seq,
            slot_id: sc.slot_id,
            bot_name: sc.bot_name,
            mc_version: sc.mc_version,
            data_version,
            dimension: sc.dimension,
            duration_ticks: sc.duration_ticks,
            file_size_bytes,
            start_utc_ms: sc.start_utc_ms,
            end_utc_ms: sc.end_utc_ms,
            zip_exists,
        };
        out.entry(session_id)
            .or_default()
            .push((clip, sc.job_id, sc.project_name));
    }
}

fn collect_orphan_raw_zips(
    raw_dir: &Path,
    out: &mut HashMap<String, Vec<(MubClipSummary, String, String)>>,
    seen_zips: &mut HashSet<PathBuf>,
) {
    let Ok(session_dirs) = std::fs::read_dir(raw_dir) else {
        return;
    };
    for sdir_entry in session_dirs.flatten() {
        let sdir = sdir_entry.path();
        if !sdir.is_dir() {
            continue;
        }
        let session_id = sdir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        let Ok(files) = std::fs::read_dir(&sdir) else {
            continue;
        };
        for fentry in files.flatten() {
            let path = fentry.path();
            if !path.is_file() {
                continue;
            }
            if !path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
            {
                continue;
            }
            let canon = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if !seen_zips.insert(canon) {
                continue;
            }
            let Ok(archive) = FlashbackArchive::open(&path) else {
                continue;
            };
            let meta = archive.metadata();
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("clip")
                .to_string();
            let clip = MubClipSummary {
                clip_id: stem,
                zip_path: path,
                sidecar_path: None,
                segment_seq: 0,
                slot_id: "main".into(),
                bot_name: String::new(),
                mc_version: meta.version_string.clone(),
                data_version: meta.data_version.max(0) as u32,
                dimension: String::new(),
                duration_ticks: meta.total_ticks,
                file_size_bytes: archive.file_size_bytes(),
                start_utc_ms: 0,
                end_utc_ms: 0,
                zip_exists: true,
            };
            out.entry(session_id.clone())
                .or_default()
                .push((clip, String::new(), meta.name.clone()));
        }
    }
}

fn infer_data_version_from_mc(mc_version: &str) -> u32 {
    if mc_version.starts_with("26.3") {
        5023
    } else if mc_version.starts_with("26.1") {
        4788
    } else if mc_version.starts_with("1.21.4") {
        4189
    } else if mc_version.starts_with("1.21.3") || mc_version.starts_with("1.21.2") {
        4082
    } else if mc_version.starts_with("1.21.1") || mc_version == "1.21" {
        3955
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_real_mub_replays_if_present() {
        let sessions = scan_default_mub_replays().unwrap();
        if let Some(dir) = default_mub_replays_dir()
            && dir.is_dir() {
                assert!(!sessions.is_empty(), "expected at least one MUB replay session");
                let first = &sessions[0];
                let summary = first.to_stage_summary();
                assert_eq!(summary.session_id, first.session_id);
                assert!(!summary.clips.is_empty());
                let refs = first.to_clip_refs();
                assert_eq!(refs.len(), summary.clips.len());
            }
    }
}
