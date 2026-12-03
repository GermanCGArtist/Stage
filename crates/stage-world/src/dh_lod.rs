//! Distant Horizons `.sqlite` LOD database discovery helper.
//!
//! Scans Flashback `metadata.json` `distantHorizonPaths` entries and nearby filesystem
//! locations for `DistantHorizons.sqlite` databases, validating the SQLite 3 magic header
//! safely without failing or crashing if absent.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use hashbrown::HashSet;

const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";

/// Metadata for one discovered Distant Horizons `.sqlite` LOD database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistantHorizonsDb {
    pub path: PathBuf,
    /// Inferred Minecraft dimension hint (e.g. `"overworld"`, `"the_nether"`, `"the_end"`).
    pub dimension_hint: Option<String>,
    pub size_bytes: u64,
    /// `true` when the file starts with the 16-byte `"SQLite format 3\0"` magic header.
    pub sqlite_header_valid: bool,
}

/// Summary of Distant Horizons `.sqlite` availability for a replay or workspace.
#[derive(Debug, Clone, Default)]
pub struct DistantHorizonsInfo {
    pub available: bool,
    pub databases: Vec<DistantHorizonsDb>,
    pub total_size_bytes: u64,
    pub status_summary: String,
}

impl DistantHorizonsInfo {
    /// Returns the largest valid `.sqlite` database, preferring the Overworld if present.
    pub fn primary_database(&self) -> Option<&DistantHorizonsDb> {
        self.databases
            .iter()
            .filter(|db| db.sqlite_header_valid)
            .max_by_key(|db| {
                let overworld_bonus =
                    u8::from(db.dimension_hint.as_deref() == Some("overworld"));
                (overworld_bonus, db.size_bytes)
            })
    }
}

/// Discovers Distant Horizons `.sqlite` databases from explicit `metadata_dh_paths`
/// (e.g. Flashback `metadata.json` `distantHorizonPaths`) and standard locations near
/// `replay_path` (same folder, parent folder, `Distant_Horizons_server_data`, etc.).
///
/// Never errors or panics if no databases exist or directories are unreadable.
pub fn discover_distant_horizons(
    replay_path: Option<&Path>,
    metadata_dh_paths: &[String],
) -> DistantHorizonsInfo {
    let mut databases = Vec::new();
    let mut seen = HashSet::new();

    let base_dir = replay_path.and_then(|p| {
        if p.is_dir() {
            Some(p.to_path_buf())
        } else {
            p.parent().map(Path::to_path_buf)
        }
    });

    // 1. Inspect explicit `distantHorizonPaths` from replay metadata
    for raw in metadata_dh_paths {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let candidate = PathBuf::from(trimmed);
        if candidate.is_absolute() {
            collect_dh_path(&candidate, 3, &mut seen, &mut databases);
        } else if let Some(ref base) = base_dir {
            collect_dh_path(&base.join(&candidate), 3, &mut seen, &mut databases);
        }
    }

    // 2. If replay_path is an unpacked directory containing `metadata.json`, inspect any
    //    `distantHorizonPaths` / `distant_horizon_paths` array inside it without external JSON deps.
    if let Some(rp) = replay_path
        && rp.is_dir()
    {
        for extra in extract_dh_paths_from_metadata_file(&rp.join("metadata.json")) {
            let p = PathBuf::from(&extra);
            if p.is_absolute() {
                collect_dh_path(&p, 3, &mut seen, &mut databases);
            } else {
                collect_dh_path(&rp.join(&p), 3, &mut seen, &mut databases);
            }
        }
    }

    // 3. Scan common Distant Horizons locations near `replay_path`
    if let Some(ref base) = base_dir {
        let mut nearby = vec![
            base.join("DistantHorizons.sqlite"),
            base.join("data").join("DistantHorizons.sqlite"),
            base.join("Distant_Horizons_server_data"),
            base.join("distant_horizons"),
        ];
        if let Some(parent) = base.parent() {
            nearby.push(parent.join("DistantHorizons.sqlite"));
            nearby.push(parent.join("Distant_Horizons_server_data"));
        }
        for p in nearby {
            collect_dh_path(&p, 3, &mut seen, &mut databases);
        }
    }

    databases.sort_by(|a, b| {
        b.sqlite_header_valid
            .cmp(&a.sqlite_header_valid)
            .then_with(|| b.size_bytes.cmp(&a.size_bytes))
            .then_with(|| a.path.cmp(&b.path))
    });

    let valid_count = databases.iter().filter(|d| d.sqlite_header_valid).count();
    let total_size_bytes: u64 = databases.iter().map(|d| d.size_bytes).sum();
    let available = valid_count > 0;
    let status_summary = if available {
        let mb = (total_size_bytes as f64) / (1024.0 * 1024.0);
        format!("DH SQLite: {valid_count} DB ({mb:.1} MB)")
    } else {
        "DH SQLite: none (using built-in 2x/4x/8x LODs)".to_string()
    };

    DistantHorizonsInfo {
        available,
        databases,
        total_size_bytes,
        status_summary,
    }
}

/// Convenience wrapper discovering Distant Horizons `.sqlite` files near a replay archive or folder.
pub fn discover_distant_horizons_for_replay(replay_path: &Path) -> DistantHorizonsInfo {
    discover_distant_horizons(Some(replay_path), &[])
}

fn collect_dh_path(
    path: &Path,
    max_depth: u8,
    seen: &mut HashSet<PathBuf>,
    out: &mut Vec<DistantHorizonsDb>,
) {
    if !path.exists() {
        return;
    }
    if path.is_file() {
        if is_sqlite_candidate_file(path) {
            let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
            if seen.insert(canonical.clone())
                && let Some(db) = inspect_sqlite_file(&canonical)
            {
                out.push(db);
            }
        }
        return;
    }
    if max_depth == 0 || !path.is_dir() {
        return;
    }
    let Ok(rd) = std::fs::read_dir(path) else {
        return;
    };
    // Cap entries per directory so we never stall on huge unrelated directories.
    for entry in rd.flatten().take(128) {
        let child = entry.path();
        if child.is_file() {
            if is_sqlite_candidate_file(&child) {
                let canonical = std::fs::canonicalize(&child).unwrap_or(child);
                if seen.insert(canonical.clone())
                    && let Some(db) = inspect_sqlite_file(&canonical)
                {
                    out.push(db);
                }
            }
        } else if child.is_dir() {
            collect_dh_path(&child, max_depth - 1, seen, out);
        }
    }
}

fn is_sqlite_candidate_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("sqlite") || ext.eq_ignore_ascii_case("db"))
}

fn inspect_sqlite_file(path: &Path) -> Option<DistantHorizonsDb> {
    let meta = std::fs::metadata(path).ok()?;
    let size_bytes = meta.len();
    let mut header = [0u8; 16];
    let sqlite_header_valid = if size_bytes >= 16 {
        File::open(path)
            .and_then(|mut f| f.read_exact(&mut header))
            .is_ok()
            && &header == SQLITE_MAGIC
    } else {
        false
    };
    let dimension_hint = infer_dimension_hint(path);
    Some(DistantHorizonsDb {
        path: path.to_path_buf(),
        dimension_hint,
        size_bytes,
        sqlite_header_valid,
    })
}

fn infer_dimension_hint(path: &Path) -> Option<String> {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    if lower.contains("nether") || lower.contains("dim-1") {
        Some("the_nether".to_string())
    } else if lower.contains("the_end") || lower.contains("dim1") {
        Some("the_end".to_string())
    } else if lower.contains("overworld")
        || lower.contains("minecraft_overworld")
        || lower.contains("distant_horizons")
    {
        Some("overworld".to_string())
    } else {
        None
    }
}

/// Lightweight parser for `"distantHorizonPaths": [...]` inside a replay `metadata.json`.
fn extract_dh_paths_from_metadata_file(path: &Path) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for key in ["\"distantHorizonPaths\"", "\"distant_horizon_paths\""] {
        if let Some(pos) = text.find(key) {
            let rest = &text[pos + key.len()..];
            if let Some(open) = rest.find('[')
                && let Some(close) = rest[open..].find(']')
            {
                let inner = &rest[open + 1..open + close];
                for part in inner.split(',') {
                    let s = part.trim().trim_matches('"').replace("\\\\", "\\");
                    if !s.is_empty() {
                        out.push(s);
                    }
                }
            }
        }
    }
    out
}
