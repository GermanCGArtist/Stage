//! Automatic discovery of local vanilla Minecraft client JARs.

use std::path::{Path, PathBuf};

/// Metadata for a discovered vanilla Minecraft client JAR on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredJar {
    /// Version string inferred from directory/file name (e.g. `"26.3"`, `"1.21.4"`).
    pub version: String,
    /// Absolute path to the client `.jar` file.
    pub path: PathBuf,
    /// Size of the `.jar` file in bytes.
    pub size_bytes: u64,
    /// Source launcher/store label (`"ModsUndBots"`, `"Official Minecraft"`, `"Modrinth"`).
    pub source: String,
}

/// Returns the default search directories for vanilla Minecraft client JARs on this OS.
pub fn default_version_search_roots() -> Vec<(String, PathBuf)> {
    let mut roots = Vec::new();

    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            roots.push((
                "ModsUndBots".to_string(),
                PathBuf::from(&local_app_data)
                    .join("ModsUndBots")
                    .join("ModsUndBots")
                    .join("data")
                    .join("shared")
                    .join("versions"),
            ));
            // Also check single-nested ModsUndBots path if present.
            roots.push((
                "ModsUndBots".to_string(),
                PathBuf::from(&local_app_data)
                    .join("ModsUndBots")
                    .join("data")
                    .join("shared")
                    .join("versions"),
            ));
        }
        if let Ok(app_data) = std::env::var("APPDATA") {
            let app_data = PathBuf::from(&app_data);
            roots.push((
                "Official Minecraft".to_string(),
                app_data.join(".minecraft").join("versions"),
            ));
            roots.push((
                "Modrinth".to_string(),
                app_data
                    .join("ModrinthApp")
                    .join("meta")
                    .join("versions"),
            ));
            roots.push((
                "PrismLauncher".to_string(),
                app_data
                    .join("PrismLauncher")
                    .join("libraries")
                    .join("com")
                    .join("mojang")
                    .join("minecraft"),
            ));
            roots.push((
                "MultiMC".to_string(),
                app_data
                    .join("MultiMC")
                    .join("libraries")
                    .join("com")
                    .join("mojang")
                    .join("minecraft"),
            ));
            roots.push((
                "ATLauncher".to_string(),
                app_data
                    .join("ATLauncher")
                    .join("libraries")
                    .join("com")
                    .join("mojang")
                    .join("minecraft"),
            ));
        }
        if let Ok(user_profile) = std::env::var("USERPROFILE") {
            let user_profile = PathBuf::from(&user_profile);
            roots.push((
                "CurseForge".to_string(),
                user_profile
                    .join("curseforge")
                    .join("minecraft")
                    .join("Install")
                    .join("versions"),
            ));
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            let home = PathBuf::from(&home);
            let app_support = home
                .join("Library")
                .join("Application Support");
            roots.push((
                "ModsUndBots".to_string(),
                app_support
                    .join("ModsUndBots")
                    .join("data")
                    .join("shared")
                    .join("versions"),
            ));
            roots.push((
                "Official Minecraft".to_string(),
                app_support.join("minecraft").join("versions"),
            ));
            roots.push((
                "Modrinth".to_string(),
                app_support
                    .join("ModrinthApp")
                    .join("meta")
                    .join("versions"),
            ));
            roots.push((
                "PrismLauncher".to_string(),
                app_support
                    .join("PrismLauncher")
                    .join("libraries")
                    .join("com")
                    .join("mojang")
                    .join("minecraft"),
            ));
            roots.push((
                "MultiMC".to_string(),
                app_support
                    .join("MultiMC")
                    .join("libraries")
                    .join("com")
                    .join("mojang")
                    .join("minecraft"),
            ));
            roots.push((
                "ATLauncher".to_string(),
                app_support
                    .join("ATLauncher")
                    .join("libraries")
                    .join("com")
                    .join("mojang")
                    .join("minecraft"),
            ));
            roots.push((
                "CurseForge".to_string(),
                home.join("curseforge")
                    .join("minecraft")
                    .join("Install")
                    .join("versions"),
            ));
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let home = PathBuf::from(home);
            roots.push((
                "ModsUndBots".to_string(),
                home.join(".local")
                    .join("share")
                    .join("ModsUndBots")
                    .join("data")
                    .join("shared")
                    .join("versions"),
            ));
            roots.push((
                "Official Minecraft".to_string(),
                home.join(".minecraft").join("versions"),
            ));
            roots.push((
                "Modrinth".to_string(),
                home.join(".local")
                    .join("share")
                    .join("ModrinthApp")
                    .join("meta")
                    .join("versions"),
            ));
            roots.push((
                "PrismLauncher".to_string(),
                home.join(".local")
                    .join("share")
                    .join("PrismLauncher")
                    .join("libraries")
                    .join("com")
                    .join("mojang")
                    .join("minecraft"),
            ));
            roots.push((
                "PrismLauncher (Flatpak)".to_string(),
                home.join(".var")
                    .join("app")
                    .join("org.prismlauncher.PrismLauncher")
                    .join("data")
                    .join("PrismLauncher")
                    .join("libraries")
                    .join("com")
                    .join("mojang")
                    .join("minecraft"),
            ));
            roots.push((
                "MultiMC".to_string(),
                home.join(".local")
                    .join("share")
                    .join("multimc")
                    .join("libraries")
                    .join("com")
                    .join("mojang")
                    .join("minecraft"),
            ));
            roots.push((
                "ATLauncher".to_string(),
                home.join(".local")
                    .join("share")
                    .join("ATLauncher")
                    .join("libraries")
                    .join("com")
                    .join("mojang")
                    .join("minecraft"),
            ));
            roots.push((
                "CurseForge".to_string(),
                home.join("curseforge")
                    .join("minecraft")
                    .join("Install")
                    .join("versions"),
            ));
        }
    }

    roots
}

/// Priority versions preferred when no explicit version is requested.
const PREFERRED_VERSIONS: &[&str] = &["26.3", "26.1.1", "1.21.4", "1.21.1"];

/// Scans all default OS launcher roots for vanilla Minecraft client JARs, deduplicated by path
/// and sorted by version preference (newest/supported first).
pub fn discover_vanilla_jars() -> Vec<DiscoveredJar> {
    let roots = default_version_search_roots();
    discover_jars_in_roots(&roots)
}

/// Scans the given `(source_label, versions_root)` directories for `<ver>/<ver>.jar` or
/// `<ver>/*.jar` client archives.
pub fn discover_jars_in_roots(roots: &[(String, PathBuf)]) -> Vec<DiscoveredJar> {
    let mut found = Vec::new();
    let mut seen_paths = hashbrown::HashSet::new();

    for (source, root) in roots {
        if !root.is_dir() {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(root) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                let Some(dir_name) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                // Primary pattern: `<versions>/<ver>/<ver>.jar`
                let exact_jar = path.join(format!("{dir_name}.jar"));
                if exact_jar.is_file() {
                    if let Some(jar) = inspect_jar_candidate(&exact_jar, dir_name, source)
                        && seen_paths.insert(jar.path.clone())
                    {
                        found.push(jar);
                    }
                    continue;
                }
                // Secondary pattern: `<versions>/<ver>/client.jar` or any `.jar` inside `<ver>`
                if let Ok(sub_entries) = std::fs::read_dir(&path) {
                    for sub in sub_entries.flatten() {
                        let sub_path = sub.path();
                        if sub_path
                            .extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("jar"))
                            && let Some(jar) = inspect_jar_candidate(&sub_path, dir_name, source)
                            && seen_paths.insert(jar.path.clone())
                        {
                            found.push(jar);
                            break;
                        }
                    }
                }
            } else if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("jar"))
                && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                && let Some(jar) = inspect_jar_candidate(&path, stem, source)
                && seen_paths.insert(jar.path.clone())
            {
                found.push(jar);
            }
        }
    }

    found.sort_by(|a, b| {
        version_sort_key(&b.version)
            .cmp(&version_sort_key(&a.version))
            .then_with(|| b.size_bytes.cmp(&a.size_bytes))
    });
    found
}

fn inspect_jar_candidate(path: &Path, version: &str, source: &str) -> Option<DiscoveredJar> {
    let meta = std::fs::metadata(path).ok()?;
    // Vanilla client JARs are at least several megabytes (skip tiny launcher stubs/JSONs).
    if meta.len() < 100_000 {
        return None;
    }
    Some(DiscoveredJar {
        version: version.to_string(),
        path: path.to_path_buf(),
        size_bytes: meta.len(),
        source: source.to_string(),
    })
}

/// Finds the best matching vanilla Minecraft JAR, preferring `preferred_version` if supplied,
/// then falling back to `26.3` -> `26.1.1` -> `1.21.4` -> `1.21.1` -> newest discovered.
pub fn find_best_vanilla_jar(preferred_version: Option<&str>) -> Option<DiscoveredJar> {
    let jars = discover_vanilla_jars();
    select_best_jar(&jars, preferred_version)
}

/// Selects the best JAR from a pre-discovered list.
pub fn select_best_jar(
    jars: &[DiscoveredJar],
    preferred_version: Option<&str>,
) -> Option<DiscoveredJar> {
    if jars.is_empty() {
        return None;
    }
    if let Some(pref) = preferred_version {
        let pref_trimmed = pref.trim();
        if !pref_trimmed.is_empty() {
            if let Some(exact) = jars.iter().find(|j| j.version == pref_trimmed) {
                return Some(exact.clone());
            }
            if let Some(prefix) = jars.iter().find(|j| {
                j.version.starts_with(pref_trimmed) || pref_trimmed.starts_with(&j.version)
            }) {
                return Some(prefix.clone());
            }
        }
    }
    for &wanted in PREFERRED_VERSIONS {
        if let Some(hit) = jars.iter().find(|j| j.version == wanted) {
            return Some(hit.clone());
        }
    }
    jars.first().cloned()
}

/// Parses numeric version segments so `26.3` > `26.1.1` > `1.21.4` > `1.21.1`.
fn version_sort_key(version: &str) -> (u8, Vec<u32>, String) {
    let preferred_rank = match version {
        "26.3" => 4,
        "26.1.1" => 3,
        "1.21.4" => 2,
        "1.21.1" => 1,
        _ => 0,
    };
    let nums: Vec<u32> = version
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<u32>().ok())
        .collect();
    (preferred_rank, nums, version.to_string())
}
