//! Per-user folders shared by the editor, the render queue and automation clients.

use std::io::Write as _;
use std::path::{Path, PathBuf};

/// Overrides [`config_dir`]. Tests and scripted runs use it to leave the user's settings alone.
pub const CONFIG_DIR_ENV: &str = "STAGE_CONFIG_DIR";

/// Folder that holds Stage preferences, the render queue and live session descriptors.
pub fn config_dir() -> Option<PathBuf> {
    let var = |name: &str| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if let Some(dir) = var(CONFIG_DIR_ENV) {
        return Some(dir);
    }
    match std::env::consts::OS {
        "windows" => var("LOCALAPPDATA").map(|dir| dir.join("Stage")),
        "macos" => var("HOME").map(|dir| dir.join("Library/Application Support/Stage")),
        _ => var("XDG_CONFIG_HOME")
            .or_else(|| var("HOME").map(|dir| dir.join(".config")))
            .map(|dir| dir.join("stage")),
    }
}

/// Replaces `path` in one step, so a crash leaves either the old or the new contents.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let folder = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(folder) = folder {
        std::fs::create_dir_all(folder)?;
    }
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{}.tmp", std::process::id()));
    let staged = path.with_file_name(name);
    let result = std::fs::File::create(&staged)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_all()
        })
        .and_then(|()| std::fs::rename(&staged, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&staged);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_writes_replace_the_file_and_leave_nothing_behind() {
        let dir = std::env::temp_dir().join(format!("stage-paths-{}", std::process::id()));
        let file = dir.join("nested").join("settings.json");
        write_atomic(&file, b"one").unwrap();
        write_atomic(&file, b"two").unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"two");
        assert_eq!(
            std::fs::read_dir(file.parent().unwrap()).unwrap().count(),
            1
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
