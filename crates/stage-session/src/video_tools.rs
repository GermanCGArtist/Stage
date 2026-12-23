use stage_encode::{EncoderCapabilityReport, probe_capabilities};

pub(crate) fn probe(custom_path: Option<&str>) -> EncoderCapabilityReport {
    if let Some(path) = custom_path.filter(|path| !path.trim().is_empty()) {
        return probe_capabilities(Some(path));
    }

    #[cfg(all(stage_bundled_ffmpeg, feature = "bundled-ffmpeg"))]
    match bundled_ffmpeg() {
        Ok(path) => {
            let report = probe_capabilities(Some(&path.to_string_lossy()));
            if report.ffmpeg_found {
                return report;
            }
            tracing::warn!(path = %path.display(), "Could not run bundled FFmpeg");
        }
        Err(error) => tracing::warn!(%error, "Could not prepare bundled FFmpeg"),
    }

    probe_capabilities(None)
}

#[cfg(all(stage_bundled_ffmpeg, feature = "bundled-ffmpeg"))]
fn bundled_ffmpeg() -> anyhow::Result<std::path::PathBuf> {
    use std::{fs, io::Write as _, path::PathBuf};

    use anyhow::Context as _;
    use sha2::{Digest, Sha256};

    const BINARY: &[u8] = include_bytes!(env!("STAGE_BUNDLED_FFMPEG"));
    let data_dir = match std::env::consts::OS {
        "windows" => std::env::var_os("LOCALAPPDATA").map(PathBuf::from),
        "macos" => std::env::var_os("HOME").map(|home| PathBuf::from(home).join("Library/Caches")),
        _ => std::env::var_os("XDG_CACHE_HOME")
            .filter(|dir| !dir.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache"))),
    }
    .context("No user cache directory for FFmpeg")?;
    let digest = Sha256::digest(BINARY);
    let folder = data_dir
        .join("Stage")
        .join("ffmpeg")
        .join(format!("{digest:x}"));
    let path = folder.join(format!("ffmpeg{}", std::env::consts::EXE_SUFFIX));
    let verified = || fs::read(&path).is_ok_and(|bytes| Sha256::digest(bytes) == digest);
    if verified() {
        return Ok(path);
    }

    fs::create_dir_all(&folder)?;
    let mut staged = tempfile::NamedTempFile::new_in(&folder)?;
    staged.write_all(BINARY)?;
    staged.as_file().sync_all()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;

        staged
            .as_file()
            .set_permissions(fs::Permissions::from_mode(0o755))?;
    }
    if let Err(error) = staged.into_temp_path().persist(&path) {
        // A second instance may already have installed and started this executable.
        if !verified() {
            return Err(error.into());
        }
    }
    Ok(path)
}
