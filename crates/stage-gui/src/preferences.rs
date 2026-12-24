//! Editor preferences: everything that belongs to the person rather than the project.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use stage_ui::ThemePreset;

use crate::layout::LayoutPrefs;

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Preferences {
    theme: String,
    pub layout: LayoutPrefs,
    /// Agents and scripts of this user may connect to the editor.
    pub automation: bool,
}

impl Preferences {
    pub fn theme(&self) -> ThemePreset {
        ThemePreset::from_id(&self.theme)
    }

    pub fn set_theme(&mut self, theme: ThemePreset) {
        self.theme = theme.id().to_owned();
    }
}

/// Reads preferences once and writes them back shortly after they change.
pub(crate) struct PreferenceStore {
    path: Option<PathBuf>,
    saved: Preferences,
    changed_at: Option<(Preferences, Instant)>,
}

const SETTLE: Duration = Duration::from_millis(600);

impl PreferenceStore {
    pub fn load() -> Self {
        Self::load_from(stage_types::paths::config_dir().map(|dir| dir.join("preferences.json")))
    }

    fn load_from(path: Option<PathBuf>) -> Self {
        let saved = path
            .as_ref()
            .and_then(|path| match std::fs::read(path) {
                Ok(bytes) => serde_json::from_slice(&bytes)
                    .inspect_err(|error| {
                        tracing::warn!("Ignoring damaged {}: {error}", path.display());
                    })
                    .ok(),
                Err(_) => None,
            })
            .unwrap_or_default();
        Self {
            path,
            saved,
            changed_at: None,
        }
    }

    pub fn saved(&self) -> &Preferences {
        &self.saved
    }

    /// Saves once the values have settled. Returns how long to wait before calling again.
    pub fn sync(&mut self, current: &Preferences) -> Option<Duration> {
        if *current == self.saved {
            self.changed_at = None;
            return None;
        }
        match &self.changed_at {
            Some((pending, since)) if pending == current => {
                let waited = since.elapsed();
                if waited < SETTLE {
                    return Some(SETTLE - waited);
                }
                self.flush(current);
                None
            }
            _ => {
                self.changed_at = Some((current.clone(), Instant::now()));
                Some(SETTLE)
            }
        }
    }

    pub fn flush(&mut self, current: &Preferences) {
        self.changed_at = None;
        if *current == self.saved {
            return;
        }
        if let Some(path) = &self.path {
            let result = serde_json::to_vec_pretty(current)
                .map_err(std::io::Error::other)
                .and_then(|bytes| stage_types::paths::write_atomic(path, &bytes));
            if let Err(error) = result {
                tracing::warn!("Could not save {}: {error}", path.display());
            }
        }
        // A failed write is not retried every frame.
        self.saved = current.clone();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preferences_survive_a_restart_and_damage() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("preferences.json");
        let mut store = PreferenceStore::load_from(Some(path.clone()));
        let mut prefs = store.saved().clone();
        prefs.set_theme(ThemePreset::TokyoNight);
        prefs.layout.rail.size = 333.0;
        prefs.layout.inspector.pinned = true;
        assert!(
            store.sync(&prefs).is_some(),
            "waits for the value to settle"
        );
        assert!(!path.exists());
        store.flush(&prefs);

        let again = PreferenceStore::load_from(Some(path.clone()));
        assert_eq!(*again.saved(), prefs);

        std::fs::write(&path, b"{ not json").unwrap();
        assert_eq!(
            *PreferenceStore::load_from(Some(path)).saved(),
            Preferences::default()
        );
    }
}
