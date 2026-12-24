//! Keeps the color table of a project in memory.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::SystemTime;

use stage_types::{Lut, LutSettings, StageProject};

#[derive(Default)]
pub(crate) struct LutCache {
    settings: LutSettings,
    /// Notices when another program writes the file again.
    changed: Option<SystemTime>,
    whole: Option<(PathBuf, Lut)>,
    result: Option<Result<Arc<Lut>, String>>,
}

impl LutCache {
    /// The table mixed as strongly as the project says. `None` when it has none.
    pub fn get(&mut self, project: &StageProject) -> Option<Result<Arc<Lut>, String>> {
        let settings = &project.look.lut;
        let file = settings.file.as_ref()?;
        if settings.strength <= 0.0 {
            return None;
        }
        let changed = std::fs::metadata(file)
            .and_then(|data| data.modified())
            .ok();
        if changed != self.changed {
            self.whole = None;
        }
        if self.result.is_none() || self.settings != *settings || changed != self.changed {
            self.changed = changed;
            self.settings = settings.clone();
            let loaded = match &self.whole {
                Some((known, _)) if known == file => Ok(()),
                _ => Lut::load(file).map(|lut| self.whole = Some((file.clone(), lut))),
            };
            self.result = Some(loaded.map(|()| {
                let (_, lut) = self.whole.as_ref().expect("the table was just loaded");
                Arc::new(lut.with_strength(settings.strength))
            }));
        }
        self.result.clone()
    }
}
