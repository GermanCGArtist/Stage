//! Copies of unsaved work, offered again after a crash or after closing without saving.

use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use eframe::egui;
use serde::{Deserialize, Serialize};
use stage_types::{StageProject, paths};
use stage_ui::{self as theme, ButtonTone, Palette};

use crate::StageApp;

const INTERVAL: Duration = Duration::from_secs(20);

#[derive(Serialize, Deserialize)]
struct Copy {
    /// The file the project was opened from or saved to.
    file: Option<PathBuf>,
    project: StageProject,
}

struct Found {
    path: PathBuf,
    changed: Option<SystemTime>,
    copy: Copy,
    /// Keeps other windows from offering the same copy.
    lock: File,
}

/// The copy of one project that was open in this window.
struct Kept {
    /// [`stage_edit::History::document`] of the project.
    document: u64,
    path: PathBuf,
    written: StageProject,
    /// Shows other windows that we are still running.
    _lock: File,
}

#[derive(Default)]
pub(crate) struct Autosave {
    folder: Option<PathBuf>,
    last_check: Option<Instant>,
    /// Revision of the edit history at that time.
    checked: u64,
    /// Work that was replaced by another project without saving stays here too.
    kept: Vec<Kept>,
    found: Vec<Found>,
    /// The recovered copy whose project is being opened.
    opening: Option<Found>,
}

fn lock_path(copy: &Path) -> PathBuf {
    copy.with_extension("lock")
}

fn remove(copy: &Path) {
    let _ = std::fs::remove_file(copy);
    let _ = std::fs::remove_file(lock_path(copy));
}

/// Copies left by windows that are no longer open, newest first.
fn find(folder: &Path) -> Vec<Found> {
    let mut found: Vec<Found> = std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|kind| kind == "json"))
        .filter_map(|path| {
            let lock = File::create(lock_path(&path)).ok()?;
            match lock.try_lock() {
                Ok(()) => {}
                Err(TryLockError::WouldBlock | TryLockError::Error(_)) => return None,
            }
            let copy = serde_json::from_slice(&std::fs::read(&path).ok()?).ok()?;
            let changed = path.metadata().and_then(|file| file.modified()).ok();
            Some(Found {
                path,
                changed,
                copy,
                lock,
            })
        })
        .collect();
    found.sort_by_key(|found| std::cmp::Reverse(found.changed));
    found
}

impl Autosave {
    pub fn start(folder: Option<PathBuf>) -> Self {
        Self {
            found: folder.as_deref().map(find).unwrap_or_default(),
            folder,
            ..Self::default()
        }
    }

    fn has_copy(&self, document: u64) -> bool {
        self.kept.iter().any(|kept| kept.document == document)
    }

    /// Another project is about to be opened, so a recovery that never got there is over.
    pub fn forget_opening(&mut self) {
        self.opening = None;
    }

    /// The project being opened is on screen. A recovered one goes on with its own copy.
    pub fn opened(&mut self, document: u64) {
        if let Some(found) = self.opening.take() {
            self.kept.push(Kept {
                document,
                path: found.path,
                written: found.copy.project,
                _lock: found.lock,
            });
        }
    }

    /// Brings the copy of one project up to date, or removes it once the work is saved.
    fn update(
        &mut self,
        document: u64,
        project: &StageProject,
        file: Option<&Path>,
        unsaved: bool,
    ) -> std::io::Result<()> {
        let Some(folder) = &self.folder else {
            return Ok(());
        };
        let index = self.kept.iter().position(|kept| kept.document == document);
        if !unsaved {
            if let Some(index) = index {
                remove(&self.kept.remove(index).path);
            }
            return Ok(());
        }
        if index.is_some_and(|index| self.kept[index].written == *project) {
            return Ok(());
        }
        let copy = Copy {
            file: file.map(Path::to_owned),
            project: project.clone(),
        };
        let bytes = serde_json::to_vec(&copy)?;
        if let Some(index) = index {
            paths::write_atomic(&self.kept[index].path, &bytes)?;
            self.kept[index].written = copy.project;
            return Ok(());
        }
        std::fs::create_dir_all(folder)?;
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |time| time.as_millis());
        let path = folder.join(format!("{}-{document}-{now}.json", std::process::id()));
        let lock = File::create(lock_path(&path))?;
        lock.try_lock().map_err(std::io::Error::from)?;
        paths::write_atomic(&path, &bytes)?;
        self.kept.push(Kept {
            document,
            path,
            written: copy.project,
            _lock: lock,
        });
        Ok(())
    }
}

impl StageApp {
    fn has_unsaved_edits(&self) -> bool {
        let history = &self.timeline.history;
        (history.can_undo() || history.can_redo() || self.autosave.has_copy(history.document()))
            && self.project_file_path.as_ref().is_none_or(|file| {
                StageProject::load_from_file(file).map_or(true, |saved| {
                    !stage_edit::changes(&saved, &self.project).is_empty()
                })
            })
    }

    pub(crate) fn autosave(&mut self, ctx: &egui::Context) {
        if self.autosave.folder.is_none()
            || self.autosave.checked == self.timeline.history.revision()
        {
            return;
        }
        let wait = (self.autosave.last_check).map_or(Duration::ZERO, |last| {
            INTERVAL.saturating_sub(last.elapsed())
        });
        if wait.is_zero() {
            self.autosave_now();
        } else {
            // An idle window does not draw, and would not get here again.
            ctx.request_repaint_after(wait);
        }
    }

    /// Also called before the project is replaced or Stage closes, for the edits of the last
    /// seconds.
    pub(crate) fn autosave_now(&mut self) {
        if self.autosave.folder.is_none() {
            return;
        }
        self.autosave.last_check = Some(Instant::now());
        self.autosave.checked = self.timeline.history.revision();
        let unsaved = self.has_unsaved_edits();
        let document = self.timeline.history.document();
        let file = self.project_file_path.as_deref();
        let result = self.autosave.update(document, &self.project, file, unsaved);
        if let Err(error) = result {
            tracing::warn!("Could not autosave: {error}");
        }
    }

    pub(crate) fn show_recovery(&mut self, ctx: &egui::Context, palette: &Palette) {
        if self.autosave.found.is_empty() {
            return;
        }
        let mut open = None;
        let mut discard = None;
        let mut later = false;
        egui::Window::new("Unsaved work")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .show(ctx, |ui| {
                ui.set_width(420.0_f32.min(ctx.screen_rect().width() - 60.0));
                ui.label("These projects have changes that were never saved.");
                egui::ScrollArea::vertical()
                    .max_height(260.0)
                    .show(ui, |ui| {
                        for (index, found) in self.autosave.found.iter().enumerate() {
                            ui.separator();
                            ui.label(&found.copy.project.name);
                            let minutes = (found.changed.and_then(|time| time.elapsed().ok()))
                                .map_or(0, |age| age.as_secs() / 60);
                            let age = match minutes {
                                0 => "less than a minute ago".into(),
                                1..=119 => format!("{minutes} min ago"),
                                120..=2879 => format!("{} hours ago", minutes / 60),
                                _ => format!("{} days ago", minutes / 1440),
                            };
                            let place = (found.copy.file.as_ref())
                                .map_or("never saved".into(), |file| file.display().to_string());
                            ui.colored_label(palette.ink_muted, format!("{age} · {place}"));
                            ui.horizontal(|ui| {
                                let button = |ui: &mut egui::Ui, text, tone| {
                                    theme::term_button_compact(ui, palette, text, tone).clicked()
                                };
                                if button(ui, "Open", ButtonTone::Focus) {
                                    open = Some(index);
                                }
                                if button(ui, "Delete copy", ButtonTone::Subtle) {
                                    discard = Some(index);
                                }
                            });
                        }
                    });
                ui.separator();
                later = ui.button("Decide next time").clicked();
            });
        if let Some(index) = open {
            let found = self.autosave.found.remove(index);
            let project = found.copy.project.clone();
            self.open_project(project, None, false);
            self.status_notice = Some(match &found.copy.file {
                Some(file) => format!("Recovered. Save it over {} to keep it", file.display()),
                None => "Recovered. Save the project to keep it".into(),
            });
            self.autosave.found.clear();
            self.autosave.opening = Some(found);
        } else if let Some(index) = discard {
            remove(&self.autosave.found.remove(index).path);
        } else if later {
            self.autosave.found.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_unsaved_work_of_closed_windows_is_offered() {
        let folder = std::env::temp_dir().join(format!("stage-autosave-{}", std::process::id()));
        let start = || Autosave::start(Some(folder.clone()));
        let mut project = StageProject::demo_citadel();
        project.name = "Lost work".into();
        let mut first = start();
        first.update(1, &project, None, true).unwrap();
        assert!(start().found.is_empty(), "the first window is still open");

        // A crash releases the lock and leaves the copy.
        drop(first);
        let second = start();
        assert_eq!(second.found.len(), 1);
        assert_eq!(second.found[0].copy.project, project);
        assert!(start().found.is_empty(), "another window offers it already");
        drop(second);

        // Recovering it, then opening and saving another project, leaves the copy alone.
        let mut third = start();
        third.opening = third.found.pop();
        third.opened(7);
        assert!(third.has_copy(7));
        let other = StageProject::demo_citadel();
        third.update(8, &other, None, true).unwrap();
        third.update(8, &other, None, false).unwrap();
        project.name = "Recovered work".into();
        third.update(7, &project, None, true).unwrap();
        drop(third);
        let mut fourth = start();
        assert_eq!(fourth.found.len(), 1);
        assert_eq!(fourth.found[0].copy.project, project);

        // Saving the recovered project ends it.
        fourth.opening = fourth.found.pop();
        fourth.opened(9);
        fourth.update(9, &project, None, false).unwrap();
        drop(fourth);
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 0);
        std::fs::remove_dir_all(folder).unwrap();
    }
}
