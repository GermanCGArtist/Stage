//! Files that a project refers to or that hold the user's presets.

use stage_session::TextPainter;
use stage_types::presets::{SavedCamera, SavedLook, UserPresets};
use stage_types::{Lut, TitleFont};
use stage_ui_left_rail::PresetAction;

use crate::StageApp;

impl StageApp {
    pub(crate) fn load_presets() -> UserPresets {
        let Some(path) = UserPresets::default_path() else {
            return UserPresets::default();
        };
        UserPresets::load(&path).unwrap_or_else(|error| {
            tracing::warn!("Could not read {}: {error}", path.display());
            UserPresets::default()
        })
    }

    pub(crate) fn preset_action(&mut self, action: PresetAction) {
        match action {
            PresetAction::SaveLook(name) => {
                let notice = format!("Saved look: {name}");
                let look = self.project.look.clone();
                self.edit_presets(notice, |all| all.keep_look(SavedLook { name, look }));
            }
            PresetAction::DeleteLook(name) => {
                let notice = format!("Deleted look: {name}");
                self.edit_presets(notice, |all| all.looks.retain(|look| look.name != name));
            }
            PresetAction::SaveCamera(index, name) => {
                let notice = format!("Saved camera path: {name}");
                let track = self.project.camera_tracks.get(index);
                let saved = track.and_then(|track| SavedCamera::of(&self.project, track, name));
                if let Some(saved) = saved {
                    self.edit_presets(notice, |all| all.keep_camera(saved));
                }
            }
            PresetAction::DeleteCamera(name) => {
                let notice = format!("Deleted camera path: {name}");
                self.edit_presets(notice, |all| {
                    all.cameras.retain(|camera| camera.name != name);
                });
            }
            PresetAction::AddCamera(name) => {
                let start = self.viewport.current_camera_pose(&self.project);
                let saved = self.presets.cameras.iter().find(|saved| saved.name == name);
                let Some(saved) = saved else { return };
                match saved.add_to(&mut self.project, start) {
                    Some(index) => {
                        self.playing = false;
                        self.select_camera(index, 0, true);
                        self.status_notice = Some(format!("Added {name}. Press play to see it"));
                    }
                    None => {
                        self.status_notice =
                            Some("Move the playhead away from the end to add the camera".into());
                    }
                }
            }
        }
    }

    fn edit_presets(&mut self, notice: String, change: impl FnOnce(&mut UserPresets)) {
        let Some(path) = UserPresets::default_path() else {
            self.status_notice = Some("There is no folder for presets".into());
            return;
        };
        match UserPresets::edit(&path, change) {
            Ok(presets) => {
                self.presets = presets;
                self.status_notice = Some(notice);
            }
            Err(error) => {
                let notice = format!("Could not change {}: {error}", path.display());
                self.status_notice = Some(notice);
            }
        }
    }

    pub(crate) fn choose_lut(&mut self) {
        let Some(file) = rfd::FileDialog::new()
            .set_title("Choose a color table (.cube)")
            .add_filter("Color table (.cube)", &["cube"])
            .pick_file()
        else {
            return;
        };
        match Lut::load(&file) {
            Ok(_) => self.project.look.lut.file = Some(file),
            Err(error) => {
                self.status_notice = Some(format!("The color table cannot be used. {error}"));
            }
        }
    }

    pub(crate) fn choose_title_font(&mut self, id: &str) {
        let Some(file) = rfd::FileDialog::new()
            .set_title("Choose a font (.ttf, .otf)")
            .add_filter("Font (.ttf, .otf)", &["ttf", "otf"])
            .pick_file()
        else {
            return;
        };
        if !TextPainter::can_read(&file) {
            self.status_notice = Some(format!("{} is not a usable font", file.display()));
            return;
        }
        if let Some(title) = self.project.titles.iter_mut().find(|title| title.id == id) {
            title.font = TitleFont::File;
            title.font_file = Some(file);
        }
    }
}
