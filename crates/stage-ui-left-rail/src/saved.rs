//! Looks and camera paths that the user keeps for other projects.

use eframe::egui::{self, RichText};
use stage_types::StageProject;
use stage_types::presets::UserPresets;
use stage_ui::{self as theme, ButtonTone, Palette};

use crate::{LeftRailAction, PresetAction};

pub(crate) fn ui_saved_looks(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    saved: &UserPresets,
    actions: &mut Vec<LeftRailAction>,
) {
    ui.add_space(4.0);
    theme::section_header(ui, "My looks", palette.warn);
    ui.add_space(3.0);
    if let Some(name) = ui_save(ui, palette, "Save look", "My look") {
        actions.push(LeftRailAction::Presets(PresetAction::SaveLook(name)));
    }
    let names = saved.looks.iter().map(|look| look.name.as_str());
    match ui_list(ui, palette, names, "Apply") {
        Some((name, false)) => {
            if let Some(look) = saved.looks.iter().find(|look| look.name == name) {
                look.apply(project);
                let notice = format!("Applied look: {name}");
                actions.push(LeftRailAction::StatusNotice(notice));
            }
        }
        Some((name, true)) => {
            actions.push(LeftRailAction::Presets(PresetAction::DeleteLook(name)));
        }
        None => {}
    }
}

pub(crate) fn ui_saved_cameras(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &StageProject,
    selected: usize,
    saved: &UserPresets,
    actions: &mut Vec<LeftRailAction>,
) {
    ui.add_space(4.0);
    theme::section_header(ui, "My camera paths", palette.bot);
    ui.add_space(3.0);
    if let Some(track) = project.camera_tracks.get(selected)
        && !track.keyframes.is_empty()
        && let Some(name) = ui_save(ui, palette, "Save path", &track.name)
    {
        let action = PresetAction::SaveCamera(selected, name);
        actions.push(LeftRailAction::Presets(action));
    }
    let names = saved.cameras.iter().map(|camera| camera.name.as_str());
    match ui_list(ui, palette, names, "Add") {
        Some((name, false)) => {
            actions.push(LeftRailAction::Presets(PresetAction::AddCamera(name)));
        }
        Some((name, true)) => {
            actions.push(LeftRailAction::Presets(PresetAction::DeleteCamera(name)));
        }
        None => {}
    }
}

/// A name and a button. Returns the name to save under.
fn ui_save(ui: &mut egui::Ui, palette: &Palette, button: &str, usual: &str) -> Option<String> {
    let id = ui.id().with(button);
    let mut typed: String = ui.data(|data| data.get_temp(id)).unwrap_or_default();
    ui.horizontal(|ui| {
        let width = (ui.available_width() - 100.0).clamp(60.0, 220.0);
        let field = egui::TextEdit::singleline(&mut typed)
            .hint_text(usual)
            .desired_width(width);
        if ui.add(field).changed() {
            ui.data_mut(|data| data.insert_temp(id, typed.clone()));
        }
        let clicked = theme::term_button_compact(ui, palette, button, ButtonTone::Secondary)
            .on_hover_text("Keeps it for all projects. The same name replaces the older one.")
            .clicked();
        clicked.then(|| {
            ui.data_mut(|data| data.remove::<String>(id));
            let name = typed.trim();
            if name.is_empty() { usual } else { name }.to_owned()
        })
    })
    .inner
}

/// Returns the chosen name and whether to delete it.
fn ui_list<'a>(
    ui: &mut egui::Ui,
    palette: &Palette,
    names: impl Iterator<Item = &'a str>,
    verb: &str,
) -> Option<(String, bool)> {
    let mut chosen = None;
    for name in names {
        let height = ui.spacing().interact_size.y.max(22.0);
        let row = egui::Vec2::new(ui.available_width(), height);
        ui.push_id(name, |ui| {
            ui.allocate_ui_with_layout(
                row,
                egui::Layout::right_to_left(egui::Align::Center),
                |ui| {
                    // Two clicks, because there is no way back.
                    theme::term_menu_button(ui, palette, "…", ButtonTone::Subtle, |ui| {
                        if ui.button(format!("Delete \"{name}\"")).clicked() {
                            chosen = Some((name.to_owned(), true));
                            ui.close_menu();
                        }
                    });
                    if theme::term_button_compact(ui, palette, verb, ButtonTone::Focus).clicked() {
                        chosen = Some((name.to_owned(), false));
                    }
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        let name = RichText::new(name)
                            .monospace()
                            .size(11.0)
                            .color(palette.ink);
                        ui.add(egui::Label::new(name).truncate());
                    });
                },
            );
        });
    }
    chosen
}
