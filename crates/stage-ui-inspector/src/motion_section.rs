//! Ready-made camera moves and the player that a camera follows.

use eframe::egui::{self, RichText};
use stage_types::{CameraMove, StageProject};
use stage_ui::{self as theme, ButtonTone, Palette};

use crate::InspectorAction;
use crate::widgets::prop_slider;

/// What is known about the players in the recordings.
#[derive(Debug, Clone, Default)]
pub enum KnownPlayers {
    #[default]
    Unread,
    /// Clips read so far, and all of them.
    Reading(usize, usize),
    Names(Vec<String>),
}

pub(crate) fn ui_moves(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &StageProject,
    actions: &mut Vec<InspectorAction>,
) {
    let id = ui.id().with("move_seconds");
    let mut seconds = ui.data(|data| data.get_temp::<f64>(id)).unwrap_or(8.0);
    let left = project.timeline.target_duration_secs - project.timeline.playhead_secs;
    ui.horizontal(|ui| {
        theme::term_menu_button(ui, palette, "Add move", ButtonTone::Player, |ui| {
            for kind in CameraMove::ALL {
                if ui.button(kind.label()).clicked() {
                    actions.push(InspectorAction::AddMove(kind, seconds.min(left)));
                    ui.close_menu();
                }
            }
        })
        .response
        .on_hover_text(
            "Starts at the playhead with the current view, and replaces the keyframes in that time",
        );
        let drag = egui::DragValue::new(&mut seconds)
            .range(0.5..=600.0)
            .speed(0.1)
            .max_decimals(1)
            .suffix(" s");
        if ui.add(drag).on_hover_text("Length of the move").changed() {
            ui.data_mut(|data| data.insert_temp(id, seconds));
        }
    });
}

pub(crate) fn ui_follow(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    camera: usize,
    players: &KnownPlayers,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut changed = false;
    let note = |ui: &mut egui::Ui, text: &str| {
        ui.label(
            RichText::new(text)
                .monospace()
                .size(10.0)
                .color(palette.ink_muted),
        );
    };
    let followed = project.camera_tracks[camera].follow.as_ref();
    let current = followed.map(|follow| follow.player.clone());
    let incomplete = followed.is_some_and(|follow| follow.misses_clips(project));
    match players {
        KnownPlayers::Reading(done, total) => {
            note(ui, &format!("Reading recordings, {done} of {total}"));
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(200));
        }
        KnownPlayers::Unread => {
            ui.horizontal(|ui| {
                let label = match &current {
                    Some(name) => format!("Follows {name}"),
                    None => "Follow a player".into(),
                };
                if theme::term_button_compact(ui, palette, &label, ButtonTone::Secondary)
                    .on_hover_text("Reads the recordings to find out where the players went")
                    .clicked()
                {
                    actions.push(InspectorAction::ReadRecordings);
                }
                if current.is_some()
                    && theme::term_button_compact(ui, palette, "Stop", ButtonTone::Subtle).clicked()
                {
                    actions.push(InspectorAction::Follow(None));
                }
            });
        }
        KnownPlayers::Names(names) if names.is_empty() && current.is_none() => {
            note(ui, "The recordings show no players to follow");
        }
        KnownPlayers::Names(names) => {
            let shown = current.as_deref().unwrap_or("Nobody");
            ui.horizontal(|ui| {
                note(ui, "Follow");
                egui::ComboBox::from_id_salt("follow_player")
                    .selected_text(shown)
                    .show_ui(ui, |ui| {
                        if ui.selectable_label(current.is_none(), "Nobody").clicked()
                            && current.is_some()
                        {
                            actions.push(InspectorAction::Follow(None));
                        }
                        for name in names {
                            let is_current = current.as_ref() == Some(name);
                            if ui.selectable_label(is_current, name).clicked() && !is_current {
                                actions.push(InspectorAction::Follow(Some(name.clone())));
                            }
                        }
                    });
            });
        }
    }
    if incomplete && let Some(name) = &current {
        ui.horizontal(|ui| {
            note(ui, "New clips are missing in the path");
            if theme::term_button_compact(ui, palette, "Update", ButtonTone::Focus).clicked() {
                actions.push(InspectorAction::UpdateFollow(name.clone()));
            }
        });
    }
    let Some(follow) = &mut project.camera_tracks[camera].follow else {
        return changed;
    };
    changed |= prop_slider(
        ui,
        palette,
        "Smoothing",
        &mut follow.smoothing_secs,
        0.0..=30.0,
        "s",
    );
    changed |= ui
        .checkbox(
            &mut follow.aims,
            "Keep the player in the middle and in focus",
        )
        .changed();
    changed |= ui
        .checkbox(&mut follow.turns, "Turn with the player")
        .on_hover_text("Stays behind or in front of the player instead of facing one direction")
        .changed();
    changed
}
