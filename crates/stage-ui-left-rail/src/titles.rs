//! Titles over the picture.

use eframe::egui::{self, Margin, RichText};
use stage_types::{StageProject, Title, TitleFont};
use stage_ui::{self as theme, ButtonTone, Icon, Palette};

use crate::LeftRailAction;

pub(crate) fn ui_titles_tab(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    actions: &mut Vec<LeftRailAction>,
) {
    theme::section_header(ui, "Titles", palette.player);
    ui.add_space(3.0);
    if theme::icon_text_button(ui, palette, Icon::Plus, "Add title", ButtonTone::Focus)
        .on_hover_text("Shows text from the playhead on")
        .clicked()
        && project.add_title().is_none()
    {
        actions.push(LeftRailAction::StatusNotice(
            "Move the playhead away from the end to add a title".into(),
        ));
    }
    ui.add_space(6.0);

    let mut removed = None;
    let playhead = project.timeline.playhead_secs;
    let end = project.timeline.target_duration_secs;
    for (index, title) in project.titles.iter_mut().enumerate() {
        let shown = title.opacity(playhead) > 0.0;
        let border = if shown { palette.focus } else { palette.border };
        ui.push_id(title.id.clone(), |ui| {
            theme::term_box(ui, palette.surface, border, Margin::same(7), |ui| {
                ui.set_width(ui.available_width());
                if ui_title(ui, palette, title, end, actions) {
                    removed = Some(index);
                }
            });
        });
        ui.add_space(4.0);
    }
    if let Some(index) = removed {
        project.titles.remove(index);
    }
}

fn seconds(value: &mut f64) -> egui::DragValue<'_> {
    egui::DragValue::new(value)
        .speed(0.05)
        .max_decimals(2)
        .suffix(" s")
}

fn percent(value: &mut f32) -> egui::DragValue<'_> {
    egui::DragValue::new(value)
        .range(0.0..=1.0)
        .clamp_existing_to_range(false)
        .speed(0.002)
        .custom_formatter(|share, _| format!("{:.1}", share * 100.0))
        .custom_parser(|text| Some(text.trim().parse::<f64>().ok()? / 100.0))
        .suffix(" %")
}

/// Returns whether to delete the title.
fn ui_title(
    ui: &mut egui::Ui,
    palette: &Palette,
    title: &mut Title,
    end: f64,
    actions: &mut Vec<LeftRailAction>,
) -> bool {
    let label = |ui: &mut egui::Ui, text: &str| {
        ui.label(
            RichText::new(text)
                .monospace()
                .size(10.5)
                .color(palette.ink_dim),
        );
    };
    ui.add(
        egui::TextEdit::multiline(&mut title.text)
            .desired_rows(1)
            .desired_width(f32::INFINITY),
    );
    ui.add_space(2.0);
    egui::Grid::new("title_values")
        .num_columns(3)
        .spacing([6.0, 4.0])
        .show(ui, |ui| {
            label(ui, "Shown");
            let shortest = 0.05;
            let latest = (title.end_secs - shortest).max(0.0);
            ui.add(
                seconds(&mut title.start_secs)
                    .range(0.0..=latest)
                    .clamp_existing_to_range(false),
            )
            .on_hover_text("From");
            let earliest = title.start_secs + shortest;
            ui.add(
                seconds(&mut title.end_secs)
                    .range(earliest..=end.max(earliest))
                    .clamp_existing_to_range(false),
            )
            .on_hover_text("Until");
            ui.end_row();

            label(ui, "Place");
            ui.add(percent(&mut title.x))
                .on_hover_text("Middle of the text, from the left");
            ui.add(percent(&mut title.y))
                .on_hover_text("Middle of the text, from the top");
            ui.end_row();

            label(ui, "Size");
            ui.add(percent(&mut title.size).range(0.005..=1.0))
                .on_hover_text("Height of a line, as a share of the picture");
            ui.color_edit_button_srgb(&mut title.color);
            ui.end_row();

            label(ui, "Fade");
            ui.add(seconds(&mut title.fade_secs).range(0.0..=60.0))
                .on_hover_text("How long the text takes to appear and to vanish");
            ui.checkbox(&mut title.shadow, "Shadow");
            ui.end_row();
        });
    ui.horizontal(|ui| {
        let mut font = title.font;
        egui::ComboBox::from_id_salt("title_font")
            .selected_text(font.label())
            .show_ui(ui, |ui| {
                for choice in TitleFont::ALL {
                    ui.selectable_value(&mut font, choice, choice.label());
                }
            });
        if font == TitleFont::File && title.font_file.is_none() {
            // It takes effect once there is a file.
            actions.push(LeftRailAction::ChooseTitleFont(title.id.clone()));
        } else {
            title.font = font;
        }
        if title.font == TitleFont::File
            && theme::term_button_compact(ui, palette, "Choose", ButtonTone::Secondary).clicked()
        {
            actions.push(LeftRailAction::ChooseTitleFont(title.id.clone()));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            theme::icon_button_sized(
                ui,
                palette,
                Icon::Trash,
                "Delete title",
                "",
                ButtonTone::Quiet,
                21.0,
            )
            .clicked()
        })
        .inner
    })
    .inner
}
