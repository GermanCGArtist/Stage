//! Shared property-row widgets for the inspector.

use eframe::egui::{self, RichText, Vec2, emath::Numeric};
use stage_ui::{self as theme, Palette};

const LABEL_WIDTH: f32 = 78.0;

pub(crate) fn section_header(ui: &mut egui::Ui, title: &str, accent: egui::Color32) {
    theme::section_header(ui, title, accent);
}

/// Small heading inside a section.
pub(crate) fn group_label(ui: &mut egui::Ui, palette: &Palette, text: &str) {
    ui.label(
        RichText::new(text)
            .monospace()
            .size(10.5)
            .color(palette.ink_muted),
    );
}

fn prop_row(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    slider: egui::Slider<'_>,
    value_chars: usize,
) -> bool {
    let changed = ui
        .horizontal(|ui| {
            let name = ui
                .allocate_ui_with_layout(
                    Vec2::new(LABEL_WIDTH, 22.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.set_min_width(LABEL_WIDTH);
                        ui.add(
                            egui::Label::new(
                                RichText::new(label)
                                    .monospace()
                                    .size(11.0)
                                    .color(palette.ink_dim),
                            )
                            .truncate(),
                        )
                    },
                )
                .inner;
            let available = ui
                .available_width()
                .min((ui.clip_rect().right() - ui.cursor().left()).max(0.0));
            // Leaves room for the longest value, so that no row pushes the panel wider.
            let value = 26.0 + 7.6 * value_chars as f32;
            ui.spacing_mut().slider_width = (available - value).clamp(30.0, 220.0);
            ui.add(slider).labelled_by(name.id).changed()
        })
        .inner;
    if changed {
        ui.ctx().request_repaint();
    }
    changed
}

/// Values outside the range stay as they are until the slider is used, so that showing a project
/// never edits it.
fn slider<'a, T: Numeric>(
    value: &'a mut T,
    range: std::ops::RangeInclusive<T>,
) -> egui::Slider<'a> {
    egui::Slider::new(value, range).clamping(egui::SliderClamping::Edits)
}

/// Length of the longest value, without decimals once the whole part is long.
fn value_chars(max: f32, decimals: usize, unit: &str) -> usize {
    let whole = format!("{max:.0}").len();
    let fraction = if whole < 4 && decimals > 0 {
        decimals + 1
    } else {
        0
    };
    whole + fraction + unit.chars().count()
}

pub(crate) fn prop_slider(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    suffix: &str,
) -> bool {
    prop_slider_decimals(ui, palette, label, val, range, suffix, 2)
}

pub(crate) fn prop_slider_decimals(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    suffix: &str,
    max_decimals: usize,
) -> bool {
    let chars = value_chars(*range.end(), max_decimals, suffix);
    let slider = slider(val, range).suffix(suffix).max_decimals(max_decimals);
    prop_row(ui, palette, label, slider, chars)
}

pub(crate) fn prop_slider_prefix(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    prefix: &str,
    max_decimals: usize,
) -> bool {
    let chars = value_chars(*range.end(), max_decimals, prefix);
    let slider = slider(val, range).prefix(prefix).max_decimals(max_decimals);
    prop_row(ui, palette, label, slider, chars)
}

pub(crate) fn prop_slider_u32(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    val: &mut u32,
    range: std::ops::RangeInclusive<u32>,
    suffix: &str,
) -> bool {
    let chars = value_chars(*range.end() as f32, 0, suffix);
    prop_row(ui, palette, label, slider(val, range).suffix(suffix), chars)
}
