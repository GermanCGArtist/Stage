//! Slim top bar, the icon strips of folded side panels, and the Preferences window.

use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, Margin, RichText, Stroke, Vec2};
use stage_ui::{
    self as theme, ButtonTone, Icon, Palette, ThemePreset, icon_button, icon_menu_button,
    icon_text_button,
};

use crate::StageApp;
use crate::layout::{PanelId, STRIP};
use crate::preferences::Preferences;

/// Toolbar switches, most important first. The ones that do not fit move into the More menu.
#[derive(Clone, Copy, PartialEq)]
enum Switch {
    Rail,
    Timeline,
    Inspector,
    Queue,
    Visibility,
    Map,
    Performance,
}

impl Switch {
    const ALL: [Self; 7] = [
        Self::Rail,
        Self::Timeline,
        Self::Inspector,
        Self::Queue,
        Self::Visibility,
        Self::Map,
        Self::Performance,
    ];

    const fn face(self) -> (Icon, &'static str, &'static str) {
        match self {
            Self::Rail => (Icon::PanelLeft, "Project panel", "Ctrl+1"),
            Self::Timeline => (Icon::PanelBottom, "Timeline", "Ctrl+2"),
            Self::Inspector => (Icon::PanelRight, "Inspector", "Ctrl+3"),
            Self::Queue => (Icon::Queue, "Render queue", "Ctrl+R"),
            Self::Visibility => (Icon::Eye, "Visible entities", ""),
            Self::Map => (Icon::Map, "Map", "M"),
            Self::Performance => (Icon::Gauge, "Performance", ""),
        }
    }

    const fn panel(self) -> Option<PanelId> {
        match self {
            Self::Rail => Some(PanelId::Rail),
            Self::Timeline => Some(PanelId::Timeline),
            Self::Inspector => Some(PanelId::Inspector),
            _ => None,
        }
    }
}

const BUTTON: f32 = 24.0;
const SPACING: f32 = 4.0;
/// Room kept for the menu, the project name and one progress bar.
const TITLE_ROOM: f32 = 300.0;

/// How many switches fit next to `rest` points of other controls.
fn visible_switches(width: f32, rest: f32) -> usize {
    let free = width - rest - TITLE_ROOM;
    let slot = BUTTON + SPACING;
    if free >= slot * Switch::ALL.len() as f32 {
        Switch::ALL.len()
    } else {
        // One slot goes to the More button.
        ((free / slot).floor() as usize)
            .saturating_sub(1)
            .min(Switch::ALL.len() - 1)
    }
}

impl StageApp {
    pub(crate) fn show_toolbar(&mut self, ctx: &egui::Context, palette: &Palette) {
        egui::TopBottomPanel::top("stage_top_bar")
            .exact_height(42.0)
            .frame(
                egui::Frame::new()
                    .fill(palette.panel)
                    .stroke(Stroke::new(1.0_f32, palette.border))
                    .inner_margin(Margin::symmetric(10, 6)),
            )
            .show(ctx, |ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = SPACING;
                    let width = ui.available_width();
                    if icon_text_button(ui, palette, Icon::Export, "Export", ButtonTone::Cta)
                        .on_hover_text("Export settings and rendering [Ctrl+E]")
                        .clicked()
                    {
                        self.show_export_modal = true;
                    }
                    ui.add_space(4.0);

                    let shown = visible_switches(width, width - ui.available_width());
                    if shown < Switch::ALL.len() {
                        let tone = ButtonTone::Quiet;
                        icon_menu_button(ui, palette, Icon::More, "More", tone, |ui| {
                            for switch in &Switch::ALL[shown..] {
                                self.switch_menu_item(ui, *switch);
                            }
                        });
                    }
                    for switch in Switch::ALL[..shown].iter().rev() {
                        self.switch_button(ui, palette, *switch);
                    }

                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        theme::paint_stage_emblem(ui, palette, 22.0);
                        icon_menu_button(
                            ui,
                            palette,
                            Icon::Menu,
                            "Project menu",
                            ButtonTone::Quiet,
                            |ui| self.project_menu(ui),
                        );
                        self.title_and_progress(ui, palette);
                    });
                });
            });
    }

    /// The name takes what the progress bars leave, so a long one never pushes them out.
    fn title_and_progress(&mut self, ui: &mut egui::Ui, palette: &Palette) {
        let bars = self.progress_bars(palette);
        let mut room = ui.available_width() - 90.0;
        let shown = bars
            .iter()
            .take_while(|bar| {
                room -= bar.width + 6.0;
                room >= 0.0
            })
            .count();
        let bars_width: f32 = bars[..shown].iter().map(|bar| bar.width + 6.0).sum();
        let name_width = (ui.available_width() - bars_width).max(0.0);
        let name = RichText::new(&self.project.name)
            .size(13.0)
            .strong()
            .color(palette.ink);
        ui.scope(|ui| {
            ui.set_max_width(name_width);
            let path = self
                .project_file_path
                .as_ref()
                .map_or("Not saved yet".to_owned(), |path| {
                    path.display().to_string()
                });
            ui.add(egui::Label::new(name).truncate())
                .on_hover_text(format!(
                    "{}\n{path}\nMinecraft {}",
                    self.project.name, self.project.mc_version
                ));
        });
        for bar in &bars[..shown] {
            theme::progress_bar(
                ui,
                palette,
                bar.fraction,
                &bar.label,
                bar.color,
                bar.width,
                18.0,
            );
            ui.ctx().request_repaint();
        }
    }

    fn progress_bars(&self, palette: &Palette) -> Vec<Progress> {
        let mut bars = Vec::new();
        let mut push = |fraction: Option<f32>, label: String, color| {
            bars.push(Progress {
                width: 40.0 + label.chars().count() as f32 * 6.0,
                fraction,
                label,
                color,
            });
        };
        let ratio = |done: usize, total: usize| done as f32 / total.max(1) as f32;
        if let Some((done, label)) = self.render.progress() {
            push(Some(done), label, palette.warn);
        }
        if let Some(engine) = &self.session {
            let (loaded, target) = engine.world_loading_progress();
            let uploads = engine.pending_upload_count();
            if !self.scene_pending() && engine.is_streaming() {
                // Reading terrain and copying it to the graphics card finish separately.
                if target > loaded {
                    push(
                        Some(ratio(loaded, target)),
                        format!("Terrain {loaded}/{target}"),
                        palette.player,
                    );
                } else if uploads > 0 {
                    push(None, format!("Uploading {uploads} chunks"), palette.player);
                } else {
                    push(None, "Building terrain".into(), palette.player);
                }
            }
            if engine.is_probing_encoders() {
                push(None, "Checking FFmpeg".into(), palette.meta);
            }
            if engine.live_renderer() == stage_types::RenderMode::PathTracing
                && let Some((done, total)) = engine.renderer.lock().pt_progress()
                && done < total
            {
                push(
                    Some(ratio(done as usize, total as usize)),
                    format!("Samples {done}/{total}"),
                    palette.focus,
                );
            }
        }
        if let Some(phase) = self.background_load()
            && !self.scene_pending()
        {
            push(phase.fraction(), phase.label(), palette.focus);
        }
        if self.pack_reload_rx.is_some() {
            push(None, "Resource packs".into(), palette.meta);
        }
        if self.mub_scan_rx.is_some() {
            push(None, "Finding sessions".into(), palette.meta);
        }
        bars
    }

    fn switch_on(&self, switch: Switch) -> bool {
        match switch {
            Switch::Queue => self.render.open,
            Switch::Map => self.show_minimap,
            Switch::Performance => self.show_perf_monitor,
            Switch::Visibility => {
                let shown = &self.project.visibility;
                !(shown.players && shown.mobs && shown.other_entities)
            }
            Switch::Rail | Switch::Timeline | Switch::Inspector => {
                switch.panel().is_some_and(|id| self.workspace.is_open(id))
            }
        }
    }

    fn flip(&mut self, switch: Switch) {
        match switch {
            Switch::Queue => self.render.open = !self.render.open,
            Switch::Map => self.toggle_map(),
            Switch::Performance => self.show_perf_monitor = !self.show_perf_monitor,
            Switch::Visibility => {}
            Switch::Rail | Switch::Timeline | Switch::Inspector => {
                if let Some(id) = switch.panel() {
                    self.workspace.toggle(id);
                }
            }
        }
    }

    pub(crate) fn toggle_map(&mut self) {
        self.show_minimap = !self.show_minimap;
        // Refresh right away instead of showing the previous map for a moment.
        self.minimap_last_refresh = Instant::now() - Duration::from_secs(10);
    }

    fn switch_button(&mut self, ui: &mut egui::Ui, palette: &Palette, switch: Switch) {
        let (icon, name, key) = switch.face();
        let tone = if self.switch_on(switch) {
            ButtonTone::Secondary
        } else {
            ButtonTone::Quiet
        };
        if switch == Switch::Visibility {
            icon_menu_button(ui, palette, icon, name, tone, |ui| self.visibility_menu(ui));
            return;
        }
        let response = icon_button(ui, palette, icon, name, key, tone);
        if response.clicked() {
            self.flip(switch);
        }
        if let Some(id) = switch.panel() {
            response.context_menu(|ui| self.panel_menu(ui, id));
        }
    }

    fn switch_menu_item(&mut self, ui: &mut egui::Ui, switch: Switch) {
        let (_, name, key) = switch.face();
        if switch == Switch::Visibility {
            ui.menu_button(name, |ui| self.visibility_menu(ui));
            return;
        }
        let button = egui::Button::new(name)
            .shortcut_text(key)
            .selected(self.switch_on(switch));
        if ui.add(button).clicked() {
            self.flip(switch);
            ui.close_menu();
        }
    }

    fn panel_menu(&mut self, ui: &mut egui::Ui, id: PanelId) {
        let mut pinned = self.workspace.is_pinned(id);
        if ui
            .checkbox(&mut pinned, "Keep open")
            .on_hover_text("Do not fold this panel when the window gets small")
            .changed()
        {
            self.workspace.toggle_pin(id);
            ui.close_menu();
        }
        if ui.button("Reset size").clicked() {
            self.workspace.panel_mut(id).size = 0.0;
            ui.close_menu();
        }
    }

    fn visibility_menu(&mut self, ui: &mut egui::Ui) {
        let shown = &mut self.project.visibility;
        ui.checkbox(&mut shown.players, "Players");
        ui.checkbox(&mut shown.mobs, "Mobs");
        ui.checkbox(
            &mut shown.other_entities,
            "Items, vehicles and other entities",
        );
        ui.label(RichText::new("Applies to the viewport and the exported video").small());
    }

    fn project_menu(&mut self, ui: &mut egui::Ui) {
        ui.set_min_width(230.0);
        let item = |ui: &mut egui::Ui, label: &str, key: &str| {
            let clicked = ui
                .add(egui::Button::new(label).shortcut_text(key))
                .clicked();
            if clicked {
                ui.close_menu();
            }
            clicked
        };
        if item(ui, "New project from a replay…", "Ctrl+N") {
            self.open_new_project();
        }
        if item(ui, "Open project…", "Ctrl+O") {
            self.open_project_dialog();
        }
        if item(ui, "Save", "Ctrl+S") {
            self.save_project_dialog(false);
        }
        if item(ui, "Save as…", "Ctrl+Shift+S") {
            self.save_project_dialog(true);
        }
        ui.separator();
        if item(ui, "Open a world as new project…", "") {
            self.browse_world_folder(false);
        }
        ui.add_enabled_ui(!self.project.is_demo_project(), |ui| {
            if item(ui, "Attach saved terrain…", "") {
                self.browse_world_folder(true);
            }
        });
        if let Some(path) = self.project.saved_world.clone() {
            let name = path.file_name().unwrap_or(path.as_os_str());
            let label = format!("Remove terrain “{}”", name.to_string_lossy());
            if item(ui, &label, "") {
                self.remove_saved_world();
            }
        }
        ui.separator();
        if item(ui, "Preferences…", "Ctrl+,") {
            self.show_preferences = true;
        }
        let updates = if self.updater.available() {
            "Update available…"
        } else {
            "Check for updates…"
        };
        if item(ui, updates, "") {
            self.updater.open = true;
        }
        ui.label(
            RichText::new(concat!(
                "Stage ",
                env!("CARGO_PKG_VERSION"),
                " · ",
                env!("STAGE_REVISION")
            ))
            .small()
            .weak(),
        );
    }

    pub(crate) fn current_preferences(&self) -> Preferences {
        let mut current = self.preferences.saved().clone();
        current.layout = self.workspace.prefs;
        current.automation = self.automation.allowed;
        if Some(self.theme) != self.theme_override {
            current.set_theme(self.theme);
        }
        current
    }

    pub(crate) fn sync_preferences(&mut self, ctx: &egui::Context) {
        if !self.keep_preferences {
            return;
        }
        let current = self.current_preferences();
        if let Some(wait) = self.preferences.sync(&current) {
            ctx.request_repaint_after(wait);
        }
    }

    pub(crate) fn show_preferences_window(&mut self, ctx: &egui::Context, palette: &Palette) {
        let mut open = self.show_preferences;
        egui::Window::new("Preferences")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .default_width(420.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .max_height(ctx.screen_rect().height() - 120.0)
                    .show(ui, |ui| {
                        ui.set_width(380.0_f32.min(ctx.screen_rect().width() - 60.0));
                        self.preference_sections(ui, palette);
                    });
            });
        self.show_preferences = open;
    }

    fn preference_sections(&mut self, ui: &mut egui::Ui, palette: &Palette) {
        theme::section_header(ui, "Theme", palette.focus);
        for preset in ThemePreset::ALL {
            let colors = Palette::for_preset(preset);
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::new(54.0, 16.0), egui::Sense::hover());
                let swatches = [colors.bg, colors.raised, colors.ink, colors.focus];
                for (index, color) in swatches.into_iter().enumerate() {
                    let min = rect.min + Vec2::new(index as f32 * 13.0, 1.0);
                    ui.painter().rect_filled(
                        egui::Rect::from_min_size(min, Vec2::splat(13.0)),
                        0,
                        color,
                    );
                }
                ui.radio_value(&mut self.theme, preset, preset.name());
            });
        }
        ui.add_space(8.0);
        theme::section_header(ui, "Workspace", palette.focus);
        ui.label(
            RichText::new(
                "Panels fold away when the viewport gets small. \
                 Keep one open to turn that off for it.",
            )
            .size(11.0)
            .color(palette.ink_dim),
        );
        for (id, name) in [
            (PanelId::Rail, "Keep the project panel open"),
            (PanelId::Inspector, "Keep the inspector open"),
            (PanelId::Timeline, "Keep the timeline open"),
        ] {
            let mut pinned = self.workspace.is_pinned(id);
            if ui.checkbox(&mut pinned, name).changed() {
                self.workspace.toggle_pin(id);
            }
        }
        if ui.button("Reset panel layout").clicked() {
            self.workspace.reset();
        }
        ui.add_space(8.0);
        theme::section_header(ui, "Automation", palette.focus);
        ui.checkbox(
            &mut self.automation.allowed,
            "Let agents and scripts connect",
        )
        .on_hover_text("Programs you start on this computer can read and edit the open project");
        let state = match (&self.automation.problem, self.automation.clients()) {
            (Some(problem), _) => format!("Not available: {problem}"),
            (None, None) => "Works with stage-mcp and the Python SDK.".into(),
            (None, Some(0)) if self.automation.forced => {
                "On for this run. Nothing is connected.".into()
            }
            (None, Some(0)) => "Nothing is connected.".into(),
            (None, Some(1)) => "1 program is connected.".into(),
            (None, Some(count)) => format!("{count} programs are connected."),
        };
        ui.label(RichText::new(state).size(11.0).color(palette.ink_dim));
    }
}

struct Progress {
    fraction: Option<f32>,
    label: String,
    color: Color32,
    width: f32,
}

/// Icon strip shown in place of a folded side panel. Returns the tab the user picked.
pub(crate) fn side_strip<T: Copy, const N: usize>(
    ctx: &egui::Context,
    palette: &Palette,
    id: PanelId,
    tabs: [(T, &'static str, Icon); N],
    frame: egui::Frame,
) -> Option<T> {
    let panel = if id == PanelId::Rail {
        egui::SidePanel::left("stage_left_strip")
    } else {
        egui::SidePanel::right("stage_right_strip")
    };
    let mut picked = None;
    panel
        .exact_width(STRIP)
        .resizable(false)
        .show_separator_line(false)
        .frame(frame)
        .show(ctx, |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;
            for (tab, name, icon) in tabs {
                if icon_button(ui, palette, icon, name, "", ButtonTone::Quiet).clicked() {
                    picked = Some(tab);
                }
            }
        });
    picked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_move_to_the_overflow_menu_before_the_title_is_squeezed() {
        let all = Switch::ALL.len();
        assert_eq!(visible_switches(1260.0, 100.0), all);
        let narrow = visible_switches(540.0, 100.0);
        assert!((1..all).contains(&narrow));
        assert_eq!(visible_switches(300.0, 100.0), 0);
        for width in 0..2000 {
            let shown = visible_switches(width as f32, 100.0);
            let more = usize::from(shown < all);
            let used = 100.0 + (shown + more) as f32 * (BUTTON + SPACING);
            assert!(shown == 0 || used + TITLE_ROOM <= width as f32);
        }
    }
}
