//! ModsUndBots-styled Import MUB Session Modal (`mub_import_modal.rs`).
//! Lists discovered ModsUndBots Flashback replay sessions (raw & spliced) with
//! 1-click virtual stitching import plus manual `.zip` / folder file pickers.

use eframe::egui::{self, Align2, CornerRadius, Id, Margin, Order, RichText, Sense, Stroke, Vec2};
use stage_types::{MubSessionSummary, format_bytes, format_replay_hms};

use stage_ui::{self as theme, ButtonTone, Palette, rgba};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MubImportFilter {
    #[default]
    All,
    Raw,
    Spliced,
}

#[derive(Default)]
pub struct MubImportModalState {
    pub search: String,
    pub filter: MubImportFilter,
    pub selected_session_id: Option<String>,
    pub scan_error: Option<String>,
    pub load_error: Option<String>,
    pub sessions: Vec<MubSessionSummary>,
}

pub enum MubImportAction {
    Rescan,
    ImportSession(MubSessionSummary),
    BrowseZipFile,
    BrowseSessionDir,
    BrowseWorldDir,
}

pub fn show_mub_import_modal(
    ctx: &egui::Context,
    palette: &Palette,
    open: &mut bool,
    state: &mut MubImportModalState,
) -> Option<MubImportAction> {
    if !*open {
        return None;
    }

    let mut action = None;
    let mut close_clicked = false;

    let screen = ctx.screen_rect();
    let backdrop = ctx.layer_painter(egui::LayerId::new(Order::Middle, Id::new("stage_mub_dim")));
    backdrop.rect_filled(screen, CornerRadius::ZERO, rgba(6, 8, 13, 178));

    let modal_w = 780.0_f32.min(screen.width() - 40.0);
    let list_h = 340.0_f32.min((screen.height() - 290.0).max(180.0));

    egui::Window::new("IMPORT MUB SESSION")
        .id(Id::new("stage_mub_import_modal_win"))
        .title_bar(false)
        .resizable(false)
        .collapsible(false)
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .min_width(modal_w)
        .max_width(modal_w)
        .order(Order::Foreground)
        .frame(
            egui::Frame::new()
                .fill(palette.raised)
                .stroke(Stroke::new(1.0_f32, palette.border_hi))
                .corner_radius(CornerRadius::ZERO)
                .inner_margin(Margin::same(0)),
        )
        .show(ctx, |ui| {
            // Top 2px orchid bot accent bar
            let (bar_r, _) =
                ui.allocate_exact_size(Vec2::new(ui.available_width(), 2.0), Sense::hover());
            ui.painter()
                .rect_filled(bar_r, CornerRadius::ZERO, palette.bot);

            egui::Frame::NONE.inner_margin(Margin::same(14)).show(ui, |ui| {
                // Header
                ui.horizontal(|ui| {
                    theme::paint_stage_emblem(ui, palette, 20.0);
                    ui.label(
                        RichText::new("IMPORT MODSUNDBOTS FLASHBACK SESSION")
                            .monospace()
                            .size(13.5)
                            .strong()
                            .color(palette.ink),
                    );
                    theme::term_badge(
                        ui,
                        &format!("{} FOUND", state.sessions.len()),
                        palette.bot,
                        palette.bot_bg,
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if theme::term_button_compact(ui, palette, "[x] CLOSE", ButtonTone::Subtle)
                            .clicked()
                        {
                            close_clicked = true;
                        }
                        if theme::term_button_compact(ui, palette, "RESCAN", ButtonTone::Secondary)
                            .clicked()
                        {
                            state.load_error = None;
                            action = Some(MubImportAction::Rescan);
                        }
                    });
                });

                ui.add_space(6.0);
                theme::term_divider(ui, palette);

                // Search & Filter strip
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("/")
                            .monospace()
                            .size(12.0)
                            .strong()
                            .color(palette.focus),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut state.search)
                            .hint_text("filter project, job, bot...")
                            .font(egui::FontId::monospace(11.5))
                            .desired_width(195.0),
                    );
                    ui.add_space(6.0);
                    for (f, lbl) in [
                        (MubImportFilter::All, "ALL"),
                        (MubImportFilter::Raw, "RAW MULTI-CLIP"),
                        (MubImportFilter::Spliced, "SPLICED .ZIP"),
                    ] {
                        let tone = if state.filter == f {
                            ButtonTone::Focus
                        } else {
                            ButtonTone::Subtle
                        };
                        if theme::term_button_compact(ui, palette, lbl, tone).clicked() {
                            state.filter = f;
                        }
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if theme::term_button_compact(
                            ui,
                            palette,
                            "OPEN WORLD FOLDER...",
                            ButtonTone::Secondary,
                        )
                        .clicked()
                        {
                            action = Some(MubImportAction::BrowseWorldDir);
                        }
                        if theme::term_button_compact(
                            ui,
                            palette,
                            "BROWSE FOLDER...",
                            ButtonTone::Secondary,
                        )
                        .clicked()
                        {
                            action = Some(MubImportAction::BrowseSessionDir);
                        }
                        if theme::term_button_compact(
                            ui,
                            palette,
                            "BROWSE .ZIP...",
                            ButtonTone::Player,
                        )
                        .clicked()
                        {
                            action = Some(MubImportAction::BrowseZipFile);
                        }
                    });
                });

                if let Some(ref err) = state.scan_error {
                    ui.add_space(4.0);
                    theme::term_box(ui, palette.warn_bg, palette.warn, Margin::same(6), |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new(err)
                                .monospace()
                                .size(10.5)
                                .color(palette.warn),
                        );
                    });
                }

                if let Some(ref err) = state.load_error {
                    ui.add_space(4.0);
                    theme::term_box(ui, palette.danger_bg, palette.danger, Margin::same(6), |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new(err)
                                .monospace()
                                .size(10.5)
                                .color(palette.danger),
                        );
                    });
                }

                ui.add_space(6.0);

                // Filtered sessions list
                let q = state.search.trim().to_ascii_lowercase();
                let filtered: Vec<MubSessionSummary> = state
                    .sessions
                    .iter()
                    .filter(|s| {
                        let ok_kind = match state.filter {
                            MubImportFilter::All => true,
                            MubImportFilter::Raw => !s.is_spliced,
                            MubImportFilter::Spliced => s.is_spliced,
                        };
                        if !ok_kind {
                            return false;
                        }
                        if q.is_empty() {
                            return true;
                        }
                        s.project_name.to_ascii_lowercase().contains(&q)
                            || s.session_id.to_ascii_lowercase().contains(&q)
                            || s.job_id.to_ascii_lowercase().contains(&q)
                            || s.mc_version.to_ascii_lowercase().contains(&q)
                            || s.bots.iter().any(|b| b.to_ascii_lowercase().contains(&q))
                    })
                    .cloned()
                    .collect();

                if state.selected_session_id.is_none()
                    && let Some(first) = filtered.first()
                {
                    state.selected_session_id = Some(first.session_id.clone());
                }

                egui::ScrollArea::vertical()
                    .id_salt("stage_mub_sessions_scroll")
                    .max_height(list_h)
                    .min_scrolled_height(list_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if filtered.is_empty() {
                            theme::term_box(ui, palette.bg, palette.border, Margin::same(16), |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(
                                    RichText::new(
                                        "No ModsUndBots replay sessions matched. Use BROWSE .ZIP... or BROWSE FOLDER... to load any Flashback recording directly.",
                                    )
                                    .monospace()
                                    .size(11.0)
                                    .color(palette.ink_muted),
                                );
                            });
                            return;
                        }

                        for s in &filtered {
                            let selected =
                                state.selected_session_id.as_deref() == Some(s.session_id.as_str());
                            let bg = if selected { palette.surface } else { palette.bg };
                            let border = if selected { palette.focus } else { palette.border };

                            // Note: DO NOT put `.interact(Sense::click())` on the outer `term_box`,
                            // as egui allocates an overlapping click sense on top of inner buttons
                            // and steals clicks from `OPEN IN STAGE`!
                            theme::term_box(ui, bg, border, Margin::same(8), |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if theme::term_button_compact(
                                                ui,
                                                palette,
                                                "OPEN IN STAGE",
                                                ButtonTone::Cta,
                                            )
                                            .clicked()
                                            {
                                                state.selected_session_id =
                                                    Some(s.session_id.clone());
                                                action =
                                                    Some(MubImportAction::ImportSession(s.clone()));
                                            }
                                            ui.label(
                                                RichText::new(format!(
                                                    "{} · {}",
                                                    format_replay_hms(s.total_ticks as f64),
                                                    format_bytes(s.total_bytes)
                                                ))
                                                .monospace()
                                                .size(10.5)
                                                .color(palette.ink_dim),
                                            );
                                            ui.with_layout(
                                                egui::Layout::left_to_right(egui::Align::Center),
                                                |ui| {
                                                    let title = if s.project_name.is_empty() {
                                                        s.session_id.as_str()
                                                    } else {
                                                        s.project_name.as_str()
                                                    };
                                                    let title_resp = ui.add(
                                                        egui::Label::new(
                                                            RichText::new(title)
                                                                .monospace()
                                                                .size(12.0)
                                                                .strong()
                                                                .color(if selected {
                                                                    palette.focus
                                                                } else {
                                                                    palette.ink
                                                                }),
                                                        )
                                                        .truncate()
                                                        .sense(Sense::click()),
                                                    );
                                                    if title_resp.clicked() {
                                                        state.selected_session_id =
                                                            Some(s.session_id.clone());
                                                    }
                                                    if title_resp.double_clicked() {
                                                        action = Some(
                                                            MubImportAction::ImportSession(
                                                                s.clone(),
                                                            ),
                                                        );
                                                    }

                                                    theme::term_badge(
                                                        ui,
                                                        &format!("MC {}", s.mc_version),
                                                        palette.mr,
                                                        palette.mr_bg,
                                                    );
                                                    if s.is_spliced {
                                                        theme::term_badge(
                                                            ui,
                                                            "SPLICED",
                                                            palette.player,
                                                            palette.player_bg,
                                                        );
                                                    } else {
                                                        theme::term_badge(
                                                            ui,
                                                            &format!(
                                                                "{} CLIPS · VIRTUAL STITCH",
                                                                s.clips.len()
                                                            ),
                                                            palette.bot,
                                                            palette.bot_bg,
                                                        );
                                                    }
                                                },
                                            );
                                        },
                                    );
                                });
                                ui.add_space(3.0);
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                                    let id_resp = ui.add(
                                        egui::Label::new(
                                            RichText::new(format!("{} ·", s.session_id))
                                                .monospace()
                                                .size(9.5)
                                                .color(palette.ink_muted),
                                        )
                                        .sense(Sense::click()),
                                    );
                                    if id_resp.clicked() {
                                        state.selected_session_id = Some(s.session_id.clone());
                                    }
                                    for bot in s.bots.iter().take(6) {
                                        theme::term_badge_bordered(
                                            ui,
                                            bot,
                                            palette.player,
                                            palette.panel,
                                            palette.border,
                                        );
                                    }
                                    if !selected
                                        && theme::term_button_compact(
                                            ui,
                                            palette,
                                            "SELECT",
                                            ButtonTone::Subtle,
                                        )
                                        .clicked()
                                    {
                                        state.selected_session_id = Some(s.session_id.clone());
                                    }
                                });
                            });
                            ui.add_space(4.0);
                        }
                    });

                ui.add_space(8.0);
                theme::term_divider(ui, palette);

                let selected_session = state.selected_session_id.as_deref().and_then(|sel_id| {
                    filtered
                        .iter()
                        .find(|s| s.session_id == sel_id)
                        .or_else(|| state.sessions.iter().find(|s| s.session_id == sel_id))
                        .cloned()
                });

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(
                            "ZERO-COPY VIRTUAL STITCHING · READS .ZIP DIRECTLY FROM DISK",
                        )
                        .monospace()
                        .size(10.0)
                        .color(palette.ink_muted),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if let Some(sel) = selected_session
                            && theme::term_button(
                                ui,
                                palette,
                                "OPEN SELECTED IN STAGE",
                                ButtonTone::Cta,
                            )
                            .clicked()
                        {
                            action = Some(MubImportAction::ImportSession(sel));
                        }
                        if theme::term_button(ui, palette, "CLOSE", ButtonTone::Secondary).clicked()
                        {
                            close_clicked = true;
                        }
                    });
                });
            });
        });

    if close_clicked {
        *open = false;
    }

    action
}
