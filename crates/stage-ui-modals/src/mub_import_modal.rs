//! Dialog for opening recorded sessions.
//! Lists discovered ModsUndBots Flashback replay sessions (raw & spliced) with
//! 1-click virtual stitching import plus manual `.zip` / folder file pickers.

use eframe::egui::{self, Margin, RichText, Sense, Vec2};
use stage_types::{MubSessionSummary, format_bytes, format_replay_hms};

use stage_ui::{self as theme, ButtonTone, Icon, Palette};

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
    let mut import = None;
    let mut rescan = false;
    let selected = state
        .selected_session_id
        .as_deref()
        .and_then(|id| state.sessions.iter().find(|s| s.session_id == id))
        .cloned();
    let keep_open = theme::dialog(
        ctx,
        palette,
        "stage_mub_import",
        "Open a replay",
        760.0,
        |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut state.search)
                        .hint_text("Filter by project, job or bot")
                        .font(egui::FontId::monospace(11.5))
                        .desired_width(195.0),
                );
                ui.add_space(6.0);
                for (f, lbl) in [
                    (MubImportFilter::All, "All"),
                    (MubImportFilter::Raw, "Separate clips"),
                    (MubImportFilter::Spliced, "Joined file"),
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
            });
            ui.horizontal_wrapped(|ui| {
                for (label, choice) in [
                    ("Replay file…", MubImportAction::BrowseZipFile),
                    ("Replay folder…", MubImportAction::BrowseSessionDir),
                    ("World folder…", MubImportAction::BrowseWorldDir),
                ] {
                    if theme::icon_text_button(
                        ui,
                        palette,
                        Icon::Folder,
                        label,
                        ButtonTone::Secondary,
                    )
                    .clicked()
                    {
                        action = Some(choice);
                    }
                }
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
                theme::term_box(
                    ui,
                    palette.danger_bg,
                    palette.danger,
                    Margin::same(6),
                    |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new(err)
                                .monospace()
                                .size(10.5)
                                .color(palette.danger),
                        );
                    },
                );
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

            ui.scope(|ui| {
                if filtered.is_empty() {
                    theme::term_box(ui, palette.bg, palette.border, Margin::same(16), |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new(
                                "No recorded sessions match. Open a replay file or folder instead.",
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
                    let bg = if selected {
                        palette.surface
                    } else {
                        palette.bg
                    };
                    let border = if selected {
                        palette.focus
                    } else {
                        palette.border
                    };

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
                                        "Open",
                                        ButtonTone::Cta,
                                    )
                                    .clicked()
                                    {
                                        state.selected_session_id = Some(s.session_id.clone());
                                        action = Some(MubImportAction::ImportSession(s.clone()));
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
                                                action =
                                                    Some(MubImportAction::ImportSession(s.clone()));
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
                                                    "Joined",
                                                    palette.player,
                                                    palette.player_bg,
                                                );
                                            } else {
                                                theme::term_badge(
                                                    ui,
                                                    &format!("{} clips", s.clips.len()),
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
                                    "Select",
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
        },
        |ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_enabled_ui(selected.is_some(), |ui| {
                    if theme::term_button(ui, palette, "Open selected", ButtonTone::Cta).clicked() {
                        import = selected.clone();
                    }
                });
                if theme::term_button(ui, palette, "Refresh list", ButtonTone::Secondary).clicked()
                {
                    rescan = true;
                }
            });
        },
    );
    *open = keep_open;
    if rescan {
        state.load_error = None;
        action = Some(MubImportAction::Rescan);
    }
    import.map(MubImportAction::ImportSession).or(action)
}
