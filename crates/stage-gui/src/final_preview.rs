//! Final Preview: the current frame rendered exactly like the export, shown over the viewport.
//!
//! The frame comes from a copy of the project in the background, so the editing settings and the
//! viewport stay as they are and come back as soon as the picture is closed.

use std::time::{Duration, Instant};

use eframe::egui::{self, Align2, Color32, Margin, Pos2, Rect, RichText, TextureHandle, Vec2};
use stage_session::{StillEvent, StillImage, StillJob, StillPhase};
use stage_types::RenderMode;
use stage_ui::{self as theme, ButtonTone, Icon, Palette, icon_button};

use crate::StageApp;

#[derive(Default)]
pub(crate) enum FinalPreview {
    #[default]
    Closed,
    Rendering {
        job: StillJob,
        phase: StillPhase,
        started: Instant,
        source: Source,
    },
    Ready {
        texture: TextureHandle,
        size: Vec2,
        renderer: RenderMode,
        took: Duration,
        source: Source,
    },
    Failed(String),
}

/// What the picture was made from, to notice when it is out of date.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Source {
    revision: u64,
    time: f64,
}

impl FinalPreview {
    /// The picture is in front of the viewport, which cannot be used meanwhile.
    pub fn covers_viewport(&self) -> bool {
        matches!(self, Self::Ready { .. })
    }

    pub fn is_rendering(&self) -> bool {
        matches!(self, Self::Rendering { .. })
    }

    /// Goes back to the viewport. A render in progress is cancelled.
    pub fn close(&mut self) {
        *self = Self::Closed;
    }
}

fn renderer_name(renderer: RenderMode) -> &'static str {
    match renderer {
        RenderMode::Raster => "Raster",
        RenderMode::RayTracing => "Ray tracing",
        RenderMode::PathTracing => "Path tracing",
    }
}

impl StageApp {
    pub(crate) fn start_final_preview(&mut self) {
        if self.scene_pending() {
            self.status_notice = Some("The project is still loading".into());
            return;
        }
        self.playing = false;
        // Include a change made in this very frame.
        self.timeline.history.observe(&self.project, false);
        let source = self.preview_source();
        let Some(session) = &self.session else {
            return;
        };
        self.final_preview = match session.begin_still(&self.project, source.time, None) {
            Ok(job) => FinalPreview::Rendering {
                job,
                phase: StillPhase::Scene,
                started: Instant::now(),
                source,
            },
            Err(error) => FinalPreview::Failed(format!("{error:#}")),
        };
    }

    fn preview_source(&self) -> Source {
        Source {
            revision: self.timeline.history.revision(),
            time: self.project.timeline.playhead_secs,
        }
    }

    fn poll_final_preview(&mut self, ctx: &egui::Context) {
        let FinalPreview::Rendering {
            job,
            phase,
            started,
            source,
        } = &mut self.final_preview
        else {
            return;
        };
        ctx.request_repaint_after(Duration::from_millis(40));
        let next = loop {
            match job.poll() {
                Some(StillEvent::Phase(new)) => *phase = new,
                Some(StillEvent::Finished(Ok(Some(still)))) => {
                    let StillImage {
                        width,
                        height,
                        rgba,
                        renderer,
                    } = still;
                    let size = [width as usize, height as usize];
                    let image = egui::ColorImage::from_rgba_unmultiplied(size, &rgba);
                    let options = egui::TextureOptions::LINEAR
                        .with_mipmap_mode(Some(egui::TextureFilter::Linear));
                    break FinalPreview::Ready {
                        texture: ctx.load_texture("final_preview", image, options),
                        size: Vec2::new(width as f32, height as f32),
                        renderer,
                        took: started.elapsed(),
                        source: *source,
                    };
                }
                Some(StillEvent::Finished(Ok(None))) => break FinalPreview::Closed,
                Some(StillEvent::Finished(Err(error))) => {
                    tracing::error!("Final preview failed: {error:#}");
                    break FinalPreview::Failed(format!("{error:#}"));
                }
                None => return,
            }
        };
        self.final_preview = next;
        ctx.request_repaint();
    }

    pub(crate) fn show_final_preview(
        &mut self,
        ctx: &egui::Context,
        palette: &Palette,
        viewport: Rect,
    ) {
        self.poll_final_preview(ctx);
        if matches!(self.final_preview, FinalPreview::Closed)
            || viewport.width() < 60.0
            || viewport.height() < 60.0
        {
            return;
        }
        let now = self.preview_source();
        let (mut close, mut again) = (false, false);
        let covers = self.final_preview.covers_viewport();
        let area = egui::Area::new(egui::Id::new("final_preview"))
            .order(egui::Order::Middle)
            .constrain_to(viewport);
        let area = if covers {
            area.fixed_pos(viewport.min)
        } else {
            area.pivot(Align2::CENTER_CENTER)
                .fixed_pos(viewport.center())
        };
        area.show(ctx, |ui| match &self.final_preview {
            FinalPreview::Closed => {}
            FinalPreview::Ready {
                texture,
                size,
                renderer,
                took,
                source,
            } => {
                let (rect, _) =
                    ui.allocate_exact_size(viewport.size(), egui::Sense::click_and_drag());
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, 0.0, Color32::BLACK);
                let bar = 32.0;
                let room = Rect::from_min_max(rect.min + Vec2::new(0.0, bar), rect.max);
                let scale = (room.width() / size.x).min(room.height() / size.y);
                painter.image(
                    texture.id(),
                    Rect::from_center_size(room.center(), *size * scale),
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
                let bar = Rect::from_min_size(rect.min, Vec2::new(rect.width(), bar));
                painter.rect_filled(bar, 0.0, palette.panel);
                let mut ui = ui.new_child(
                    egui::UiBuilder::new()
                        .max_rect(bar.shrink2(Vec2::new(8.0, 4.0)))
                        .layout(egui::Layout::right_to_left(egui::Align::Center)),
                );
                let tone = ButtonTone::Quiet;
                close = icon_button(
                    &mut ui,
                    palette,
                    Icon::Close,
                    "Back to editing",
                    "Esc",
                    tone,
                )
                .clicked();
                let stale = *source != now;
                let tone = if stale {
                    ButtonTone::Cta
                } else {
                    ButtonTone::Subtle
                };
                again =
                    theme::term_button_compact(&mut ui, palette, "Render again", tone).clicked();
                let mut text = format!(
                    "Final preview · {:.0} × {:.0} · {} · {:.1} s",
                    size.x,
                    size.y,
                    renderer_name(*renderer),
                    took.as_secs_f32()
                );
                let wanted = self.project.look.renderer;
                let color = if stale {
                    text = format!("Out of date · {text}");
                    palette.warn
                } else if wanted != *renderer {
                    text = format!("{} is not available here · {text}", renderer_name(wanted));
                    palette.warn
                } else {
                    palette.ink
                };
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add(
                        egui::Label::new(RichText::new(text).size(11.5).color(color)).truncate(),
                    );
                });
            }
            FinalPreview::Rendering { phase, started, .. } => {
                card(ui, palette, viewport, |ui, width| {
                    ui.label(
                        RichText::new("Final preview")
                            .size(13.0)
                            .strong()
                            .color(palette.ink),
                    );
                    ui.add_space(6.0);
                    let label = format!(
                        "{} · {:.0} s",
                        phase.label(),
                        started.elapsed().as_secs_f32()
                    );
                    theme::progress_bar(ui, palette, None, &label, palette.focus, width, 20.0);
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(
                            "Uses the export settings. Your editing settings stay as they are.",
                        )
                        .size(11.0)
                        .color(palette.ink_dim),
                    );
                    close = ui.button("Cancel").clicked();
                });
            }
            FinalPreview::Failed(error) => card(ui, palette, viewport, |ui, _| {
                ui.label(
                    RichText::new("The final preview could not be rendered")
                        .size(13.0)
                        .strong()
                        .color(palette.ink),
                );
                egui::ScrollArea::vertical()
                    .max_height(120.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new(error).size(11.0).color(palette.danger));
                    });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    again = ui.button("Try again").clicked();
                    close = ui.button("Close").clicked();
                });
            }),
        });
        if again {
            self.start_final_preview();
        } else if close {
            self.final_preview.close();
        }
    }
}

fn card(
    ui: &mut egui::Ui,
    palette: &Palette,
    viewport: Rect,
    add: impl FnOnce(&mut egui::Ui, f32),
) {
    let width = (viewport.width() - 24.0).clamp(80.0, 320.0) - 28.0;
    let margin = Margin::same(14);
    theme::term_box(ui, palette.surface, palette.border_hi, margin, |ui| {
        ui.set_width(width);
        add(ui, width);
    });
}
