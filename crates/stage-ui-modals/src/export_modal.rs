//! ModsUndBots-styled Export Video Modal wired to `stage-encode`:
//! Cached encoder selection (zero 60fps log spam), FFmpeg path/re-probe controls,
//! automatic `.mov`/`.mp4` extension switching, live `LIVE RENDER PREVIEW` monitor,
//! and clean non-overlapping status/progress bar.

use eframe::egui::{
    self, Align2, Color32, ColorImage, CornerRadius, Id, Margin, Order, Pos2, Rect, RichText,
    Stroke, StrokeKind, TextureHandle, TextureOptions, Vec2,
};
use stage_encode::{
    EncoderCapabilityReport, ExportJobConfig, ExportProgress, ExportStatus, ResolvedBackend,
    build_ffmpeg_command, select_encoder,
};
use stage_types::{
    EncodeBackend, HdrMode, RenderMode, ResolutionPreset, StageProject, VideoCodec,
};

use stage_ui::{self as theme, ButtonTone, Palette, rgba};

#[derive(Debug, Clone, PartialEq, Eq)]
struct EncoderCacheKey {
    codec: VideoCodec,
    backend: EncodeBackend,
    hdr_mode: HdrMode,
    width: u32,
    height: u32,
    fps: u32,
    crf: u8,
    bitrate: u32,
    output_path: String,
    probe_gen: u64,
}

#[derive(Default)]
pub struct ExportModalState {
    pub preview_progress: f32,
    pub custom_ffmpeg_path: Option<String>,
    pub probe_generation: u64,
    cache_key: Option<EncoderCacheKey>,
    cached_badge: (String, Color32, Color32),
    cached_cmd_preview: String,
    pub preview_texture: Option<TextureHandle>,
    pub preview_dims: (u32, u32),
    pub preview_frame_idx: u64,
}

impl ExportModalState {
    pub fn invalidate_cache(&mut self) {
        self.probe_generation = self.probe_generation.wrapping_add(1);
        self.cache_key = None;
    }

    pub fn update_preview_frame(
        &mut self,
        ctx: &egui::Context,
        w: u32,
        h: u32,
        rgba: &[u8],
        frame_idx: u64,
    ) {
        if w == 0 || h == 0 || rgba.len() < (w as usize * h as usize * 4) {
            return;
        }
        let img = ColorImage::from_rgba_unmultiplied(
            [w as usize, h as usize],
            &rgba[..(w as usize * h as usize * 4)],
        );
        if let Some(tex) = &mut self.preview_texture {
            tex.set(img, TextureOptions::LINEAR);
        } else {
            self.preview_texture =
                Some(ctx.load_texture("stage_export_live_preview", img, TextureOptions::LINEAR));
        }
        self.preview_dims = (w, h);
        self.preview_frame_idx = frame_idx;
    }
}

pub enum ExportModalAction {
    StartRender,
    CancelRender,
    ReprobeEncoders(Option<String>),
}

/// Switches `.mp4` <-> `.mov` automatically when the user changes video codec.
pub fn sync_output_extension_for_codec(path: &mut String, codec: VideoCodec) {
    let want_ext = codec.extension();
    let trimmed = path.trim();
    if trimmed.is_empty() {
        *path = format!("stage_export.{want_ext}");
        return;
    }
    let p = std::path::Path::new(trimmed);
    let current_ext = p
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    if current_ext.as_deref() == Some(want_ext) {
        return;
    }
    let mut pb = p.to_path_buf();
    pb.set_extension(want_ext);
    *path = pb.display().to_string();
}

#[allow(clippy::too_many_arguments)]
pub fn show_export_modal(
    ctx: &egui::Context,
    palette: &Palette,
    project: &mut StageProject,
    open: &mut bool,
    state: &mut ExportModalState,
    caps: Option<&EncoderCapabilityReport>,
    live_progress: Option<&ExportProgress>,
) -> Option<ExportModalAction> {
    if !*open {
        return None;
    }

    let mut action = None;
    let screen = ctx.screen_rect();
    let backdrop = ctx.layer_painter(egui::LayerId::new(
        Order::Middle,
        Id::new("stage_export_dim"),
    ));
    backdrop.rect_filled(screen, CornerRadius::ZERO, rgba(6, 8, 13, 178));

    let mut close_clicked = false;
    let modal_w = 880.0_f32.min(screen.width() - 40.0);
    let modal_max_h = (screen.height() - 32.0).max(240.0);
    let body_max_h = (modal_max_h - 120.0).max(160.0);

    egui::Window::new("EXPORT VIDEO")
        .id(Id::new("stage_export_modal_win"))
        .title_bar(false)
        .resizable(false)
        .collapsible(false)
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .min_width(modal_w)
        .max_width(modal_w)
        .max_height(modal_max_h)
        .order(Order::Foreground)
        .frame(
            egui::Frame::new()
                .fill(palette.raised)
                .stroke(Stroke::new(1.0_f32, palette.border_hi))
                .corner_radius(CornerRadius::ZERO)
                .inner_margin(Margin::same(0)),
        )
        .show(ctx, |ui| {
            let (bar_r, _) =
                ui.allocate_exact_size(Vec2::new(ui.available_width(), 2.0), egui::Sense::hover());
            ui.painter()
                .rect_filled(bar_r, CornerRadius::ZERO, palette.focus);

            egui::Frame::NONE.inner_margin(Margin::same(14)).show(ui, |ui| {
                // Header
                ui.horizontal(|ui| {
                    theme::paint_stage_emblem(ui, palette, 20.0);
                    ui.label(
                        RichText::new("EXPORT TIMELAPSE VIDEO")
                            .monospace()
                            .size(14.0)
                            .strong()
                            .color(palette.ink),
                    );
                    theme::term_badge(
                        ui,
                        &format!("{} · {:.0}s", project.name, project.timeline.target_duration_secs),
                        palette.player,
                        palette.player_bg,
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if theme::term_button_compact(ui, palette, "[x] CLOSE", ButtonTone::Subtle)
                            .clicked()
                        {
                            close_clicked = true;
                        }
                    });
                });

                ui.add_space(6.0);
                theme::term_divider(ui, palette);

                let (w, h) = project.export.dimensions();
                let total_frames =
                    (project.timeline.target_duration_secs * project.export.fps.max(1) as f64)
                        .round()
                        .max(1.0) as u64;
                let est_mb = project
                    .export
                    .estimated_file_size_mb(project.timeline.target_duration_secs);

                let (is_active, is_done, is_failed, prog_frac, status_msg, metrics_line) =
                    if let Some(p) = live_progress {
                        let active = matches!(
                            p.status,
                            ExportStatus::Preparing
                                | ExportStatus::Encoding
                                | ExportStatus::Finalizing
                        );
                        let done = p.status == ExportStatus::Completed;
                        let failed = matches!(
                            p.status,
                            ExportStatus::Failed(_) | ExportStatus::Cancelled
                        );
                        let frac = if p.total_frames > 0 {
                            (p.frame as f32 / p.total_frames as f32).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let msg = match &p.status {
                            ExportStatus::Preparing => {
                                "PREPARING GPU & FFMPEG PIPELINE...".to_string()
                            }
                            ExportStatus::Encoding => {
                                format!("ENCODING VIA {} ({:?})", p.encoder_name, p.backend)
                            }
                            ExportStatus::Finalizing => {
                                "FINALIZING VIDEO CONTAINER...".to_string()
                            }
                            ExportStatus::Completed => {
                                format!("RENDER COMPLETE · {}", p.encoder_name)
                            }
                            ExportStatus::Cancelled => "RENDER CANCELLED BY USER".to_string(),
                            ExportStatus::Failed(err) => format!("EXPORT FAILED: {err}"),
                        };
                        let metrics = format!(
                            "FRAME {}/{} ({:.0}%) · {:.1} fps · ETA {:.0}s",
                            p.frame,
                            p.total_frames,
                            frac * 100.0,
                            p.fps,
                            p.eta_secs
                        );
                        (active, done, failed, frac, msg, metrics)
                    } else if state.preview_progress > 0.0 {
                        let cur = (total_frames as f32 * state.preview_progress).round() as u64;
                        (
                            false,
                            false,
                            false,
                            state.preview_progress,
                            "RENDER QUEUED (PREVIEW) · DETERMINISTIC STEPPER".into(),
                            format!(
                                "FRAME {cur}/{total_frames} ({:.0}%)",
                                state.preview_progress * 100.0
                            ),
                        )
                    } else {
                        (
                            false,
                            false,
                            false,
                            0.0,
                            "READY TO RENDER · DETERMINISTIC OFFSCREEN WGPU -> FFMPEG".into(),
                            format!("FRAME 0/{total_frames} (0%)"),
                        )
                    };

                egui::ScrollArea::vertical()
                    .id_salt("stage_export_body_scroll")
                    .max_height(body_max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {

                // Top 2-column split: Left = Export Controls, Right = Live Render Preview Monitor
                let left_w = (ui.available_width() - 316.0).max(380.0);
                let right_w = 304.0_f32;

                ui.horizontal_top(|ui| {
                    ui.allocate_ui_with_layout(
                        Vec2::new(left_w, 0.0),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            // Resolution & FPS / Color
                            theme::section_header(ui, "RESOLUTION & FRAME RATE", palette.player);
                            ui.add_space(3.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                                for res in ResolutionPreset::ALL {
                                    let tone = if project.export.resolution == res {
                                        ButtonTone::Focus
                                    } else {
                                        ButtonTone::Subtle
                                    };
                                    if theme::term_button_compact(ui, palette, res.label(), tone)
                                        .clicked()
                                    {
                                        project.export.resolution = res;
                                    }
                                }
                                ui.add_space(4.0);
                                for fps in [24u32, 30, 60, 120] {
                                    let tone = if project.export.fps == fps {
                                        ButtonTone::Player
                                    } else {
                                        ButtonTone::Subtle
                                    };
                                    if theme::term_button_compact(
                                        ui,
                                        palette,
                                        &format!("{fps}p"),
                                        tone,
                                    )
                                    .clicked()
                                    {
                                        project.export.fps = fps;
                                    }
                                }
                            });
                            if project.export.resolution == ResolutionPreset::Custom {
                                ui.add_space(3.0);
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut project.export.custom_width)
                                            .range(640..=7680)
                                            .suffix("px"),
                                    );
                                    ui.label(
                                        RichText::new("x").monospace().color(palette.ink_muted),
                                    );
                                    ui.add(
                                        egui::DragValue::new(&mut project.export.custom_height)
                                            .range(360..=4320)
                                            .suffix("px"),
                                    );
                                });
                            }

                            ui.add_space(6.0);
                            theme::section_header(ui, "CODEC & COLOR SPACE", palette.bot);
                            ui.add_space(3.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                                for codec in VideoCodec::ALL {
                                    let tone = if project.export.codec == codec {
                                        ButtonTone::Bot
                                    } else {
                                        ButtonTone::Secondary
                                    };
                                    if theme::term_button_compact(ui, palette, codec.label(), tone)
                                        .clicked()
                                    {
                                        project.export.codec = codec;
                                        sync_output_extension_for_codec(
                                            &mut project.export.output_path,
                                            codec,
                                        );
                                        if !codec.supports_hdr10()
                                            && project.export.hdr_mode != HdrMode::SdrRec709
                                        {
                                            project.export.hdr_mode = HdrMode::SdrRec709;
                                        }
                                    }
                                }
                            });
                            ui.add_space(3.0);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                for hdr in HdrMode::ALL {
                                    let tone = if project.export.hdr_mode == hdr {
                                        ButtonTone::Warn
                                    } else {
                                        ButtonTone::Subtle
                                    };
                                    if theme::term_button_compact(
                                        ui,
                                        palette,
                                        hdr.short_badge(),
                                        tone,
                                    )
                                    .clicked()
                                    {
                                        project.export.hdr_mode = hdr;
                                    }
                                }
                            });

                            ui.add_space(6.0);
                            theme::section_header(ui, "ENCODE BACKEND & FFMPEG", palette.mr);
                            ui.add_space(3.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                                for backend in EncodeBackend::ALL {
                                    let tone = if project.export.backend == backend {
                                        ButtonTone::Mr
                                    } else {
                                        ButtonTone::Subtle
                                    };
                                    if theme::term_button_compact(
                                        ui,
                                        palette,
                                        backend.label(),
                                        tone,
                                    )
                                    .clicked()
                                    {
                                        project.export.backend = backend;
                                    }
                                }
                            });

                            // Cached encoder resolution (ZERO 60fps select_encoder spam!)
                            let key = EncoderCacheKey {
                                codec: project.export.codec,
                                backend: project.export.backend,
                                hdr_mode: project.export.hdr_mode,
                                width: w,
                                height: h,
                                fps: project.export.fps,
                                crf: project.export.crf_or_cq,
                                bitrate: project.export.bitrate_mbps,
                                output_path: project.export.output_path.clone(),
                                probe_gen: state.probe_generation,
                            };
                            if state.cache_key.as_ref() != Some(&key) {
                                state.cached_badge = live_capability_badge(
                                    project.export.codec,
                                    project.export.backend,
                                    project.export.hdr_mode,
                                    caps,
                                    palette,
                                );
                                let job_preview = ExportJobConfig {
                                    settings: project.export.clone(),
                                    total_frames,
                                    peak_nits: project.look.peak_nits,
                                    tonemapper: project.look.tonemapper,
                                    contrast: project.look.contrast,
                                    vanilla: project.look.style == stage_types::VisualStyle::Vanilla,
                                    custom_ffmpeg_path: state.custom_ffmpeg_path.clone(),
                                };
                                state.cached_cmd_preview = if let Some(c) = caps {
                                    match build_ffmpeg_command(&job_preview, c) {
                                        Ok(spec) => {
                                            format!("{} {}", spec.program, spec.args.join(" "))
                                        }
                                        Err(e) => format!("Encoder unavailable: {e}"),
                                    }
                                } else {
                                    format!(
                                        "ffmpeg -f rawvideo -s {w}x{h} -r {} -i pipe:0 -b:v {}M \"{}\"",
                                        project.export.fps,
                                        project.export.bitrate_mbps,
                                        project.export.output_path
                                    )
                                };
                                state.cache_key = Some(key);
                            }

                            ui.add_space(4.0);
                            let (ref cap_label, cap_fg, cap_bg) = state.cached_badge;
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                                theme::term_badge(ui, cap_label, cap_fg, cap_bg);
                                if let Some(c) = caps {
                                    if let Some(ref gpu) = c.gpu_name {
                                        theme::term_badge_bordered(
                                            ui,
                                            gpu,
                                            palette.ink_dim,
                                            palette.bg,
                                            palette.border,
                                        );
                                    }
                                    if let Some(ref ver) = c.ffmpeg_version {
                                        theme::term_badge_bordered(
                                            ui,
                                            &format!("FFmpeg {ver}"),
                                            palette.meta,
                                            palette.bg,
                                            palette.border,
                                        );
                                    }
                                }
                            });

                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if theme::term_button_compact(
                                            ui,
                                            palette,
                                            "RE-PROBE",
                                            ButtonTone::Secondary,
                                        )
                                        .clicked()
                                        {
                                            state.invalidate_cache();
                                            action = Some(ExportModalAction::ReprobeEncoders(
                                                state.custom_ffmpeg_path.clone(),
                                            ));
                                        }
                                        if theme::term_button_compact(
                                            ui,
                                            palette,
                                            "BROWSE FFMPEG...",
                                            ButtonTone::Subtle,
                                        )
                                        .clicked()
                                            && let Some(p) = rfd::FileDialog::new()
                                                .set_title("Select FFmpeg Executable")
                                                .pick_file()
                                        {
                                            let s = p.display().to_string();
                                            state.custom_ffmpeg_path = Some(s.clone());
                                            state.invalidate_cache();
                                            action =
                                                Some(ExportModalAction::ReprobeEncoders(Some(s)));
                                        }
                                        ui.with_layout(
                                            egui::Layout::left_to_right(egui::Align::Center),
                                            |ui| {
                                                let ff_disp = state
                                                    .custom_ffmpeg_path
                                                    .as_deref()
                                                    .or_else(|| caps.map(|c| c.ffmpeg_path.as_str()))
                                                    .unwrap_or("ffmpeg");
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(format!("BIN: {ff_disp}"))
                                                            .monospace()
                                                            .size(9.5)
                                                            .color(palette.ink_muted),
                                                    )
                                                    .truncate(),
                                                );
                                            },
                                        );
                                    },
                                );
                            });

                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("CQ")
                                        .monospace()
                                        .size(10.0)
                                        .color(palette.ink_muted),
                                );
                                ui.spacing_mut().slider_width = 95.0;
                                ui.add(egui::Slider::new(&mut project.export.crf_or_cq, 12..=32));
                                ui.add_space(8.0);
                                ui.label(
                                    RichText::new("BITRATE")
                                        .monospace()
                                        .size(10.0)
                                        .color(palette.ink_muted),
                                );
                                ui.add(
                                    egui::Slider::new(&mut project.export.bitrate_mbps, 15..=250)
                                        .suffix("M"),
                                );
                            });
                            ui.add_space(6.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                                ui.label(
                                    RichText::new("ANTI-ALIASING")
                                        .monospace()
                                        .size(10.0)
                                        .color(palette.ink_muted),
                                );
                                let samples = &mut project.export.samples;
                                let label = |count: u32| match count {
                                    1 => "Off".to_owned(),
                                    count => format!("{count} samples"),
                                };
                                egui::ComboBox::from_id_salt("export_samples")
                                    .width(95.0)
                                    .selected_text(label(*samples))
                                    .show_ui(ui, |ui| {
                                        for count in [1, 4, 8, 16, 32, 64] {
                                            ui.selectable_value(samples, count, label(count));
                                        }
                                    })
                                    .response
                                    .on_hover_text(
                                        "Smooths edges and distant terrain. More samples take longer.",
                                    );
                                ui.add_space(8.0);
                                ui.label(
                                    RichText::new("MOTION BLUR")
                                        .monospace()
                                        .size(10.0)
                                        .color(palette.ink_muted),
                                );
                                ui.spacing_mut().slider_width = 70.0;
                                ui.add(
                                    egui::Slider::new(
                                        &mut project.export.shutter_degrees,
                                        0.0..=360.0,
                                    )
                                    .step_by(5.0)
                                    .suffix("°"),
                                )
                                .on_hover_text(
                                    "Shutter angle for camera movement. 180° looks like film. 0° is off.",
                                );
                            });

                            if project.look.renderer == RenderMode::PathTracing {
                                ui.add_space(6.0);
                                theme::section_header(ui, "PATH TRACER (OPTIX)", palette.focus);
                                ui.add_space(3.0);
                                let pt = &mut project.look.path_tracer;
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 4.0);
                                    ui.checkbox(&mut pt.denoiser, "AI Denoiser")
                                        .on_hover_text(
                                            "Enable OptiX AI denoising during export/preview",
                                        );
                                    ui.add_enabled_ui(pt.denoiser, |ui| {
                                        ui.checkbox(&mut pt.upscale_2x, "2x AI Upscale")
                                            .on_hover_text(
                                                "Trace at half resolution and upscale 2x with OptiX",
                                            );
                                    });
                                    ui.checkbox(&mut pt.adaptive_sampling, "Adaptive")
                                        .on_hover_text(
                                            "Stop tracing pixels early once noise falls below threshold",
                                        );
                                });
                                ui.add_space(3.0);
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                                    ui.label(
                                        RichText::new("BOUNCES")
                                            .monospace()
                                            .size(10.0)
                                            .color(palette.ink_muted),
                                    );
                                    ui.add_sized(
                                        Vec2::new(56.0, 20.0),
                                        egui::DragValue::new(&mut pt.max_bounces)
                                            .range(1..=8)
                                            .speed(0.1),
                                    );
                                    ui.label(
                                        RichText::new("SPP/PASS")
                                            .monospace()
                                            .size(10.0)
                                            .color(palette.ink_muted),
                                    );
                                    ui.add_sized(
                                        Vec2::new(56.0, 20.0),
                                        egui::DragValue::new(&mut pt.spp_per_pass)
                                            .range(1..=16)
                                            .speed(0.1),
                                    );
                                    ui.label(
                                        RichText::new("SAMPLES")
                                            .monospace()
                                            .size(10.0)
                                            .color(palette.ink_muted),
                                    );
                                    ui.add_sized(
                                        Vec2::new(62.0, 20.0),
                                        egui::DragValue::new(&mut pt.max_samples)
                                            .range(8..=256)
                                            .speed(1.0),
                                    );
                                });
                                ui.add_enabled_ui(pt.adaptive_sampling, |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                                        ui.label(
                                            RichText::new("ADAPT THRESH")
                                                .monospace()
                                                .size(10.0)
                                                .color(palette.ink_muted),
                                        );
                                        ui.spacing_mut().slider_width = 110.0;
                                        ui.add(
                                            egui::Slider::new(
                                                &mut pt.adaptive_threshold,
                                                0.002..=0.1,
                                            )
                                            .fixed_decimals(3)
                                            .clamping(egui::SliderClamping::Always),
                                        );
                                    });
                                });
                            }
                        },
                    );

                    ui.add_space(10.0);

                    // Right column: LIVE RENDER PREVIEW Monitor
                    ui.allocate_ui_with_layout(
                        Vec2::new(right_w, 0.0),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            ui.horizontal(|ui| {
                                theme::section_header(ui, "LIVE RENDER PREVIEW", palette.warn);
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let badge = if state.preview_texture.is_some() {
                                            format!("F#{}", state.preview_frame_idx)
                                        } else {
                                            "STANDBY".into()
                                        };
                                        theme::term_badge_bordered(
                                            ui,
                                            &badge,
                                            palette.warn,
                                            palette.bg,
                                            palette.border,
                                        );
                                    },
                                );
                            });
                            ui.add_space(4.0);

                            let mon_w = right_w;
                            let mon_h = (mon_w * 9.0 / 16.0).round();
                            let (mon_rect, _) = ui.allocate_exact_size(
                                Vec2::new(mon_w, mon_h),
                                egui::Sense::hover(),
                            );
                            let p = ui.painter();
                            p.rect_filled(mon_rect, CornerRadius::ZERO, palette.bg);
                            if let Some(tex) = &state.preview_texture {
                                let (pw, ph) = state.preview_dims;
                                let aspect = if pw > 0 && ph > 0 {
                                    pw as f32 / ph as f32
                                } else {
                                    16.0 / 9.0
                                };
                                let img_rect = fit_aspect_rect(mon_rect.shrink(1.0), aspect);
                                p.image(
                                    tex.id(),
                                    img_rect,
                                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                    Color32::WHITE,
                                );
                            } else {
                                // Crisp broadcast monitor standby grid
                                let st = Stroke::new(1.0_f32, palette.border);
                                for i in 1..3 {
                                    let f = i as f32 / 3.0;
                                    p.line_segment(
                                        [
                                            Pos2::new(mon_rect.left() + mon_rect.width() * f, mon_rect.top()),
                                            Pos2::new(mon_rect.left() + mon_rect.width() * f, mon_rect.bottom()),
                                        ],
                                        st,
                                    );
                                    p.line_segment(
                                        [
                                            Pos2::new(mon_rect.left(), mon_rect.top() + mon_rect.height() * f),
                                            Pos2::new(mon_rect.right(), mon_rect.top() + mon_rect.height() * f),
                                        ],
                                        st,
                                    );
                                }
                                let g = p.layout_no_wrap(
                                    "LIVE MONITOR · PRESS START RENDER".to_string(),
                                    egui::FontId::monospace(10.0),
                                    palette.ink_muted,
                                );
                                p.galley(
                                    Pos2::new(
                                        mon_rect.center().x - g.size().x * 0.5,
                                        mon_rect.center().y - g.size().y * 0.5,
                                    ),
                                    g,
                                    palette.ink_muted,
                                );
                            }
                            p.rect_stroke(
                                mon_rect,
                                CornerRadius::ZERO,
                                Stroke::new(1.0_f32, palette.border_hi),
                                StrokeKind::Inside,
                            );

                            ui.add_space(6.0);
                            theme::term_box(ui, palette.bg, palette.border, Margin::same(7), |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(
                                    RichText::new(format!(
                                        "{w}x{h} @ {} FPS · {total_frames} FRAMES",
                                        project.export.fps
                                    ))
                                    .monospace()
                                    .size(10.0)
                                    .color(palette.ink),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "EST SIZE ~{est_mb:.0} MB · .{}",
                                        project.export.codec.extension().to_uppercase()
                                    ))
                                    .monospace()
                                    .size(10.0)
                                    .color(palette.ink_dim),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "{} · {:.0} NITS PEAK",
                                        project.export.hdr_mode.short_badge(),
                                        project.look.peak_nits
                                    ))
                                    .monospace()
                                    .size(10.0)
                                    .color(palette.warn),
                                );
                            });
                        },
                    );
                });

                ui.add_space(6.0);
                theme::term_divider(ui, palette);

                // Output path row
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("OUTPUT")
                            .monospace()
                            .size(10.5)
                            .color(palette.ink_muted),
                    );
                    let w_edit = (ui.available_width() - 82.0).max(200.0);
                    ui.add(
                        egui::TextEdit::singleline(&mut project.export.output_path)
                            .font(egui::FontId::monospace(11.0))
                            .desired_width(w_edit),
                    );
                    if theme::term_button_compact(ui, palette, "BROWSE", ButtonTone::Secondary)
                        .clicked()
                    {
                        let ext = project.export.codec.extension();
                        if let Some(p) = rfd::FileDialog::new()
                            .set_title("Save Exported Video")
                            .add_filter("Video", &[ext])
                            .save_file()
                        {
                            project.export.output_path = p.display().to_string();
                        }
                    }
                });

                ui.add_space(5.0);
                // Cached FFmpeg pipeline command box
                theme::term_box(ui, palette.bg, palette.border, Margin::same(7), |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new("PIPELINE PREVIEW (STAGE-ENCODE)")
                            .monospace()
                            .size(9.5)
                            .color(palette.ink_muted),
                    );
                    ui.label(
                        RichText::new(&state.cached_cmd_preview)
                            .monospace()
                            .size(9.5)
                            .color(palette.focus),
                    );
                });

                ui.add_space(6.0);

                // Non-overlapping Stacked Render Progress & Error Box
                theme::term_box(ui, palette.surface, palette.border_hi, Margin::same(8), |ui| {
                    ui.set_width(ui.available_width());
                    let status_col = if is_failed {
                        palette.danger
                    } else if is_done {
                        palette.mr
                    } else if is_active {
                        palette.warn
                    } else {
                        palette.ink_dim
                    };

                    // Line 1: full-width status/error line (wraps cleanly, NEVER overlaps metrics!)
                    ui.label(
                        RichText::new(&status_msg)
                            .monospace()
                            .size(10.0)
                            .strong()
                            .color(status_col),
                    );
                    ui.add_space(2.0);
                    // Line 2: dedicated metrics line
                    ui.label(
                        RichText::new(metrics_line)
                            .monospace()
                            .size(10.0)
                            .color(palette.ink),
                    );
                    ui.add_space(4.0);
                    let meter_w = ui.available_width();
                    let fill_col = if is_failed {
                        palette.danger
                    } else if is_done {
                        palette.mr
                    } else {
                        palette.focus
                    };
                    theme::term_pixel_meter(ui, palette, 28, prog_frac, fill_col, meter_w, 10.0);
                });
                }); // end ScrollArea

                ui.add_space(8.0);

                // Footer CTA bar
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "CONTAINER .{} · 16-BIT LINEAR -> {}",
                            project.export.codec.extension().to_uppercase(),
                            project.export.hdr_mode.short_badge()
                        ))
                        .monospace()
                        .size(10.0)
                        .color(palette.ink_muted),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if is_active {
                            if theme::term_button(ui, palette, "CANCEL RENDER", ButtonTone::Danger)
                                .clicked()
                            {
                                action = Some(ExportModalAction::CancelRender);
                            }
                        } else if theme::term_button(ui, palette, "START RENDER", ButtonTone::Cta)
                            .clicked()
                        {
                            state.preview_progress = 0.0;
                            action = Some(ExportModalAction::StartRender);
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

fn fit_aspect_rect(bounds: Rect, target_aspect: f32) -> Rect {
    let bw = bounds.width().max(1.0);
    let bh = bounds.height().max(1.0);
    let cur = bw / bh;
    let (w, h) = if cur > target_aspect {
        (bh * target_aspect, bh)
    } else {
        (bw, bw / target_aspect)
    };
    Rect::from_center_size(bounds.center(), Vec2::new(w, h))
}

fn live_capability_badge(
    codec: VideoCodec,
    backend: EncodeBackend,
    hdr_mode: HdrMode,
    caps: Option<&EncoderCapabilityReport>,
    palette: &Palette,
) -> (String, Color32, Color32) {
    let Some(report) = caps else {
        return ("PROBING ENCODERS...".into(), palette.ink_dim, palette.bg);
    };
    if !report.ffmpeg_found {
        return (
            "FFMPEG NOT FOUND ON PATH".into(),
            palette.danger,
            palette.danger_bg,
        );
    }
    match select_encoder(codec, backend, hdr_mode, report) {
        Ok(sel) => {
            let (fg, bg, prefix) = match sel.backend {
                ResolvedBackend::Nvenc => (palette.mr, palette.mr_bg, "HW NVENC READY"),
                ResolvedBackend::VideoToolbox => (palette.mr, palette.mr_bg, "HW VIDEOTOOLBOX"),
                ResolvedBackend::Software => {
                    if matches!(backend, EncodeBackend::Auto | EncodeBackend::NvidiaNvenc) {
                        (palette.warn, palette.warn_bg, "SW FALLBACK")
                    } else {
                        (palette.player, palette.player_bg, "SOFTWARE")
                    }
                }
                ResolvedBackend::Unavailable => (palette.danger, palette.danger_bg, "UNAVAILABLE"),
            };
            let bit = if sel.is_10bit_capable {
                "10-BIT"
            } else {
                "8-BIT"
            };
            (format!("{prefix}: {} ({bit})", sel.ffmpeg_encoder), fg, bg)
        }
        Err(e) => (
            format!("UNAVAILABLE: {e}"),
            palette.danger,
            palette.danger_bg,
        ),
    }
}
