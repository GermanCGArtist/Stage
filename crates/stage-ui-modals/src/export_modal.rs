//! Export dialog: output settings, encoder choice and render progress.

use eframe::egui::{
    self, Color32, ColorImage, Pos2, Rect, RichText, Stroke, StrokeKind, TextureHandle,
    TextureOptions, Vec2,
};
use stage_encode::{
    EncoderCapabilityReport, ExportJobConfig, ExportProgress, ExportStatus, ResolvedBackend,
    build_ffmpeg_command, select_encoder,
};
use stage_types::{
    EncodeBackend, HdrMode, RenderMode, ResolutionPreset, StageProject, VideoCodec,
    WorldRenderSettings,
};

use stage_ui::{self as theme, ButtonTone, Palette};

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

/// Buttons of which one is chosen. True when the choice changed.
fn choice<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    palette: &Palette,
    current: &mut T,
    options: impl IntoIterator<Item = (T, String)>,
) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(4.0);
        for (option, label) in options {
            let tone = if *current == option {
                ButtonTone::Focus
            } else {
                ButtonTone::Subtle
            };
            if theme::term_button_compact(ui, palette, &label, tone).clicked() {
                changed |= *current != option;
                *current = option;
            }
        }
    });
    changed
}

fn field(ui: &mut egui::Ui, palette: &Palette, label: &str, add: impl FnOnce(&mut egui::Ui)) {
    ui.horizontal_wrapped(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(92.0, 22.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_width(92.0);
                ui.label(RichText::new(label).size(11.0).color(palette.ink_dim));
            },
        );
        add(ui);
    });
}

fn note(ui: &mut egui::Ui, text: impl Into<String>, color: Color32) {
    ui.label(RichText::new(text).size(10.5).color(color));
}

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
    let mut start = None;
    let running = live_progress.is_some_and(|progress| is_running(&progress.status));
    let keep_open = theme::dialog(
        ctx,
        palette,
        "stage_export",
        "Export video",
        860.0,
        |ui| {
            update_encoder_cache(project, state, caps, palette);
            let width = ui.available_width();
            if width >= 700.0 {
                let monitor = 290.0;
                ui.horizontal_top(|ui| {
                    column(ui, width - monitor - 18.0, |ui| {
                        export_settings(ui, palette, project, state, caps, &mut action);
                    });
                    ui.add_space(8.0);
                    column(ui, monitor, |ui| {
                        export_monitor(ui, palette, project, state, live_progress);
                    });
                });
            } else {
                export_settings(ui, palette, project, state, caps, &mut action);
                ui.add_space(8.0);
                export_monitor(ui, palette, project, state, live_progress);
            }
            ui.add_space(6.0);
            output_row(ui, palette, project);
            egui::CollapsingHeader::new("FFmpeg command")
                .id_salt("export_command")
                .show(ui, |ui| {
                    note(ui, &state.cached_cmd_preview, palette.ink_dim);
                });
        },
        |ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                start = Some(if running {
                    theme::term_button(ui, palette, "Cancel render", ButtonTone::Danger).clicked()
                } else {
                    theme::term_button(ui, palette, "Start render", ButtonTone::Cta).clicked()
                });
            });
        },
    );
    if start == Some(true) {
        action = Some(if running {
            ExportModalAction::CancelRender
        } else {
            ExportModalAction::StartRender
        });
    }
    *open = keep_open;
    action
}

fn column(ui: &mut egui::Ui, width: f32, add: impl FnOnce(&mut egui::Ui)) {
    ui.allocate_ui_with_layout(
        Vec2::new(width, 0.0),
        egui::Layout::top_down(egui::Align::Min),
        |ui| {
            ui.set_width(width);
            add(ui);
        },
    );
}

fn total_frames(project: &StageProject) -> u64 {
    (project.timeline.target_duration_secs * f64::from(project.export.fps.max(1)))
        .round()
        .max(1.0) as u64
}

/// Looks up the encoder only when a setting that matters has changed.
fn update_encoder_cache(
    project: &StageProject,
    state: &mut ExportModalState,
    caps: Option<&EncoderCapabilityReport>,
    palette: &Palette,
) {
    let (width, height) = project.export.dimensions();
    let key = EncoderCacheKey {
        codec: project.export.codec,
        backend: project.export.backend,
        hdr_mode: project.export.hdr_mode,
        width,
        height,
        fps: project.export.fps,
        crf: project.export.crf_or_cq,
        bitrate: project.export.bitrate_mbps,
        output_path: project.export.output_path.clone(),
        probe_gen: state.probe_generation,
    };
    if state.cache_key.as_ref() == Some(&key) {
        return;
    }
    state.cached_badge = live_capability_badge(
        project.export.codec,
        project.export.backend,
        project.export.hdr_mode,
        caps,
        palette,
    );
    let job = ExportJobConfig {
        settings: project.export.clone(),
        total_frames: total_frames(project),
        peak_nits: project.look.peak_nits,
        tonemapper: project.look.tonemapper,
        contrast: project.look.contrast,
        vanilla: project.look.style == stage_types::VisualStyle::Vanilla,
        custom_ffmpeg_path: state.custom_ffmpeg_path.clone(),
    };
    state.cached_cmd_preview = match caps.map(|caps| build_ffmpeg_command(&job, caps)) {
        Some(Ok(spec)) => format!("{} {}", spec.program, spec.args.join(" ")),
        Some(Err(error)) => format!("Encoder unavailable: {error}"),
        None => "Looking for FFmpeg…".into(),
    };
    state.cache_key = Some(key);
}

fn export_settings(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    state: &mut ExportModalState,
    caps: Option<&EncoderCapabilityReport>,
    action: &mut Option<ExportModalAction>,
) {
    let export = &mut project.export;
    theme::section_header(ui, "Picture", palette.player);
    field(ui, palette, "Resolution", |ui| {
        choice(
            ui,
            palette,
            &mut export.resolution,
            ResolutionPreset::ALL.map(|preset| (preset, preset.label().into())),
        );
    });
    if export.resolution == ResolutionPreset::Custom {
        field(ui, palette, "Size", |ui| {
            ui.add(
                egui::DragValue::new(&mut export.custom_width)
                    .range(640..=7680)
                    .suffix(" px"),
            );
            ui.label("×");
            ui.add(
                egui::DragValue::new(&mut export.custom_height)
                    .range(360..=4320)
                    .suffix(" px"),
            );
        });
    }
    field(ui, palette, "Frame rate", |ui| {
        choice(
            ui,
            palette,
            &mut export.fps,
            [24, 30, 60, 120].map(|fps| (fps, format!("{fps} fps"))),
        );
    });
    field(ui, palette, "Color", |ui| {
        choice(
            ui,
            palette,
            &mut export.hdr_mode,
            HdrMode::ALL.map(|mode| (mode, mode.short_badge().into())),
        );
    });
    field(ui, palette, "Anti-aliasing", |ui| {
        let label = |count: u32| match count {
            1 => "Off".to_owned(),
            count => format!("{count} samples"),
        };
        let samples = &mut export.samples;
        egui::ComboBox::from_id_salt("export_samples")
            .width(95.0)
            .selected_text(label(*samples))
            .show_ui(ui, |ui| {
                for count in [1, 4, 8, 16, 32, 64] {
                    ui.selectable_value(samples, count, label(count));
                }
            })
            .response
            .on_hover_text("Smooths edges and distant terrain. More samples take longer.");
    });
    field(ui, palette, "Motion blur", |ui| {
        ui.spacing_mut().slider_width = 110.0;
        ui.add(
            egui::Slider::new(&mut export.shutter_degrees, 0.0..=360.0)
                .step_by(5.0)
                .suffix("°"),
        )
        .on_hover_text("Shutter angle for camera movement. 180° looks like film. 0° is off.");
    });

    ui.add_space(6.0);
    theme::section_header(ui, "File", palette.bot);
    field(ui, palette, "Codec", |ui| {
        if choice(
            ui,
            palette,
            &mut export.codec,
            VideoCodec::ALL.map(|codec| (codec, codec.label().into())),
        ) {
            sync_output_extension_for_codec(&mut export.output_path, export.codec);
            if !export.codec.supports_hdr10() {
                export.hdr_mode = HdrMode::SdrRec709;
            }
        }
    });
    field(ui, palette, "Quality", |ui| {
        ui.spacing_mut().slider_width = 110.0;
        ui.add(egui::Slider::new(&mut export.crf_or_cq, 12..=32))
            .on_hover_text("Lower values keep more detail and make larger files.");
    });
    field(ui, palette, "Bit rate", |ui| {
        ui.spacing_mut().slider_width = 110.0;
        ui.add(egui::Slider::new(&mut export.bitrate_mbps, 15..=250).suffix(" Mbit/s"));
    });
    field(ui, palette, "Encoder", |ui| {
        choice(
            ui,
            palette,
            &mut export.backend,
            EncodeBackend::ALL.map(|backend| (backend, backend.label().into())),
        );
    });
    let (ref badge, foreground, background) = state.cached_badge;
    ui.horizontal_wrapped(|ui| {
        theme::term_badge(ui, badge, foreground, background);
        for text in [
            caps.and_then(|caps| caps.gpu_name.clone()),
            caps.and_then(|caps| caps.ffmpeg_version.as_ref())
                .map(|version| format!("FFmpeg {version}")),
        ]
        .into_iter()
        .flatten()
        {
            theme::term_badge_bordered(ui, &text, palette.ink_dim, palette.bg, palette.border);
        }
    });
    ui.horizontal_wrapped(|ui| {
        if theme::term_button_compact(ui, palette, "Choose FFmpeg…", ButtonTone::Subtle).clicked()
            && let Some(path) = rfd::FileDialog::new()
                .set_title("Select the FFmpeg program")
                .pick_file()
        {
            state.custom_ffmpeg_path = Some(path.display().to_string());
            state.invalidate_cache();
            *action = Some(ExportModalAction::ReprobeEncoders(
                state.custom_ffmpeg_path.clone(),
            ));
        }
        if theme::term_button_compact(ui, palette, "Check again", ButtonTone::Subtle)
            .on_hover_text("Look for FFmpeg and hardware encoders again")
            .clicked()
        {
            state.invalidate_cache();
            *action = Some(ExportModalAction::ReprobeEncoders(
                state.custom_ffmpeg_path.clone(),
            ));
        }
    });

    ui.add_space(6.0);
    theme::section_header(ui, "Renderer", palette.focus);
    if theme::term_button_compact(ui, palette, "Copy from the preview", ButtonTone::Subtle)
        .on_hover_text("Use the renderer, quality and terrain distances of the viewport")
        .clicked()
    {
        project.export_like_preview();
    }
    field(ui, palette, "Lighting", |ui| {
        choice(
            ui,
            palette,
            &mut project.look.renderer,
            [
                (RenderMode::Raster, "Raster".into()),
                (RenderMode::RayTracing, "Ray tracing".into()),
                (RenderMode::PathTracing, "Path tracing".into()),
            ],
        );
    });
    if project.look.renderer == RenderMode::PathTracing {
        let pt = &mut project.look.path_tracer;
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut pt.denoiser, "AI denoiser");
            ui.add_enabled_ui(pt.denoiser, |ui| {
                ui.checkbox(&mut pt.upscale_2x, "AI upscale")
                    .on_hover_text("Trace at half resolution and enlarge the picture twofold");
            });
            ui.checkbox(&mut pt.adaptive_sampling, "Adaptive sampling")
                .on_hover_text("Stop tracing pixels once their noise is low");
        });
        field(ui, palette, "Bounces", |ui| {
            ui.add(
                egui::DragValue::new(&mut pt.max_bounces)
                    .range(1..=8)
                    .speed(0.1),
            );
        });
        field(ui, palette, "Samples", |ui| {
            ui.add(egui::DragValue::new(&mut pt.max_samples).range(8..=256));
            ui.label("in passes of");
            ui.add(
                egui::DragValue::new(&mut pt.spp_per_pass)
                    .range(1..=16)
                    .speed(0.1),
            );
        });
        if pt.adaptive_sampling {
            field(ui, palette, "Noise limit", |ui| {
                ui.spacing_mut().slider_width = 110.0;
                ui.add(
                    egui::Slider::new(&mut pt.adaptive_threshold, 0.002..=0.1).fixed_decimals(3),
                );
            });
        }
    }
    field(ui, palette, "Shadows", |ui| {
        let world = &mut project.world;
        ui.add_enabled_ui(project.look.renderer != RenderMode::PathTracing, |ui| {
            egui::ComboBox::from_id_salt("export_shadows")
                .selected_text(format!("{} px", world.shadow_resolution))
                .show_ui(ui, |ui| {
                    for size in [1024, 2048, 4096, 8192] {
                        ui.selectable_value(
                            &mut world.shadow_resolution,
                            size,
                            format!("{size} px"),
                        );
                    }
                });
        });
    });
    terrain_settings(ui, palette, &mut project.world);
}

fn terrain_settings(ui: &mut egui::Ui, palette: &Palette, world: &mut WorldRenderSettings) {
    field(ui, palette, "Distance", |ui| {
        let changed = ui
            .add(
                egui::DragValue::new(&mut world.render_distance_chunks)
                    .range(1..=u32::MAX)
                    .suffix(" chunks"),
            )
            .changed();
        if changed {
            world.near_detail_chunks = world.near_detail_chunks.min(world.render_distance_chunks);
        }
        ui.label("full detail to");
        if ui
            .add(egui::DragValue::new(&mut world.near_detail_chunks).range(1..=u32::MAX))
            .changed()
        {
            world.render_distance_chunks =
                world.render_distance_chunks.max(world.near_detail_chunks);
        }
    });
    ui.checkbox(&mut world.distant_horizons_lods, "Simplify distant terrain");
}

fn is_running(status: &ExportStatus) -> bool {
    matches!(
        status,
        ExportStatus::Preparing | ExportStatus::Encoding | ExportStatus::Finalizing
    )
}

fn export_monitor(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &StageProject,
    state: &ExportModalState,
    progress: Option<&ExportProgress>,
) {
    let width = ui.available_width().min(420.0);
    let height = (width * 9.0 / 16.0).round();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), egui::Sense::hover());
    let radius = theme::radius(ui);
    let painter = ui.painter();
    painter.rect_filled(rect, radius, palette.bg);
    if let Some(texture) = &state.preview_texture {
        let (w, h) = state.preview_dims;
        painter.image(
            texture.id(),
            fit_aspect_rect(rect.shrink(1.0), w.max(1) as f32 / h.max(1) as f32),
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
    } else {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "Frames appear here while rendering",
            egui::FontId::proportional(11.0),
            palette.ink_muted,
        );
    }
    painter.rect_stroke(
        rect,
        radius,
        Stroke::new(1.0_f32, palette.border_hi),
        StrokeKind::Inside,
    );
    ui.add_space(4.0);
    let (w, h) = project.export.dimensions();
    let frames = total_frames(project);
    note(
        ui,
        format!("{w} × {h}, {} fps, {frames} frames", project.export.fps),
        palette.ink,
    );
    note(
        ui,
        format!(
            "About {:.0} MB · {} · peak {:.0} nits",
            project
                .export
                .estimated_file_size_mb(project.timeline.target_duration_secs),
            project.export.hdr_mode.short_badge(),
            project.look.peak_nits
        ),
        palette.ink_dim,
    );
    let Some(progress) = progress else {
        return;
    };
    ui.add_space(6.0);
    let (text, color) = match &progress.status {
        ExportStatus::Preparing => ("Preparing the scene".to_owned(), palette.focus),
        ExportStatus::Encoding => (
            format!("Rendering with {}", progress.encoder_name),
            palette.focus,
        ),
        ExportStatus::Finalizing => ("Finishing the file".to_owned(), palette.focus),
        ExportStatus::Completed => ("Export finished".to_owned(), palette.mr),
        ExportStatus::Cancelled => ("Export cancelled".to_owned(), palette.ink_dim),
        ExportStatus::Failed(error) => (format!("Export failed: {error}"), palette.danger),
    };
    ui.label(RichText::new(text).size(11.0).color(color));
    if is_running(&progress.status) {
        let fraction = progress.frame as f32 / progress.total_frames.max(1) as f32;
        let label = format!("{}/{}", progress.frame, progress.total_frames);
        theme::progress_bar(ui, palette, Some(fraction), &label, color, width, 18.0);
        if progress.fps > 0.0 {
            note(
                ui,
                format!("{:.1} fps, {:.0} s left", progress.fps, progress.eta_secs),
                palette.ink_dim,
            );
        }
    }
}

fn output_row(ui: &mut egui::Ui, palette: &Palette, project: &mut StageProject) {
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if theme::term_button_compact(ui, palette, "Browse…", ButtonTone::Secondary).clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .set_title("Save the exported video")
                    .add_filter("Video", &[project.export.codec.extension()])
                    .save_file()
            {
                project.export.output_path = path.display().to_string();
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                let label = ui.label(RichText::new("Save as").size(11.0).color(palette.ink_dim));
                ui.add(
                    egui::TextEdit::singleline(&mut project.export.output_path)
                        .desired_width(f32::INFINITY),
                )
                .labelled_by(label.id);
            });
        });
    });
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
        return ("Checking encoders".into(), palette.ink_dim, palette.bg);
    };
    if !report.ffmpeg_found {
        return ("FFmpeg not found".into(), palette.danger, palette.danger_bg);
    }
    match select_encoder(codec, backend, hdr_mode, report) {
        Ok(sel) => {
            let (fg, bg, prefix) = match sel.backend {
                ResolvedBackend::Nvenc => (palette.mr, palette.mr_bg, "NVENC"),
                ResolvedBackend::VideoToolbox => (palette.mr, palette.mr_bg, "VideoToolbox"),
                ResolvedBackend::Software => {
                    if matches!(backend, EncodeBackend::Auto | EncodeBackend::NvidiaNvenc) {
                        (
                            palette.warn,
                            palette.warn_bg,
                            "Software (no hardware encoder)",
                        )
                    } else {
                        (palette.player, palette.player_bg, "Software")
                    }
                }
                ResolvedBackend::Unavailable => (palette.danger, palette.danger_bg, "Unavailable"),
            };
            let bit = if sel.is_10bit_capable {
                "10 bit"
            } else {
                "8 bit"
            };
            (format!("{prefix}: {} ({bit})", sel.ffmpeg_encoder), fg, bg)
        }
        Err(e) => (
            format!("Unavailable: {e}"),
            palette.danger,
            palette.danger_bg,
        ),
    }
}
