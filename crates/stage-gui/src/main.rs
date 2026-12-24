//! Stage — Native Minecraft Flashback Timelapse Renderer & Studio UI.
#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

mod benchmark;
mod cli;
mod startup;
mod updates;

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Instant;

use cli::{CliArgs, parse_cli_args};

use eframe::egui::{self, CornerRadius, Margin, RichText, Stroke, Vec2};
use stage_encode::ExportStatus;
use stage_session::session::SessionEngine;
use stage_types::{
    ClipSourceKind, FlashbackClipRef, MubSessionSummary, ResourcePackEntry, StageProject,
};
use stage_ui::{self as theme, ButtonTone, Palette, ThemePreset};
use stage_ui_inspector::{InspectorAction, InspectorTab, show_inspector};
use stage_ui_left_rail::{LeftRailAction, LeftTab, show_left_rail};
use stage_ui_modals::export_modal::{self, ExportModalAction, ExportModalState, show_export_modal};
use stage_ui_modals::minimap::{MinimapAction, MinimapSnapshot, MinimapState, show_minimap_window};
use stage_ui_modals::mub_import_modal::{
    MubImportAction, MubImportModalState, show_mub_import_modal,
};
use stage_ui_modals::perf_overlay::{PerfMonitorState, PerfSnapshot, show_perf_monitor};
use stage_ui_timeline::{TimelineAction, TimelineSelection, TimelineUiState, show_timeline_dock};
use stage_ui_viewport::{ViewportAction, ViewportState, show_viewport};

struct StageApp {
    project: StageProject,
    project_file_path: Option<PathBuf>,
    session: Option<SessionEngine>,
    started_at: Instant,
    theme: ThemePreset,
    theme_applied: Option<ThemePreset>,

    // Layout toggles
    show_left_rail: bool,
    show_right_inspector: bool,
    left_tab: LeftTab,
    inspector_tab: InspectorTab,

    // Selection & playback
    playing: bool,
    selected_clip_idx: usize,
    selected_camera_idx: usize,
    selected_keyframe_idx: usize,
    player_jump_idx: usize,

    // Sub-view state
    viewport: ViewportState,
    timeline: TimelineUiState,
    updater: updates::Updater,
    show_export_modal: bool,
    export_state: ExportModalState,
    show_mub_modal: bool,
    mub_modal_state: MubImportModalState,
    show_minimap: bool,
    minimap_state: MinimapState,
    minimap_regions_cache: Vec<(i32, i32)>,
    minimap_chunks_cache: Vec<(i32, i32, i16)>,
    minimap_last_refresh: Instant,
    show_perf_monitor: bool,
    perf_state: PerfMonitorState,
    last_update_instant: Instant,
    status_notice: Option<String>,

    // Background non-blocking task receivers
    mub_scan_rx: Option<mpsc::Receiver<Result<Vec<MubSessionSummary>, String>>>,
    pack_reload_rx: Option<mpsc::Receiver<(SessionEngine, Result<String, String>)>>,

    // Automated screenshot capture state
    benchmark: Option<benchmark::ViewportBench>,
    screenshot_path: Option<PathBuf>,
    frames_rendered: u32,
    screenshot_requested: bool,
    screenshot_saved: bool,
}

impl StageApp {
    fn initialize(
        render_state: Option<egui_wgpu::RenderState>,
        cli: CliArgs,
        progress: impl Fn(&'static str),
    ) -> Self {
        progress("Preparing graphics");
        let session = render_state
            .map(|rs| SessionEngine::new(rs.device, rs.queue, rs.target_format, &progress));
        #[cfg(feature = "optix-cuda")]
        if let Some(session) = &session {
            progress("Initializing OptiX path tracer");
            match stage_nvidia::OptixPathTracer::new() {
                Ok(mut pt) => {
                    let atlas = stage_render::AtlasUpload::default_procedural();
                    if let Err(err) = stage_render::PathTracerBackend::upload_atlas(&mut pt, &atlas)
                    {
                        tracing::warn!("OptiX path tracer atlas upload failed: {err:#}");
                    }
                    for chunk in stage_render::build_demo_citadel_chunks() {
                        if let Err(err) =
                            stage_render::PathTracerBackend::upsert_chunk(&mut pt, &chunk)
                        {
                            tracing::warn!("OptiX path tracer demo chunk upload failed: {err:#}");
                        }
                    }
                    if let Err(err) = pt.build_ias() {
                        tracing::warn!("OptiX path tracer IAS build failed: {err:#}");
                    }
                    session.renderer.lock().set_path_tracer(Some(Box::new(pt)));
                    tracing::info!("OptiX 9.1 path tracer attached to live viewport");
                }
                Err(err) => {
                    tracing::warn!("OptiX path tracer unavailable: {err:#}");
                }
            }
        }
        #[cfg(all(not(feature = "optix-cuda"), target_os = "macos", feature = "metal-pt"))]
        if let Some(session) = &session {
            progress("Initializing Metal path tracer");
            match stage_metal::MetalPathTracer::new() {
                Ok(mut pt) => {
                    let atlas = stage_render::AtlasUpload::default_procedural();
                    if let Err(err) = stage_render::PathTracerBackend::upload_atlas(&mut pt, &atlas)
                    {
                        tracing::warn!("Metal path tracer atlas upload failed: {err:#}");
                    }
                    for chunk in stage_render::build_demo_citadel_chunks() {
                        if let Err(err) =
                            stage_render::PathTracerBackend::upsert_chunk(&mut pt, &chunk)
                        {
                            tracing::warn!("Metal path tracer demo chunk upload failed: {err:#}");
                        }
                    }
                    if let Err(err) = pt.build_ias() {
                        tracing::warn!("Metal path tracer IAS build failed: {err:#}");
                    }
                    let label = stage_render::PathTracerBackend::name(&pt).to_owned();
                    session.renderer.lock().set_path_tracer(Some(Box::new(pt)));
                    tracing::info!("{label} attached to live viewport");
                }
                Err(err) => {
                    tracing::warn!("Metal path tracer unavailable: {err:#}");
                }
            }
        }

        let mut export_state = ExportModalState::default();
        if cli.open_export_modal {
            export_state.preview_progress = 0.64;
        }

        let mut app = Self {
            project: StageProject::demo_citadel(),
            project_file_path: None,
            session,
            started_at: Instant::now(),
            theme: cli.theme,
            theme_applied: Some(cli.theme),
            show_left_rail: true,
            show_right_inspector: true,
            left_tab: LeftTab::Clips,
            inspector_tab: InspectorTab::All,
            playing: false,
            selected_clip_idx: 0,
            selected_camera_idx: 0,
            selected_keyframe_idx: 1,
            player_jump_idx: 0,
            viewport: ViewportState::default(),
            timeline: TimelineUiState::default(),
            updater: updates::Updater::default(),
            show_export_modal: cli.open_export_modal,
            export_state,
            show_mub_modal: cli.open_mub_modal,
            mub_modal_state: MubImportModalState::default(),
            show_minimap: false,
            minimap_state: MinimapState::default(),
            minimap_regions_cache: Vec::new(),
            minimap_chunks_cache: Vec::new(),
            minimap_last_refresh: Instant::now() - std::time::Duration::from_secs(10),
            show_perf_monitor: false,
            perf_state: PerfMonitorState::default(),
            last_update_instant: Instant::now(),
            status_notice: None,
            mub_scan_rx: None,
            pack_reload_rx: None,
            benchmark: None,
            screenshot_path: cli.screenshot_path,
            frames_rendered: 0,
            screenshot_requested: false,
            screenshot_saved: false,
        };

        app.timeline.history.reset(&app.project);
        if cli.open_mub_modal {
            progress("Finding recorded sessions");
            app.rescan_mub_sessions();
        }

        if cli.open_project.is_some() || cli.open_zip.is_some() || cli.open_dir.is_some() {
            progress("Opening replay and preparing terrain");
        }
        if let Some(proj_path) = cli.open_project {
            app.load_stage_project_file(&proj_path);
        } else if let Some(zip_path) = cli.open_zip {
            app.open_clip_paths(&[zip_path]);
        } else if let Some(dir_path) = cli.open_dir {
            app.open_session_dir(&dir_path);
        }
        if let Some(world_path) = cli.open_world {
            progress("Opening Minecraft world");
            let attach = app.project_file_path.is_some() || !app.project.is_demo_project();
            app.benchmark = cli.benchmark.map(|path| {
                benchmark::ViewportBench::new(path, cli.benchmark_radius, cli.benchmark_vram_mb)
            });
            app.open_world_folder(world_path, attach);
            if let Some(bench) = &mut app.benchmark {
                bench.opened();
            }
        }

        if let Some(codec) = cli.export_codec {
            app.project.export.codec = codec;
            export_modal::sync_output_extension_for_codec(
                &mut app.project.export.output_path,
                codec,
            );
        }
        if cli.jump_player {
            app.jump_to_next_player();
        }

        app
    }

    fn load_stage_project_file(&mut self, path: &Path) {
        match StageProject::load_from_file(path) {
            Ok(loaded) => {
                if self.switch_project(loaded, Some(path.to_path_buf()), false) {
                    self.status_notice = Some(format!(
                        "Opened {}",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    ));
                }
            }
            Err(e) => {
                tracing::error!("Failed to load project {}: {e}", path.display());
                self.status_notice = Some(format!("Open failed: {e}"));
            }
        }
    }

    fn open_world_folder(&mut self, folder: PathBuf, attach: bool) {
        let folder = std::path::absolute(&folder).unwrap_or(folder);
        let name = folder
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        let (mut project, save_path) = if attach {
            (self.project.clone(), self.project_file_path.clone())
        } else {
            (
                StageProject::from_real_clips(name, "26.3".into(), Vec::new(), glam::Vec3::ZERO),
                None,
            )
        };
        project.saved_world = Some(folder);
        if let Some(bench) = &self.benchmark {
            project.world.render_distance_chunks = bench.radius;
            project.world.near_detail_chunks = 16.min(bench.radius);
            if let Some(mb) = bench.vram_mb {
                project.world.vram_budget_mb = mb;
            }
            project.look.renderer = stage_types::RenderMode::PathTracing;
        }
        self.switch_project(project, save_path, !attach);
    }

    fn browse_world_folder(&mut self, attach: bool) {
        if let Some(folder) = rfd::FileDialog::new()
            .set_title("Select a Minecraft Java world folder")
            .pick_folder()
        {
            self.open_world_folder(folder, attach);
        }
    }

    fn open_project_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Open Stage Project (.stage.json)")
            .add_filter("Stage Project (*.stage.json)", &["json"])
            .pick_file()
        {
            self.load_stage_project_file(&path);
        }
    }

    fn save_project_dialog(&mut self, force_prompt: bool) {
        let target = if !force_prompt && self.project_file_path.is_some() {
            self.project_file_path.clone()
        } else {
            let safe_name: String = self
                .project
                .name
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            let default_name = if safe_name.is_empty() {
                "project.stage.json".to_string()
            } else {
                format!("{safe_name}.stage.json")
            };
            rfd::FileDialog::new()
                .set_title("Save Stage Project (.stage.json)")
                .set_file_name(default_name)
                .add_filter("Stage Project (*.stage.json)", &["json"])
                .save_file()
        };

        if let Some(mut path) = target {
            let fname = path
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            if !fname.to_ascii_lowercase().ends_with(".stage.json") {
                path.set_extension("stage.json");
            }
            match self.project.save_to_file(&path) {
                Ok(()) => {
                    self.project_file_path = Some(path.clone());
                    let short = path
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| path.display().to_string());
                    self.status_notice = Some(format!("Saved {short}"));
                }
                Err(e) => {
                    tracing::error!("Failed to save project {}: {e}", path.display());
                    self.status_notice = Some(format!("Save failed: {e}"));
                }
            }
        }
    }

    fn rescan_mub_sessions(&mut self) {
        if self.mub_scan_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.mub_scan_rx = Some(rx);
        self.mub_modal_state.scan_error = None;
        self.status_notice = Some("Scanning MUB sessions...".into());
        let spawned = std::thread::Builder::new()
            .name("stage-mub-scan".into())
            .spawn(move || {
                let res = stage_replay::scan_default_mub_summaries()
                    .map_err(|e| format!("MUB scan notice: {e}"));
                let _ = tx.send(res);
            });
        if let Err(e) = spawned {
            self.mub_scan_rx = None;
            self.mub_modal_state.scan_error = Some(format!("MUB scan thread failed: {e}"));
        }
    }

    fn reprobe_encoders_async(&mut self, custom_ffmpeg_path: Option<String>) {
        if let Some(eng) = &mut self.session {
            eng.reprobe_encoders_async(custom_ffmpeg_path);
            self.export_state.invalidate_cache();
            self.status_notice = Some("Probing FFmpeg encoders...".into());
        }
    }

    fn reload_resource_packs_async(&mut self) {
        if self.pack_reload_rx.is_some() {
            return;
        }
        let Some(mut eng) = self.session.take() else {
            return;
        };
        let project_clone = self.project.clone();
        let (tx, rx) = mpsc::channel();
        self.pack_reload_rx = Some(rx);
        self.status_notice = Some("Reloading resource packs...".into());
        let spawned = std::thread::Builder::new()
            .name("stage-pack-reload".into())
            .spawn(move || {
                let res = eng
                    .reload_resource_packs(&project_clone)
                    .map_err(|e| format!("Pack reload failed: {e}"));
                let _ = tx.send((eng, res));
            });
        if let Err(e) = spawned {
            self.pack_reload_rx = None;
            self.status_notice = Some(format!("Pack reload thread failed: {e}"));
        }
    }

    fn poll_background_tasks(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.mub_scan_rx {
            match rx.try_recv() {
                Ok(Ok(sessions)) => {
                    self.mub_modal_state.sessions = sessions;
                    self.mub_modal_state.scan_error = None;
                    self.mub_scan_rx = None;
                    if self.status_notice.as_deref() == Some("Scanning MUB sessions...") {
                        self.status_notice = None;
                    }
                    ctx.request_repaint();
                }
                Ok(Err(err)) => {
                    self.mub_modal_state.scan_error = Some(err);
                    self.mub_scan_rx = None;
                    ctx.request_repaint();
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint();
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.mub_scan_rx = None;
                }
            }
        }

        if let Some(eng) = &mut self.session {
            if eng.poll_encoder_probe() {
                self.export_state.invalidate_cache();
                self.status_notice =
                    Some(format!("Probed FFmpeg: {}", eng.capabilities.ffmpeg_path));
                ctx.request_repaint();
            } else if eng.is_probing_encoders() {
                ctx.request_repaint();
            }
        }

        if let Some(rx) = &self.pack_reload_rx {
            match rx.try_recv() {
                Ok((eng, res)) => {
                    self.session = Some(eng);
                    self.pack_reload_rx = None;
                    self.status_notice = Some(match res {
                        Ok(msg) => msg,
                        Err(err) => err,
                    });
                    ctx.request_repaint();
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint();
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pack_reload_rx = None;
                }
            }
        }
    }

    fn switch_project(
        &mut self,
        project: StageProject,
        save_path: Option<PathBuf>,
        initialize_cameras: bool,
    ) -> bool {
        let previous = std::mem::replace(&mut self.project, project);
        if self.activate_loaded_project(initialize_cameras).is_err() {
            self.project = previous;
            return false;
        }
        self.project_file_path = save_path;
        self.selected_clip_idx = 0;
        self.selected_camera_idx = 0;
        self.selected_keyframe_idx = 0;
        self.playing = false;
        self.timeline = TimelineUiState::default();
        self.timeline.history.reset(&self.project);
        true
    }

    fn activate_loaded_project(&mut self, initialize_cameras: bool) -> Result<(), String> {
        if let Some(eng) = &mut self.session {
            match eng.load_project_clips(&mut self.project, initialize_cameras) {
                Ok(msg) => {
                    let anchor = eng.world_spawn_or_center();
                    self.viewport.focus_world_anchor(anchor, &self.project);
                    self.minimap_state.invalidate();
                    self.minimap_regions_cache.clear();
                    self.minimap_chunks_cache.clear();
                    self.minimap_last_refresh = Instant::now() - std::time::Duration::from_secs(10);
                    self.player_jump_idx = 0;
                    self.mub_modal_state.load_error = None;
                    self.status_notice = Some(msg);
                    Ok(())
                }
                Err(e) => {
                    let err_msg = format!("Load error: {e:#}");
                    tracing::error!("{err_msg}");
                    self.mub_modal_state.load_error = Some(err_msg.clone());
                    self.status_notice = Some(format!("Load error: {e}"));
                    Err(err_msg)
                }
            }
        } else {
            Ok(())
        }
    }

    fn jump_to_next_player(&mut self) {
        if let Some(eng) = &self.session {
            if let Some((name, pos)) = eng.cycle_player_target(&mut self.player_jump_idx) {
                let look = pos + glam::Vec3::new(0.0, 1.5, 0.0);
                let cam_pos = pos + glam::Vec3::new(-9.0, 6.5, 11.0);
                self.viewport.jump_to_target(cam_pos, look);
                self.status_notice = Some(format!(
                    "Jumped to {name} ({:.0}, {:.0}, {:.0})",
                    pos.x, pos.y, pos.z
                ));
            } else {
                self.status_notice = Some("No player entities decoded at current tick".into());
            }
        }
    }

    fn frame_loaded_world(&mut self) {
        if let Some(eng) = &self.session {
            let (cam_pos, look) = eng.world_frame_camera_pose();
            self.viewport.frame_target(cam_pos, look);
            self.status_notice = Some("Framed loaded world".into());
        }
    }

    fn open_clip_paths(&mut self, paths: &[PathBuf]) {
        let mut clips = Vec::new();
        for (i, path) in paths.iter().enumerate() {
            let name = path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| format!("clip_{:02}", i + 1));
            let file_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            let source_kind = if path.is_dir() {
                ClipSourceKind::FlashbackDir
            } else {
                ClipSourceKind::FlashbackZip
            };
            clips.push(FlashbackClipRef {
                id: format!("clip_{:02}", i + 1),
                name,
                path: std::path::absolute(path)
                    .unwrap_or_else(|_| path.clone())
                    .display()
                    .to_string(),
                mc_version: "26.3".into(),
                data_version: 5023,
                bot_name: "Replay".into(),
                total_ticks: 0,
                trim_in_ticks: 0,
                trim_out_ticks: u64::MAX,
                file_size_bytes: file_size,
                chunk_count: 192,
                color_slot: (i as u8) % 4,
                enabled: true,
                source_kind,
            });
        }
        if clips.is_empty() {
            return;
        }
        let proj_name = clips[0].name.clone();
        let mut project = StageProject::from_real_clips(
            proj_name,
            "26.3".into(),
            clips,
            glam::Vec3::new(0.0, 64.0, 0.0),
        );
        project.saved_world = self.project.saved_world.clone();
        self.switch_project(project, None, true);
    }

    fn open_session_dir(&mut self, dir: &Path) {
        if looks_like_world_dir(dir) {
            self.open_world_folder(dir.to_path_buf(), false);
            return;
        }
        let mut zips: Vec<PathBuf> = std::fs::read_dir(dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
            })
            .collect();
        zips.sort();
        if !zips.is_empty() {
            self.open_clip_paths(&zips);
            if let Some(folder_name) = dir.file_name().map(|s| s.to_string_lossy().to_string()) {
                self.project.name = folder_name;
            }
        } else {
            self.open_clip_paths(&[dir.to_path_buf()]);
        }
    }

    fn import_mub_session(&mut self, session: MubSessionSummary) {
        let clips: Vec<FlashbackClipRef> = session
            .clips
            .iter()
            .enumerate()
            .map(|(i, c)| FlashbackClipRef {
                id: format!("clip_{:02}", i + 1),
                name: c.name.clone(),
                path: c.path.clone(),
                mc_version: c.mc_version.clone(),
                data_version: c.data_version,
                bot_name: c.bot_name.clone(),
                total_ticks: c.total_ticks.max(1),
                trim_in_ticks: 0,
                trim_out_ticks: c.total_ticks.max(1),
                file_size_bytes: c.file_size_bytes,
                chunk_count: 192,
                color_slot: (i as u8) % 4,
                enabled: true,
                source_kind: c.source_kind,
            })
            .collect();

        if clips.is_empty() {
            self.status_notice = Some("Selected MUB session had no clips".into());
            return;
        }
        let title = if session.project_name.is_empty() {
            session.session_id.clone()
        } else {
            session.project_name.clone()
        };
        let project = StageProject::from_real_clips(
            title,
            session.mc_version.clone(),
            clips,
            glam::Vec3::new(0.0, 64.0, 0.0),
        );
        if self.switch_project(project, None, true) {
            self.show_mub_modal = false;
        }
    }

    fn browse_add_clip_dialog(&mut self) {
        if let Some(files) = rfd::FileDialog::new()
            .set_title("Add Flashback Replay Clip (.zip)")
            .add_filter("Flashback Replay (.zip)", &["zip"])
            .pick_files()
        {
            if self.project.is_demo_project() && !self.project.clips.is_empty() {
                self.open_clip_paths(&files);
            } else {
                for path in files {
                    let idx = self.project.clips.len();
                    let name = path
                        .file_stem()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| format!("clip_{:02}", idx + 1));
                    let file_size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                    self.project.clips.push(FlashbackClipRef {
                        id: format!("clip_{:02}", idx + 1),
                        name,
                        path: path.display().to_string(),
                        mc_version: self.project.mc_version.clone(),
                        data_version: 5023,
                        bot_name: "Replay".into(),
                        total_ticks: 0,
                        trim_in_ticks: 0,
                        trim_out_ticks: u64::MAX,
                        file_size_bytes: file_size,
                        chunk_count: 192,
                        color_slot: (idx as u8) % 4,
                        enabled: true,
                        source_kind: ClipSourceKind::FlashbackZip,
                    });
                    self.selected_clip_idx = idx;
                }
                let _ = self.activate_loaded_project(false);
            }
        }
    }

    fn browse_add_resource_pack_dialog(&mut self) {
        if let Some(files) = rfd::FileDialog::new()
            .set_title("Add Minecraft Resource Pack (.zip)")
            .add_filter("Resource Pack (.zip)", &["zip"])
            .pick_files()
        {
            for path in files {
                let fname = path
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "pack.zip".into());
                let name = path
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| fname.clone());
                let size_mb = std::fs::metadata(&path)
                    .map(|m| m.len() as f32 / (1024.0 * 1024.0))
                    .unwrap_or(1.0);
                let lab_pbr = fname.to_ascii_lowercase().contains("pbr");
                self.project.resource_packs.insert(
                    0,
                    ResourcePackEntry {
                        id: format!("pack_user_{}", self.project.resource_packs.len()),
                        name,
                        filename: path.display().to_string(),
                        mc_version: self.project.mc_version.clone(),
                        enabled: true,
                        is_vanilla: false,
                        lab_pbr,
                        resolution_px: 16,
                        size_mb,
                    },
                );
            }
            self.reload_resource_packs_async();
        }
    }

    fn add_camera(&mut self) {
        self.playing = false;
        let pose = self.viewport.current_camera_pose(&self.project);
        let index = self.project.create_camera(pose);
        self.select_camera(index, 0, true);
        self.timeline.selection = Some(TimelineSelection::Camera(index));
        self.timeline.reveal_camera = Some(index);
        self.status_notice = Some(format!(
            "Created {}",
            self.project.camera_tracks[index].name
        ));
    }

    fn select_camera(&mut self, track: usize, key: usize, preview: bool) {
        if let Some(camera) = self.project.camera_tracks.get(track) {
            self.selected_camera_idx = track;
            self.selected_keyframe_idx = key.min(camera.keyframes.len().saturating_sub(1));
            if preview {
                self.viewport.preview_camera(&camera.id);
            }
        }
    }

    fn add_keyframe_at_playhead(&mut self) {
        self.playing = false;
        let pose = self.viewport.current_camera_pose(&self.project);
        if let Some(index) = self
            .project
            .capture_camera_key(self.selected_camera_idx, pose)
        {
            self.selected_keyframe_idx = index;
            self.timeline.selection = Some(TimelineSelection::Key(self.selected_camera_idx, index));
            self.timeline.reveal_camera = Some(self.selected_camera_idx);
            self.status_notice = Some(format!(
                "Captured keyframe at {:.2}s",
                self.project.camera_tracks[self.selected_camera_idx].keyframes[index].time_secs
            ));
        } else {
            self.status_notice = Some("Select an unlocked camera to capture a keyframe".into());
        }
    }

    fn add_cut_at_playhead(&mut self) {
        self.playing = false;
        if let Some(index) = self
            .project
            .assign_director_camera(self.selected_camera_idx)
        {
            self.timeline.selection = Some(TimelineSelection::Cut(index));
            self.viewport.follow_director();
            self.status_notice = Some("Assigned the selected camera at the playhead".into());
        } else {
            self.status_notice =
                Some("Choose a camera and move the playhead before the end".into());
        }
    }

    fn delete_timeline_item(&mut self, item: TimelineSelection) {
        use TimelineSelection::*;
        let changed = match item {
            Clip(index) if index < self.project.clips.len() => {
                let previous = self.project.clips.clone();
                self.project.clips.remove(index);
                if self.update_replay_clips() {
                    self.selected_clip_idx = index.min(self.project.clips.len().saturating_sub(1));
                    true
                } else {
                    self.project.clips = previous;
                    return;
                }
            }
            Camera(track) => {
                if !self.project.delete_camera(track) {
                    false
                } else {
                    self.selected_camera_idx =
                        track.min(self.project.camera_tracks.len().saturating_sub(1));
                    self.selected_keyframe_idx = 0;
                    self.viewport.follow_director();
                    true
                }
            }
            Key(track, key) => {
                let changed = self.project.delete_camera_key(track, key);
                if changed {
                    self.select_camera(track, key, true);
                }
                changed
            }
            Cut(index) => {
                let changed = self.project.delete_director_cut(index);
                if changed {
                    self.viewport.follow_director();
                }
                changed
            }
            Sky(index) if index < self.project.look_keyframes.len() => {
                self.project.look_keyframes.remove(index);
                true
            }
            Remap(index) if index > 0 && index + 1 < self.project.timeline.time_remap.len() => {
                self.project.timeline.time_remap.remove(index);
                true
            }
            _ => false,
        };
        if changed {
            self.timeline.clear_selection();
            self.playing = false;
        } else {
            self.status_notice = Some("This item is locked or is a required remap endpoint".into());
        }
    }

    fn move_timeline_item(&mut self, item: TimelineSelection, time: f64, duplicate: bool) {
        use TimelineSelection::*;
        let result = match item {
            Key(track, index) => {
                let index = if duplicate {
                    self.project.duplicate_camera_key(track, index, time)
                } else {
                    let Some(key) = self
                        .project
                        .camera_tracks
                        .get(track)
                        .and_then(|track| track.keyframes.get(index))
                    else {
                        return;
                    };
                    self.project.move_camera_key(track, &key.id.clone(), time)
                };
                index.map(|index| {
                    (
                        Key(track, index),
                        self.project.camera_tracks[track].keyframes[index].time_secs,
                    )
                })
            }
            Cut(index) => self
                .project
                .move_director_boundary(index, time)
                .map(|time| (item, time)),
            Sky(index) if index < self.project.look_keyframes.len() => {
                let frame = self.project.timeline.frame_duration();
                let cues = &mut self.project.look_keyframes;
                if cues.iter().enumerate().any(|(other, cue)| {
                    other != index && (cue.time_secs - time).abs() < frame * 0.5
                }) {
                    None
                } else {
                    let mut cue = cues.remove(index);
                    cue.time_secs = time;
                    let index = cues.partition_point(|other| other.time_secs < time);
                    cues.insert(index, cue);
                    Some((Sky(index), time))
                }
            }
            Remap(index) if index > 0 && index + 1 < self.project.timeline.time_remap.len() => {
                let duration = self.project.timeline.target_duration_secs;
                let gap = self.project.timeline.frame_duration() / duration;
                let points = &mut self.project.timeline.time_remap;
                let min = points[index - 1].output_norm + gap;
                let max = points[index + 1].output_norm - gap;
                if min <= max {
                    points[index].output_norm = (time / duration).clamp(min, max);
                    Some((item, points[index].output_norm * duration))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((selected, time)) = result {
            self.timeline.selection = Some(selected);
            self.project.timeline.playhead_secs = time;
            self.playing = false;
            match selected {
                Key(track, index) => self.select_camera(track, index, true),
                Cut(_) => self.viewport.follow_director(),
                _ => {}
            }
        } else {
            self.status_notice = Some("Choose an unoccupied frame inside the item's range".into());
        }
    }

    fn update_replay_clips(&mut self) -> bool {
        self.playing = false;
        self.activate_loaded_project(false).is_ok()
    }

    fn restore_timeline_edit(&mut self, redo: bool) {
        let clips = self.project.clips.clone();
        let changed = if redo {
            self.timeline.history.redo(&mut self.project)
        } else {
            self.timeline.history.undo(&mut self.project)
        };
        if changed {
            self.playing = false;
            self.timeline.clear_selection();
            if self.project.clips != clips {
                if !self.update_replay_clips() {
                    if redo {
                        self.timeline.history.undo(&mut self.project);
                    } else {
                        self.timeline.history.redo(&mut self.project);
                    }
                    self.project.clips = clips;
                    return;
                }
                self.selected_clip_idx = self
                    .selected_clip_idx
                    .min(self.project.clips.len().saturating_sub(1));
            }
            self.select_camera(
                self.selected_camera_idx
                    .min(self.project.camera_tracks.len().saturating_sub(1)),
                self.selected_keyframe_idx,
                false,
            );
            self.viewport.follow_director();
        }
    }

    fn toggle_play(&mut self) {
        self.playing = !self.playing;
        if self.playing {
            let time = self.project.timeline.playhead_secs;
            if time >= self.project.timeline.target_duration_secs {
                self.project.timeline.playhead_secs = 0.0;
            }
            self.viewport.follow_animation();
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input()
            || self.viewport.walk_active()
            || self.updater.open
            || self.timeline.is_grabbing()
        {
            return;
        }
        ctx.input(|i| {
            if i.modifiers.command
                && i.key_pressed(egui::Key::Z)
                && !self.show_export_modal
                && !self.show_mub_modal
            {
                self.restore_timeline_edit(i.modifiers.shift);
                return;
            }
            if i.modifiers.command && i.key_pressed(egui::Key::O) {
                self.open_project_dialog();
                return;
            }
            if i.modifiers.command && i.key_pressed(egui::Key::S) {
                self.save_project_dialog(i.modifiers.shift);
                return;
            }
            if i.key_pressed(egui::Key::Escape) {
                self.show_export_modal = false;
                self.show_mub_modal = false;
            }
            if self.show_export_modal || self.show_mub_modal {
                return;
            }
            if i.key_pressed(egui::Key::Space) {
                self.toggle_play();
            }
            if i.key_pressed(egui::Key::K) {
                self.add_keyframe_at_playhead();
            }
            if i.key_pressed(egui::Key::C) {
                self.add_cut_at_playhead();
            }
            if i.key_pressed(egui::Key::F) {
                self.jump_to_next_player();
            }
        });
    }

    fn handle_panel_shortcuts(&mut self, ctx: &egui::Context) {
        if self.viewport.pointer_over_viewport
            || self.viewport.walk_active()
            || self.updater.open
            || self.show_export_modal
            || self.show_mub_modal
            || ctx.wants_keyboard_input()
        {
            return;
        }
        let tab = ctx.input(|i| {
            if i.modifiers.any() {
                return None;
            }
            [
                (egui::Key::Num1, LeftTab::Clips),
                (egui::Key::Num2, LeftTab::Cameras),
                (egui::Key::Num3, LeftTab::Packs),
                (egui::Key::Num4, LeftTab::Looks),
            ]
            .into_iter()
            .find_map(|(key, tab)| i.key_pressed(key).then_some(tab))
        });
        if let Some(tab) = tab {
            self.left_tab = tab;
            self.show_left_rail = true;
            ctx.request_repaint();
        }
    }

    fn process_screenshot_lifecycle(&mut self, ctx: &egui::Context) {
        let Some(ref target_path) = self.screenshot_path else {
            return;
        };

        let mut captured_img: Option<std::sync::Arc<egui::ColorImage>> = None;
        ctx.input(|i| {
            for ev in &i.events {
                if let egui::Event::Screenshot { image, .. } = ev {
                    captured_img = Some(std::sync::Arc::clone(image));
                }
            }
        });

        if let Some(color_img) = captured_img {
            if let Some(parent) = target_path.parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = std::fs::create_dir_all(parent);
            }
            let [w, h] = color_img.size;
            let mut raw = Vec::with_capacity(w * h * 4);
            for px in &color_img.pixels {
                let [r, g, b, a] = px.to_srgba_unmultiplied();
                raw.extend_from_slice(&[r, g, b, a]);
            }
            if let Some(buf) = image::RgbaImage::from_raw(w as u32, h as u32, raw) {
                match buf.save(target_path) {
                    Ok(()) => {
                        tracing::info!("Saved Stage UI screenshot to {}", target_path.display());
                    }
                    Err(e) => {
                        tracing::error!("Failed to save screenshot {}: {e}", target_path.display());
                    }
                }
            }
            self.screenshot_saved = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        self.frames_rendered = self.frames_rendered.saturating_add(1);
        if !self.screenshot_requested && self.frames_rendered >= 8 {
            self.screenshot_requested = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
        }
        if !self.screenshot_saved {
            ctx.request_repaint();
        }
    }

    fn shutdown(&mut self) {
        if let Some(eng) = &mut self.session {
            eng.renderer.lock().detach_path_tracer();
        }
    }
}

impl Drop for StageApp {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl eframe::App for StageApp {
    fn raw_input_hook(&mut self, _ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        self.viewport.capture_walk_buttons(raw_input);
    }

    fn on_exit(&mut self) {
        self.shutdown();
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let frame_ms = (now - self.last_update_instant).as_secs_f32() * 1000.0;
        self.last_update_instant = now;
        self.perf_state.push_frame_ms(frame_ms);

        if self.theme_applied != Some(self.theme) {
            theme::apply_theme(ctx, self.theme);
            self.theme_applied = Some(self.theme);
        }

        // Poll non-blocking background UI tasks (MUB scan, encoder probe, pack reload)
        self.poll_background_tasks(ctx);

        // Poll background video export progress + live preview frames
        if let Some(eng) = &mut self.session {
            if let Some(prog) = eng.poll_export() {
                if let Some((pw, ph, ref rgba)) = prog.preview_rgba {
                    self.export_state
                        .update_preview_frame(ctx, pw, ph, rgba, prog.frame);
                }
                if matches!(
                    prog.status,
                    ExportStatus::Preparing | ExportStatus::Encoding | ExportStatus::Finalizing
                ) {
                    ctx.request_repaint();
                } else if prog.status == ExportStatus::Completed {
                    self.status_notice = Some("Video export completed!".into());
                }
            } else if eng.active_export.as_ref().is_some_and(|j| {
                matches!(
                    j.last_progress.status,
                    ExportStatus::Preparing | ExportStatus::Encoding | ExportStatus::Finalizing
                )
            }) {
                ctx.request_repaint();
            }
        }

        let palette = Palette::for_preset(self.theme);
        theme::paint_dot_grid_backdrop(ctx, &palette);

        if self.screenshot_path.is_none() && self.benchmark.is_none() {
            self.updater.auto_check(ctx);
        }
        self.handle_shortcuts(ctx);

        let exporting = self
            .session
            .as_ref()
            .is_some_and(SessionEngine::is_exporting);
        if self.playing && !exporting {
            let dt = f64::from(ctx.input(|i| i.stable_dt).clamp(0.0, 0.25));
            let next = self.project.timeline.playhead_secs + dt;
            let dur = self.project.timeline.target_duration_secs.max(1.0);
            if next >= dur {
                if self.project.timeline.looping {
                    self.project.timeline.playhead_secs = next % dur;
                } else {
                    self.project.timeline.playhead_secs = dur;
                    self.playing = false;
                }
            } else {
                self.project.timeline.playhead_secs = next;
            }
            ctx.request_repaint();
        }

        // 1. Top Studio Bar
        egui::TopBottomPanel::top("stage_top_bar")
            .exact_height(42.0)
            .frame(
                egui::Frame::new()
                    .fill(palette.panel)
                    .stroke(Stroke::new(1.0_f32, palette.border))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::symmetric(10, 6)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;

                    // Allocate right-to-left controls first so `project.name` truncates cleanly
                    // in whatever left-side space remains.
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;

                        if theme::term_button(ui, &palette, "EXPORT VIDEO", ButtonTone::Cta)
                            .clicked()
                        {
                            self.show_export_modal = true;
                        }

                        theme::term_badge(
                            ui,
                            self.project.look.hdr_mode.short_badge(),
                            palette.warn,
                            palette.warn_bg,
                        );

                        ui.add_space(2.0);
                        theme::term_menu_button(
                            ui,
                            &palette,
                            &format!("THEME: {}", self.theme.short_label()),
                            ButtonTone::Secondary,
                            |ui| {
                                for preset in ThemePreset::ALL {
                                    if ui
                                        .selectable_value(&mut self.theme, preset, preset.name())
                                        .clicked()
                                    {
                                        ui.close_menu();
                                    }
                                }
                            },
                        )
                        .response
                        .on_hover_text("Switch terminal color theme");

                        ui.add_space(2.0);
                        let r_tone = if self.show_right_inspector {
                            ButtonTone::Secondary
                        } else {
                            ButtonTone::Subtle
                        };
                        if theme::term_button_compact(ui, &palette, "INSP", r_tone).clicked() {
                            self.show_right_inspector = !self.show_right_inspector;
                        }
                        let l_tone = if self.show_left_rail {
                            ButtonTone::Secondary
                        } else {
                            ButtonTone::Subtle
                        };
                        if theme::term_button_compact(ui, &palette, "RAIL", l_tone).clicked() {
                            self.show_left_rail = !self.show_left_rail;
                        }
                        let perf_tone = if self.show_perf_monitor {
                            ButtonTone::Mr
                        } else {
                            ButtonTone::Subtle
                        };
                        if theme::term_button_compact(ui, &palette, "PERF", perf_tone)
                            .on_hover_text("Toggle live Performance Monitor overlay")
                            .clicked()
                        {
                            self.show_perf_monitor = !self.show_perf_monitor;
                        }
                        let map_tone = if self.show_minimap {
                            ButtonTone::Player
                        } else {
                            ButtonTone::Subtle
                        };
                        if theme::term_button_compact(ui, &palette, "MAP", map_tone)
                            .on_hover_text("Toggle interactive World Minimap (click to teleport)")
                            .clicked()
                        {
                            self.show_minimap = !self.show_minimap;
                            if self.show_minimap {
                                self.minimap_last_refresh =
                                    Instant::now() - std::time::Duration::from_secs(10);
                            }
                        }

                        ui.add_space(2.0);
                        theme::term_menu_button(
                            ui,
                            &palette,
                            "VISIBILITY",
                            ButtonTone::Secondary,
                            |ui| {
                                ui.checkbox(&mut self.project.visibility.players, "Players");
                                ui.checkbox(&mut self.project.visibility.mobs, "Mobs");
                                ui.checkbox(
                                    &mut self.project.visibility.other_entities,
                                    "Items, vehicles and other entities",
                                );
                            },
                        )
                        .response
                        .on_hover_text("Applies to the viewport and video export");
                        let (update_label, update_tone) = if self.updater.available() {
                            ("UPDATE", ButtonTone::Focus)
                        } else {
                            ("UPDATES", ButtonTone::Secondary)
                        };
                        if theme::term_button_compact(ui, &palette, update_label, update_tone)
                            .on_hover_text("Check GitHub for a new version of Stage")
                            .clicked()
                        {
                            self.updater.open = true;
                        }
                        if theme::term_button_compact(ui, &palette, "SAVE", ButtonTone::Secondary)
                            .on_hover_text("Save Stage project (.stage.json) [Ctrl+S]")
                            .clicked()
                        {
                            self.save_project_dialog(false);
                        }
                        if theme::term_button_compact(ui, &palette, "NEW", ButtonTone::Focus)
                            .on_hover_text("Start a new project from a Flashback replay")
                            .clicked()
                        {
                            self.rescan_mub_sessions();
                            self.show_mub_modal = true;
                        }
                        if theme::term_button_compact(ui, &palette, "OPEN", ButtonTone::Secondary)
                            .on_hover_text("Open Stage project (.stage.json) [Ctrl+O]")
                            .clicked()
                        {
                            self.open_project_dialog();
                        }
                        theme::term_menu_button(
                            ui,
                            &palette,
                            "WORLD",
                            ButtonTone::Secondary,
                            |ui| {
                                if ui.button("Open world as new project…").clicked() {
                                    ui.close_menu();
                                    self.browse_world_folder(false);
                                }
                                let can_attach = !self.project.is_demo_project();
                                if ui
                                    .add_enabled(
                                        can_attach,
                                        egui::Button::new("Attach saved terrain…"),
                                    )
                                    .clicked()
                                {
                                    ui.close_menu();
                                    self.browse_world_folder(true);
                                }
                                if let Some(path) = self.project.saved_world.as_ref() {
                                    ui.label(
                                        path.file_name()
                                            .unwrap_or(path.as_os_str())
                                            .to_string_lossy(),
                                    )
                                    .on_hover_text(path.display().to_string());
                                    if ui.button("Remove saved terrain").clicked() {
                                        ui.close_menu();
                                        let mut project = self.project.clone();
                                        project.saved_world = None;
                                        self.switch_project(
                                            project,
                                            self.project_file_path.clone(),
                                            false,
                                        );
                                    }
                                }
                            },
                        );

                        // Remaining left-to-right space: logo, version, truncated project name, status badges
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            theme::paint_stage_emblem(ui, &palette, 24.0);
                            ui.label(
                                RichText::new("STAGE")
                                    .monospace()
                                    .size(15.0)
                                    .strong()
                                    .color(palette.ink),
                            );
                            theme::term_badge_bordered(
                                ui,
                                concat!(
                                    "v",
                                    env!("CARGO_PKG_VERSION"),
                                    " ",
                                    env!("STAGE_REVISION")
                                ),
                                palette.ink_muted,
                                palette.bg,
                                palette.border,
                            );
                            ui.label(
                                RichText::new("/")
                                    .monospace()
                                    .size(13.0)
                                    .color(palette.border_hi),
                            );
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&self.project.name)
                                        .monospace()
                                        .size(12.5)
                                        .strong()
                                        .color(palette.ink_dim),
                                )
                                .truncate(),
                            )
                            .on_hover_text(&self.project.name);
                            theme::term_badge(
                                ui,
                                &format!("MC {}", self.project.mc_version),
                                palette.mr,
                                palette.mr_bg,
                            );

                            if let Some(eng) = &self.session {
                                let (loaded, target) = eng.world_loading_progress();
                                let streaming = eng.is_streaming();
                                if streaming && target > 0 {
                                    let frac =
                                        (loaded as f32 / target.max(1) as f32).clamp(0.0, 1.0);
                                    theme::progress_bar(
                                        ui,
                                        &palette,
                                        Some(frac),
                                        &format!("CH {loaded}/{target}"),
                                        palette.player,
                                        112.0,
                                        18.0,
                                    );
                                    ctx.request_repaint();
                                } else if streaming {
                                    theme::progress_bar(
                                        ui,
                                        &palette,
                                        None,
                                        "STREAMING",
                                        palette.player,
                                        96.0,
                                        18.0,
                                    );
                                    ctx.request_repaint();
                                }

                                // Background tasks (pack reload / MUB scan / encoder probe)
                                let bg_label = if self.pack_reload_rx.is_some() {
                                    Some("PACKS")
                                } else if self.mub_scan_rx.is_some() {
                                    Some("SCANNING")
                                } else if eng.is_probing_encoders() {
                                    Some("FFMPEG")
                                } else {
                                    None
                                };
                                if let Some(lbl) = bg_label {
                                    theme::progress_bar(
                                        ui,
                                        &palette,
                                        None,
                                        lbl,
                                        palette.meta,
                                        84.0,
                                        18.0,
                                    );
                                    ctx.request_repaint();
                                }

                                // Active video export progress
                                if let Some(job) = &eng.active_export
                                    && matches!(
                                        job.last_progress.status,
                                        ExportStatus::Preparing
                                            | ExportStatus::Encoding
                                            | ExportStatus::Finalizing
                                    )
                                {
                                    let total = job.last_progress.total_frames.max(1);
                                    let cur = job.last_progress.frame.min(total);
                                    let frac = (cur as f32 / total as f32).clamp(0.0, 1.0);
                                    theme::progress_bar(
                                        ui,
                                        &palette,
                                        Some(frac),
                                        &format!("EXP {:.0}%", frac * 100.0),
                                        palette.warn,
                                        88.0,
                                        18.0,
                                    );
                                }
                            }
                            if self.project.look.renderer == stage_types::RenderMode::PathTracing
                                && let Some((cur, total)) = self
                                    .session
                                    .as_ref()
                                    .and_then(|s| s.renderer.lock().pt_progress())
                            {
                                let pct = (cur as f32 / total.max(1) as f32).clamp(0.0, 1.0);
                                let label = if cur >= total {
                                    format!("PT {cur}/{total} · Done")
                                } else {
                                    format!("PT {cur}/{total} · {:.0}%", pct * 100.0)
                                };
                                theme::progress_bar(
                                    ui,
                                    &palette,
                                    Some(pct),
                                    &label,
                                    if cur >= total {
                                        palette.mr
                                    } else {
                                        palette.focus
                                    },
                                    122.0,
                                    18.0,
                                );
                                if cur < total {
                                    ctx.request_repaint();
                                }
                            }
                        });
                    });
                });
            });

        if let Some(msg) = self.status_notice.clone() {
            let mut dismiss = false;
            egui::TopBottomPanel::top("stage_status_bar")
                .exact_height(26.0)
                .frame(
                    egui::Frame::NONE
                        .fill(palette.focus_bg)
                        .stroke(egui::Stroke::new(1.0_f32, palette.focus))
                        .inner_margin(egui::Margin::symmetric(10, 3)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if theme::term_button_compact(ui, &palette, "×", ButtonTone::Subtle)
                                .on_hover_text("Dismiss message")
                                .clicked()
                            {
                                dismiss = true;
                            }
                            ui.with_layout(
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(&msg)
                                                .monospace()
                                                .size(11.0)
                                                .color(palette.focus),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(&msg);
                                },
                            );
                        });
                    });
                });
            if dismiss {
                self.status_notice = None;
            }
        }

        // 2. Bottom NLE Timeline Dock
        let dock_max_h = (ctx.screen_rect().height() - 260.0).max(300.0);
        egui::TopBottomPanel::bottom("stage_timeline_dock")
            .resizable(true)
            .default_height(344.0_f32.min(dock_max_h))
            .height_range(300.0..=dock_max_h)
            .frame(
                egui::Frame::new()
                    .fill(palette.panel)
                    .stroke(Stroke::new(1.0_f32, palette.border))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::symmetric(10, 8)),
            )
            .show(ctx, |ui| {
                let actions = show_timeline_dock(
                    ui,
                    &palette,
                    &mut self.project,
                    &mut self.timeline,
                    self.playing,
                    &mut self.selected_clip_idx,
                    &mut self.selected_camera_idx,
                    !self.show_export_modal
                        && !self.show_mub_modal
                        && !self.updater.open
                        && !self.viewport.walk_active(),
                );
                for act in actions {
                    match act {
                        TimelineAction::TogglePlay => self.toggle_play(),
                        TimelineAction::JumpStart => {
                            self.playing = false;
                            self.project.timeline.playhead_secs = 0.0;
                        }
                        TimelineAction::JumpEnd => {
                            self.playing = false;
                            self.project.timeline.playhead_secs =
                                self.project.timeline.target_duration_secs;
                        }
                        TimelineAction::StepFrame(delta) => {
                            self.playing = false;
                            let step = self.project.timeline.frame_duration();
                            self.project.timeline.playhead_secs = self.project.timeline.snap_time(
                                self.project.timeline.playhead_secs + f64::from(delta) * step,
                            );
                        }
                        TimelineAction::Scrub => self.playing = false,
                        TimelineAction::Undo => self.restore_timeline_edit(false),
                        TimelineAction::Redo => self.restore_timeline_edit(true),
                        TimelineAction::AddCamera => self.add_camera(),
                        TimelineAction::AddKeyframe => self.add_keyframe_at_playhead(),
                        TimelineAction::Delete(item) => self.delete_timeline_item(item),
                        TimelineAction::Move(item, time, duplicate) => {
                            self.move_timeline_item(item, time, duplicate)
                        }
                        TimelineAction::FollowDirector => {
                            self.playing = false;
                            self.viewport.follow_director();
                        }
                        TimelineAction::AddCut => self.add_cut_at_playhead(),
                        TimelineAction::AddClip => self.browse_add_clip_dialog(),
                        TimelineAction::ImportMub => {
                            self.rescan_mub_sessions();
                            self.show_mub_modal = true;
                        }
                        TimelineAction::SelectClip(i) => {
                            self.selected_clip_idx = i;
                            self.left_tab = LeftTab::Clips;
                        }
                        TimelineAction::SelectCameraKeyframe(ti, ki) => {
                            self.playing = false;
                            self.select_camera(ti, ki, true);
                        }
                    }
                }
            });

        // 3. Collapsible Left Rail
        if self.show_left_rail {
            egui::SidePanel::left("stage_left_rail")
                .exact_width(276.0)
                .resizable(false)
                .frame(
                    egui::Frame::new()
                        .fill(palette.panel)
                        .stroke(Stroke::new(1.0_f32, palette.border))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::same(8)),
                )
                .show(ctx, |ui| {
                    let actions = show_left_rail(
                        ui,
                        &palette,
                        &mut self.project,
                        &mut self.left_tab,
                        &mut self.selected_clip_idx,
                        &mut self.selected_camera_idx,
                    );
                    for act in actions {
                        match act {
                            LeftRailAction::AddClip => self.browse_add_clip_dialog(),
                            LeftRailAction::ImportFromMub => {
                                self.rescan_mub_sessions();
                                self.show_mub_modal = true;
                            }
                            LeftRailAction::AddResourcePackZip => {
                                self.browse_add_resource_pack_dialog();
                            }
                            LeftRailAction::AddCamera => self.add_camera(),
                            LeftRailAction::ClipsChanged => {
                                self.update_replay_clips();
                            }
                            LeftRailAction::AddCameraKeyframe => self.add_keyframe_at_playhead(),
                            LeftRailAction::SelectClip(i) => {
                                self.selected_clip_idx = i;
                                self.timeline.selection = Some(TimelineSelection::Clip(i));
                            }
                            LeftRailAction::SelectCamera(i) => {
                                self.playing = false;
                                self.select_camera(i, 0, true);
                                self.timeline.selection = Some(TimelineSelection::Camera(i));
                                self.timeline.reveal_camera = Some(i);
                            }
                            LeftRailAction::StatusNotice(msg) => self.status_notice = Some(msg),
                        }
                    }
                });
        }

        // 4. Collapsible Right Inspector
        if self.show_right_inspector {
            egui::SidePanel::right("stage_right_inspector")
                .exact_width(296.0)
                .resizable(false)
                .frame(
                    egui::Frame::new()
                        .fill(palette.panel)
                        .stroke(Stroke::new(1.0_f32, palette.border))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::same(8)),
                )
                .show(ctx, |ui| {
                    let insp_acts = show_inspector(
                        ui,
                        &palette,
                        &mut self.project,
                        &mut self.inspector_tab,
                        self.selected_camera_idx,
                        &mut self.selected_keyframe_idx,
                        self.session.as_ref().is_some_and(|session| {
                            let r = session.renderer.lock();
                            r.supports_ray_tracing() || r.supports_path_tracing()
                        }),
                    );
                    for act in insp_acts {
                        match act {
                            InspectorAction::JumpToPlayer => self.jump_to_next_player(),
                            InspectorAction::FrameWorld => self.frame_loaded_world(),
                            InspectorAction::OpenWorld => self.browse_world_folder(false),
                            InspectorAction::AttachWorld => self.browse_world_folder(true),
                            InspectorAction::RemoveWorld => {
                                let mut project = self.project.clone();
                                project.saved_world = None;
                                self.switch_project(project, self.project_file_path.clone(), false);
                            }
                        }
                    }
                });
        }

        // 5. Central 3D wgpu HDR Viewport Canvas
        let elapsed_secs = self.started_at.elapsed().as_secs_f32();
        let mut vp_actions = Vec::new();
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.inner_margin(Margin::same(8)))
            .show(ctx, |ui| {
                vp_actions = show_viewport(
                    ui,
                    &palette,
                    &mut self.project,
                    &mut self.viewport,
                    self.session.as_mut(),
                    self.playing,
                    elapsed_secs,
                    !self.show_export_modal
                        && !self.show_mub_modal
                        && !self.updater.open
                        && !self.timeline.is_grabbing(),
                );
            });
        self.handle_panel_shortcuts(ctx);
        for act in vp_actions {
            match act {
                ViewportAction::JumpToPlayer => self.jump_to_next_player(),
                ViewportAction::FrameWorld => self.frame_loaded_world(),
            }
        }

        // 6. Export Video Modal
        let caps = self.session.as_ref().map(|s| &s.capabilities);
        let live_prog = self
            .session
            .as_ref()
            .and_then(|s| s.active_export.as_ref().map(|j| &j.last_progress));
        if let Some(exp_act) = show_export_modal(
            ctx,
            &palette,
            &mut self.project,
            &mut self.show_export_modal,
            &mut self.export_state,
            caps,
            live_prog,
        ) {
            match exp_act {
                ExportModalAction::StartRender => {
                    if let Some(eng) = &mut self.session {
                        let custom_ff = self.export_state.custom_ffmpeg_path.clone();
                        match eng.start_real_export(&self.project, custom_ff) {
                            Ok(()) => {
                                self.status_notice = Some("Video export started".into());
                                ctx.request_repaint();
                            }
                            Err(e) => {
                                self.status_notice = Some(format!("Export failed: {e}"));
                            }
                        }
                    }
                }
                ExportModalAction::CancelRender => {
                    if let Some(eng) = &mut self.session {
                        eng.cancel_export();
                    }
                }
                ExportModalAction::ReprobeEncoders(custom_path) => {
                    self.reprobe_encoders_async(custom_path);
                }
            }
        }

        // 7. Import MUB Session Modal
        if let Some(mub_act) = show_mub_import_modal(
            ctx,
            &palette,
            &mut self.show_mub_modal,
            &mut self.mub_modal_state,
        ) {
            match mub_act {
                MubImportAction::Rescan => {
                    self.rescan_mub_sessions();
                }
                MubImportAction::ImportSession(session) => {
                    self.import_mub_session(session);
                }
                MubImportAction::BrowseZipFile => {
                    if let Some(files) = rfd::FileDialog::new()
                        .set_title("Open Flashback Replay (.zip)")
                        .add_filter("Flashback Replay (.zip)", &["zip"])
                        .pick_files()
                    {
                        self.show_mub_modal = false;
                        self.open_clip_paths(&files);
                    }
                }
                MubImportAction::BrowseSessionDir => {
                    if let Some(dir) = rfd::FileDialog::new()
                        .set_title("Open Flashback Session Folder")
                        .pick_folder()
                    {
                        self.show_mub_modal = false;
                        self.open_session_dir(&dir);
                    }
                }
                MubImportAction::BrowseWorldDir => {
                    self.show_mub_modal = false;
                    self.browse_world_folder(false);
                }
            }
        }

        let bg_active = self.mub_scan_rx.is_some()
            || self.pack_reload_rx.is_some()
            || self
                .session
                .as_ref()
                .is_some_and(SessionEngine::is_probing_encoders);
        let pt_converging = !exporting
            && self.project.look.renderer == stage_types::RenderMode::PathTracing
            && self.session.as_ref().is_some_and(|session| {
                session
                    .renderer
                    .lock()
                    .pt_progress()
                    .is_some_and(|(cur, total)| cur < total)
            });
        let streaming_or_rt_pending = !exporting
            && self.session.as_ref().is_some_and(|session| {
                session.is_streaming()
                    || self.project.look.renderer == stage_types::RenderMode::RayTracing
                        && session.renderer.lock().ray_build_pending()
            });
        if bg_active || pt_converging || streaming_or_rt_pending {
            ctx.request_repaint();
        }

        if self
            .timeline
            .history
            .observe(&self.project, ctx.input(|i| i.pointer.primary_down()))
        {
            ctx.request_repaint();
        }
        self.updater.show(ctx);

        // 8. Interactive World Minimap (click-to-teleport)
        if self.show_minimap {
            if let Some(eng) = &self.session
                && self.minimap_last_refresh.elapsed().as_millis() >= 250
            {
                self.minimap_regions_cache = eng.world_saved_region_coords();
                self.minimap_chunks_cache = eng.world_loaded_chunk_summary();
                self.minimap_last_refresh = Instant::now();
            }
            let cam = self.viewport.current_camera_pose(&self.project);
            let (spawn, loaded_total) = if let Some(eng) = &self.session {
                (eng.world_spawn_or_center(), eng.world_loading_progress())
            } else {
                (glam::Vec3::new(0.0, 64.0, 0.0), (0, 0))
            };
            let snap = MinimapSnapshot {
                saved_regions: &self.minimap_regions_cache,
                loaded_chunks: &self.minimap_chunks_cache,
                spawn_xz: (spawn.x, spawn.z),
                default_y: spawn.y,
                cam_pos: [cam.position.x, cam.position.y, cam.position.z],
                cam_yaw_deg: cam.yaw_deg,
                loaded_total,
            };
            if let Some(MinimapAction::Teleport { x, y, z }) = show_minimap_window(
                ctx,
                &palette,
                &mut self.show_minimap,
                &mut self.minimap_state,
                &snap,
            ) {
                let target = glam::Vec3::new(x, y, z);
                let forward = cam.forward();
                self.viewport
                    .jump_to_target(target, target + forward * 32.0);
                self.status_notice = Some(format!("Teleported to ({x:.0}, {y:.0}, {z:.0})"));
                ctx.request_repaint();
            }
        }

        // 9. Live Performance Monitor overlay
        if self.show_perf_monitor {
            let (
                render_ms,
                upload_ms,
                pending_mesh,
                pending_upload,
                pt_progress,
                pt_ias_ms,
                pt_trace_ms,
                pt_denoise_ms,
            ) = if let Some(eng) = &self.session {
                let r = eng.renderer.lock();
                let pt_s = r.pt_stats().unwrap_or_default();
                (
                    r.last_render_ms(),
                    eng.last_upload_ms(),
                    eng.world_pending_mesh_jobs(),
                    eng.pending_upload_count(),
                    r.pt_progress(),
                    pt_s.ias_ms,
                    pt_s.trace_ms,
                    pt_s.denoise_ms,
                )
            } else {
                (0.0, 0.0, 0, 0, None, 0.0, 0.0, 0.0)
            };
            let tel = &self.project.telemetry;
            let snap = PerfSnapshot {
                fps: tel.fps,
                frame_ms,
                render_ms,
                upload_ms,
                chunks_full: tel.chunks_full as usize,
                chunks_lod: tel.chunks_lod as usize,
                pending_mesh,
                pending_upload,
                vram_used_mb: tel.vram_used_mb,
                vram_budget_mb: tel.vram_budget_mb,
                ram_used_mb: tel.ram_used_mb,
                ram_budget_mb: tel.ram_budget_mb,
                is_path_tracing: self.project.look.renderer == stage_types::RenderMode::PathTracing,
                pt_progress,
                pt_ias_ms,
                pt_trace_ms,
                pt_denoise_ms,
            };
            show_perf_monitor(
                ctx,
                &palette,
                &mut self.show_perf_monitor,
                &self.perf_state,
                &snap,
            );
        }

        // 10. Automated Screenshot Capture Lifecycle
        if let Some(benchmark) = &mut self.benchmark {
            benchmark.tick(ctx, self.session.as_ref(), &self.project);
        } else {
            self.process_screenshot_lifecycle(ctx);
        }
    }
}

fn init_logging() {
    let subscriber = tracing_subscriber::fmt().with_env_filter(
        tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
    );
    #[cfg(target_os = "windows")]
    if let Some(log) = windows_log_file() {
        subscriber
            .with_ansi(false)
            .with_writer(std::sync::Mutex::new(log))
            .init();
        return;
    }
    subscriber.init();
}

#[cfg(target_os = "windows")]
fn windows_log_file() -> Option<std::fs::File> {
    let folder = PathBuf::from(std::env::var_os("LOCALAPPDATA")?)
        .join("Stage")
        .join("logs");
    std::fs::create_dir_all(&folder).ok()?;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(folder.join("stage.log"))
        .ok()
}

fn main() -> eframe::Result<()> {
    if std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == "--version")
    {
        // Release packaging checks the short form verbatim.
        if std::env::args_os()
            .nth(2)
            .is_some_and(|arg| arg == "--verbose")
        {
            println!(
                "Stage {} ({})",
                env!("CARGO_PKG_VERSION"),
                env!("STAGE_REVISION")
            );
        } else {
            println!("Stage {}", env!("CARGO_PKG_VERSION"));
        }
        return Ok(());
    }

    init_logging();
    let default_panic_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic| {
        tracing::error!("{panic}");
        default_panic_hook(panic);
    }));

    let cli = parse_cli_args();
    let mut wgpu_options = egui_wgpu::WgpuConfiguration::default();
    if let egui_wgpu::WgpuSetup::CreateNew(ref mut setup) = wgpu_options.wgpu_setup {
        let base_descriptor = setup.device_descriptor.clone();
        setup.device_descriptor = std::sync::Arc::new(move |adapter| {
            let mut desc = base_descriptor(adapter);
            desc.required_features |= adapter.features() & stage_render::ray_tracing::FEATURES;
            desc
        });
        if cfg!(target_os = "windows") && std::env::var_os("WGPU_BACKEND").is_none() {
            setup.instance_descriptor.backends = wgpu::Backends::DX12 | wgpu::Backends::VULKAN;
            setup.native_adapter_selector = Some(std::sync::Arc::new(|adapters, surface| {
                stage_render::ray_tracing::preferred_adapter(adapters, surface)
                    .or_else(|| {
                        adapters
                            .iter()
                            .find(|adapter| {
                                surface.is_none_or(|surface| adapter.is_surface_supported(surface))
                            })
                            .cloned()
                    })
                    .ok_or_else(|| "No adapter supports the Stage viewport".to_owned())
            }));
        }
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size(Vec2::new(1600.0, 960.0))
            .with_min_inner_size(Vec2::new(1180.0, 720.0))
            .with_title("Stage — Native Flashback Timelapse Studio")
            .with_icon(theme::build_window_icon()),
        wgpu_options,
        ..Default::default()
    };

    let result = eframe::run_native(
        "Stage",
        options,
        Box::new(move |cc| Ok(Box::new(startup::StartupApp::new(cc, cli)))),
    );
    if let Err(error) = &result {
        tracing::error!(%error, "Stage could not open the studio");
    }
    result
}

fn dir_has_mca(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("r.") && n.ends_with(".mca"))
        })
}

fn looks_like_world_dir_direct(dir: &Path) -> bool {
    dir.join("level.dat").is_file()
        || dir.join("region").is_dir()
        || dir
            .join("dimensions")
            .join("minecraft")
            .join("overworld")
            .join("region")
            .is_dir()
        || dir.join("DIM-1").join("region").is_dir()
        || dir.join("DIM1").join("region").is_dir()
        || dir_has_mca(dir)
}

fn looks_like_world_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if looks_like_world_dir_direct(dir) {
        return true;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    let children: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'))
        })
        .collect();
    if children.iter().any(|c| looks_like_world_dir_direct(c)) {
        return true;
    }
    children.iter().any(|c| {
        std::fs::read_dir(c)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .any(|sub| sub.is_dir() && looks_like_world_dir_direct(&sub))
    })
}
