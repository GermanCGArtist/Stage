//! Local child-process protocol used by the Stage OpenFX generator.
//!
//! Each request is one UTF-8 JSON line with a `command` field. Every response
//! message is a status byte, a little-endian u32 payload length, and a payload:
//!
//! - `0` frame: two little-endian f32 base camera angles, then top-down pixels
//!   (RGBA8, or RGBA16 little-endian for the 16-bit and HDR outputs).
//! - `1` error: a UTF-8 message. Ends the request.
//! - `2` load phase: one byte. Sent while a source loads.
//! - `3` reply: UTF-8 JSON. Ends a non-frame request.
//! - `4` percent: one byte, 0 to 100. Sent while an update downloads.
//! - `5` source info: UTF-8 JSON describing a freshly loaded source.

use std::collections::VecDeque;
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, bail, ensure};
use glam::Vec3;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use stage_assets::{
    AssetBuildConfig, BlockRegistryVisuals, PlayerSkinBank, TextureAtlas, load_default_assets,
    load_player_skins_from_packs,
};
use stage_encode::{ConversionParams, GpuReadbackRing, PixelOutputFormat};
use stage_replay::{VirtualClip, VirtualTimelinePlayer};
use stage_types::{
    ClipSourceKind, FlashbackClipRef, HdrMode, LookPresetKind, RenderMode, SkyPreset, StageProject,
    TonemapperKind, VisualStyle,
};
use stage_world::SavedWorld;

use stage_session::offscreen_scene::{
    FrameAdjustments, FrameSampling, LoadedAssets, OffscreenScene, SkyOverride,
};
use stage_session::session::enabled_extra_pack_paths;

const MAX_REQUEST: u64 = 64 * 1024;
const MAX_FRAME_BYTES: usize = 256 * 1024 * 1024;
const MAX_CACHED_FRAMES: usize = 32;
const MAX_CACHED_BYTES: usize = 192 * 1024 * 1024;
/// A worker without requests for this long exits and frees its memory. The plugin starts a new one
/// when the clip is needed again.
const IDLE_EXIT: Duration = Duration::from_secs(15 * 60);
const VERSION: &str = match option_env!("STAGE_RESOLVE_VERSION") {
    Some(version) => version,
    None => "0.0.0",
};
const RELEASES_API: &str = "https://api.github.com/repos/GermanCGArtist/Stage/releases?per_page=40";
const DOWNLOAD_PREFIX: &str = "https://github.com/GermanCGArtist/Stage/releases/download/";
const INSTALLER: &str = "Install-Stage-for-Resolve.exe";
const MAX_INSTALLER: u64 = 512 * 1024 * 1024;

#[derive(Clone, Copy)]
#[repr(u8)]
enum LoadPhase {
    Source = 1,
    Graphics = 2,
    Assets = 3,
    World = 4,
    Frame = 5,
}

#[derive(Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
enum Command {
    Frame(Box<FrameRequest>),
    MakeProject {
        source: PathBuf,
    },
    CheckUpdate,
    DownloadUpdate {
        url: String,
        sha256: String,
        size: u64,
    },
}

#[derive(Deserialize)]
struct FrameRequest {
    project: PathBuf,
    #[serde(default)]
    progress: bool,
    revision: i32,
    #[serde(default)]
    auto_reload: bool,
    width: u32,
    height: u32,
    seconds: f64,
    /// 0 = SDR Rec.709 8-bit, 1 = SDR Rec.709 16-bit, 2 = HDR10 PQ, 3 = HLG.
    #[serde(default)]
    output: u8,
    position: [f32; 3],
    yaw: f32,
    pitch: f32,
    roll: f32,
    fov: f32,
    exposure: f32,
    time_of_day: Option<f32>,
    rain: Option<f32>,
    /// 0 follows the director cuts. `n` renders camera track `n`.
    #[serde(default)]
    camera: u32,
    /// 0 = project, 1 = raster, 2 = ray tracing.
    #[serde(default)]
    renderer: u8,
    /// 0 keeps the project setting.
    #[serde(default)]
    render_distance: u32,
    #[serde(default)]
    near_detail: u32,
    /// 0 = project, 1 = on, 2 = off.
    #[serde(default)]
    lods: u8,
    /// 0 = project, then `LookPresetKind::PRESETS` in order.
    #[serde(default)]
    look_preset: u8,
    /// 0 = project, 1 = Vibrant Visuals, 2 = Vanilla.
    #[serde(default)]
    style: u8,
    /// 0 = project, then `TONEMAPPERS` in order.
    #[serde(default)]
    tonemapper: u8,
    #[serde(default = "one")]
    contrast: f32,
    #[serde(default = "one")]
    saturation: f32,
    #[serde(default = "one")]
    vibrance: f32,
    #[serde(default = "one")]
    bloom: f32,
    #[serde(default = "one")]
    fog: f32,
    #[serde(default = "one")]
    clouds: f32,
    #[serde(default = "one")]
    water: f32,
    #[serde(default)]
    sun: Option<[f32; 2]>,
    #[serde(default)]
    lens: Option<[f32; 5]>,
    /// 0 = project, then `SkyPreset::ALL` in order.
    #[serde(default)]
    sky_preset: u8,
    #[serde(default)]
    sky: Option<SkyOverride>,
    /// Focus distance in blocks and f-number.
    #[serde(default)]
    focus: Option<[f32; 2]>,
    #[serde(default = "full_lights")]
    lights: [f32; 12],
    #[serde(default = "all_visible")]
    visibility: [bool; 3],
    /// Anti-aliasing samples per pixel.
    #[serde(default = "one_sample")]
    samples: u32,
    /// Seconds of source time that the shutter stays open. 0 turns motion blur off.
    #[serde(default)]
    shutter: f64,
    /// How far position, yaw, pitch, roll and field of view move while the shutter is open.
    #[serde(default)]
    drift: [f32; 7],
}

/// The order of the choices in the plugin. Resolve projects store the position, so new ones go last.
const TONEMAPPERS: [TonemapperKind; 5] = [
    TonemapperKind::AgxPunchy,
    TonemapperKind::AcesFilmic,
    TonemapperKind::KhronosPbrNeutral,
    TonemapperKind::ReinhardExtended,
    TonemapperKind::AgX,
];

fn one_sample() -> u32 {
    1
}

fn one() -> f32 {
    1.0
}

fn full_lights() -> [f32; 12] {
    [1.0; 12]
}

fn all_visible() -> [bool; 3] {
    [true; 3]
}

fn finite(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

impl FrameRequest {
    fn adjustments(&self) -> FrameAdjustments {
        let index = |value: u8, len: usize| (value as usize).checked_sub(1).filter(|i| *i < len);
        FrameAdjustments {
            position: Vec3::from_array(self.position.map(|v| finite(v, 0.0))),
            yaw: finite(self.yaw, 0.0),
            pitch: finite(self.pitch, 0.0),
            roll: finite(self.roll, 0.0),
            fov: finite(self.fov, 0.0),
            exposure: finite(self.exposure, 0.0),
            time_of_day: self.time_of_day.filter(|v| v.is_finite()),
            rain: self.rain.filter(|v| v.is_finite()),
            camera: (self.camera as usize).checked_sub(1),
            look_preset: index(self.look_preset, LookPresetKind::PRESETS.len())
                .map(|i| LookPresetKind::PRESETS[i]),
            style: match self.style {
                1 => Some(VisualStyle::Vibrant),
                2 => Some(VisualStyle::Vanilla),
                _ => None,
            },
            tonemapper: index(self.tonemapper, TONEMAPPERS.len()).map(|i| TONEMAPPERS[i]),
            contrast: finite(self.contrast, 1.0).clamp(0.0, 4.0),
            saturation: finite(self.saturation, 1.0).clamp(0.0, 4.0),
            vibrance: finite(self.vibrance, 1.0).clamp(0.0, 4.0),
            bloom: finite(self.bloom, 1.0).clamp(0.0, 8.0),
            fog: finite(self.fog, 1.0).clamp(0.0, 8.0),
            clouds: finite(self.clouds, 1.0).clamp(0.0, 8.0),
            water: finite(self.water, 1.0).clamp(0.0, 8.0),
            sun: self.sun.filter(|sun| sun.iter().all(|v| v.is_finite())),
            lens: self.lens.filter(|lens| lens.iter().all(|v| v.is_finite())),
            sky_preset: index(self.sky_preset, SkyPreset::ALL.len()).map(|i| SkyPreset::ALL[i].0),
            sky: self.sky,
            focus: self
                .focus
                .filter(|focus| focus.iter().all(|v| v.is_finite())),
            lights: self.lights.map(|v| finite(v, 1.0).clamp(0.0, 16.0)),
            visibility: self.visibility,
        }
    }

    fn sampling(&self) -> FrameSampling {
        FrameSampling {
            samples: self.samples.clamp(1, stage_render::MAX_FRAME_SAMPLES),
            shutter_secs: if self.shutter.is_finite() {
                self.shutter.clamp(0.0, 60.0)
            } else {
                0.0
            },
            drift: self.drift.map(|v| finite(v, 0.0)),
        }
    }

    fn output_format(&self) -> (PixelOutputFormat, HdrMode) {
        match self.output {
            1 => (PixelOutputFormat::Rgba64Le, HdrMode::SdrRec709),
            2 => (PixelOutputFormat::Rgba64Le, HdrMode::Hdr10Pq),
            3 => (PixelOutputFormat::Rgba64Le, HdrMode::Hlg),
            _ => (PixelOutputFormat::Rgba8Sdr, HdrMode::SdrRec709),
        }
    }

    fn source_key(&self) -> SourceKey {
        SourceKey {
            path: self.project.clone(),
            revision: self.revision,
            modified: if self.auto_reload {
                modified_time(&self.project)
            } else {
                None
            },
            renderer: self.renderer,
            render_distance: self.render_distance,
            near_detail: self.near_detail,
            lods: self.lods,
        }
    }
}

/// Everything that requires a full reload of the scene when it changes.
#[derive(Clone, PartialEq)]
struct SourceKey {
    path: PathBuf,
    revision: i32,
    modified: Option<SystemTime>,
    renderer: u8,
    render_distance: u32,
    near_detail: u32,
    lods: u8,
}

fn modified_time(path: &Path) -> Option<SystemTime> {
    if path.is_dir() {
        return None;
    }
    std::fs::metadata(path)
        .and_then(|meta| meta.modified())
        .ok()
}

#[derive(Clone, Copy, PartialEq)]
struct Frame {
    size: (u32, u32),
    seconds: f64,
    output: u8,
    adjustments: FrameAdjustments,
    sampling: FrameSampling,
}

struct RenderedFrame {
    base_angles: [f32; 2],
    pixels: Vec<u8>,
}

#[derive(Clone, Copy, PartialEq)]
enum SourceKind {
    Replay,
    World,
    Project,
}

impl SourceKind {
    fn of(path: &Path) -> Self {
        if path.is_dir() && path.join("level.dat").is_file() {
            Self::World
        } else if path.is_dir()
            || path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
        {
            Self::Replay
        } else {
            Self::Project
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Replay => "Flashback replay",
            Self::World => "Minecraft world",
            Self::Project => "Stage project",
        }
    }
}

fn source_name(path: &Path) -> String {
    let name = path
        .file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned();
    name.strip_suffix(".stage.json")
        .or_else(|| name.strip_suffix(".zip"))
        .or_else(|| name.strip_suffix(".ZIP"))
        .map(str::to_owned)
        .unwrap_or(name)
}

fn open_replay(path: &Path) -> Result<(StageProject, VirtualTimelinePlayer)> {
    let clip = VirtualClip::open(path)
        .with_context(|| format!("Could not open Flashback replay {}", path.display()))?;
    let total_ticks = clip.effective_ticks();
    ensure!(
        total_ticks > 0 && !clip.archive.segments().is_empty(),
        "This Flashback replay is empty"
    );
    let metadata = clip.archive.metadata();
    let version = metadata.version_string.clone();
    let name = source_name(path);
    let clip_ref = FlashbackClipRef {
        markers: Vec::new(),
        id: "clip_01".into(),
        name: name.clone(),
        path: path.to_string_lossy().into_owned(),
        mc_version: version.clone(),
        data_version: u32::try_from(metadata.data_version).unwrap_or_default(),
        bot_name: "Replay".into(),
        total_ticks,
        trim_in_ticks: 0,
        trim_out_ticks: total_ticks,
        file_size_bytes: if path.is_dir() {
            0
        } else {
            std::fs::metadata(path)?.len()
        },
        chunk_count: 0,
        color_slot: 0,
        enabled: true,
        source_kind: if path.is_dir() {
            ClipSourceKind::FlashbackDir
        } else {
            ClipSourceKind::FlashbackZip
        },
    };
    let first = VirtualTimelinePlayer::new(vec![clip.clone()])
        .seek_to_tick(0)
        .context("Could not decode the first Flashback frame")?;
    let anchor = first
        .local_player
        .map(|player| player.position_f32())
        .or_else(|| {
            let first_chunk = first.loaded_chunks.first()?;
            let initial = (
                [first_chunk.cx, first_chunk.cz],
                [first_chunk.cx, first_chunk.cz],
            );
            let (min, max) = first
                .loaded_chunks
                .iter()
                .fold(initial, |(min, max), chunk| {
                    (
                        [min[0].min(chunk.cx), min[1].min(chunk.cz)],
                        [max[0].max(chunk.cx), max[1].max(chunk.cz)],
                    )
                });
            let center = |axis: usize| (min[axis] as f32 + max[axis] as f32) * 8.0 + 8.0;
            Some(Vec3::new(center(0), 68.0, center(1)))
        })
        .unwrap_or(Vec3::new(0.0, 68.0, 0.0));
    // The scene starts with a fresh seek so the renderer receives the initial chunk delta.
    let player = VirtualTimelinePlayer::new(vec![clip]);
    let mut project = StageProject::from_real_clips(name, version, vec![clip_ref], anchor);
    // A replay clip plays at its original speed. Stage projects keep their authored retime.
    let natural_duration = project.total_replay_secs();
    project.camera_tracks[0].keyframes.truncate(1);
    project.camera_cuts.truncate(1);
    project.camera_cuts[0].end_secs = natural_duration;
    project.look_keyframes.clear();
    project.timeline.target_duration_secs = natural_duration;
    Ok((project, player))
}

/// A world on its own has no recording, so its clip can run as long as Resolve asks.
const WORLD_DURATION_SECS: f64 = 24.0 * 3600.0;

fn open_world(path: &Path) -> Result<StageProject> {
    let world = SavedWorld::open(path)
        .with_context(|| format!("Could not open Minecraft world {}", path.display()))?;
    let version = if world.version.trim().is_empty() {
        "26.3".to_owned()
    } else {
        world.version.clone()
    };
    let mut project =
        StageProject::from_real_clips(source_name(path), version, Vec::new(), world.spawn);
    project.saved_world = Some(path.to_path_buf());
    project.camera_tracks[0].keyframes.truncate(1);
    project.camera_cuts.truncate(1);
    project.camera_cuts[0].end_secs = WORLD_DURATION_SECS;
    project.look_keyframes.clear();
    project.timeline.target_duration_secs = WORLD_DURATION_SECS;
    Ok(project)
}

/// Opens any supported source and resolves the file paths it references.
fn load_source(path: &Path) -> Result<(StageProject, Option<VirtualTimelinePlayer>, SourceKind)> {
    ensure!(
        path.is_absolute(),
        "Choose a Flashback replay, Minecraft world, or Stage project using its full path"
    );
    ensure!(path.exists(), "Stage could not find {}", path.display());
    let kind = SourceKind::of(path);
    let (mut project, player) = match kind {
        SourceKind::Replay => {
            let (project, player) = open_replay(path)?;
            (project, Some(player))
        }
        SourceKind::World => (open_world(path)?, None),
        SourceKind::Project => (
            StageProject::load_from_file(path)
                .with_context(|| format!("Could not open Stage project {}", path.display()))?,
            None,
        ),
    };
    let folder = path
        .parent()
        .context("The Stage source has no parent folder")?;
    for clip in &mut project.clips {
        if clip.enabled && clip.source_kind != ClipSourceKind::Demo {
            let clip_path = folder.join(&clip.path);
            ensure!(
                clip_path.is_file()
                    || clip_path.is_dir() && clip.source_kind == ClipSourceKind::FlashbackDir,
                "Missing replay: {}",
                clip_path.display()
            );
            clip.path = clip_path.to_string_lossy().into_owned();
        }
    }
    if let Some(world) = &mut project.saved_world {
        *world = folder.join(&*world);
        ensure!(
            world.is_dir(),
            "Missing Minecraft world: {}",
            world.display()
        );
    }
    for pack in &mut project.resource_packs {
        if pack.enabled && !pack.is_vanilla {
            let pack_path = folder.join(Path::new(&pack.filename));
            // Desktop Stage also skips absent optional overlays, including demo presets.
            pack.filename = pack_path.to_string_lossy().into_owned();
        }
    }
    Ok((project, player, kind))
}

type AssetKey = (String, Vec<PathBuf>);

/// Minecraft assets survive a reload, so saving a project in Stage refreshes quickly.
struct AssetCache {
    key: AssetKey,
    atlas: Arc<TextureAtlas>,
    visuals: Arc<BlockRegistryVisuals>,
    skins: PlayerSkinBank,
}

impl AssetCache {
    fn loaded(&self) -> LoadedAssets {
        LoadedAssets {
            atlas: self.atlas.clone(),
            visuals: self.visuals.clone(),
            skins: self.skins.clone(),
        }
    }
}

struct Clip {
    key: SourceKey,
    project: StageProject,
    scene: OffscreenScene,
    readback: Option<((u32, u32), PixelOutputFormat, GpuReadbackRing)>,
    frames: VecDeque<(Frame, RenderedFrame)>,
    cached_bytes: usize,
}

impl Clip {
    fn open(
        request: &FrameRequest,
        assets: &mut Option<AssetCache>,
        progress: &mut impl FnMut(LoadPhase) -> Result<()>,
        info: &mut impl FnMut(&serde_json::Value) -> Result<()>,
    ) -> Result<Self> {
        progress(LoadPhase::Source)?;
        let key = request.source_key();
        let (mut project, player, kind) = load_source(&request.project)?;
        match request.renderer {
            1 => project.look.renderer = RenderMode::Raster,
            2 => project.look.renderer = RenderMode::RayTracing,
            3 => project.look.renderer = RenderMode::PathTracing,
            _ => {}
        }
        if request.render_distance > 0 {
            project.world.render_distance_chunks = request.render_distance.clamp(2, 256);
        }
        if request.near_detail > 0 {
            project.world.near_detail_chunks = request.near_detail.clamp(1, 256);
        }
        match request.lods {
            1 => project.world.distant_horizons_lods = true,
            2 => project.world.distant_horizons_lods = false,
            _ => {}
        }
        let needs_assets = project.saved_world.is_some()
            || project
                .clips
                .iter()
                .any(|clip| clip.enabled && clip.source_kind != ClipSourceKind::Demo);

        progress(LoadPhase::Graphics)?;
        let scene =
            OffscreenScene::with_replay(&project, None, Default::default(), player, || {
                progress(LoadPhase::Assets)?;
                if !needs_assets {
                    return Ok(None);
                }
                let key = (
                    project.mc_version.clone(),
                    enabled_extra_pack_paths(&project),
                );
                if let Some(cache) = assets.as_ref().filter(|cache| cache.key == key) {
                    return Ok(Some(cache.loaded()));
                }
                *assets = None;
                let (atlas, visuals, packs) =
                    load_default_assets(Some(&key.0), &key.1, &AssetBuildConfig::default())?;
                let cache = AssetCache {
                    key,
                    atlas: Arc::new(atlas),
                    visuals: Arc::new(visuals),
                    skins: load_player_skins_from_packs(&Arc::new(packs)),
                };
                let loaded = cache.loaded();
                *assets = Some(cache);
                Ok(Some(loaded))
            })?;

        let ray_tracing = project.look.renderer == RenderMode::RayTracing;
        info(&json!({
            "name": if project.name.trim().is_empty() { source_name(&request.project) } else { project.name.clone() },
            "kind": kind.label(),
            "duration": if kind == SourceKind::World { serde_json::Value::Null } else { json!(project.timeline.target_duration_secs) },
            "version": project.mc_version,
            "cameras": project.camera_tracks.iter().map(|track| track.name.clone()).collect::<Vec<_>>(),
            "cuts": project.camera_cuts.len(),
            "world": project.saved_world.is_some(),
            "ray_tracing": ray_tracing && scene.renderer.supports_ray_tracing(),
            "ray_tracing_fallback": ray_tracing && !scene.renderer.supports_ray_tracing(),
        }))?;
        Ok(Self {
            key,
            project,
            scene,
            readback: None,
            frames: VecDeque::new(),
            cached_bytes: 0,
        })
    }

    fn render(
        &mut self,
        request: &FrameRequest,
        cold_load: bool,
        progress: &mut impl FnMut(LoadPhase) -> Result<()>,
    ) -> Result<&RenderedFrame> {
        let (width, height) = (request.width, request.height);
        let (format, _) = request.output_format();
        let limits = self.scene.gpu.device.limits();
        let max_side = limits.max_texture_dimension_2d;
        let max_bytes = MAX_FRAME_BYTES.min(limits.max_storage_buffer_binding_size as usize);
        ensure!(
            (4..=max_side).contains(&width)
                && (2..=max_side).contains(&height)
                && format.frame_byte_len(width, height) <= max_bytes,
            "Stage cannot render {width}x{height} frames on this graphics device"
        );
        ensure!(request.seconds.is_finite(), "Invalid Stage clip time");
        let duration = self.project.timeline.target_duration_secs;
        let frame = Frame {
            size: (width, height),
            seconds: request.seconds.clamp(0.0, duration.max(0.0)),
            output: request.output,
            adjustments: request.adjustments(),
            sampling: request.sampling(),
        };

        if let Some(index) = self.frames.iter().position(|(key, _)| *key == frame) {
            let hit = self
                .frames
                .remove(index)
                .expect("cache index was just found");
            self.frames.push_back(hit);
        } else {
            self.render_uncached(request, frame, cold_load, progress)?;
        }
        Ok(&self.frames.back().expect("frame was cached").1)
    }

    fn render_uncached(
        &mut self,
        request: &FrameRequest,
        frame: Frame,
        cold_load: bool,
        progress: &mut impl FnMut(LoadPhase) -> Result<()>,
    ) -> Result<()> {
        if cold_load {
            progress(LoadPhase::World)?;
        }
        let (width, height) = frame.size;
        let (format, hdr_mode) = request.output_format();
        if self
            .readback
            .as_ref()
            .is_none_or(|(size, current, _)| *size != frame.size || *current != format)
        {
            let lut = self.scene.lut(&self.project)?;
            let gpu = &self.scene.gpu;
            let mut ring = GpuReadbackRing::new(&gpu.device, width, height, format)?;
            ring.set_lut(&gpu.device, &gpu.queue, lut.as_deref());
            self.readback = Some((frame.size, format, ring));
        }
        let params = self
            .scene
            .prepare_frame(
                &self.project,
                frame.seconds,
                frame.adjustments,
                frame.sampling,
                || false,
            )?
            .context("Stage frame render was cancelled")?;
        if cold_load {
            progress(LoadPhase::Frame)?;
        }
        let overlay = self
            .scene
            .overlay(&self.project, frame.seconds, &params, frame.size);
        let gpu = &self.scene.gpu;
        let texture = self.scene.renderer.render_offscreen_hdr(
            &gpu.device,
            &gpu.queue,
            width,
            height,
            &params,
        );
        let (_, _, ring) = self
            .readback
            .as_mut()
            .expect("readback ring was initialized");
        ring.set_overlay(&gpu.device, &gpu.queue, overlay.as_deref());
        let pixels = ring.convert_and_read(
            &gpu.device,
            &gpu.queue,
            texture,
            ConversionParams {
                hdr_mode,
                tonemapper: params.look.tonemapper,
                peak_nits: params.look.peak_nits,
                contrast: params.look.contrast,
                vanilla: params.look.style == VisualStyle::Vanilla,
                ..Default::default()
            },
        )?;

        while !self.frames.is_empty()
            && (self.cached_bytes + pixels.len() > MAX_CACHED_BYTES
                || self.frames.len() >= MAX_CACHED_FRAMES)
        {
            let (_, evicted) = self.frames.pop_front().expect("the cache is not empty");
            self.cached_bytes -= evicted.pixels.len();
        }
        self.cached_bytes += pixels.len();
        self.frames.push_back((
            frame,
            RenderedFrame {
                base_angles: [
                    params.camera.yaw_deg - frame.adjustments.yaw,
                    params.camera.pitch_deg - frame.adjustments.pitch,
                ],
                pixels,
            },
        ));
        Ok(())
    }
}

/// Ends the process once it has waited for a request for `IDLE_EXIT`.
struct IdleExit(Arc<Mutex<Option<Instant>>>);

impl IdleExit {
    fn watch() -> Result<Self> {
        let waiting_since = Arc::new(Mutex::new(None::<Instant>));
        let watched = Arc::clone(&waiting_since);
        std::thread::Builder::new()
            .name("stage-idle-exit".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_secs(20));
                    // Holding the lock keeps a request from starting while the process ends.
                    let since = watched.lock().unwrap_or_else(|error| error.into_inner());
                    if since.is_some_and(|since| since.elapsed() >= IDLE_EXIT) {
                        std::process::exit(0);
                    }
                }
            })?;
        Ok(Self(waiting_since))
    }

    fn set_waiting(&self, waiting: bool) {
        *self.0.lock().unwrap_or_else(|error| error.into_inner()) = waiting.then(Instant::now);
    }
}

pub fn run() -> Result<()> {
    let idle = IdleExit::watch()?;
    let mut input = std::io::stdin().lock();
    let mut output = std::io::BufWriter::new(std::io::stdout().lock());
    let mut line = Vec::new();
    let mut active: Option<Clip> = None;
    let mut assets: Option<AssetCache> = None;
    loop {
        line.clear();
        idle.set_waiting(true);
        let received = input
            .by_ref()
            .take(MAX_REQUEST)
            .read_until(b'\n', &mut line)?;
        idle.set_waiting(false);
        if received == 0 {
            return Ok(());
        }
        ensure!(
            line.ends_with(b"\n"),
            "Incomplete or oversized Stage render request"
        );
        let command = match serde_json::from_slice::<Command>(&line) {
            Ok(command) => command,
            Err(error) => {
                write_response(
                    &mut output,
                    1,
                    format!("Invalid Stage request: {error}").as_bytes(),
                )?;
                output.flush()?;
                continue;
            }
        };
        match command {
            Command::Frame(request) => {
                let response = {
                    let mut messages = MessageSink(&mut output);
                    render_request(&mut active, &mut assets, &request, &mut messages)
                };
                match response {
                    Ok(frame) => {
                        output.write_all(&[0])?;
                        output.write_all(&u32::try_from(frame.pixels.len() + 8)?.to_le_bytes())?;
                        for angle in frame.base_angles {
                            output.write_all(&angle.to_le_bytes())?;
                        }
                        output.write_all(&frame.pixels)?;
                    }
                    Err(error) => {
                        // A failed load leaves nothing usable behind.
                        if active
                            .as_ref()
                            .is_some_and(|clip| clip.key != request.source_key())
                        {
                            active = None;
                        }
                        write_response(&mut output, 1, format!("{error:#}").as_bytes())?
                    }
                }
            }
            Command::MakeProject { source } => {
                reply(&mut output, make_project(&source))?;
            }
            Command::CheckUpdate => reply(&mut output, check_update())?,
            Command::DownloadUpdate { url, sha256, size } => {
                let result = {
                    let mut messages = MessageSink(&mut output);
                    download_update(&url, &sha256, size, &mut messages)
                };
                reply(&mut output, result)?;
            }
        }
        output.flush()?;
    }
}

struct MessageSink<'a, W: Write>(&'a mut W);

impl<W: Write> MessageSink<'_, W> {
    fn send(&mut self, status: u8, payload: &[u8]) -> Result<()> {
        write_response(self.0, status, payload)?;
        self.0.flush()?;
        Ok(())
    }
}

fn reply(output: &mut impl Write, result: Result<serde_json::Value>) -> Result<()> {
    match result {
        Ok(value) => write_response(output, 3, value.to_string().as_bytes()),
        Err(error) => write_response(output, 1, format!("{error:#}").as_bytes()),
    }
}

fn render_request<'a, W: Write>(
    active: &'a mut Option<Clip>,
    assets: &mut Option<AssetCache>,
    request: &FrameRequest,
    messages: &mut MessageSink<'_, W>,
) -> Result<&'a RenderedFrame> {
    let show_progress = request.progress;
    let key = request.source_key();
    let cold_load = active.as_ref().is_none_or(|clip| clip.key != key);
    // A reload triggered by saving in Stage always reports its progress to the viewer.
    let show_progress = show_progress || cold_load && active.is_some();
    let messages = std::cell::RefCell::new(messages);
    let mut progress = |phase: LoadPhase| {
        if show_progress {
            messages.borrow_mut().send(2, &[phase as u8])
        } else {
            Ok(())
        }
    };
    if cold_load {
        *active = None; // Release the previous scene's GPU resources before opening the next one.
        let mut info =
            |value: &serde_json::Value| messages.borrow_mut().send(5, value.to_string().as_bytes());
        *active = Some(Clip::open(request, assets, &mut progress, &mut info)?);
    }
    active
        .as_mut()
        .expect("Stage source was opened")
        .render(request, cold_load, &mut progress)
}

/// Saves a Stage project for a replay or world so the full Stage editor can open it.
/// An existing project next to the source is reused, never overwritten.
fn make_project(source: &Path) -> Result<serde_json::Value> {
    let kind = SourceKind::of(source);
    if kind == SourceKind::Project {
        ensure!(
            source.is_file(),
            "Stage could not find {}",
            source.display()
        );
        return Ok(json!({ "project": source, "created": false }));
    }
    let folder = source
        .parent()
        .context("The Stage source has no parent folder")?;
    let file_name = format!("{}.stage.json", source_name(source));
    let beside = folder.join(&file_name);
    if beside.is_file() {
        return Ok(json!({ "project": beside, "created": false }));
    }
    let (mut project, _, _) = load_source(source)?;
    project.name = source_name(source);
    let documents = std::env::var_os("USERPROFILE").map(|home| {
        PathBuf::from(home)
            .join("Documents")
            .join("Stage Projects")
            .join(&file_name)
    });
    for target in std::iter::once(beside).chain(documents) {
        if target.is_file() {
            return Ok(json!({ "project": target, "created": false }));
        }
        if project.save_to_file(&target).is_ok() {
            return Ok(json!({ "project": target, "created": true }));
        }
    }
    bail!(
        "Stage could not save a project next to {} or in Documents",
        source.display()
    )
}

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    html_url: String,
    #[serde(default)]
    body: Option<String>,
    draft: bool,
    assets: Vec<ReleaseAsset>,
}

#[derive(Deserialize)]
struct ReleaseAsset {
    name: String,
    size: u64,
    browser_download_url: String,
    digest: Option<String>,
}

fn http() -> Result<reqwest::blocking::Client> {
    Ok(reqwest::blocking::Client::builder()
        .user_agent(concat!("Stage-Resolve-Updater/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(600))
        .build()?)
}

fn check_update() -> Result<serde_json::Value> {
    let current = semver::Version::parse(VERSION).unwrap_or(semver::Version::new(0, 0, 0));
    let releases: Vec<Release> = http()?
        .get(RELEASES_API)
        .header("Accept", "application/vnd.github+json")
        .send()
        .context("Could not reach GitHub")?
        .error_for_status()
        .context("GitHub did not return the Stage releases")?
        .json()
        .context("GitHub returned an unexpected release list")?;
    let latest = releases
        .iter()
        .filter(|release| !release.draft)
        .filter_map(|release| {
            let version = release.tag_name.strip_prefix("resolve-v")?;
            Some((semver::Version::parse(version).ok()?, release))
        })
        .max_by(|a, b| a.0.cmp(&b.0));
    let Some((version, release)) = latest else {
        return Ok(json!({ "current": VERSION, "available": false }));
    };
    let asset = release.assets.iter().find(|asset| asset.name == INSTALLER);
    let sha256 = asset
        .and_then(|asset| asset.digest.as_deref())
        .and_then(|digest| digest.strip_prefix("sha256:"))
        .map(str::to_ascii_lowercase);
    let notes: String = release
        .body
        .as_deref()
        .unwrap_or_default()
        .chars()
        .take(700)
        .collect();
    Ok(json!({
        "current": VERSION,
        "latest": version.to_string(),
        "available": version > current && asset.is_some() && sha256.is_some(),
        "url": asset.map(|asset| asset.browser_download_url.clone()),
        "size": asset.map(|asset| asset.size),
        "sha256": sha256,
        "page": release.html_url,
        "notes": notes,
    }))
}

fn download_update<W: Write>(
    url: &str,
    sha256: &str,
    size: u64,
    messages: &mut MessageSink<'_, W>,
) -> Result<serde_json::Value> {
    ensure!(
        url.starts_with(DOWNLOAD_PREFIX) && url.ends_with(INSTALLER),
        "Stage only installs updates from its GitHub releases"
    );
    ensure!(
        sha256.len() == 64 && sha256.bytes().all(|b| b.is_ascii_hexdigit()),
        "The update has no valid checksum"
    );
    ensure!(
        size > 0 && size <= MAX_INSTALLER,
        "The update has an unexpected size"
    );
    let mut response = http()?
        .get(url)
        .send()
        .context("Could not download the Stage update")?
        .error_for_status()
        .context("GitHub refused the Stage update download")?;
    let folder = std::env::temp_dir().join("Stage-Resolve-Update");
    std::fs::create_dir_all(&folder)?;
    let target = folder.join(INSTALLER);
    let partial = folder.join(format!("{INSTALLER}.part"));
    let mut file = std::fs::File::create(&partial)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 256 * 1024];
    let mut received = 0u64;
    let mut last_percent = u8::MAX;
    loop {
        let count = response.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        received += count as u64;
        ensure!(
            received <= size,
            "The Stage update is larger than announced"
        );
        hasher.update(&buffer[..count]);
        file.write_all(&buffer[..count])?;
        let percent = (received * 100 / size).min(100) as u8;
        if percent != last_percent {
            last_percent = percent;
            messages.send(4, &[percent])?;
        }
    }
    file.flush()?;
    drop(file);
    ensure!(received == size, "The Stage update download was incomplete");
    let digest: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    ensure!(
        digest.eq_ignore_ascii_case(sha256),
        "The Stage update failed its checksum. Nothing was installed."
    );
    let _ = std::fs::remove_file(&target);
    std::fs::rename(&partial, &target)?;
    Ok(json!({ "path": target }))
}

fn write_response(output: &mut impl Write, status: u8, payload: &[u8]) -> Result<()> {
    output.write_all(&[status])?;
    output.write_all(&u32::try_from(payload.len())?.to_le_bytes())?;
    output.write_all(payload)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use stage_types::SkySettings;

    const PLUGIN: &str = include_str!("../../../integrations/resolve/StageGenerator.cpp");

    #[test]
    fn sky_effects_of_the_plugin_are_known_here_and_start_as_the_plain_sky() {
        let table = PLUGIN.split("effect_controls[] = {").nth(1).unwrap();
        let table = table.split("\n};").next().unwrap();
        let values: serde_json::Map<_, _> = (table.lines().map(str::trim))
            .filter(|line| line.starts_with('{'))
            .map(|line| {
                let text: Vec<&str> = line.split('"').collect();
                let initial = text[8].split(',').nth(1).unwrap().trim();
                let initial: f32 = initial.parse().unwrap();
                (text[1].to_owned(), initial.into())
            })
            .collect();
        let sky: SkyOverride = serde_json::from_value(values.into()).unwrap();
        let mut settings = SkySettings::default();
        sky.apply(&mut settings);
        assert_eq!(settings, SkySettings::default());
    }

    #[test]
    fn choices_of_the_plugin_mean_what_they_say() {
        let options = |parameter: &str| {
            let define = format!("define_choice(set, {parameter},");
            let list = PLUGIN.split(&define).nth(1).unwrap();
            let list = list.split('{').nth(1).unwrap().split('}').next().unwrap();
            let names = list.split('"').skip(1).step_by(2).skip(1);
            names.map(str::to_owned).collect::<Vec<_>>()
        };
        let tonemappers = options("tonemapper_parameter");
        assert_eq!(tonemappers.len(), TONEMAPPERS.len());
        for (shown, meant) in tonemappers.iter().zip(TONEMAPPERS) {
            assert!(shown.starts_with(meant.label()), "{shown} {meant:?}");
        }
        assert_eq!(options("sky_preset_parameter").len(), SkyPreset::ALL.len());
        assert_eq!(
            options("preset_parameter").len(),
            LookPresetKind::PRESETS.len()
        );
    }
}
