//! Core data model, deterministic time-remap math, and camera spline evaluation for Stage.

mod camera_edit;
mod follow;
pub mod lut;
mod overlay;
pub mod paths;
pub mod presets;
mod preview;
pub mod shape;
mod sky;
mod timelapse;

pub use follow::{CameraFollow, CameraMove, ClipPath, PathPoint, PlayerPath};
use glam::{Mat4, Vec3};
pub use lut::{Lut, LutSettings};
pub use overlay::{OverlayPicture, Title, TitleFont};
pub use preview::{PreviewMode, PreviewSettings, TraceQuality};
use serde::{Deserialize, Serialize};
pub use sky::{SkyPreset, SkySettings};
pub use timelapse::{ClipActivity, Moment, TimelapseSettings, TimelapseSummary};

/// WGSL tone mapping functions shared by the viewport and the video encoder.
pub const TONEMAP_WGSL: &str = include_str!("tonemap.wgsl");

/// Minecraft server/replay tick rate (20 ticks per second).
pub const TICKS_PER_SECOND: f64 = 20.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ClipSourceKind {
    #[default]
    Demo,
    FlashbackZip,
    FlashbackDir,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraPose {
    pub position: Vec3,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub fov_deg: f32,
}

impl CameraPose {
    /// Forward unit vector in right-handed Minecraft-style world coordinates
    /// (yaw 0 looks toward -Z, yaw +90 looks toward +X, pitch + looks up).
    pub fn forward(&self) -> Vec3 {
        let yaw = self.yaw_deg.to_radians();
        let pitch = self.pitch_deg.to_radians();
        let cp = pitch.cos();
        Vec3::new(yaw.sin() * cp, pitch.sin(), -yaw.cos() * cp).normalize_or_zero()
    }

    pub fn right(&self) -> Vec3 {
        let fwd = self.forward();
        let r = fwd.cross(Vec3::Y);
        if r.length_squared() < 1e-6 {
            Vec3::X
        } else {
            r.normalize()
        }
    }

    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward()).normalize_or_zero()
    }

    pub fn view_matrix(&self) -> Mat4 {
        let fwd = self.forward();
        let roll = self.roll_deg.to_radians();
        let base_up = self.up();
        let rolled_up = if roll.abs() > 1e-4 {
            (base_up * roll.cos() + self.right() * roll.sin()).normalize_or_zero()
        } else {
            base_up
        };
        Mat4::look_to_rh(self.position, fwd, rolled_up)
    }
}

impl From<EvaluatedCamera> for CameraPose {
    fn from(c: EvaluatedCamera) -> Self {
        Self {
            position: c.position,
            yaw_deg: c.yaw_deg,
            pitch_deg: c.pitch_deg,
            roll_deg: c.roll_deg,
            fov_deg: c.fov_deg,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlyCamState {
    pub position: Vec3,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub fov_deg: f32,
    pub move_speed: f32,
}

impl Default for FlyCamState {
    fn default() -> Self {
        Self {
            position: Vec3::new(-42.0, 118.0, 192.0),
            yaw_deg: 12.0,
            pitch_deg: -21.0,
            fov_deg: 68.0,
            move_speed: 48.0,
        }
    }
}

impl FlyCamState {
    pub fn pose(&self) -> CameraPose {
        CameraPose {
            position: self.position,
            yaw_deg: self.yaw_deg,
            pitch_deg: self.pitch_deg,
            roll_deg: 0.0,
            fov_deg: self.fov_deg,
        }
    }

    pub fn sync_from_pose(&mut self, pose: CameraPose) {
        self.position = pose.position;
        self.yaw_deg = pose.yaw_deg;
        self.pitch_deg = pose.pitch_deg.clamp(-89.0, 89.0);
        self.fov_deg = pose.fov_deg.clamp(15.0, 130.0);
    }

    pub fn look_at(&mut self, target: Vec3) {
        let dir = (target - self.position).normalize_or_zero();
        if dir.length_squared() > 1e-6 {
            self.pitch_deg = dir.y.clamp(-0.999, 0.999).asin().to_degrees();
            self.yaw_deg = dir.x.atan2(-dir.z).to_degrees();
        }
    }

    pub fn apply_look_delta(&mut self, dx: f32, dy: f32, sensitivity: f32) {
        self.yaw_deg = (self.yaw_deg + dx * sensitivity).rem_euclid(360.0);
        if self.yaw_deg > 180.0 {
            self.yaw_deg -= 360.0;
        }
        self.pitch_deg = (self.pitch_deg - dy * sensitivity).clamp(-89.0, 89.0);
    }

    pub fn apply_wasd_qe(
        &mut self,
        forward_axis: f32,
        right_axis: f32,
        up_axis: f32,
        dt_secs: f32,
        boost: bool,
    ) {
        let pose = self.pose();
        let fwd = pose.forward();
        let right = pose.right();
        let mut vel = fwd * forward_axis + right * right_axis + Vec3::Y * up_axis;
        if vel.length_squared() > 1e-6 {
            vel = vel.normalize();
            let speed = self.move_speed * if boost { 3.0 } else { 1.0 };
            self.position += vel * speed * dt_secs.max(0.0);
        }
    }

    pub fn adjust_speed_scroll(&mut self, scroll_y: f32) {
        if scroll_y.abs() > 0.01 {
            let factor = 1.12_f32.powf((scroll_y / 40.0).clamp(-4.0, 4.0));
            self.move_speed = (self.move_speed * factor).clamp(4.0, 400.0);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MubClipSummary {
    pub path: String,
    pub name: String,
    pub bot_name: String,
    pub mc_version: String,
    pub data_version: u32,
    pub total_ticks: u64,
    pub file_size_bytes: u64,
    pub source_kind: ClipSourceKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MubSessionSummary {
    pub session_id: String,
    pub project_name: String,
    pub job_id: String,
    pub session_dir: String,
    pub mc_version: String,
    pub is_spliced: bool,
    pub total_ticks: u64,
    pub total_bytes: u64,
    pub bots: Vec<String>,
    pub clips: Vec<MubClipSummary>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageProject {
    pub name: String,
    pub mc_version: String,
    pub clips: Vec<FlashbackClipRef>,
    #[serde(default)]
    pub saved_world: Option<std::path::PathBuf>,
    pub timeline: TimelineConfig,
    pub camera_tracks: Vec<CameraTrack>,
    pub camera_cuts: Vec<CameraCut>,
    pub look_keyframes: Vec<LookKeyframe>,
    /// Picture settings. The renderer and its quality in here are those of the export.
    pub look: LookSettings,
    #[serde(default)]
    pub preview: PreviewSettings,
    #[serde(default)]
    pub visibility: SceneVisibility,
    /// Terrain distances and detail of the export.
    pub world: WorldRenderSettings,
    pub resource_packs: Vec<ResourcePackEntry>,
    pub export: ExportSettings,
    pub telemetry: RenderTelemetry,
    #[serde(default)]
    pub titles: Vec<Title>,
}

impl StageProject {
    /// Saves the complete Stage project (clips, trims, time-remap, cameras, cuts, looks,
    /// world budgets, resource packs, export settings) as pretty-printed `.stage.json`.
    pub fn save_to_file(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        let path = path.as_ref();
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        paths::write_atomic(path, json.as_bytes())
    }

    /// Loads a `.stage.json` project file from disk.
    pub fn load_from_file(path: impl AsRef<std::path::Path>) -> std::io::Result<Self> {
        #[derive(Deserialize)]
        struct Parts {
            preview: Option<serde::de::IgnoredAny>,
        }
        let data = std::fs::read_to_string(path)?;
        let invalid = |e| std::io::Error::new(std::io::ErrorKind::InvalidData, e);
        let mut project: Self = serde_json::from_str(&data).map_err(invalid)?;
        let parts: Parts = serde_json::from_str(&data).map_err(invalid)?;
        if parts.preview.is_none() {
            // Saved before the preview had its own settings.
            project.preview = PreviewSettings::like_export(&project.look, &project.world);
        }
        Ok(project)
    }

    /// Returns true if all clips in this project are synthetic demo placeholders.
    pub fn is_demo_project(&self) -> bool {
        self.saved_world.is_none()
            && self
                .clips
                .iter()
                .all(|c| c.source_kind == ClipSourceKind::Demo)
    }

    /// Creates a real Stage project from discovered or user-selected Flashback clips,
    /// centered around `spawn_pos` with ready-to-edit orbit/hero camera tracks.
    pub fn from_real_clips(
        name: String,
        mc_version: String,
        clips: Vec<FlashbackClipRef>,
        spawn_pos: Vec3,
    ) -> Self {
        let mut proj = Self::demo_citadel();
        proj.name = name;
        proj.mc_version = mc_version;
        proj.clips = clips;
        // The demo's other packs are samples that exist on nobody's disk.
        proj.resource_packs.retain(|pack| pack.is_vanilla);

        let total_secs = proj.total_replay_secs();
        let target = if total_secs <= 30.0 {
            total_secs.max(10.0)
        } else {
            60.0
        };
        proj.timeline.target_duration_secs = target;
        proj.timeline.playhead_secs = 0.0;
        proj.timeline.time_remap = vec![
            TimeRemapPoint {
                output_norm: 0.0,
                replay_norm: 0.0,
                easing: EasingKind::Linear,
            },
            TimeRemapPoint {
                output_norm: 1.0,
                replay_norm: 1.0,
                easing: EasingKind::Linear,
            },
        ];

        // Anchor default orbit track around actual replay spawn/world center
        let c = spawn_pos;
        let k1 = CameraKeyframe {
            id: "kf_101".into(),
            time_secs: 0.0,
            position: c + Vec3::new(-48.0, 34.0, 54.0),
            yaw_deg: 42.0,
            pitch_deg: -24.0,
            roll_deg: 0.0,
            fov_deg: 70.0,
            focal_length_mm: 35.0,
            focus_distance: 72.0,
            aperture_fstop: 4.0,
            easing: EasingKind::EaseInOut,
        };
        let k2 = CameraKeyframe {
            id: "kf_102".into(),
            time_secs: target * 0.5,
            position: c + Vec3::new(0.0, 46.0, 68.0),
            yaw_deg: 0.0,
            pitch_deg: -28.0,
            roll_deg: 0.0,
            fov_deg: 66.0,
            focal_length_mm: 35.0,
            focus_distance: 76.0,
            aperture_fstop: 3.5,
            easing: EasingKind::EaseInOut,
        };
        let k3 = CameraKeyframe {
            id: "kf_103".into(),
            time_secs: target,
            position: c + Vec3::new(56.0, 42.0, 46.0),
            yaw_deg: -48.0,
            pitch_deg: -24.0,
            roll_deg: 0.0,
            fov_deg: 62.0,
            focal_length_mm: 40.0,
            focus_distance: 72.0,
            aperture_fstop: 2.8,
            easing: EasingKind::EaseOut,
        };
        proj.camera_tracks = vec![CameraTrack {
            id: "cam_01".into(),
            name: "CAM-01 ORBIT".into(),
            color_slot: 0,
            visible: true,
            locked: false,
            interpolation: CameraInterpolation::CatmullRom,
            motion: CameraMotion::default(),
            follow: None,
            keyframes: vec![k1, k2, k3],
        }];
        proj.camera_cuts = vec![CameraCut {
            id: "cut_01".into(),
            track_id: "cam_01".into(),
            start_secs: 0.0,
            end_secs: target,
            label: "CAM-01 WIDE ORBIT".into(),
        }];
        proj.look_keyframes = vec![
            LookKeyframe {
                id: "lk_01".into(),
                time_secs: 0.0,
                label: "VIBRANT DAY".into(),
                preset: LookPresetKind::CinematicVibrant,
                time_of_day: 10.2,
                weather_rain: 0.0,
                look: None,
            },
            LookKeyframe {
                id: "lk_02".into(),
                time_secs: target,
                label: "GOLDEN HOUR".into(),
                preset: LookPresetKind::GoldenHourHdr,
                time_of_day: 17.4,
                weather_rain: 0.0,
                look: None,
            },
        ];
        proj
    }

    /// Total stitched replay duration across all enabled clips in Minecraft ticks.
    pub fn total_replay_ticks(&self) -> u64 {
        self.clips
            .iter()
            .filter(|c| c.enabled)
            .map(FlashbackClipRef::effective_ticks)
            .sum()
    }

    /// Total stitched replay duration in real-time seconds (at 20 TPS).
    pub fn total_replay_secs(&self) -> f64 {
        self.total_replay_ticks() as f64 / TICKS_PER_SECOND
    }

    /// Returns `(clip_index, local_tick_in_clip)` for a global stitched replay tick.
    pub fn locate_clip_at_tick(&self, replay_tick: f64) -> Option<(usize, f64)> {
        let mut cursor = 0.0_f64;
        for (idx, clip) in self.clips.iter().enumerate() {
            if !clip.enabled {
                continue;
            }
            let len = clip.effective_ticks() as f64;
            if replay_tick <= cursor + len || idx + 1 == self.clips.len() {
                return Some((idx, (replay_tick - cursor).clamp(0.0, len)));
            }
            cursor += len;
        }
        None
    }

    /// Rescale target video duration while preserving relative keyframe, cut, and playhead timing.
    pub fn set_target_duration(&mut self, new_duration_secs: f64) {
        let clamped = new_duration_secs.clamp(0.1, 86_400.0);
        let old = self.timeline.target_duration_secs.max(1e-6);
        let scale = clamped / old;
        self.timeline.target_duration_secs = clamped;
        self.timeline.playhead_secs = (self.timeline.playhead_secs * scale).clamp(0.0, clamped);
        for track in &mut self.camera_tracks {
            for kf in &mut track.keyframes {
                kf.time_secs = (kf.time_secs * scale).clamp(0.0, clamped);
            }
        }
        for cut in &mut self.camera_cuts {
            cut.start_secs = (cut.start_secs * scale).clamp(0.0, clamped);
            cut.end_secs = (cut.end_secs * scale).clamp(cut.start_secs, clamped);
        }
        for lk in &mut self.look_keyframes {
            lk.time_secs = (lk.time_secs * scale).clamp(0.0, clamped);
        }
        for title in &mut self.titles {
            title.start_secs = (title.start_secs * scale).clamp(0.0, clamped);
            title.end_secs = (title.end_secs * scale).clamp(title.start_secs, clamped);
        }
    }

    /// Evaluates which camera track is live at `time_secs` (using director cuts, falling back to track 0).
    pub fn active_camera_at(&self, time_secs: f64) -> Option<(&CameraTrack, EvaluatedCamera)> {
        let track = self
            .camera_cut_index_at(time_secs)
            .map(|index| &self.camera_cuts[index].track_id)
            .and_then(|id| {
                self.camera_tracks
                    .iter()
                    .find(|t| &t.id == id && !t.keyframes.is_empty())
            })
            .or_else(|| self.camera_tracks.iter().find(|t| !t.keyframes.is_empty()))?;
        Some((track, self.camera_shot(track, time_secs)?))
    }

    /// Evaluates interpolated time-of-day and weather from look keyframes if not manually overridden.
    pub fn evaluated_sky_at(&self, time_secs: f64) -> (f32, f32, LookPresetKind) {
        if self.look_keyframes.is_empty() {
            return (
                self.look.time_of_day,
                self.look.weather_rain,
                self.look.preset,
            );
        }
        let mut sorted: Vec<&LookKeyframe> = self.look_keyframes.iter().collect();
        sorted.sort_by(|a, b| a.time_secs.total_cmp(&b.time_secs));

        if time_secs <= sorted[0].time_secs {
            let k = sorted[0];
            return (k.time_of_day, k.weather_rain, k.preset);
        }
        let last = sorted[sorted.len() - 1];
        if time_secs >= last.time_secs {
            return (last.time_of_day, last.weather_rain, last.preset);
        }
        for pair in sorted.windows(2) {
            let a = pair[0];
            let b = pair[1];
            if time_secs >= a.time_secs && time_secs <= b.time_secs {
                let span = (b.time_secs - a.time_secs).max(1e-6);
                let t = ((time_secs - a.time_secs) / span).clamp(0.0, 1.0) as f32;
                let s = t * t * (3.0 - 2.0 * t);
                let hours = (b.time_of_day - a.time_of_day).rem_euclid(24.0);
                let tod = (a.time_of_day + hours * s).rem_euclid(24.0);
                let rain = a.weather_rain + (b.weather_rain - a.weather_rain) * s;
                let preset = if t < 0.5 { a.preset } else { b.preset };
                return (tod, rain, preset);
            }
        }
        (
            self.look.time_of_day,
            self.look.weather_rain,
            self.look.preset,
        )
    }

    /// The look between the two nearest cues that hold one.
    pub fn cue_look_at(&self, time_secs: f64) -> Option<CueLook> {
        let mut before: Option<(f64, CueLook)> = None;
        let mut after: Option<(f64, CueLook)> = None;
        for cue in &self.look_keyframes {
            let Some(look) = cue.look else { continue };
            let time = cue.time_secs;
            if time <= time_secs {
                if before.is_none_or(|(best, _)| time >= best) {
                    before = Some((time, look));
                }
            } else if after.is_none_or(|(best, _)| time < best) {
                after = Some((time, look));
            }
        }
        match (before, after) {
            (Some((start, a)), Some((end, b))) => {
                let t = ((time_secs - start) / (end - start).max(1e-6)) as f32;
                Some(a.blend(&b, t * t * (3.0 - 2.0 * t)))
            }
            (one, other) => one.or(other).map(|(_, look)| look),
        }
    }

    pub fn effective_look_at(&self, time: f64, replay_sky: Option<(f32, f32)>) -> LookSettings {
        let mut look = self.look.clone();
        let timeline_sky = || {
            let (clock, rain, _) = self.evaluated_sky_at(time);
            (clock, rain)
        };
        let (clock, rain) = match look.clock_source() {
            ClockSource::Manual => (look.time_of_day, look.weather_rain),
            ClockSource::Replay => replay_sky.unwrap_or_else(timeline_sky),
            ClockSource::Timeline => timeline_sky(),
        };
        if look.clock_source() != ClockSource::Manual
            && let Some(cue) = self.cue_look_at(time)
        {
            cue.apply(&mut look);
        }
        look.time_of_day = clock.rem_euclid(24.0);
        look.weather_rain = rain;
        look
    }

    pub fn capture_sky_cue(&mut self, clock: f32, rain: f32) -> usize {
        let time_secs = self.timeline.snap_time(self.timeline.playhead_secs);
        let tolerance = self.timeline.frame_duration() * 0.5;
        let time_of_day = clock.rem_euclid(24.0);
        let label = format!(
            "{:02}:{:02}",
            time_of_day.floor() as u32,
            (time_of_day.fract() * 60.0).floor() as u32
        );
        if let Some((index, key)) = self
            .look_keyframes
            .iter_mut()
            .enumerate()
            .find(|(_, key)| (key.time_secs - time_secs).abs() < tolerance)
        {
            key.time_of_day = time_of_day;
            key.weather_rain = rain;
            key.label = label;
            return index;
        }
        let number = (1..)
            .find(|n| {
                !self
                    .look_keyframes
                    .iter()
                    .any(|k| k.id == format!("sky_{n}"))
            })
            .unwrap();
        let index = self
            .look_keyframes
            .partition_point(|key| key.time_secs < time_secs);
        self.look_keyframes.insert(
            index,
            LookKeyframe {
                id: format!("sky_{number}"),
                time_secs,
                label,
                preset: self.look.preset,
                time_of_day,
                weather_rain: rain,
                look: None,
            },
        );
        index
    }

    /// Rich default studio project showcasing a multi-clip Citadel timelapse.
    pub fn demo_citadel() -> Self {
        let clips = vec![
            FlashbackClipRef {
                markers: Vec::new(),
                id: "clip_01".into(),
                name: "clip_01_foundation".into(),
                path: "replays/citadel/clip_01_foundation.zip".into(),
                mc_version: "1.21.4".into(),
                data_version: 4189,
                bot_name: "BuilderBot-01".into(),
                total_ticks: 48_000, // 40 min
                trim_in_ticks: 0,
                trim_out_ticks: 48_000,
                file_size_bytes: 184_520_000,
                chunk_count: 148,
                color_slot: 0,
                enabled: true,
                source_kind: ClipSourceKind::Demo,
            },
            FlashbackClipRef {
                markers: Vec::new(),
                id: "clip_02".into(),
                name: "clip_02_walls".into(),
                path: "replays/citadel/clip_02_walls.zip".into(),
                mc_version: "1.21.4".into(),
                data_version: 4189,
                bot_name: "MasonBot-02".into(),
                total_ticks: 72_000, // 60 min
                trim_in_ticks: 1_200,
                trim_out_ticks: 72_000,
                file_size_bytes: 296_110_000,
                chunk_count: 192,
                color_slot: 1,
                enabled: true,
                source_kind: ClipSourceKind::Demo,
            },
            FlashbackClipRef {
                markers: Vec::new(),
                id: "clip_03".into(),
                name: "clip_03_spires".into(),
                path: "replays/citadel/clip_03_spires.zip".into(),
                mc_version: "1.21.4".into(),
                data_version: 4189,
                bot_name: "ArchBot-03".into(),
                total_ticks: 64_800, // 54 min
                trim_in_ticks: 0,
                trim_out_ticks: 64_800,
                file_size_bytes: 248_900_000,
                chunk_count: 210,
                color_slot: 2,
                enabled: true,
                source_kind: ClipSourceKind::Demo,
            },
            FlashbackClipRef {
                markers: Vec::new(),
                id: "clip_04".into(),
                name: "clip_04_finishing".into(),
                path: "replays/citadel/clip_04_finishing.zip".into(),
                mc_version: "1.21.4".into(),
                data_version: 4189,
                bot_name: "DetailBot-04".into(),
                total_ticks: 36_000, // 30 min
                trim_in_ticks: 0,
                trim_out_ticks: 34_800,
                file_size_bytes: 142_300_000,
                chunk_count: 224,
                color_slot: 3,
                enabled: true,
                source_kind: ClipSourceKind::Demo,
            },
        ];

        let timeline = TimelineConfig {
            target_duration_secs: 90.0,
            playhead_secs: 24.18,
            fps: 60,
            looping: true,
            time_remap: vec![
                TimeRemapPoint {
                    output_norm: 0.0,
                    replay_norm: 0.0,
                    easing: EasingKind::EaseOut,
                },
                TimeRemapPoint {
                    output_norm: 0.18,
                    replay_norm: 0.12,
                    easing: EasingKind::EaseInOut,
                },
                TimeRemapPoint {
                    output_norm: 0.45,
                    replay_norm: 0.56,
                    easing: EasingKind::EaseInOut,
                },
                TimeRemapPoint {
                    output_norm: 0.72,
                    replay_norm: 0.86,
                    easing: EasingKind::EaseOut,
                },
                TimeRemapPoint {
                    output_norm: 1.0,
                    replay_norm: 1.0,
                    easing: EasingKind::Linear,
                },
            ],
        };

        let mut cam_orbit = CameraTrack {
            id: "cam_01".into(),
            name: "CAM-01 ORBIT".into(),
            color_slot: 0,
            visible: true,
            locked: false,
            interpolation: CameraInterpolation::CatmullRom,
            motion: CameraMotion::default(),
            follow: None,
            keyframes: vec![
                CameraKeyframe {
                    id: "kf_101".into(),
                    time_secs: 0.0,
                    position: Vec3::new(-145.0, 96.0, 165.0),
                    yaw_deg: -42.0,
                    pitch_deg: -16.0,
                    roll_deg: 0.0,
                    fov_deg: 70.0,
                    focal_length_mm: 35.0,
                    focus_distance: 185.0,
                    aperture_fstop: 4.0,
                    easing: EasingKind::EaseOut,
                },
                CameraKeyframe {
                    id: "kf_102".into(),
                    time_secs: 24.0,
                    position: Vec3::new(-42.0, 118.0, 192.0),
                    yaw_deg: -12.0,
                    pitch_deg: -21.0,
                    roll_deg: 0.0,
                    fov_deg: 68.0,
                    focal_length_mm: 35.0,
                    focus_distance: 168.0,
                    aperture_fstop: 3.5,
                    easing: EasingKind::EaseInOut,
                },
                CameraKeyframe {
                    id: "kf_103".into(),
                    time_secs: 54.0,
                    position: Vec3::new(128.0, 134.0, 148.0),
                    yaw_deg: 38.0,
                    pitch_deg: -24.0,
                    roll_deg: 1.2,
                    fov_deg: 62.0,
                    focal_length_mm: 40.0,
                    focus_distance: 155.0,
                    aperture_fstop: 2.8,
                    easing: EasingKind::EaseInOut,
                },
                CameraKeyframe {
                    id: "kf_104".into(),
                    time_secs: 90.0,
                    position: Vec3::new(182.0, 148.0, -36.0),
                    yaw_deg: 96.0,
                    pitch_deg: -19.0,
                    roll_deg: 0.0,
                    fov_deg: 58.0,
                    focal_length_mm: 50.0,
                    focus_distance: 170.0,
                    aperture_fstop: 2.8,
                    easing: EasingKind::EaseIn,
                },
            ],
        };

        let mut cam_hero = CameraTrack {
            id: "cam_02".into(),
            name: "CAM-02 HERO".into(),
            color_slot: 1,
            visible: true,
            locked: false,
            interpolation: CameraInterpolation::CubicBezier,
            motion: CameraMotion::default(),
            follow: None,
            keyframes: vec![
                CameraKeyframe {
                    id: "kf_201".into(),
                    time_secs: 30.0,
                    position: Vec3::new(18.0, 72.0, 112.0),
                    yaw_deg: 8.0,
                    pitch_deg: 6.0,
                    roll_deg: 0.0,
                    fov_deg: 50.0,
                    focal_length_mm: 50.0,
                    focus_distance: 108.0,
                    aperture_fstop: 2.0,
                    easing: EasingKind::EaseInOut,
                },
                CameraKeyframe {
                    id: "kf_202".into(),
                    time_secs: 60.0,
                    position: Vec3::new(36.0, 152.0, 96.0),
                    yaw_deg: 20.0,
                    pitch_deg: -14.0,
                    roll_deg: 0.0,
                    fov_deg: 52.0,
                    focal_length_mm: 50.0,
                    focus_distance: 94.0,
                    aperture_fstop: 2.2,
                    easing: EasingKind::EaseOut,
                },
            ],
        };

        let mut cam_detail = CameraTrack {
            id: "cam_03".into(),
            name: "CAM-03 SPIRE".into(),
            color_slot: 2,
            visible: true,
            locked: false,
            interpolation: CameraInterpolation::CatmullRom,
            motion: CameraMotion::default(),
            follow: None,
            keyframes: vec![
                CameraKeyframe {
                    id: "kf_301".into(),
                    time_secs: 60.0,
                    position: Vec3::new(-16.0, 178.0, 62.0),
                    yaw_deg: -14.0,
                    pitch_deg: -12.0,
                    roll_deg: 0.0,
                    fov_deg: 42.0,
                    focal_length_mm: 85.0,
                    focus_distance: 64.0,
                    aperture_fstop: 1.8,
                    easing: EasingKind::EaseInOut,
                },
                CameraKeyframe {
                    id: "kf_302".into(),
                    time_secs: 90.0,
                    position: Vec3::new(48.0, 196.0, 42.0),
                    yaw_deg: 46.0,
                    pitch_deg: -18.0,
                    roll_deg: 0.0,
                    fov_deg: 45.0,
                    focal_length_mm: 85.0,
                    focus_distance: 72.0,
                    aperture_fstop: 2.0,
                    easing: EasingKind::EaseOut,
                },
            ],
        };

        for (track, target, distance) in [
            (&mut cam_orbit, Vec3::new(0.0, 78.0, 0.0), 0.47),
            (&mut cam_hero, Vec3::new(0.0, 79.0, 0.0), 0.64),
            (&mut cam_detail, Vec3::new(0.0, 96.0, 0.0), 0.55),
        ] {
            for key in &mut track.keyframes {
                key.position = target + (key.position - target) * distance;
                let direction = (target - key.position).normalize();
                key.yaw_deg = direction.x.atan2(-direction.z).to_degrees();
                key.pitch_deg = direction.y.asin().to_degrees();
                key.focus_distance = key.position.distance(target);
            }
        }

        let camera_cuts = vec![
            CameraCut {
                id: "cut_01".into(),
                track_id: "cam_01".into(),
                start_secs: 0.0,
                end_secs: 34.0,
                label: "CAM-01 WIDE ORBIT".into(),
            },
            CameraCut {
                id: "cut_02".into(),
                track_id: "cam_02".into(),
                start_secs: 34.0,
                end_secs: 62.0,
                label: "CAM-02 HERO CRANE".into(),
            },
            CameraCut {
                id: "cut_03".into(),
                track_id: "cam_03".into(),
                start_secs: 62.0,
                end_secs: 78.0,
                label: "CAM-03 SPIRE MACRO".into(),
            },
            CameraCut {
                id: "cut_04".into(),
                track_id: "cam_01".into(),
                start_secs: 78.0,
                end_secs: 90.0,
                label: "CAM-01 FINALE".into(),
            },
        ];

        let look_keyframes = vec![
            LookKeyframe {
                id: "lk_01".into(),
                time_secs: 0.0,
                label: "DAWN MIST".into(),
                preset: LookPresetKind::GoldenHourHdr,
                time_of_day: 6.4,
                weather_rain: 0.0,
                look: None,
            },
            LookKeyframe {
                id: "lk_02".into(),
                time_secs: 28.0,
                label: "VIBRANT NOON".into(),
                preset: LookPresetKind::CinematicVibrant,
                time_of_day: 11.2,
                weather_rain: 0.0,
                look: None,
            },
            LookKeyframe {
                id: "lk_03".into(),
                time_secs: 60.0,
                label: "GOLDEN SUNSET".into(),
                preset: LookPresetKind::GoldenHourHdr,
                time_of_day: 17.8,
                weather_rain: 0.0,
                look: None,
            },
            LookKeyframe {
                id: "lk_04".into(),
                time_secs: 82.0,
                label: "NEON TWILIGHT".into(),
                preset: LookPresetKind::NeonNight,
                time_of_day: 20.6,
                weather_rain: 0.15,
                look: None,
            },
        ];

        let look = LookSettings::from_preset(LookPresetKind::CinematicVibrant);

        let world = WorldRenderSettings::default();

        let resource_packs = vec![
            ResourcePackEntry {
                id: "pack_pbr_01".into(),
                name: "Patrix 32x Architecture".into(),
                filename: "Patrix_1.21.4_32x_LabPBR.zip".into(),
                mc_version: "1.21.4".into(),
                enabled: true,
                is_vanilla: false,
                lab_pbr: true,
                resolution_px: 32,
                size_mb: 86.4,
            },
            ResourcePackEntry {
                id: "pack_pbr_02".into(),
                name: "AVPBR Foliage & Stone".into(),
                filename: "AVPBR_R1.6_1.21.4.zip".into(),
                mc_version: "1.21.4".into(),
                enabled: true,
                is_vanilla: false,
                lab_pbr: true,
                resolution_px: 16,
                size_mb: 42.1,
            },
            ResourcePackEntry {
                id: "pack_ctm_03".into(),
                name: "Connected Glass & Timber".into(),
                filename: "StageCTM_1.21.4.zip".into(),
                mc_version: "1.21.4".into(),
                enabled: false,
                is_vanilla: false,
                lab_pbr: false,
                resolution_px: 16,
                size_mb: 11.8,
            },
            ResourcePackEntry {
                id: "pack_vanilla".into(),
                name: "Vanilla 1.21.4 Assets".into(),
                filename: "minecraft-1.21.4-client.jar".into(),
                mc_version: "1.21.4".into(),
                enabled: true,
                is_vanilla: true,
                lab_pbr: false,
                resolution_px: 16,
                size_mb: 24.6,
            },
        ];

        let export = ExportSettings {
            resolution: ResolutionPreset::Uhd4k,
            custom_width: 3840,
            custom_height: 2160,
            fps: 60,
            codec: VideoCodec::Hevc,
            backend: EncodeBackend::Auto,
            hdr_mode: HdrMode::Hdr10Pq,
            crf_or_cq: 18,
            bitrate_mbps: 65,
            audio_enabled: false,
            output_path: r"F:\Renders\Citadel_MegaBuild_4K60_HDR10.mp4".into(),
            samples: default_export_samples(),
            shutter_degrees: 0.0,
            depth_pass: false,
            mask_pass: false,
        };

        let telemetry = RenderTelemetry {
            fps: 144.0,
            frame_time_ms: 6.9,
            chunks_full: 48,
            chunks_lod: 144,
            vram_used_mb: 5_420,
            vram_budget_mb: 12_288,
            ram_used_mb: 6_840,
            ram_budget_mb: 16_384,
            active_workers: 12,
        };

        Self {
            titles: Vec::new(),
            name: "Citadel Mega-Build Timelapse".into(),
            mc_version: "1.21.4".into(),
            clips,
            saved_world: None,
            timeline,
            camera_tracks: vec![cam_orbit, cam_hero, cam_detail],
            camera_cuts,
            look_keyframes,
            preview: PreviewSettings::like_export(&look, &world),
            look,
            visibility: SceneVisibility::default(),
            world,
            resource_packs,
            export,
            telemetry,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlashbackClipRef {
    pub id: String,
    pub name: String,
    pub path: String,
    pub mc_version: String,
    pub data_version: u32,
    pub bot_name: String,
    pub total_ticks: u64,
    pub trim_in_ticks: u64,
    pub trim_out_ticks: u64,
    pub file_size_bytes: u64,
    pub chunk_count: u32,
    pub color_slot: u8,
    pub enabled: bool,
    #[serde(default)]
    pub source_kind: ClipSourceKind,
    /// Moments that were marked while recording.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub markers: Vec<ClipMarker>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipMarker {
    /// Counted from the start of the untrimmed recording.
    pub tick: u64,
    #[serde(default)]
    pub label: String,
    pub color: [u8; 3],
}

impl FlashbackClipRef {
    pub fn effective_ticks(&self) -> u64 {
        let end = self.trim_out_ticks.min(self.total_ticks);
        end.saturating_sub(self.trim_in_ticks.min(end))
    }

    pub fn duration_secs(&self) -> f64 {
        self.effective_ticks() as f64 / TICKS_PER_SECOND
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimelineConfig {
    pub target_duration_secs: f64,
    pub playhead_secs: f64,
    pub fps: u32,
    pub looping: bool,
    pub time_remap: Vec<TimeRemapPoint>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TimeRemapPoint {
    /// Normalized output timeline position in `0.0..=1.0`.
    pub output_norm: f64,
    /// Normalized stitched replay progress in `0.0..=1.0`.
    pub replay_norm: f64,
    pub easing: EasingKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraTrack {
    pub id: String,
    pub name: String,
    pub color_slot: u8,
    pub visible: bool,
    pub locked: bool,
    pub interpolation: CameraInterpolation,
    #[serde(default)]
    pub motion: CameraMotion,
    /// The player that carries this camera along.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow: Option<CameraFollow>,
    pub keyframes: Vec<CameraKeyframe>,
}

/// Movement on top of the keyframes of a camera.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CameraMotion {
    /// Handheld shake, from 0 (off) to 1 (strong) and beyond.
    pub shake: f32,
    /// How quickly the shake moves. 1 is a calm hand.
    pub shake_speed: f32,
    /// Point in the world that the camera keeps in the middle.
    pub look_at: Option<Vec3>,
}

impl Default for CameraMotion {
    fn default() -> Self {
        Self {
            shake: 0.0,
            shake_speed: 1.0,
            look_at: None,
        }
    }
}

impl CameraMotion {
    pub fn is_still(&self) -> bool {
        self.shake <= 0.0 && self.look_at.is_none()
    }

    fn apply(&self, camera: &mut EvaluatedCamera, time_secs: f64) {
        if let Some(point) = self.look_at {
            camera.aim(point - camera.position);
        }
        if self.shake > 0.0 {
            let time = time_secs * f64::from(self.shake_speed.max(0.0));
            // Slow sway with a little tremor. The rates have no common period.
            let wave = |seed: f64| {
                let slow = (time * 2.1 + seed * 7.3).sin() + (time * 3.7 + seed * 3.1).sin() * 0.6;
                let fast = (time * 9.3 + seed * 5.9).sin() * 0.22;
                (slow + fast) as f32 * self.shake
            };
            camera.yaw_deg += wave(1.0) * 0.7;
            camera.pitch_deg += wave(2.0) * 0.6;
            camera.roll_deg += wave(3.0) * 0.4;
            camera.position += Vec3::new(wave(4.0), wave(5.0), wave(6.0)) * 0.03;
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraKeyframe {
    pub id: String,
    pub time_secs: f64,
    pub position: Vec3,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub fov_deg: f32,
    pub focal_length_mm: f32,
    pub focus_distance: f32,
    pub aperture_fstop: f32,
    pub easing: EasingKind,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvaluatedCamera {
    pub position: Vec3,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub fov_deg: f32,
    pub focal_length_mm: f32,
    pub focus_distance: f32,
    pub aperture_fstop: f32,
}

impl Default for EvaluatedCamera {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            fov_deg: 68.0,
            focal_length_mm: 35.0,
            focus_distance: 120.0,
            aperture_fstop: 2.8,
        }
    }
}

impl From<&CameraKeyframe> for EvaluatedCamera {
    fn from(k: &CameraKeyframe) -> Self {
        Self {
            position: k.position,
            yaw_deg: k.yaw_deg,
            pitch_deg: k.pitch_deg,
            roll_deg: k.roll_deg,
            fov_deg: k.fov_deg,
            focal_length_mm: k.focal_length_mm,
            focus_distance: k.focus_distance,
            aperture_fstop: k.aperture_fstop,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraCut {
    pub id: String,
    pub track_id: String,
    pub start_secs: f64,
    pub end_secs: f64,
    pub label: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CameraInterpolation {
    Linear,
    CatmullRom,
    CubicBezier,
}

impl CameraInterpolation {
    pub const ALL: [Self; 3] = [Self::Linear, Self::CatmullRom, Self::CubicBezier];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::CatmullRom => "Smooth",
            Self::CubicBezier => "Bezier",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EasingKind {
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
    Hold,
}

impl EasingKind {
    pub const ALL: [Self; 5] = [
        Self::Linear,
        Self::EaseIn,
        Self::EaseOut,
        Self::EaseInOut,
        Self::Hold,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::EaseIn => "Ease in",
            Self::EaseOut => "Ease out",
            Self::EaseInOut => "Ease both",
            Self::Hold => "Hold",
        }
    }

    pub fn apply(self, t: f64) -> f64 {
        let u = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => u,
            Self::EaseIn => u * u * u,
            Self::EaseOut => {
                let inv = 1.0 - u;
                1.0 - inv * inv * inv
            }
            Self::EaseInOut => u * u * (3.0 - 2.0 * u),
            Self::Hold => {
                if u >= 1.0 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LookPresetKind {
    CinematicVibrant,
    GoldenHourHdr,
    NoonArchitect,
    MoodyOvercast,
    NeonNight,
    Custom,
}

impl LookPresetKind {
    pub const PRESETS: [Self; 5] = [
        Self::CinematicVibrant,
        Self::GoldenHourHdr,
        Self::NoonArchitect,
        Self::MoodyOvercast,
        Self::NeonNight,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::CinematicVibrant => "Cinematic vibrant",
            Self::GoldenHourHdr => "Golden hour HDR",
            Self::NoonArchitect => "Noon architect",
            Self::MoodyOvercast => "Moody overcast",
            Self::NeonNight => "Neon night",
            Self::Custom => "Custom",
        }
    }

    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::CinematicVibrant => "Punchy AgX · Azure Sky · Crisp Bounce",
            Self::GoldenHourHdr => "Low Amber Sun · 1000-Nit Rim Glow",
            Self::NoonArchitect => "High Neutral Key · Clean Form Read",
            Self::MoodyOvercast => "Soft Volumetric Fog · Wet Stone",
            Self::NeonNight => "Emissive Lanterns · Deep Indigo Sky",
            Self::Custom => "User Tuned Look Profile",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LookKeyframe {
    pub id: String,
    pub time_secs: f64,
    pub label: String,
    pub preset: LookPresetKind,
    pub time_of_day: f32,
    pub weather_rain: f32,
    /// Color, clouds and sky at this cue. Cues without it only change the time and the rain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look: Option<CueLook>,
}

/// The part of a look that sky cues can animate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CueLook {
    pub exposure_ev: f32,
    pub vibrance: f32,
    pub saturation: f32,
    pub contrast: f32,
    pub cloud_coverage: f32,
    pub cloud_density: f32,
    pub fog_density: f32,
    #[serde(default)]
    pub god_rays: f32,
    pub bloom_intensity: f32,
    #[serde(default)]
    pub sky: SkySettings,
}

impl CueLook {
    pub fn of(look: &LookSettings) -> Self {
        Self {
            exposure_ev: look.exposure_ev,
            vibrance: look.vibrance,
            saturation: look.saturation,
            contrast: look.contrast,
            cloud_coverage: look.cloud_coverage,
            cloud_density: look.cloud_density,
            fog_density: look.fog_density,
            god_rays: look.god_rays,
            bloom_intensity: look.bloom_intensity,
            sky: look.sky,
        }
    }

    pub fn apply(&self, look: &mut LookSettings) {
        look.exposure_ev = self.exposure_ev;
        look.vibrance = self.vibrance;
        look.saturation = self.saturation;
        look.contrast = self.contrast;
        look.cloud_coverage = self.cloud_coverage;
        look.cloud_density = self.cloud_density;
        look.fog_density = self.fog_density;
        look.god_rays = self.god_rays;
        look.bloom_intensity = self.bloom_intensity;
        look.sky = self.sky;
    }

    fn blend(&self, next: &Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Self {
            exposure_ev: mix(self.exposure_ev, next.exposure_ev),
            vibrance: mix(self.vibrance, next.vibrance),
            saturation: mix(self.saturation, next.saturation),
            contrast: mix(self.contrast, next.contrast),
            cloud_coverage: mix(self.cloud_coverage, next.cloud_coverage),
            cloud_density: mix(self.cloud_density, next.cloud_density),
            fog_density: mix(self.fog_density, next.fog_density),
            god_rays: mix(self.god_rays, next.god_rays),
            bloom_intensity: mix(self.bloom_intensity, next.bloom_intensity),
            sky: self.sky.blend(&next.sky, t),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum VisualStyle {
    #[default]
    Vibrant,
    Vanilla,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClockSource {
    Replay,
    Timeline,
    Manual,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct LensEffects {
    pub streaks: f32,
    pub streak_angle_deg: f32,
    pub flares: f32,
    pub vignette: f32,
    pub chromatic_aberration: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneVisibility {
    pub players: bool,
    pub mobs: bool,
    pub other_entities: bool,
    /// Names above the heads of players.
    pub player_names: bool,
    /// Names of mobs that somebody gave one.
    pub mob_names: bool,
    /// Names further away than this many blocks are hidden.
    pub name_distance: f32,
}

impl Default for SceneVisibility {
    fn default() -> Self {
        Self {
            players: true,
            mobs: true,
            other_entities: true,
            player_names: false,
            mob_names: false,
            name_distance: 64.0,
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SceneLight {
    #[default]
    Other,
    Torch,
    SoulTorch,
    Lantern,
    SoulLantern,
    SeaLantern,
    Glowstone,
    RedstoneLamp,
    Froglight,
    Shroomlight,
    EndRod,
    Fire,
}

impl SceneLight {
    pub const ALL: [(Self, &'static str); 12] = [
        (Self::Torch, "Torches"),
        (Self::SoulTorch, "Soul torches"),
        (Self::Lantern, "Lanterns"),
        (Self::SoulLantern, "Soul lanterns"),
        (Self::SeaLantern, "Sea lanterns"),
        (Self::Glowstone, "Glowstone"),
        (Self::RedstoneLamp, "Redstone lamps"),
        (Self::Froglight, "Froglights"),
        (Self::Shroomlight, "Shroomlights"),
        (Self::EndRod, "End rods"),
        (Self::Fire, "Fire and lava"),
        (Self::Other, "Other lights"),
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneLightMix {
    pub strength: [f32; 12],
}

impl Default for SceneLightMix {
    fn default() -> Self {
        Self {
            strength: [1.0; 12],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LookSettings {
    #[serde(default)]
    pub renderer: RenderMode,
    #[serde(default)]
    pub path_tracer: PathTracerSettings,
    #[serde(default)]
    pub lights: SceneLightMix,
    #[serde(default)]
    pub style: VisualStyle,
    #[serde(default)]
    pub clock: Option<ClockSource>,
    #[serde(default)]
    pub custom_sun: bool,
    #[serde(default)]
    pub lens: LensEffects,
    pub preset: LookPresetKind,
    pub hdr_mode: HdrMode,
    pub peak_nits: f32,
    pub exposure_ev: f32,
    pub vibrance: f32,
    pub saturation: f32,
    pub contrast: f32,
    pub sun_elevation_deg: f32,
    pub sun_azimuth_deg: f32,
    pub override_time_of_day: bool,
    pub time_of_day: f32,
    pub cloud_coverage: f32,
    pub cloud_density: f32,
    pub fog_density: f32,
    #[serde(default)]
    pub god_rays: f32,
    pub water_reflection: f32,
    pub water_caustics: f32,
    pub bloom_intensity: f32,
    pub tonemapper: TonemapperKind,
    pub weather_rain: f32,
    #[serde(default)]
    pub weather: WeatherSettings,
    #[serde(default)]
    pub waves: WaveSettings,
    #[serde(default)]
    pub wind: WindSettings,
    #[serde(default)]
    pub particles: ParticleSettings,
    #[serde(default)]
    pub sky: SkySettings,
    #[serde(default)]
    pub lut: LutSettings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum WeatherKind {
    #[default]
    Clear,
    Rain,
    Storm,
    Snow,
}

impl WeatherKind {
    pub const ALL: [Self; 4] = [Self::Clear, Self::Rain, Self::Storm, Self::Snow];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Clear => "Clear",
            Self::Rain => "Rain",
            Self::Storm => "Storm",
            Self::Snow => "Snow",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WeatherSettings {
    pub kind: WeatherKind,
    pub intensity: f32,
    pub wetness: f32,
    pub puddle_coverage: f32,
}

impl Default for WeatherSettings {
    fn default() -> Self {
        Self {
            kind: WeatherKind::Clear,
            intensity: 0.0,
            wetness: 0.0,
            puddle_coverage: 0.35,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WaveSettings {
    pub height: f32,
    pub choppiness: f32,
    pub speed: f32,
}

impl Default for WaveSettings {
    fn default() -> Self {
        Self {
            height: 0.35,
            choppiness: 0.6,
            speed: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WindSettings {
    pub strength: f32,
    pub direction_deg: f32,
    pub gustiness: f32,
}

impl Default for WindSettings {
    fn default() -> Self {
        Self {
            strength: 0.35,
            direction_deg: 35.0,
            gustiness: 0.4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ParticleSettings {
    pub enabled: bool,
    pub density: f32,
    pub max_particles: u32,
    pub rain: f32,
    pub snow: f32,
    pub embers: f32,
    pub fireflies: f32,
    pub dust: f32,
    pub leaves: f32,
    pub splashes: f32,
}

impl Default for ParticleSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            density: 1.0,
            max_particles: 25_000,
            rain: 1.0,
            snow: 1.0,
            embers: 0.6,
            fireflies: 0.5,
            dust: 0.45,
            leaves: 0.4,
            splashes: 0.8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum RenderMode {
    #[default]
    Raster,
    RayTracing,
    PathTracing,
}

impl RenderMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Raster => "Raster",
            Self::RayTracing => "Ray tracing",
            Self::PathTracing => "Path tracing",
        }
    }
}

/// Cycles-style controls for the OptiX/CUDA path tracer viewport & export.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PathTracerSettings {
    /// Enable OptiX AI denoising during interactive movement (and on single-pass frames).
    pub denoiser: bool,
    /// Trace at half resolution and 2× AI-upscale while moving the camera.
    pub upscale_2x: bool,
    /// Maximum ray bounce depth (1..=8).
    pub max_bounces: u32,
    /// Samples per progressive accumulation pass (1..=16).
    pub spp_per_pass: u32,
    /// Total target samples when the camera is stationary (like Blender Cycles).
    pub max_samples: u32,
    /// Also keep the AI denoiser active on the final converged frame.
    pub denoise_still: bool,
    /// Enable physically-based thin-lens depth of field.
    pub dof_enabled: bool,
    /// Lens aperture f-stop controlling bokeh radius.
    pub dof_f_stop: f32,
    /// Focus plane distance in world blocks.
    pub dof_focal_distance: f32,
    /// Aperture diaphragm blade count (0/circle or polygon blades).
    pub dof_aperture_blades: u32,
    /// Take aperture and focus from the camera's keyframes. Projects from before this setting
    /// keep the fixed values above.
    #[serde(default)]
    pub dof_from_camera: bool,
    /// Stop tracing converged pixels adaptively.
    pub adaptive_sampling: bool,
    /// Relative noise threshold for adaptive sampling convergence.
    pub adaptive_threshold: f32,
    /// HDR bloom intensity applied in post-processing.
    pub bloom_intensity: f32,
    /// Linear luminance threshold above which bloom contributes.
    pub bloom_threshold: f32,
    /// Underwater/refractive caustics strength multiplier.
    pub caustics_strength: f32,
    /// Ray-marching step count for volumetric fog/god rays.
    pub volumetric_fog_steps: u32,
    /// Motion blur shutter fraction (0.0..=1.0).
    pub motion_blur_shutter: f32,
}

impl Default for PathTracerSettings {
    fn default() -> Self {
        Self {
            denoiser: true,
            upscale_2x: true,
            max_bounces: 4,
            spp_per_pass: 2,
            max_samples: 64,
            denoise_still: false,
            dof_enabled: false,
            dof_f_stop: 2.8,
            dof_focal_distance: 18.0,
            dof_aperture_blades: 6,
            dof_from_camera: true,
            adaptive_sampling: true,
            adaptive_threshold: 0.015,
            bloom_intensity: 0.25,
            bloom_threshold: 1.2,
            caustics_strength: 0.75,
            volumetric_fog_steps: 6,
            motion_blur_shutter: 0.5,
        }
    }
}

impl PathTracerSettings {
    /// Radius of the lens opening in blocks, or `None` when everything is in focus.
    pub fn lens_radius(&self) -> Option<f32> {
        (self.dof_enabled && self.dof_f_stop > 0.1 && self.dof_focal_distance > 0.1)
            .then(|| (0.35 / self.dof_f_stop.max(0.25)).min(0.65))
    }
}

impl LookSettings {
    /// Focuses like `camera` does, unless the project uses one fixed focus.
    pub fn focus_with(&mut self, camera: Option<&EvaluatedCamera>) {
        if let Some(camera) = camera.filter(|_| self.path_tracer.dof_from_camera) {
            self.path_tracer.dof_focal_distance = camera.focus_distance;
            self.path_tracer.dof_f_stop = camera.aperture_fstop;
        }
    }

    pub fn clock_source(&self) -> ClockSource {
        self.clock.unwrap_or(if self.override_time_of_day {
            ClockSource::Manual
        } else {
            ClockSource::Replay
        })
    }

    pub fn from_preset(preset: LookPresetKind) -> Self {
        match preset {
            LookPresetKind::CinematicVibrant => Self {
                lut: LutSettings::default(),
                style: VisualStyle::Vibrant,
                lights: SceneLightMix::default(),
                renderer: RenderMode::default(),
                path_tracer: PathTracerSettings::default(),
                clock: None,
                custom_sun: false,
                lens: LensEffects::default(),
                preset,
                hdr_mode: HdrMode::Hdr10Pq,
                peak_nits: 1000.0,
                exposure_ev: 0.25,
                vibrance: 1.32,
                saturation: 1.12,
                contrast: 1.08,
                sun_elevation_deg: 34.0,
                sun_azimuth_deg: 138.0,
                override_time_of_day: true,
                time_of_day: 9.8,
                cloud_coverage: 0.44,
                cloud_density: 0.72,
                fog_density: 0.24,
                god_rays: 0.35,
                water_reflection: 0.88,
                water_caustics: 0.65,
                bloom_intensity: 0.36,
                tonemapper: TonemapperKind::AgxPunchy,
                weather_rain: 0.0,
                weather: WeatherSettings::default(),
                waves: WaveSettings::default(),
                wind: WindSettings::default(),
                particles: ParticleSettings::default(),
                sky: SkySettings::default(),
            },
            LookPresetKind::GoldenHourHdr => Self {
                lut: LutSettings::default(),
                style: VisualStyle::Vibrant,
                lights: SceneLightMix::default(),
                renderer: RenderMode::default(),
                path_tracer: PathTracerSettings::default(),
                clock: None,
                custom_sun: false,
                lens: LensEffects::default(),
                preset,
                hdr_mode: HdrMode::Hdr10Pq,
                peak_nits: 1200.0,
                exposure_ev: 0.35,
                vibrance: 1.42,
                saturation: 1.18,
                contrast: 1.12,
                sun_elevation_deg: 11.5,
                sun_azimuth_deg: 248.0,
                override_time_of_day: true,
                time_of_day: 17.6,
                cloud_coverage: 0.52,
                cloud_density: 0.80,
                fog_density: 0.36,
                god_rays: 0.65,
                water_reflection: 0.94,
                water_caustics: 0.55,
                bloom_intensity: 0.54,
                tonemapper: TonemapperKind::AgxPunchy,
                weather_rain: 0.0,
                weather: WeatherSettings::default(),
                waves: WaveSettings::default(),
                wind: WindSettings::default(),
                particles: ParticleSettings::default(),
                sky: SkySettings::default(),
            },
            LookPresetKind::NoonArchitect => Self {
                lut: LutSettings::default(),
                style: VisualStyle::Vibrant,
                lights: SceneLightMix::default(),
                renderer: RenderMode::default(),
                path_tracer: PathTracerSettings::default(),
                clock: None,
                custom_sun: false,
                lens: LensEffects::default(),
                preset,
                hdr_mode: HdrMode::SdrRec709,
                peak_nits: 400.0,
                exposure_ev: 0.0,
                vibrance: 1.08,
                saturation: 1.02,
                contrast: 1.04,
                sun_elevation_deg: 64.0,
                sun_azimuth_deg: 165.0,
                override_time_of_day: true,
                time_of_day: 12.5,
                cloud_coverage: 0.26,
                cloud_density: 0.55,
                fog_density: 0.14,
                god_rays: 0.0,
                water_reflection: 0.76,
                water_caustics: 0.72,
                bloom_intensity: 0.18,
                tonemapper: TonemapperKind::KhronosPbrNeutral,
                weather_rain: 0.0,
                weather: WeatherSettings::default(),
                waves: WaveSettings::default(),
                wind: WindSettings::default(),
                particles: ParticleSettings::default(),
                sky: SkySettings::default(),
            },
            LookPresetKind::MoodyOvercast => Self {
                lut: LutSettings::default(),
                renderer: RenderMode::default(),
                path_tracer: PathTracerSettings::default(),
                style: VisualStyle::Vibrant,
                lights: SceneLightMix::default(),
                clock: None,
                custom_sun: false,
                lens: LensEffects::default(),
                preset,
                hdr_mode: HdrMode::Hlg,
                peak_nits: 800.0,
                exposure_ev: -0.15,
                vibrance: 0.92,
                saturation: 0.88,
                contrast: 1.15,
                sun_elevation_deg: 24.0,
                sun_azimuth_deg: 112.0,
                override_time_of_day: true,
                time_of_day: 15.2,
                cloud_coverage: 0.86,
                cloud_density: 0.92,
                fog_density: 0.58,
                god_rays: 0.20,
                water_reflection: 0.82,
                water_caustics: 0.25,
                bloom_intensity: 0.28,
                tonemapper: TonemapperKind::AcesFilmic,
                weather_rain: 0.35,
                weather: WeatherSettings::default(),
                waves: WaveSettings::default(),
                wind: WindSettings::default(),
                particles: ParticleSettings::default(),
                sky: SkySettings::default(),
            },
            LookPresetKind::NeonNight | LookPresetKind::Custom => Self {
                lut: LutSettings::default(),
                renderer: RenderMode::default(),
                path_tracer: PathTracerSettings::default(),
                style: VisualStyle::Vibrant,
                lights: SceneLightMix::default(),
                clock: None,
                custom_sun: false,
                lens: LensEffects::default(),
                preset: LookPresetKind::NeonNight,
                hdr_mode: HdrMode::Hdr10Pq,
                peak_nits: 1400.0,
                exposure_ev: 0.45,
                vibrance: 1.48,
                saturation: 1.24,
                contrast: 1.18,
                sun_elevation_deg: -18.0,
                sun_azimuth_deg: 292.0,
                override_time_of_day: true,
                time_of_day: 21.8,
                cloud_coverage: 0.38,
                cloud_density: 0.64,
                fog_density: 0.42,
                god_rays: 0.0,
                water_reflection: 0.96,
                water_caustics: 0.40,
                bloom_intensity: 0.68,
                tonemapper: TonemapperKind::AgxPunchy,
                weather_rain: 0.1,
                weather: WeatherSettings::default(),
                waves: WaveSettings::default(),
                wind: WindSettings::default(),
                particles: ParticleSettings::default(),
                sky: SkySettings::default(),
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HdrMode {
    SdrRec709,
    Hdr10Pq,
    Hlg,
}

impl HdrMode {
    pub const ALL: [Self; 3] = [Self::SdrRec709, Self::Hdr10Pq, Self::Hlg];

    pub const fn short_badge(self) -> &'static str {
        match self {
            Self::SdrRec709 => "SDR REC.709",
            Self::Hdr10Pq => "HDR 10-BIT PQ",
            Self::Hlg => "HDR10 HLG",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::SdrRec709 => "SDR Rec.709 (8-bit)",
            Self::Hdr10Pq => "HDR10 PQ (ST.2084)",
            Self::Hlg => "HLG (Rec.2100)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TonemapperKind {
    AgxPunchy,
    AcesFilmic,
    KhronosPbrNeutral,
    ReinhardExtended,
    AgX,
}

impl TonemapperKind {
    pub const ALL: [Self; 5] = [
        Self::AgxPunchy,
        Self::AgX,
        Self::AcesFilmic,
        Self::KhronosPbrNeutral,
        Self::ReinhardExtended,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::AgxPunchy => "AgX Punchy",
            Self::AgX => "AgX",
            Self::AcesFilmic => "ACES Filmic",
            Self::KhronosPbrNeutral => "Khronos PBR Neutral",
            Self::ReinhardExtended => "Reinhard Ext",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldRenderSettings {
    pub render_distance_chunks: u32,
    pub near_detail_chunks: u32,
    pub keep_unloaded_chunks: bool,
    pub distant_horizons_lods: bool,
    pub lod_quality: u8,
    pub vram_budget_mb: u32,
    pub ram_budget_mb: u32,
    /// Not used. Stage sizes its thread pool to the machine.
    pub worker_threads: u32,
    /// Texels along one side of each shadow cascade.
    pub shadow_resolution: u32,
    /// Not used. `ExportSettings::samples` sets the anti-aliasing of exports.
    pub msaa_samples: u8,
}

impl Default for WorldRenderSettings {
    fn default() -> Self {
        Self {
            render_distance_chunks: 128,
            near_detail_chunks: 32,
            keep_unloaded_chunks: true,
            distant_horizons_lods: true,
            lod_quality: 3,
            vram_budget_mb: 12_288,
            ram_budget_mb: 16_384,
            worker_threads: 12,
            shadow_resolution: 4096,
            msaa_samples: 4,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResourcePackEntry {
    pub id: String,
    pub name: String,
    pub filename: String,
    pub mc_version: String,
    pub enabled: bool,
    pub is_vanilla: bool,
    pub lab_pbr: bool,
    pub resolution_px: u32,
    pub size_mb: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportSettings {
    pub resolution: ResolutionPreset,
    pub custom_width: u32,
    pub custom_height: u32,
    pub fps: u32,
    pub codec: VideoCodec,
    pub backend: EncodeBackend,
    pub hdr_mode: HdrMode,
    pub crf_or_cq: u8,
    pub bitrate_mbps: u32,
    /// Not used yet. Kept so that saved projects keep the value.
    pub audio_enabled: bool,
    pub output_path: String,
    /// Anti-aliasing samples per pixel.
    #[serde(default = "default_export_samples")]
    pub samples: u32,
    /// How long the shutter stays open, where 360 is a whole frame. 0 turns motion blur off.
    #[serde(default)]
    pub shutter_degrees: f32,
    /// Adds the distance of every pixel to image sequences.
    #[serde(default)]
    pub depth_pass: bool,
    /// Adds masks of players and mobs to image sequences.
    #[serde(default)]
    pub mask_pass: bool,
}

const fn default_export_samples() -> u32 {
    8
}

impl ExportSettings {
    pub fn dimensions(&self) -> (u32, u32) {
        match self.resolution {
            ResolutionPreset::Fhd1080p => (1920, 1080),
            ResolutionPreset::Qhd1440p => (2560, 1440),
            ResolutionPreset::Uhd4k => (3840, 2160),
            ResolutionPreset::Vertical1080 => (1080, 1920),
            ResolutionPreset::Vertical4k => (2160, 3840),
            ResolutionPreset::Square1080 => (1080, 1080),
            ResolutionPreset::Custom => (self.custom_width.max(320), self.custom_height.max(180)),
        }
    }

    pub fn estimated_file_size_mb(&self, duration_secs: f64) -> f64 {
        if self.codec.is_image_sequence() {
            // Bytes per pixel, measured with a recording at 1080p. It hardly compresses.
            let (width, height) = self.dimensions();
            let exr = self.codec == VideoCodec::ExrSequence;
            let mut bytes = if exr { 3.3 } else { 4.4 };
            if self.depth_pass {
                bytes += if exr { 2.5 } else { 0.25 };
            }
            if self.mask_pass {
                bytes += 0.02;
            }
            let frames = duration_secs * f64::from(self.fps.max(1));
            return f64::from(width) * f64::from(height) * bytes * frames / 1e6;
        }
        let mbps = match self.codec {
            VideoCodec::ProRes422 => self.bitrate_mbps.max(180) as f64,
            VideoCodec::ProRes4444 => self.bitrate_mbps.max(330) as f64,
            _ => self.bitrate_mbps as f64,
        };
        (mbps * duration_secs) / 8.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VideoCodec {
    H264,
    Hevc,
    Av1,
    ProRes422,
    ProRes4444,
    /// 16-bit pictures, one file per frame.
    PngSequence,
    /// Linear light, one file per frame.
    ExrSequence,
}

impl VideoCodec {
    pub const ALL: [Self; 7] = [
        Self::H264,
        Self::Hevc,
        Self::Av1,
        Self::ProRes422,
        Self::ProRes4444,
        Self::PngSequence,
        Self::ExrSequence,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::H264 => "H.264 / AVC",
            Self::Hevc => "H.265 / HEVC 10-bit",
            Self::Av1 => "AV1 10-bit",
            Self::ProRes422 => "ProRes 422 HQ",
            Self::ProRes4444 => "ProRes 4444 XQ",
            Self::PngSequence => "PNG sequence",
            Self::ExrSequence => "EXR sequence",
        }
    }

    pub const fn extension(self) -> &'static str {
        match self {
            Self::ProRes422 | Self::ProRes4444 => "mov",
            Self::PngSequence => "png",
            Self::ExrSequence => "exr",
            _ => "mp4",
        }
    }

    pub const fn supports_hdr10(self) -> bool {
        !matches!(self, Self::H264 | Self::PngSequence | Self::ExrSequence)
    }

    /// Writes a folder with one file per frame, without FFmpeg.
    pub const fn is_image_sequence(self) -> bool {
        matches!(self, Self::PngSequence | Self::ExrSequence)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EncodeBackend {
    Auto,
    NvidiaNvenc,
    AppleVideoToolbox,
    Software,
}

impl EncodeBackend {
    pub const ALL: [Self; 4] = [
        Self::Auto,
        Self::NvidiaNvenc,
        Self::AppleVideoToolbox,
        Self::Software,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Automatic",
            Self::NvidiaNvenc => "NVIDIA NVENC",
            Self::AppleVideoToolbox => "Apple VideoToolbox",
            Self::Software => "Software (CPU)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResolutionPreset {
    Fhd1080p,
    Qhd1440p,
    Uhd4k,
    Vertical1080,
    Vertical4k,
    Square1080,
    Custom,
}

impl ResolutionPreset {
    pub const ALL: [Self; 7] = [
        Self::Fhd1080p,
        Self::Qhd1440p,
        Self::Uhd4k,
        Self::Vertical1080,
        Self::Vertical4k,
        Self::Square1080,
        Self::Custom,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Fhd1080p => "1080p FHD",
            Self::Qhd1440p => "1440p QHD",
            Self::Uhd4k => "4K UHD",
            Self::Vertical1080 => "Vertical 1080p (9:16)",
            Self::Vertical4k => "Vertical 4K (9:16)",
            Self::Square1080 => "Square 1080p (1:1)",
            Self::Custom => "Custom",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderTelemetry {
    pub fps: f32,
    pub frame_time_ms: f32,
    pub chunks_full: u32,
    pub chunks_lod: u32,
    pub vram_used_mb: u32,
    pub vram_budget_mb: u32,
    pub ram_used_mb: u32,
    pub ram_budget_mb: u32,
    pub active_workers: u32,
}

/// Evaluates the normalized time-remap curve `u in [0, 1] -> replay_norm in [0, 1]`.
pub fn eval_time_remap_norm(points: &[TimeRemapPoint], output_norm: f64) -> f64 {
    let u = output_norm.clamp(0.0, 1.0);
    if points.is_empty() {
        return u;
    }
    if points.len() == 1 {
        return points[0].replay_norm.clamp(0.0, 1.0);
    }

    let ordered = points.is_sorted_by(|a, b| a.output_norm <= b.output_norm);
    let mut sorted = std::borrow::Cow::Borrowed(points);
    if !ordered {
        sorted
            .to_mut()
            .sort_by(|a, b| a.output_norm.total_cmp(&b.output_norm));
    }

    if u <= sorted[0].output_norm {
        return sorted[0].replay_norm.clamp(0.0, 1.0);
    }
    let last = sorted[sorted.len() - 1];
    if u >= last.output_norm {
        return last.replay_norm.clamp(0.0, 1.0);
    }

    for pair in sorted.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if u >= a.output_norm && u <= b.output_norm {
            let span = (b.output_norm - a.output_norm).max(1e-9);
            let local_t = ((u - a.output_norm) / span).clamp(0.0, 1.0);
            let eased = a.easing.apply(local_t);
            let v = a.replay_norm + (b.replay_norm - a.replay_norm) * eased;
            return v.clamp(0.0, 1.0);
        }
    }

    u
}

/// Deterministic mapping from final output video time (seconds) to stitched replay tick.
pub fn output_time_to_replay_tick(
    output_secs: f64,
    timeline: &TimelineConfig,
    total_replay_ticks: u64,
) -> f64 {
    if total_replay_ticks == 0 || timeline.target_duration_secs <= 0.0 {
        return 0.0;
    }
    let u = (output_secs / timeline.target_duration_secs).clamp(0.0, 1.0);
    let replay_norm = eval_time_remap_norm(&timeline.time_remap, u);
    replay_norm * total_replay_ticks as f64
}

/// Average timelapse speed multiplier across the entire video (`replay_secs / output_secs`).
pub fn average_timelapse_speed(timeline: &TimelineConfig, total_replay_ticks: u64) -> f64 {
    if timeline.target_duration_secs <= 0.0 || total_replay_ticks == 0 {
        return 1.0;
    }
    (total_replay_ticks as f64 / TICKS_PER_SECOND) / timeline.target_duration_secs
}

/// Instantaneous effective timelapse speed multiplier at `output_secs` (via central difference).
pub fn effective_speed_multiplier(
    output_secs: f64,
    timeline: &TimelineConfig,
    total_replay_ticks: u64,
) -> f64 {
    let dur = timeline.target_duration_secs;
    if dur <= 0.0 || total_replay_ticks == 0 {
        return 0.0;
    }
    let eps = (dur * 0.002).clamp(1e-4, 0.05);
    let t0 = (output_secs - eps).max(0.0);
    let t1 = (output_secs + eps).min(dur);
    let dt = (t1 - t0).max(1e-6);
    let tick0 = output_time_to_replay_tick(t0, timeline, total_replay_ticks);
    let tick1 = output_time_to_replay_tick(t1, timeline, total_replay_ticks);
    let d_replay_secs = (tick1 - tick0) / TICKS_PER_SECOND;
    (d_replay_secs / dt).max(0.0)
}

fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn shortest_angle_delta_deg(from: f32, to: f32) -> f32 {
    let mut d = (to - from) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d
}

fn catmull_rom_vec3(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

fn cubic_bezier_vec3(p0: Vec3, c1: Vec3, c2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let u = 1.0 - t;
    let u2 = u * u;
    let t2 = t * t;
    p0 * (u2 * u) + c1 * (3.0 * u2 * t) + c2 * (3.0 * u * t2) + p3 * (t2 * t)
}

impl EvaluatedCamera {
    /// The point in the middle of the picture that is in focus.
    pub fn focus_point(&self) -> Vec3 {
        let (yaw, pitch) = (self.yaw_deg.to_radians(), self.pitch_deg.to_radians());
        let forward = Vec3::new(
            yaw.sin() * pitch.cos(),
            pitch.sin(),
            -yaw.cos() * pitch.cos(),
        );
        self.position + forward * self.focus_distance
    }
}

/// Evaluates the keyframes of a camera, without what it follows and without its motion.
pub fn evaluate_camera_track(track: &CameraTrack, time_secs: f64) -> Option<EvaluatedCamera> {
    if track.keyframes.is_empty() {
        return None;
    }
    let mut sorted: Vec<&CameraKeyframe> = track.keyframes.iter().collect();
    sorted.sort_by(|a, b| a.time_secs.total_cmp(&b.time_secs));

    if sorted.len() == 1 || time_secs <= sorted[0].time_secs {
        return Some(EvaluatedCamera::from(sorted[0]));
    }
    let last_idx = sorted.len() - 1;
    if time_secs >= sorted[last_idx].time_secs {
        return Some(EvaluatedCamera::from(sorted[last_idx]));
    }

    let mut seg_idx = 0usize;
    for i in 0..last_idx {
        if time_secs >= sorted[i].time_secs && time_secs <= sorted[i + 1].time_secs {
            seg_idx = i;
            break;
        }
    }

    let k1 = sorted[seg_idx];
    let k2 = sorted[seg_idx + 1];
    let span = (k2.time_secs - k1.time_secs).max(1e-9);
    let raw_t = ((time_secs - k1.time_secs) / span).clamp(0.0, 1.0);
    let eased_t = k1.easing.apply(raw_t) as f32;

    let k0 = sorted[seg_idx.saturating_sub(1)];
    let k3 = sorted[(seg_idx + 2).min(last_idx)];

    let position = match track.interpolation {
        CameraInterpolation::Linear => k1.position.lerp(k2.position, eased_t),
        CameraInterpolation::CatmullRom => {
            catmull_rom_vec3(k0.position, k1.position, k2.position, k3.position, eased_t)
        }
        CameraInterpolation::CubicBezier => {
            // Smooth auto-tangents derived from neighboring keyframes (Catmull-to-Bezier form).
            let c1 = k1.position + (k2.position - k0.position) / 6.0;
            let c2 = k2.position - (k3.position - k1.position) / 6.0;
            cubic_bezier_vec3(k1.position, c1, c2, k2.position, eased_t)
        }
    };

    let yaw_deg = k1.yaw_deg + shortest_angle_delta_deg(k1.yaw_deg, k2.yaw_deg) * eased_t;
    let pitch_deg = lerp_f32(k1.pitch_deg, k2.pitch_deg, eased_t);
    let roll_deg = lerp_f32(k1.roll_deg, k2.roll_deg, eased_t);
    let fov_deg = lerp_f32(k1.fov_deg, k2.fov_deg, eased_t);
    let focal_length_mm = lerp_f32(k1.focal_length_mm, k2.focal_length_mm, eased_t);
    let focus_distance = lerp_f32(k1.focus_distance, k2.focus_distance, eased_t);
    let aperture_fstop = lerp_f32(k1.aperture_fstop, k2.aperture_fstop, eased_t);

    Some(EvaluatedCamera {
        position,
        yaw_deg,
        pitch_deg,
        roll_deg,
        fov_deg,
        focal_length_mm,
        focus_distance,
        aperture_fstop,
    })
}

/// Formats seconds as `MM:SS.cc` (e.g., `00:24.18`).
pub fn format_timecode(secs: f64) -> String {
    let clamped = secs.max(0.0);
    let total_centis = (clamped * 100.0).round() as u64;
    let centis = total_centis % 100;
    let total_secs = total_centis / 100;
    let s = total_secs % 60;
    let m = total_secs / 60;
    format!("{m:02}:{s:02}.{centis:02}")
}

/// Formats Minecraft ticks as `HH:MM:SS` (at 20 TPS).
pub fn format_replay_hms(ticks: f64) -> String {
    let secs = (ticks.max(0.0) / TICKS_PER_SECOND).round() as u64;
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

/// Formats byte size nicely (`248.9 MB` / `1.24 GB`).
pub fn format_bytes(bytes: u64) -> String {
    const GB: f64 = 1_073_741_824.0;
    const MB: f64 = 1_048_576.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else {
        format!("{:.1} MB", b / MB)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_remap_is_monotonic_and_matches_endpoints() {
        let proj = StageProject::demo_citadel();
        let total = proj.total_replay_ticks();
        assert!(total > 100_000);

        let start = output_time_to_replay_tick(0.0, &proj.timeline, total);
        let end =
            output_time_to_replay_tick(proj.timeline.target_duration_secs, &proj.timeline, total);
        assert!((start - 0.0).abs() < 1e-6);
        assert!((end - total as f64).abs() < 1e-3);

        let mut prev = -1.0_f64;
        for step in 0..=100 {
            let t = proj.timeline.target_duration_secs * (step as f64 / 100.0);
            let tick = output_time_to_replay_tick(t, &proj.timeline, total);
            assert!(
                tick >= prev - 1e-6,
                "remap must be non-decreasing: prev={prev} cur={tick} at t={t}"
            );
            prev = tick;
        }
    }

    #[test]
    fn target_duration_rescale_updates_speed_proportionally() {
        let mut proj = StageProject::demo_citadel();
        let total = proj.total_replay_ticks();
        let speed_90 = average_timelapse_speed(&proj.timeline, total);
        let inst_90 = effective_speed_multiplier(30.0, &proj.timeline, total);
        assert!(inst_90 > 0.0);

        proj.set_target_duration(45.0);
        let speed_45 = average_timelapse_speed(&proj.timeline, total);
        assert!((speed_45 - speed_90 * 2.0).abs() < 1e-4);
        assert!((proj.timeline.playhead_secs - 12.09).abs() < 0.02);
    }

    #[test]
    fn catmull_rom_and_bezier_camera_eval_hit_keyframes_and_wrap_yaw() {
        let track = CameraTrack {
            id: "test".into(),
            name: "TEST".into(),
            color_slot: 0,
            visible: true,
            locked: false,
            interpolation: CameraInterpolation::CatmullRom,
            motion: CameraMotion::default(),
            follow: None,
            keyframes: vec![
                CameraKeyframe {
                    id: "a".into(),
                    time_secs: 0.0,
                    position: Vec3::new(0.0, 10.0, 0.0),
                    yaw_deg: 170.0,
                    pitch_deg: -10.0,
                    roll_deg: 0.0,
                    fov_deg: 70.0,
                    focal_length_mm: 35.0,
                    focus_distance: 100.0,
                    aperture_fstop: 4.0,
                    easing: EasingKind::Linear,
                },
                CameraKeyframe {
                    id: "b".into(),
                    time_secs: 10.0,
                    position: Vec3::new(100.0, 20.0, 50.0),
                    yaw_deg: -170.0,
                    pitch_deg: -20.0,
                    roll_deg: 0.0,
                    fov_deg: 50.0,
                    focal_length_mm: 50.0,
                    focus_distance: 80.0,
                    aperture_fstop: 2.8,
                    easing: EasingKind::Linear,
                },
                CameraKeyframe {
                    id: "c".into(),
                    time_secs: 20.0,
                    position: Vec3::new(200.0, 15.0, 0.0),
                    yaw_deg: -150.0,
                    pitch_deg: -15.0,
                    roll_deg: 0.0,
                    fov_deg: 60.0,
                    focal_length_mm: 40.0,
                    focus_distance: 90.0,
                    aperture_fstop: 2.8,
                    easing: EasingKind::Linear,
                },
            ],
        };

        let at_0 = evaluate_camera_track(&track, 0.0).unwrap();
        assert!((at_0.position - Vec3::new(0.0, 10.0, 0.0)).length() < 1e-4);

        let at_mid = evaluate_camera_track(&track, 5.0).unwrap();
        // Shortest path from +170 to -170 passes through +180
        assert!((at_mid.yaw_deg - 180.0).abs() < 1e-3);
        assert!((at_mid.fov_deg - 60.0).abs() < 1e-3);

        let at_10 = evaluate_camera_track(&track, 10.0).unwrap();
        assert!((at_10.position - Vec3::new(100.0, 20.0, 50.0)).length() < 1e-3);

        let mut bez = track.clone();
        bez.interpolation = CameraInterpolation::CubicBezier;
        let bez_mid = evaluate_camera_track(&bez, 5.0).unwrap();
        assert!(bez_mid.position.x > 0.0 && bez_mid.position.x < 100.0);
        assert!(bez_mid.position.z > 0.0);
    }

    #[test]
    fn project_json_roundtrip() {
        let mut proj = StageProject::demo_citadel();
        proj.look.renderer = RenderMode::RayTracing;
        let json = serde_json::to_string(&proj).expect("serialize");
        let parsed: StageProject = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed.name, proj.name);
        assert_eq!(parsed.clips.len(), 4);
        assert_eq!(parsed.camera_tracks.len(), 3);
        assert_eq!(parsed.resource_packs.len(), 4);
        assert_eq!(parsed.look.renderer, RenderMode::RayTracing);

        let mut older: serde_json::Value = serde_json::from_str(&json).unwrap();
        older["look"].as_object_mut().unwrap().remove("renderer");
        let older: StageProject = serde_json::from_value(older).unwrap();
        assert_eq!(older.look.renderer, RenderMode::Raster);

        let tmp = std::env::temp_dir().join("stage_test_roundtrip.stage.json");
        proj.save_to_file(&tmp).expect("save_to_file");
        let loaded = StageProject::load_from_file(&tmp).expect("load_from_file");
        assert_eq!(loaded.name, proj.name);
        assert_eq!(
            loaded.timeline.time_remap.len(),
            proj.timeline.time_remap.len()
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn timecode_formatting() {
        assert_eq!(format_timecode(24.18), "00:24.18");
        assert_eq!(format_timecode(90.0), "01:30.00");
        assert_eq!(format_replay_hms(72_000.0), "01:00:00");
    }

    #[test]
    fn fly_cam_and_pose_math() {
        let mut cam = FlyCamState {
            position: Vec3::ZERO,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            fov_deg: 70.0,
            move_speed: 20.0,
        };
        assert!((cam.pose().forward() - Vec3::NEG_Z).length() < 1e-4);
        cam.apply_wasd_qe(1.0, 0.0, 0.0, 1.0, false);
        assert!((cam.position - Vec3::new(0.0, 0.0, -20.0)).length() < 1e-3);
        cam.apply_wasd_qe(0.0, 0.0, 1.0, 0.5, true);
        assert!((cam.position.y - 30.0).abs() < 1e-3);
        let before = cam.move_speed;
        cam.adjust_speed_scroll(80.0);
        assert!(cam.move_speed > before);
    }

    #[test]
    fn legacy_project_json_without_m4_fields_deserializes_with_defaults() {
        let proj = StageProject::demo_citadel();
        let mut val = serde_json::to_value(&proj).expect("serialize");
        let look = val["look"].as_object_mut().expect("look object");
        look.remove("weather");
        look.remove("waves");
        look.remove("wind");
        look.remove("particles");
        look.remove("god_rays");
        let pt = look["path_tracer"]
            .as_object_mut()
            .expect("path_tracer object");
        for field in [
            "dof_enabled",
            "dof_f_stop",
            "dof_focal_distance",
            "dof_aperture_blades",
            "adaptive_sampling",
            "adaptive_threshold",
            "bloom_intensity",
            "bloom_threshold",
            "caustics_strength",
            "volumetric_fog_steps",
            "motion_blur_shutter",
        ] {
            pt.remove(field);
        }

        let loaded: StageProject = serde_json::from_value(val).expect("deserialize legacy");
        assert!(!loaded.look.path_tracer.dof_enabled);
        assert!((loaded.look.path_tracer.dof_f_stop - 2.8).abs() < 1e-5);
        assert!((loaded.look.path_tracer.dof_focal_distance - 18.0).abs() < 1e-5);
        assert_eq!(loaded.look.path_tracer.dof_aperture_blades, 6);
        assert!(loaded.look.path_tracer.adaptive_sampling);
        assert!((loaded.look.path_tracer.adaptive_threshold - 0.015).abs() < 1e-5);
        assert!((loaded.look.path_tracer.bloom_intensity - 0.25).abs() < 1e-5);
        assert!((loaded.look.path_tracer.bloom_threshold - 1.2).abs() < 1e-5);
        assert!((loaded.look.path_tracer.caustics_strength - 0.75).abs() < 1e-5);
        assert_eq!(loaded.look.path_tracer.volumetric_fog_steps, 6);
        assert!((loaded.look.path_tracer.motion_blur_shutter - 0.5).abs() < 1e-5);
        assert_eq!(loaded.look.weather.kind, WeatherKind::Clear);
        assert!((loaded.look.waves.speed - 1.0).abs() < 1e-5);
        assert!((loaded.look.wind.direction_deg - 35.0).abs() < 1e-5);
        assert!(!loaded.look.particles.enabled);
        assert_eq!(loaded.look.particles.max_particles, 25_000);
        assert_eq!(loaded.look.god_rays, 0.0);
    }
}
