//! Local child-process protocol used by the Stage OpenFX generator.
//! Each UTF-8 JSON request line receives a status byte, a little-endian u32 payload
//! length, and either two little-endian f32 base camera angles followed by
//! top-down RGBA8 pixels or a UTF-8 error message. A cold load can first
//! send status 2 messages containing a one-byte load phase.

use std::collections::VecDeque;
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use glam::Vec3;
use serde::Deserialize;
use stage_encode::{ConversionParams, GpuReadbackRing, PixelOutputFormat};
use stage_replay::{VirtualClip, VirtualTimelinePlayer};
use stage_types::{ClipSourceKind, FlashbackClipRef, HdrMode, StageProject, VisualStyle};

use crate::offscreen_scene::{FrameAdjustments, OffscreenScene};

const MAX_REQUEST: u64 = 64 * 1024;
const MAX_FRAME_BYTES: usize = 128 * 1024 * 1024;
const MAX_CACHED_FRAMES: usize = 32;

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
struct Request {
    project: PathBuf,
    #[serde(default)]
    progress: bool,
    revision: i32,
    width: u32,
    height: u32,
    seconds: f64,
    position: [f32; 3],
    yaw: f32,
    pitch: f32,
    roll: f32,
    fov: f32,
    exposure: f32,
    time_of_day: Option<f32>,
    rain: Option<f32>,
}

#[derive(Clone, Copy, PartialEq)]
struct Frame {
    size: (u32, u32),
    seconds: f64,
    adjustments: FrameAdjustments,
}

struct RenderedFrame {
    base_angles: [f32; 2],
    pixels: Vec<u8>,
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
    let name = path
        .file_stem()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned();
    let clip_ref = FlashbackClipRef {
        id: "clip_01".into(),
        name: name.clone(),
        path: path.to_string_lossy().into_owned(),
        mc_version: version.clone(),
        data_version: u32::try_from(metadata.data_version).unwrap_or_default(),
        bot_name: "Replay".into(),
        total_ticks,
        trim_in_ticks: 0,
        trim_out_ticks: total_ticks,
        file_size_bytes: std::fs::metadata(path)?.len(),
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
    project.camera_cuts[0].end_secs = natural_duration;
    project.look_keyframes.clear();
    project.timeline.target_duration_secs = natural_duration;
    Ok((project, player))
}

struct Clip {
    path: PathBuf,
    revision: i32,
    project: StageProject,
    scene: OffscreenScene,
    readback: Option<((u32, u32), GpuReadbackRing)>,
    frames: VecDeque<(Frame, RenderedFrame)>,
    cached_bytes: usize,
}

impl Clip {
    fn open(
        path: PathBuf,
        revision: i32,
        progress: &mut impl FnMut(LoadPhase) -> Result<()>,
    ) -> Result<Self> {
        progress(LoadPhase::Source)?;
        ensure!(
            path.is_absolute(),
            "Choose a Stage project or Flashback replay using its full file path"
        );
        let is_replay = path.is_dir()
            || path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"));
        let (mut project, player) = if is_replay {
            let (project, player) = open_replay(&path)?;
            (project, Some(player))
        } else {
            (
                StageProject::load_from_file(&path)
                    .with_context(|| format!("Could not open Stage project {}", path.display()))?,
                None,
            )
        };
        let folder = path
            .parent()
            .context("Stage project path has no parent folder")?;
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
        progress(LoadPhase::Graphics)?;
        let scene =
            OffscreenScene::with_replay(&project, None, Default::default(), player, || {
                progress(LoadPhase::Assets)
            })?;
        Ok(Self {
            path,
            revision,
            project,
            scene,
            readback: None,
            frames: VecDeque::new(),
            cached_bytes: 0,
        })
    }

    fn render(
        &mut self,
        request: &Request,
        cold_load: bool,
        progress: &mut impl FnMut(LoadPhase) -> Result<()>,
    ) -> Result<&RenderedFrame> {
        let (width, height) = (request.width, request.height);
        let limits = self.scene.gpu.device.limits();
        let max_side = limits.max_texture_dimension_2d;
        let max_bytes = MAX_FRAME_BYTES.min(limits.max_storage_buffer_binding_size as usize);
        ensure!(
            (4..=max_side).contains(&width)
                && (2..=max_side).contains(&height)
                && u64::from(width) * u64::from(height) * 4 <= max_bytes as u64,
            "Unsupported Stage frame size: {width}x{height}"
        );
        ensure!(request.seconds.is_finite(), "Invalid Stage clip time");
        let duration = self.project.timeline.target_duration_secs;
        let frame = Frame {
            size: (width, height),
            seconds: request.seconds.clamp(0.0, duration.max(0.0)),
            adjustments: FrameAdjustments {
                position: Vec3::from_array(request.position),
                yaw: request.yaw,
                pitch: request.pitch,
                roll: request.roll,
                fov: request.fov,
                exposure: request.exposure,
                time_of_day: request.time_of_day,
                rain: request.rain,
            },
        };

        if let Some(index) = self.frames.iter().position(|(key, _)| *key == frame) {
            let hit = self
                .frames
                .remove(index)
                .expect("cache index was just found");
            self.frames.push_back(hit);
        } else {
            self.render_uncached(frame, cold_load, progress)?;
        }
        Ok(&self.frames.back().expect("frame was cached").1)
    }

    fn render_uncached(
        &mut self,
        frame: Frame,
        cold_load: bool,
        progress: &mut impl FnMut(LoadPhase) -> Result<()>,
    ) -> Result<()> {
        if cold_load {
            progress(LoadPhase::World)?;
        }
        let (width, height) = frame.size;
        let device = &self.scene.gpu.device;
        if self
            .readback
            .as_ref()
            .is_none_or(|(size, _)| *size != frame.size)
        {
            self.readback = Some((
                frame.size,
                GpuReadbackRing::new(device, width, height, PixelOutputFormat::Rgba8Sdr)?,
            ));
        }
        let params = self
            .scene
            .prepare_frame(&self.project, frame.seconds, frame.adjustments, || false)?
            .context("Stage frame render was cancelled")?;
        if cold_load {
            progress(LoadPhase::Frame)?;
        }
        let gpu = &self.scene.gpu;
        let texture = self.scene.renderer.render_offscreen_hdr(
            &gpu.device,
            &gpu.queue,
            width,
            height,
            &params,
        );
        let (_, ring) = self
            .readback
            .as_mut()
            .expect("readback ring was initialized");
        let pixels = ring.convert_and_read(
            &gpu.device,
            &gpu.queue,
            texture,
            ConversionParams {
                hdr_mode: HdrMode::SdrRec709,
                tonemapper: params.look.tonemapper,
                peak_nits: params.look.peak_nits,
                contrast: params.look.contrast,
                vanilla: params.look.style == VisualStyle::Vanilla,
                ..Default::default()
            },
        )?;

        while self.cached_bytes + pixels.len() > MAX_FRAME_BYTES
            || self.frames.len() == MAX_CACHED_FRAMES
        {
            let (_, evicted) = self.frames.pop_front().expect("a frame fits in the cache");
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

pub fn run() -> Result<()> {
    let mut input = std::io::stdin().lock();
    let mut output = std::io::BufWriter::new(std::io::stdout().lock());
    let mut line = Vec::new();
    let mut active: Option<Clip> = None;
    loop {
        line.clear();
        if input
            .by_ref()
            .take(MAX_REQUEST)
            .read_until(b'\n', &mut line)?
            == 0
        {
            return Ok(());
        }
        ensure!(
            line.ends_with(b"\n"),
            "Incomplete or oversized Stage render request"
        );
        let response = render_request(&mut active, &line, &mut |phase| {
            write_response(&mut output, 2, &[phase as u8])?;
            output.flush()?;
            Ok(())
        });
        match response {
            Ok(frame) => {
                output.write_all(&[0])?;
                output.write_all(&u32::try_from(frame.pixels.len() + 8)?.to_le_bytes())?;
                for angle in frame.base_angles {
                    output.write_all(&angle.to_le_bytes())?;
                }
                output.write_all(&frame.pixels)?;
            }
            Err(error) => write_response(&mut output, 1, format!("{error:#}").as_bytes())?,
        }
        output.flush()?;
    }
}

fn render_request<'a>(
    active: &'a mut Option<Clip>,
    line: &[u8],
    progress: &mut impl FnMut(LoadPhase) -> Result<()>,
) -> Result<&'a RenderedFrame> {
    let request: Request = serde_json::from_slice(line).context("Invalid Stage render request")?;
    let mut progress = |phase| {
        if request.progress {
            progress(phase)
        } else {
            Ok(())
        }
    };
    let cold_load = active
        .as_ref()
        .is_none_or(|clip| clip.path != request.project || clip.revision != request.revision);
    if cold_load {
        *active = None; // Release the previous scene's GPU resources before opening the next one.
        *active = Some(Clip::open(
            request.project.clone(),
            request.revision,
            &mut progress,
        )?);
    }
    active
        .as_mut()
        .expect("Stage project was opened")
        .render(&request, cold_load, &mut progress)
}

fn write_response(output: &mut impl Write, status: u8, payload: &[u8]) -> Result<()> {
    output.write_all(&[status])?;
    output.write_all(&u32::try_from(payload.len())?.to_le_bytes())?;
    output.write_all(payload)?;
    Ok(())
}
