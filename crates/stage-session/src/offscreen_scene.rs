use std::sync::Arc;

use anyhow::{Context, Result};
use glam::Vec3;
use stage_assets::{
    AssetBuildConfig, BlockRegistryVisuals, PlayerSkinBank, TextureAtlas, load_default_assets,
    load_player_skins_from_packs,
};
use stage_render::{
    EntityRenderInstance, HeadlessGpuContext, LiveBackends, RenderFrameParams, ShutterMoment,
    StageRenderer, build_demo_citadel_chunks,
};
use stage_replay::{EntitySnapshot, VirtualTimelinePlayer};
use stage_types::{
    CameraPose, CameraTrack, ClipSourceKind, EvaluatedCamera, ExportSettings, LensEffects,
    LookPresetKind, LookSettings, Lut, OverlayPicture, RenderMode, SceneVisibility, SkyPreset,
    StageProject, TonemapperKind, VisualStyle, output_time_to_replay_tick,
};
use stage_world::{SavedWorld, WorldMeshManager};

use crate::lut_cache::LutCache;
use crate::overlay::{Canvas, OverlayPainter};
use crate::replay_feed::ReplayFeed;
use crate::session::{
    LIMB_SPEED, atlas_to_upload, convert_chunk_upload, convert_entities, demo_entities,
    enabled_extra_pack_paths, light_entities, load_pictures, mc_ticks_to_hours,
    skin_bank_to_uploads,
};

/// Per-frame overrides applied on top of a Stage project. The defaults leave the project unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameAdjustments {
    pub position: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub fov: f32,
    pub exposure: f32,
    pub time_of_day: Option<f32>,
    pub rain: Option<f32>,
    /// `Some(n)` renders camera track `n` instead of following the director cuts.
    pub camera: Option<usize>,
    pub look_preset: Option<LookPresetKind>,
    pub style: Option<VisualStyle>,
    pub tonemapper: Option<TonemapperKind>,
    pub contrast: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub bloom: f32,
    pub fog: f32,
    pub clouds: f32,
    pub water: f32,
    /// Sun elevation and azimuth in degrees.
    pub sun: Option<[f32; 2]>,
    /// Streaks, streak angle, flares, vignette, and chromatic fringing.
    pub lens: Option<[f32; 5]>,
    pub sky_preset: Option<SkyPreset>,
    pub sky: Option<SkyOverride>,
    /// Focus distance in blocks and aperture as an f-number.
    pub focus: Option<[f32; 2]>,
    /// Multipliers indexed by `SceneLight` discriminant, like `SceneLightMix::strength`.
    pub lights: [f32; 12],
    /// Players, mobs, and other entities. Each is combined with the project setting.
    pub visibility: [bool; 3],
}

/// Sky effects that replace those of the project.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkyOverride {
    pub stars: f32,
    pub milky_way: f32,
    pub meteors: f32,
    pub star_rotation: f32,
    pub moon_brightness: f32,
    pub moon_size: f32,
    pub moon_phase: f32,
    pub moonlight: f32,
    pub aurora: f32,
    pub aurora_coverage: f32,
    pub aurora_speed: f32,
    pub sun_size: f32,
    pub eclipse: f32,
    pub halo: f32,
    pub rainbow: f32,
    pub lightning: f32,
    pub cirrus: f32,
    pub cloud_height: f32,
    pub cloud_speed: f32,
}

impl SkyOverride {
    pub fn apply(&self, sky: &mut stage_types::SkySettings) {
        for (value, target) in [
            (self.stars, &mut sky.stars),
            (self.milky_way, &mut sky.milky_way),
            (self.meteors, &mut sky.meteors),
            (self.star_rotation, &mut sky.star_rotation_deg),
            (self.moon_brightness, &mut sky.moon),
            (self.moon_size, &mut sky.moon_size),
            (self.moon_phase, &mut sky.moon_phase),
            (self.moonlight, &mut sky.moonlight),
            (self.aurora, &mut sky.aurora),
            (self.aurora_coverage, &mut sky.aurora_coverage),
            (self.aurora_speed, &mut sky.aurora_speed),
            (self.sun_size, &mut sky.sun_size),
            (self.eclipse, &mut sky.eclipse),
            (self.halo, &mut sky.halo),
            (self.rainbow, &mut sky.rainbow),
            (self.lightning, &mut sky.lightning),
            (self.cirrus, &mut sky.cirrus),
            (self.cloud_height, &mut sky.cloud_height),
            (self.cloud_speed, &mut sky.cloud_speed),
        ] {
            if value.is_finite() {
                *target = value;
            }
        }
    }
}

/// Anti-aliasing and motion blur of one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameSampling {
    pub samples: u32,
    /// How long the shutter is open, in seconds of the project's timeline.
    pub shutter_secs: f64,
    /// How far the camera adjustments move while the shutter is open: position, yaw, pitch, roll
    /// and field of view.
    pub drift: [f32; 7],
}

impl Default for FrameSampling {
    fn default() -> Self {
        Self {
            samples: 1,
            shutter_secs: 0.0,
            drift: [0.0; 7],
        }
    }
}

impl FrameSampling {
    /// Fewer samples than this show up as separate ghosts instead of a blur.
    const MIN_BLUR_SAMPLES: u32 = 8;

    pub fn for_export(settings: &ExportSettings) -> Self {
        Self {
            samples: settings.samples,
            shutter_secs: f64::from(settings.shutter_degrees.clamp(0.0, 360.0))
                / 360.0
                / f64::from(settings.fps.max(1)),
            ..Default::default()
        }
    }
}

impl Default for FrameAdjustments {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
            fov: 0.0,
            exposure: 0.0,
            time_of_day: None,
            rain: None,
            camera: None,
            look_preset: None,
            style: None,
            tonemapper: None,
            contrast: 1.0,
            saturation: 1.0,
            vibrance: 1.0,
            bloom: 1.0,
            fog: 1.0,
            clouds: 1.0,
            water: 1.0,
            sun: None,
            lens: None,
            sky_preset: None,
            sky: None,
            focus: None,
            lights: [1.0; 12],
            visibility: [true; 3],
        }
    }
}

impl FrameAdjustments {
    fn active_camera<'a>(
        &self,
        project: &'a StageProject,
        time: f64,
    ) -> Option<(&'a CameraTrack, EvaluatedCamera)> {
        let chosen = self.camera.and_then(|index| {
            let track = project.camera_tracks.get(index)?;
            Some((track, project.camera_shot(track, time)?))
        });
        chosen.or_else(|| project.active_camera_at(time))
    }

    /// The camera at `time` with these adjustments, and the track it belongs to.
    fn camera_at(&self, project: &StageProject, time: f64) -> (CameraPose, Option<usize>) {
        let active = self.active_camera(project, time);
        let track = active.as_ref().and_then(|(track, _)| {
            project
                .camera_tracks
                .iter()
                .position(|other| std::ptr::eq(other, *track))
        });
        let mut camera = active
            .map(|(_, camera)| CameraPose::from(camera))
            .unwrap_or(CameraPose {
                position: Vec3::new(-45.0, 96.0, 68.0),
                yaw_deg: 34.0,
                pitch_deg: -18.0,
                roll_deg: 0.0,
                fov_deg: 68.0,
            });
        camera.position += self.position;
        camera.yaw_deg += self.yaw;
        camera.pitch_deg += self.pitch;
        camera.roll_deg += self.roll;
        if self.fov != 0.0 {
            camera.fov_deg = (camera.fov_deg + self.fov).clamp(1.0, 179.0);
        }
        (camera, track)
    }

    /// Camera poses spread evenly over the open shutter, and whether the camera moves.
    fn shutter_path(
        &self,
        project: &StageProject,
        time: f64,
        sampling: &FrameSampling,
    ) -> (Vec<ShutterMoment>, bool) {
        if sampling.shutter_secs <= 0.0 {
            return (Vec::new(), false);
        }
        let (centre, track) = self.camera_at(project, time);
        let count = sampling.samples.max(FrameSampling::MIN_BLUR_SAMPLES);
        let path: Vec<_> = (0..count)
            .map(|index| {
                let offset = (f64::from(index) + 0.5) / f64::from(count) - 0.5;
                let moment = time + offset * sampling.shutter_secs;
                let [x, y, z, yaw, pitch, roll, fov] =
                    sampling.drift.map(|value| value * offset as f32);
                let moved = Self {
                    position: self.position + Vec3::new(x, y, z),
                    yaw: self.yaw + yaw,
                    pitch: self.pitch + pitch,
                    roll: self.roll + roll,
                    fov: self.fov + fov,
                    ..*self
                };
                let (pose, moment_track) = moved.camera_at(project, moment);
                // A shutter that spans a cut must not blend two cameras.
                let pose = if moment_track == track { pose } else { centre };
                ShutterMoment {
                    camera: pose,
                    time_secs: moment as f32,
                    entities: None,
                }
            })
            .collect();
        let moving = path.iter().any(|ShutterMoment { camera: pose, .. }| {
            pose.position.distance(centre.position) > 1e-4
                || (pose.yaw_deg - centre.yaw_deg).abs() > 1e-3
                || (pose.pitch_deg - centre.pitch_deg).abs() > 1e-3
                || (pose.roll_deg - centre.roll_deg).abs() > 1e-3
                || (pose.fov_deg - centre.fov_deg).abs() > 1e-3
        });
        (path, moving)
    }

    fn apply_to_look(&self, look: &mut LookSettings) {
        if let Some(preset) = self.look_preset {
            let graded = LookSettings::from_preset(preset);
            look.preset = graded.preset;
            look.peak_nits = graded.peak_nits;
            look.exposure_ev = graded.exposure_ev;
            look.vibrance = graded.vibrance;
            look.saturation = graded.saturation;
            look.contrast = graded.contrast;
            look.cloud_coverage = graded.cloud_coverage;
            look.cloud_density = graded.cloud_density;
            look.fog_density = graded.fog_density;
            look.god_rays = graded.god_rays;
            look.water_reflection = graded.water_reflection;
            look.water_caustics = graded.water_caustics;
            look.bloom_intensity = graded.bloom_intensity;
            look.tonemapper = graded.tonemapper;
        }
        if let Some(preset) = self.sky_preset {
            look.apply_sky_preset(preset);
        }
        if let Some(sky) = &self.sky {
            sky.apply(&mut look.sky);
        }
        if let Some([distance, f_stop]) = self.focus {
            look.path_tracer.dof_enabled = true;
            look.path_tracer.dof_focal_distance = distance.max(0.1);
            look.path_tracer.dof_f_stop = f_stop.max(0.3);
        }
        if let Some(style) = self.style {
            look.style = style;
        }
        if let Some(tonemapper) = self.tonemapper {
            look.tonemapper = tonemapper;
        }
        look.exposure_ev += self.exposure;
        look.contrast *= self.contrast;
        look.saturation *= self.saturation;
        look.vibrance *= self.vibrance;
        look.bloom_intensity *= self.bloom;
        look.fog_density = (look.fog_density * self.fog).clamp(0.0, 1.0);
        look.cloud_coverage = (look.cloud_coverage * self.clouds).clamp(0.0, 1.0);
        look.water_reflection = (look.water_reflection * self.water).clamp(0.0, 1.0);
        if let Some([elevation, azimuth]) = self.sun {
            look.custom_sun = true;
            look.sun_elevation_deg = elevation;
            look.sun_azimuth_deg = azimuth;
        }
        if let Some([streaks, angle, flares, vignette, fringing]) = self.lens {
            look.lens = LensEffects {
                streaks,
                streak_angle_deg: angle,
                flares,
                vignette,
                chromatic_aberration: fringing,
            };
        }
        for (strength, factor) in look.lights.strength.iter_mut().zip(self.lights) {
            *strength *= factor;
        }
        if let Some(hours) = self.time_of_day {
            look.time_of_day = hours.rem_euclid(24.0);
        }
        if let Some(rain) = self.rain {
            look.weather_rain = rain.clamp(0.0, 1.0);
        }
    }

    fn visibility(&self, project: SceneVisibility) -> SceneVisibility {
        SceneVisibility {
            players: project.players && self.visibility[0],
            mobs: project.mobs && self.visibility[1],
            other_entities: project.other_entities && self.visibility[2],
            ..project
        }
    }
}

/// Minecraft assets that a caller loaded ahead of time, for example to reuse them across reloads.
pub struct LoadedAssets {
    pub atlas: Arc<TextureAtlas>,
    pub visuals: Arc<BlockRegistryVisuals>,
    pub skins: PlayerSkinBank,
}

struct ReplayScene {
    world: WorldMeshManager,
    feed: Option<ReplayFeed>,
    entities: Vec<EntitySnapshot>,
    last_tick: Option<u64>,
    /// Everybody at the tick when the shutter opened, and the ticks of its opening and middle.
    opening: Option<(u64, u64, Vec<EntitySnapshot>)>,
    sky: Option<(f32, f32)>,
}

impl ReplayScene {
    fn advance(&mut self, tick: u64) -> Result<()> {
        if self.last_tick == Some(tick) {
            return Ok(());
        }
        let Some(feed) = &mut self.feed else {
            return Ok(());
        };
        for step in feed.read(tick)? {
            self.world.apply_prepared_delta(&step.delta, step.chunks);
            self.sky = Some((
                mc_ticks_to_hours(step.delta.time_of_day_ticks),
                step.delta.rain_level,
            ));
            self.entities = step.delta.entities;
        }
        self.last_tick = Some(tick);
        Ok(())
    }
}

pub struct OffscreenScene {
    pub gpu: HeadlessGpuContext,
    pub renderer: StageRenderer,
    replay: Option<ReplayScene>,
    skins: PlayerSkinBank,
    uploaded_skin_revision: u64,
    overlay: OverlayPainter,
    lut: LutCache,
}

impl OffscreenScene {
    pub fn new(
        project: &StageProject,
        cached_assets: Option<(Arc<TextureAtlas>, Arc<BlockRegistryVisuals>)>,
        skins: PlayerSkinBank,
    ) -> Result<Self> {
        Self::with_replay(project, cached_assets, skins, None, || Ok(None))
    }

    pub fn with_replay(
        project: &StageProject,
        cached_assets: Option<(Arc<TextureAtlas>, Arc<BlockRegistryVisuals>)>,
        mut skins: PlayerSkinBank,
        player: Option<VirtualTimelinePlayer>,
        loading_assets: impl FnOnce() -> Result<Option<LoadedAssets>>,
    ) -> Result<Self> {
        let gpu = HeadlessGpuContext::for_mode(project.look.renderer)
            .context("Failed to initialize the offscreen graphics device")?;
        let mut renderer =
            StageRenderer::new(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8Unorm);
        if project.look.renderer == RenderMode::RayTracing && !renderer.supports_ray_tracing() {
            tracing::warn!("Offscreen GPU does not support ray tracing. Using raster lighting.");
        }
        #[cfg(feature = "optix-cuda")]
        if project.look.renderer == RenderMode::PathTracing {
            match stage_nvidia::OptixPathTracer::new() {
                Ok(pt) => {
                    tracing::info!("Attached OptiX path tracer to offscreen renderer.");
                    renderer.set_path_tracer(Some(Box::new(pt)));
                }
                Err(err) => {
                    tracing::warn!(
                        "Offscreen OptiX path tracer unavailable ({err:#}). Falling back to raster."
                    );
                }
            }
        }
        #[cfg(all(not(feature = "optix-cuda"), target_os = "macos", feature = "metal-pt"))]
        if project.look.renderer == RenderMode::PathTracing {
            match stage_metal::MetalPathTracer::new() {
                Ok(pt) => {
                    tracing::info!("Attached Metal path tracer to offscreen renderer.");
                    renderer.set_path_tracer(Some(Box::new(pt)));
                }
                Err(err) => {
                    tracing::warn!(
                        "Offscreen Metal path tracer unavailable ({err:#}). Falling back to raster."
                    );
                }
            }
        }
        #[cfg(all(
            not(feature = "optix-cuda"),
            not(feature = "embree-cpu"),
            not(all(target_os = "macos", feature = "metal-pt"))
        ))]
        if project.look.renderer == RenderMode::PathTracing {
            tracing::warn!(
                "Offscreen export requested PathTracing, but binary was built without `optix-cuda`, `metal-pt` or `embree-cpu`. Using raster."
            );
        }
        #[cfg(feature = "embree-cpu")]
        if project.look.renderer == RenderMode::PathTracing {
            crate::cpu_tracer::attach_cpu_path_tracer(&mut renderer, false);
        }
        renderer.set_vram_budget_mb(project.world.vram_budget_mb);
        renderer.set_shadow_resolution(&gpu.device, project.world.shadow_resolution);

        let has_replay = project
            .clips
            .iter()
            .any(|clip| clip.enabled && clip.source_kind != ClipSourceKind::Demo);
        let provided = loading_assets()?;
        let replay = if project.saved_world.is_none() && !has_replay {
            if project.clips.iter().any(|clip| clip.enabled) {
                for chunk in build_demo_citadel_chunks() {
                    renderer.upload_chunk(&gpu.device, chunk, Vec3::new(0.0, 90.0, 90.0));
                }
            }
            None
        } else {
            let player = match player {
                Some(player) => Some(player),
                None if has_replay => Some(VirtualTimelinePlayer::from_clip_refs(&project.clips)?),
                None => None,
            };
            let (atlas, visuals) = match (cached_assets, provided) {
                (Some(assets), _) => assets,
                (None, Some(loaded)) => {
                    skins = loaded.skins;
                    (loaded.atlas, loaded.visuals)
                }
                (None, None) => {
                    let extra = enabled_extra_pack_paths(project);
                    let (atlas, visuals, packs) = load_default_assets(
                        Some(&project.mc_version),
                        &extra,
                        &AssetBuildConfig::default(),
                    )?;
                    skins = load_player_skins_from_packs(&Arc::new(packs));
                    (Arc::new(atlas), Arc::new(visuals))
                }
            };
            renderer.upload_atlas(&gpu.device, &gpu.queue, &atlas_to_upload(&atlas));
            let mut world = WorldMeshManager::new(visuals, project.world.clone());
            if let Some(path) = project.saved_world.as_deref() {
                world.attach_saved_world(SavedWorld::open(path)?, &project.mc_version);
            }
            Some(ReplayScene {
                world,
                feed: player.map(ReplayFeed::new),
                entities: Vec::new(),
                last_tick: None,
                opening: None,
                sky: None,
            })
        };

        renderer.upload_player_skins(&gpu.device, &gpu.queue, &skin_bank_to_uploads(&skins));
        let uploaded_skin_revision = skins.revision();
        Ok(Self {
            gpu,
            renderer,
            replay,
            skins,
            uploaded_skin_revision,
            overlay: OverlayPainter::default(),
            lut: LutCache::default(),
        })
    }

    /// Titles and names over a prepared frame that is `size` pixels large.
    pub fn overlay(
        &mut self,
        project: &StageProject,
        time: f64,
        frame: &RenderFrameParams,
        (width, height): (u32, u32),
    ) -> Option<Arc<OverlayPicture>> {
        let world = self.replay.as_ref().map(|replay| &replay.world);
        let canvas = Canvas::whole(width, height);
        self.overlay
            .draw(project, time, frame, canvas, world, &self.skins)
    }

    /// The color table of the project.
    pub fn lut(&mut self, project: &StageProject) -> Result<Option<Arc<Lut>>> {
        self.lut
            .get(project)
            .transpose()
            .map_err(|error| anyhow::anyhow!("The color table cannot be used. {error}"))
    }

    /// Collects terrain that an export has seen by the time it reaches `time`.
    ///
    /// Terrain of earlier recordings stays visible, so a frame that is rendered on its own needs
    /// it too. Returns whether it finished before a cancellation.
    pub fn catch_up(
        &mut self,
        project: &StageProject,
        time: f64,
        cancelled: impl Fn() -> bool,
    ) -> Result<bool> {
        if !project.world.keep_unloaded_chunks {
            return Ok(true);
        }
        let Some(replay) = &mut self.replay else {
            return Ok(true);
        };
        let Some(feed) = &mut replay.feed else {
            return Ok(true);
        };
        let ticks = earlier_ticks(project, time, feed.total_ticks());
        feed.visit(&ticks, cancelled, |step| {
            replay.world.apply_prepared_delta(&step.delta, step.chunks);
        })
    }

    pub fn prepare_frame(
        &mut self,
        project: &StageProject,
        time: f64,
        adjustments: FrameAdjustments,
        sampling: FrameSampling,
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<RenderFrameParams>> {
        let (camera, _) = adjustments.camera_at(project, time);
        let visibility = adjustments.visibility(project.visibility);
        let opens = time - sampling.shutter_secs * 0.5;
        let mut opening_entities = None;
        let (entities, sky) = if let Some(replay) = &mut self.replay {
            let mut sub_alpha = 1.0;
            if let Some(total_ticks) = replay.feed.as_ref().map(ReplayFeed::total_ticks) {
                let tick_at = |time: f64| {
                    let exact = output_time_to_replay_tick(time, &project.timeline, total_ticks);
                    let tick = exact.floor().max(0.0) as u64;
                    (tick, (exact - tick as f64).clamp(0.0, 1.0) as f32)
                };
                let (tick, alpha) = tick_at(time);
                sub_alpha = alpha;
                let (first, first_alpha) = tick_at(opens);
                // Entity numbers mean somebody else in the next recording.
                let clip = |tick: u64| Some(project.locate_clip_at_tick(tick as f64)?.0);
                let blurred = sampling.shutter_secs > 0.0 && clip(first) == clip(tick);
                let known = |opening: &(u64, u64, Vec<_>)| opening.0 == first && opening.1 == tick;
                if blurred && first != tick && !replay.opening.as_ref().is_some_and(known) {
                    replay.advance(first)?;
                    replay.opening = Some((first, tick, replay.entities.clone()));
                }
                let before = replay.last_tick;
                replay.advance(tick)?;
                if before != Some(tick) {
                    load_pictures(&mut self.skins, &replay.entities);
                    if self.skins.revision() != self.uploaded_skin_revision {
                        self.uploaded_skin_revision = self.skins.revision();
                        self.renderer.upload_player_skins(
                            &self.gpu.device,
                            &self.gpu.queue,
                            &skin_bank_to_uploads(&self.skins),
                        );
                    }
                }
                if blurred {
                    let snapshots = match &replay.opening {
                        Some((.., snapshots)) if first != tick => snapshots,
                        _ => &replay.entities,
                    };
                    let there = convert_entities(
                        snapshots,
                        opens as f32,
                        first_alpha,
                        visibility,
                        &self.skins,
                    );
                    opening_entities = Some((there, tick - first));
                }
                if let Some(feed) = &mut replay.feed {
                    // The next frame begins when its shutter opens.
                    let lead = sampling.shutter_secs * 0.5;
                    feed.look_ahead(time, tick, |time| tick_at(time - lead).0);
                }
            }
            replay
                .world
                .load_saved_world_sync(camera.position, usize::MAX, &cancelled);
            if cancelled() {
                return Ok(None);
            }
            let path_tracing = project.look.renderer == RenderMode::PathTracing
                && self.renderer.supports_path_tracing();
            let backends = LiveBackends {
                raster: !path_tracing,
                path_tracer: path_tracing,
            };
            replay
                .world
                .set_mesh_budget(self.renderer.mesh_budget_bytes(backends));
            let lost: Vec<_> = self
                .renderer
                .take_lost_chunks(backends)
                .into_iter()
                .map(|(cx, cz, kind)| (cx, cz, crate::session::world_mesh_kind(kind)))
                .collect();
            if !lost.is_empty() {
                replay.world.restore_meshes(&lost);
            }
            let updates = replay.world.flush_sync(camera.position);
            for (cx, cz, kind) in updates.removals {
                self.renderer
                    .remove_chunk_kind(cx, cz, crate::session::convert_mesh_kind(kind));
            }
            for upload in updates.uploads {
                self.renderer.upload_chunk(
                    &self.gpu.device,
                    convert_chunk_upload(upload),
                    camera.position,
                );
            }
            let mut entities = convert_entities(
                &replay.entities,
                time as f32,
                sub_alpha,
                visibility,
                &self.skins,
            );
            light_entities(replay.world.store(), &mut entities);
            (entities, replay.sky)
        } else {
            (demo_entities(project, time as f32), None)
        };

        let mut look = project.effective_look_at(time, sky);
        look.focus_with(
            adjustments
                .active_camera(project, time)
                .map(|(_, camera)| camera)
                .as_ref(),
        );
        adjustments.apply_to_look(&mut look);
        let (mut shutter, mut moving) = adjustments.shutter_path(project, time, &sampling);
        if let Some((there, ticks)) = &opening_entities {
            moving |= spread_entities(&mut shutter, &entities, there, *ticks, time as f32);
        }
        if !moving {
            shutter.clear();
        }
        Ok(Some(RenderFrameParams {
            camera,
            orthographic_height: None,
            look,
            time_secs: time as f32,
            sky_time: time as f32,
            render_distance_chunks: project.world.render_distance_chunks,
            entities,
            gizmos: Vec::new(),
            show_gizmos: false,
            near_plane: 0.25,
            far_plane: (project.world.render_distance_chunks as f32 * 16.0 + 256.0).max(1024.0),
            samples: sampling.samples.max(shutter.len() as u32),
            shutter,
            passes: false,
            lut: None,
        }))
    }
}

/// Lets everybody move on a straight line while the shutter is open. `here` is the middle of it,
/// `there` is its beginning, `ticks` earlier. Returns whether anybody moves.
fn spread_entities(
    shutter: &mut [ShutterMoment],
    here: &[EntityRenderInstance],
    there: &[EntityRenderInstance],
    ticks: u64,
    time: f32,
) -> bool {
    /// Nobody goes faster than this many blocks in a tick, so it was a teleport.
    const FASTEST: f32 = 5.0;
    let earlier: std::collections::HashMap<i32, &EntityRenderInstance> =
        there.iter().map(|entity| (entity.id, entity)).collect();
    let turn = |from: f32, to: f32| {
        let full = std::f32::consts::TAU;
        (to - from + full * 0.5).rem_euclid(full) - full * 0.5
    };
    let ways: Vec<Option<(Vec3, f32, f32)>> = here
        .iter()
        .map(|entity| {
            let from = earlier.get(&entity.id)?;
            let way = Vec3::from(entity.position) - Vec3::from(from.position);
            let yaw = turn(from.yaw_rad, entity.yaw_rad);
            let body = turn(from.body_yaw_rad, entity.body_yaw_rad);
            let still = way.length() < 1e-3 && yaw.abs() < 1e-2 && body.abs() < 1e-2;
            let jumped = way.length() > FASTEST * (ticks + 1) as f32;
            (!still && !jumped).then_some((way, yaw, body))
        })
        .collect();
    if ways.iter().all(Option::is_none) {
        return false;
    }
    let count = shutter.len() as f32;
    for (index, moment) in shutter.iter_mut().enumerate() {
        // -1 when the shutter opens, 0 in the middle, 1 when it closes.
        let part = (index as f32 + 0.5) / count * 2.0 - 1.0;
        let mut entities = here.to_vec();
        for (entity, way) in entities.iter_mut().zip(&ways) {
            if let Some((way, yaw, body)) = way {
                entity.position = (Vec3::from(entity.position) + *way * part).into();
                entity.yaw_rad += yaw * part;
                entity.body_yaw_rad += body * part;
                entity.limb_swing += (moment.time_secs - time) * LIMB_SPEED;
            }
        }
        moment.entities = Some(entities);
    }
    true
}

/// Reading one recording can take a second, so long projects are sampled.
const EARLIER_CLIPS: usize = 12;

/// A clip has received the terrain around its player by then. Later ticks take longer to reach.
const SETTLED_TICKS: u64 = 200;

/// One early replay tick of each clip that an export shows before it reaches `time`. With many
/// clips only some are chosen, spread evenly and including the first and the latest one.
fn earlier_ticks(project: &StageProject, time: f64, total_ticks: u64) -> Vec<u64> {
    let fps = f64::from(project.export.fps.max(1));
    let mut end = 0;
    let ends: Vec<u64> = (project.clips.iter().filter(|clip| clip.enabled))
        .map(|clip| {
            end += clip.effective_ticks();
            end
        })
        .collect();
    let mut ticks: Vec<(usize, u64)> = Vec::new();
    for frame in 0..(time * fps - 1e-6).ceil().max(0.0) as u64 {
        let tick = output_time_to_replay_tick(frame as f64 / fps, &project.timeline, total_ticks)
            .floor()
            .max(0.0) as u64;
        let clip = ends.partition_point(|&end| end <= tick);
        let start = clip.checked_sub(1).map_or(0, |previous| ends[previous]);
        match ticks.last_mut() {
            Some(last) if last.0 != clip => ticks.push((clip, tick)),
            None => ticks.push((clip, tick)),
            Some(last) if last.1 < start + SETTLED_TICKS => last.1 = tick,
            Some(_) => {}
        }
    }
    let count = ticks.len().min(EARLIER_CLIPS);
    (0..count)
        .map(|index| ticks[index * (ticks.len() - 1) / (count - 1).max(1)].1)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use stage_encode::{ConversionParams, GpuReadbackRing, PixelOutputFormat};

    fn blurred(samples: u32) -> FrameSampling {
        FrameSampling {
            samples,
            shutter_secs: 0.5,
            ..Default::default()
        }
    }

    #[test]
    fn a_single_frame_knows_the_clips_before_it() {
        let mut project = StageProject::demo_citadel();
        project.clips.truncate(1);
        let clip = project.clips.remove(0);
        project.clips = vec![clip; 100];
        // Constant speed.
        project.timeline.time_remap.clear();
        let length = project.clips[0].effective_ticks();
        let total = length * 100;
        assert!(earlier_ticks(&project, 0.0, total).is_empty());

        let duration = project.timeline.target_duration_secs;
        let clips = |time| -> Vec<u64> {
            let ticks = earlier_ticks(&project, time, total);
            assert!(ticks.is_sorted());
            ticks.iter().map(|tick| tick / length).collect()
        };
        assert_eq!(clips(duration * 0.035), [0, 1, 2, 3]);
        let sampled = clips(duration * 0.995);
        assert_eq!(sampled.len(), EARLIER_CLIPS);
        assert_eq!((sampled[0], sampled[EARLIER_CLIPS - 1]), (0, 99));
        assert!(sampled.windows(2).all(|pair| pair[1] - pair[0] == 9));
    }

    #[test]
    fn focus_follows_the_camera_that_is_shown() {
        let mut project = StageProject::demo_citadel();
        for (index, track) in project.camera_tracks.iter_mut().enumerate() {
            for key in &mut track.keyframes {
                key.focus_distance = 10.0 + index as f32;
            }
        }
        let shown = |project: &StageProject, camera| {
            let adjustments = FrameAdjustments {
                camera: Some(camera),
                ..Default::default()
            };
            let mut look = project.look.clone();
            let lens = adjustments.active_camera(project, 0.0).map(|(_, c)| c);
            look.focus_with(lens.as_ref());
            look.path_tracer.dof_focal_distance
        };
        assert_eq!((shown(&project, 0), shown(&project, 1)), (10.0, 11.0));
        // Projects from before the setting existed keep their fixed focus.
        let mut saved = serde_json::to_value(project.look.path_tracer).unwrap();
        saved.as_object_mut().unwrap().remove("dof_from_camera");
        project.look.path_tracer = serde_json::from_value(saved).unwrap();
        assert_eq!(shown(&project, 1), 18.0);
    }

    #[test]
    fn motion_blur_follows_the_camera_but_never_crosses_a_cut() {
        let project = StageProject::demo_citadel();
        let adjustments = FrameAdjustments::default();
        let cut = project.camera_cuts[1].start_secs;
        let (centre, track) = adjustments.camera_at(&project, cut + 0.1);
        let (path, moving) = adjustments.shutter_path(&project, cut + 0.1, &blurred(16));
        assert!(moving);
        assert_eq!(path.len(), 16);
        for moment in &path {
            let time = f64::from(moment.time_secs);
            let (expected, other) = adjustments.camera_at(&project, time);
            let expected = if other == track { expected } else { centre };
            assert!(moment.camera.position.distance(expected.position) < 0.01);
        }
        assert!(path.iter().any(|moment| f64::from(moment.time_secs) < cut));

        // No shutter, no blur.
        let (path, _) = adjustments.shutter_path(&project, 5.0, &FrameSampling::default());
        assert!(path.is_empty());
    }

    #[test]
    fn players_smear_along_their_way_but_not_when_they_teleport() {
        let at = |id, x: f32, yaw_deg: f32| EntityRenderInstance {
            id,
            position: [x, 64.0, 0.0],
            yaw_rad: yaw_deg.to_radians(),
            ..Default::default()
        };
        let camera = FrameAdjustments::default()
            .camera_at(&StageProject::demo_citadel(), 0.0)
            .0;
        let open = |_| ShutterMoment {
            camera,
            time_secs: 1.0,
            entities: None,
        };
        let mut shutter: Vec<_> = (0..4).map(open).collect();
        // One walks and turns across north, one teleports, one has just appeared.
        let there = [at(1, 10.0, 170.0), at(2, 0.0, 0.0)];
        let here = [at(1, 12.0, -170.0), at(2, 900.0, 0.0), at(3, 5.0, 0.0)];
        assert!(spread_entities(&mut shutter, &here, &there, 4, 1.0));
        let seen = |id: usize| -> Vec<f32> {
            let entities = shutter.iter().map(|moment| moment.entities.as_ref());
            entities.map(|all| all.unwrap()[id].position[0]).collect()
        };
        assert_eq!(seen(0), [10.5, 11.5, 12.5, 13.5]);
        assert_eq!(seen(1), [900.0; 4]);
        assert_eq!(seen(2), [5.0; 4]);
        let last = shutter[3].entities.as_ref().unwrap()[0].yaw_rad;
        assert!((last.to_degrees() - -155.0).abs() < 0.01, "{last}");

        assert!(!spread_entities(&mut shutter, &here, &here, 0, 1.0));
    }

    #[test]
    fn keyframed_offsets_blur_a_still_camera() {
        let mut project = StageProject::demo_citadel();
        project.camera_tracks.clear();
        let adjustments = FrameAdjustments::default();
        let (_, moving) = adjustments.shutter_path(&project, 5.0, &blurred(4));
        assert!(!moving);
        let mut sampling = blurred(4);
        sampling.drift[0] = 8.0;
        let (path, moving) = adjustments.shutter_path(&project, 5.0, &sampling);
        assert!(moving);
        assert_eq!(path.len(), FrameSampling::MIN_BLUR_SAMPLES as usize);
        let travel = path[7].camera.position.x - path[0].camera.position.x;
        assert!((travel - 7.0).abs() < 0.01, "travelled {travel}");
    }

    #[test]
    fn more_samples_keep_the_exposure_and_smooth_the_edges() {
        let mut project = StageProject::demo_citadel();
        // Disable ambient HDR particles so single-pixel embers/fireflies do not skew
        // horizontal edge roughness when streaked across shutter samples.
        project.look.particles.enabled = false;
        let Ok(mut scene) = OffscreenScene::new(&project, None, PlayerSkinBank::default()) else {
            eprintln!("Skipping: no graphics device");
            return;
        };
        let (width, height) = (320, 180);
        let mut ring = GpuReadbackRing::new(
            &scene.gpu.device,
            width,
            height,
            PixelOutputFormat::Rgba8Sdr,
        )
        .expect("readback");
        let mut shoot = |sampling: FrameSampling| {
            let frame = scene
                .prepare_frame(&project, 5.0, Default::default(), sampling, || false)
                .expect("frame")
                .expect("not cancelled");
            let (device, queue) = (&scene.gpu.device, &scene.gpu.queue);
            let texture = scene
                .renderer
                .render_offscreen_hdr(device, queue, width, height, &frame);
            ring.convert_and_read(device, queue, texture, ConversionParams::default())
                .expect("pixels")
        };
        let mean =
            |pixels: &[u8]| pixels.iter().map(|v| f64::from(*v)).sum::<f64>() / pixels.len() as f64;
        let roughness = |pixels: &[u8]| {
            pixels
                .windows(5)
                .map(|w| f64::from(w[0].abs_diff(w[4])))
                .sum::<f64>()
        };
        let one = shoot(FrameSampling::default());
        let many = shoot(FrameSampling {
            samples: 16,
            ..Default::default()
        });
        let blur = shoot(blurred(32));
        assert!(mean(&one) > 80.0, "the picture is nearly black");
        assert!((mean(&one) - mean(&many)).abs() < 3.0);
        assert!(roughness(&many) < roughness(&one) * 0.97);
        assert!(roughness(&blur) < roughness(&many) * 0.97);
    }

    #[cfg(feature = "embree-cpu")]
    #[test]
    fn exports_path_trace_without_a_supported_graphics_card() {
        let mut project = StageProject::demo_citadel();
        let mut shoot = |renderer| {
            project.look.renderer = renderer;
            if renderer == RenderMode::PathTracing {
                let scene = OffscreenScene::new(&project, None, PlayerSkinBank::default()).ok()?;
                assert!(scene.renderer.supports_path_tracing());
            }
            let skins = PlayerSkinBank::default();
            let size = Some((320, 180));
            crate::render_still(&project, None, skins, 5.0, size, || false, |_| {}).ok()?
        };
        let (Some(raster), Some(traced)) =
            (shoot(RenderMode::Raster), shoot(RenderMode::PathTracing))
        else {
            eprintln!("Skipping: no graphics device");
            return;
        };
        let mean =
            |pixels: &[u8]| pixels.iter().map(|v| f64::from(*v)).sum::<f64>() / pixels.len() as f64;
        assert!(raster.rgba != traced.rgba, "the export fell back to raster");
        assert!(mean(&traced.rgba) > 80.0, "the picture is nearly black");
    }
}
