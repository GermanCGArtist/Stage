use std::sync::Arc;

use anyhow::{Context, Result};
use glam::Vec3;
use stage_assets::{
    AssetBuildConfig, BlockRegistryVisuals, PlayerSkinBank, TextureAtlas, load_default_assets,
    load_player_skins_from_packs,
};
use stage_render::{
    HeadlessGpuContext, RenderFrameParams, StageRenderer, build_demo_citadel_chunks,
};
use stage_replay::{EntitySnapshot, VirtualTimelinePlayer};
use stage_types::{
    CameraPose, ClipSourceKind, ExportSettings, LensEffects, LookPresetKind, LookSettings,
    RenderMode, SceneVisibility, StageProject, TonemapperKind, VisualStyle, evaluate_camera_track,
    output_time_to_replay_tick,
};
use stage_world::{SavedWorld, WorldMeshManager};

use crate::replay_feed::ReplayFeed;
use crate::session::{
    atlas_to_upload, convert_chunk_upload, convert_entities, demo_entities,
    enabled_extra_pack_paths, mc_ticks_to_hours, skin_bank_to_uploads,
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
    /// Multipliers indexed by `SceneLight` discriminant, like `SceneLightMix::strength`.
    pub lights: [f32; 12],
    /// Players, mobs, and other entities. Each is combined with the project setting.
    pub visibility: [bool; 3],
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
            lights: [1.0; 12],
            visibility: [true; 3],
        }
    }
}

impl FrameAdjustments {
    /// The camera at `time` with these adjustments, and the track it belongs to.
    fn camera_at(&self, project: &StageProject, time: f64) -> (CameraPose, Option<usize>) {
        let chosen = self.camera.and_then(|index| {
            let track = project.camera_tracks.get(index)?;
            Some((track, evaluate_camera_track(track, time)?))
        });
        let active = chosen.or_else(|| project.active_camera_at(time));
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

    /// Camera poses spread evenly over the open shutter, or nothing when the camera is still.
    fn shutter_path(
        &self,
        project: &StageProject,
        time: f64,
        sampling: &FrameSampling,
    ) -> Vec<(CameraPose, f32)> {
        if sampling.shutter_secs <= 0.0 {
            return Vec::new();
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
                (pose, moment as f32)
            })
            .collect();
        let moving = path.iter().any(|(pose, _)| {
            pose.position.distance(centre.position) > 1e-4
                || (pose.yaw_deg - centre.yaw_deg).abs() > 1e-3
                || (pose.pitch_deg - centre.pitch_deg).abs() > 1e-3
                || (pose.roll_deg - centre.roll_deg).abs() > 1e-3
                || (pose.fov_deg - centre.fov_deg).abs() > 1e-3
        });
        if moving { path } else { Vec::new() }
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
            look.water_reflection = graded.water_reflection;
            look.water_caustics = graded.water_caustics;
            look.bloom_intensity = graded.bloom_intensity;
            look.tonemapper = graded.tonemapper;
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
    sky: Option<(f32, f32)>,
}

pub struct OffscreenScene {
    pub gpu: HeadlessGpuContext,
    pub renderer: StageRenderer,
    replay: Option<ReplayScene>,
    skins: PlayerSkinBank,
    uploaded_skin_revision: u64,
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
            not(all(target_os = "macos", feature = "metal-pt"))
        ))]
        if project.look.renderer == RenderMode::PathTracing {
            tracing::warn!(
                "Offscreen export requested PathTracing, but binary was built without `optix-cuda` or `metal-pt`. Using raster."
            );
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
                    skins = load_player_skins_from_packs(&packs);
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
        let (entities, sky) = if let Some(replay) = &mut self.replay {
            let mut sub_alpha = 1.0;
            if let Some(feed) = &mut replay.feed {
                let total_ticks = feed.total_ticks();
                let exact_tick = output_time_to_replay_tick(time, &project.timeline, total_ticks);
                let tick = exact_tick.floor().max(0.0) as u64;
                sub_alpha = (exact_tick - tick as f64).clamp(0.0, 1.0) as f32;
                if replay.last_tick != Some(tick) {
                    let steps = feed.read(tick)?;
                    for step in steps {
                        replay.world.apply_prepared_delta(&step.delta, step.chunks);
                        replay.sky = Some((
                            mc_ticks_to_hours(step.delta.time_of_day_ticks),
                            step.delta.rain_level,
                        ));
                        replay.entities = step.delta.entities;
                    }
                    for entity in &replay.entities {
                        if entity.is_player || entity.is_local_player {
                            let name = entity.username.as_deref().or(entity.name.as_deref());
                            let _ = self.skins.resolve_or_load(
                                entity.skin_hash.as_deref(),
                                name,
                                entity.slim_arms,
                            );
                        }
                    }
                    if self.skins.revision() != self.uploaded_skin_revision {
                        self.uploaded_skin_revision = self.skins.revision();
                        self.renderer.upload_player_skins(
                            &self.gpu.device,
                            &self.gpu.queue,
                            &skin_bank_to_uploads(&self.skins),
                        );
                    }
                    replay.last_tick = Some(tick);
                }
                feed.look_ahead(time, tick, |time| {
                    output_time_to_replay_tick(time, &project.timeline, total_ticks)
                        .floor()
                        .max(0.0) as u64
                });
            }
            replay
                .world
                .load_saved_world_sync(camera.position, usize::MAX, &cancelled);
            if cancelled() {
                return Ok(None);
            }
            let path_tracing = project.look.renderer == RenderMode::PathTracing
                && self.renderer.supports_path_tracing();
            replay
                .world
                .set_mesh_budget(self.renderer.mesh_budget_bytes(path_tracing));
            let lost: Vec<_> = self
                .renderer
                .take_lost_chunks(path_tracing)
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
            (
                convert_entities(
                    &replay.entities,
                    time as f32,
                    sub_alpha,
                    adjustments.visibility(project.visibility),
                ),
                replay.sky,
            )
        } else {
            (demo_entities(project, time as f32), None)
        };

        let mut look = project.effective_look_at(time, sky);
        adjustments.apply_to_look(&mut look);
        let shutter = adjustments.shutter_path(project, time, &sampling);
        Ok(Some(RenderFrameParams {
            camera,
            orthographic_height: None,
            look,
            time_secs: time as f32,
            render_distance_chunks: project.world.render_distance_chunks,
            entities,
            gizmos: Vec::new(),
            show_gizmos: false,
            near_plane: 0.25,
            far_plane: (project.world.render_distance_chunks as f32 * 16.0 + 256.0).max(1024.0),
            samples: sampling.samples.max(shutter.len() as u32),
            shutter,
        }))
    }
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
    fn motion_blur_follows_the_camera_but_never_crosses_a_cut() {
        let project = StageProject::demo_citadel();
        let adjustments = FrameAdjustments::default();
        let cut = project.camera_cuts[1].start_secs;
        let (centre, track) = adjustments.camera_at(&project, cut + 0.1);
        let path = adjustments.shutter_path(&project, cut + 0.1, &blurred(16));
        assert_eq!(path.len(), 16);
        for (pose, moment) in &path {
            let (expected, other) = adjustments.camera_at(&project, f64::from(*moment));
            let expected = if other == track { expected } else { centre };
            assert!(pose.position.distance(expected.position) < 0.01);
        }
        assert!(path.iter().any(|(_, moment)| f64::from(*moment) < cut));

        // No shutter, no blur.
        assert!(
            adjustments
                .shutter_path(&project, 5.0, &FrameSampling::default())
                .is_empty()
        );
    }

    #[test]
    fn keyframed_offsets_blur_a_still_camera() {
        let mut project = StageProject::demo_citadel();
        project.camera_tracks.clear();
        let adjustments = FrameAdjustments::default();
        assert!(
            adjustments
                .shutter_path(&project, 5.0, &blurred(4))
                .is_empty()
        );
        let mut sampling = blurred(4);
        sampling.drift[0] = 8.0;
        let path = adjustments.shutter_path(&project, 5.0, &sampling);
        assert_eq!(path.len(), FrameSampling::MIN_BLUR_SAMPLES as usize);
        let travel = path[7].0.position.x - path[0].0.position.x;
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
}
