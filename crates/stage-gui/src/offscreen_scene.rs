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
    CameraPose, ClipSourceKind, LensEffects, LookPresetKind, LookSettings, RenderMode,
    SceneVisibility, StageProject, TonemapperKind, VisualStyle, evaluate_camera_track,
    output_time_to_replay_tick,
};
use stage_world::{SavedWorld, WorldMeshManager};

use crate::session::{
    atlas_to_upload, convert_chunk_upload, convert_entities, demo_entities,
    enabled_extra_pack_paths, mc_ticks_to_hours, skin_bank_to_uploads,
};

/// Per-frame overrides applied on top of a Stage project. The defaults leave the project unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FrameAdjustments {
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
pub(crate) struct LoadedAssets {
    pub atlas: Arc<TextureAtlas>,
    pub visuals: Arc<BlockRegistryVisuals>,
    pub skins: PlayerSkinBank,
}

struct ReplayScene {
    world: WorldMeshManager,
    player: Option<VirtualTimelinePlayer>,
    entities: Vec<EntitySnapshot>,
    last_tick: Option<u64>,
    sky: Option<(f32, f32)>,
}

pub(crate) struct OffscreenScene {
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

    pub(crate) fn with_replay(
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
        renderer.set_vram_budget_mb(project.world.vram_budget_mb);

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
                player,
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
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<RenderFrameParams>> {
        let chosen = adjustments.camera.and_then(|index| {
            let track = project.camera_tracks.get(index)?;
            evaluate_camera_track(track, time)
        });
        let mut camera = chosen
            .or_else(|| project.active_camera_at(time).map(|(_, camera)| camera))
            .map(CameraPose::from)
            .unwrap_or(CameraPose {
                position: Vec3::new(-45.0, 96.0, 68.0),
                yaw_deg: 34.0,
                pitch_deg: -18.0,
                roll_deg: 0.0,
                fov_deg: 68.0,
            });
        camera.position += adjustments.position;
        camera.yaw_deg += adjustments.yaw;
        camera.pitch_deg += adjustments.pitch;
        camera.roll_deg += adjustments.roll;
        if adjustments.fov != 0.0 {
            camera.fov_deg = (camera.fov_deg + adjustments.fov).clamp(1.0, 179.0);
        }

        let (entities, sky) = if let Some(replay) = &mut self.replay {
            let mut sub_alpha = 1.0;
            if let Some(player) = &mut replay.player {
                let exact_tick =
                    output_time_to_replay_tick(time, &project.timeline, player.total_ticks());
                let tick = exact_tick.floor().max(0.0) as u64;
                sub_alpha = (exact_tick - tick as f64).clamp(0.0, 1.0) as f32;
                if replay.last_tick != Some(tick) {
                    let delta = player.seek_to_tick(tick)?;
                    if delta.full_reset && project.saved_world.is_none() {
                        self.renderer.clear_chunks();
                    }
                    replay.world.apply_frame_delta(&delta);
                    for entity in &delta.entities {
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
                    replay.entities = delta.entities;
                    replay.sky =
                        Some((mc_ticks_to_hours(delta.time_of_day_ticks), delta.rain_level));
                    replay.last_tick = Some(tick);
                }
            }
            replay
                .world
                .load_saved_world_sync(camera.position, usize::MAX, &cancelled);
            if cancelled() {
                return Ok(None);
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
        }))
    }
}
