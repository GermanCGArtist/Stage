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
    CameraPose, ClipSourceKind, RenderMode, StageProject, output_time_to_replay_tick,
};
use stage_world::{SavedWorld, WorldMeshManager};

use crate::session::{
    atlas_to_upload, convert_chunk_upload, convert_entities, demo_entities,
    enabled_extra_pack_paths, mc_ticks_to_hours, skin_bank_to_uploads,
};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FrameAdjustments {
    pub position: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub fov: f32,
    pub exposure: f32,
    pub time_of_day: Option<f32>,
    pub rain: Option<f32>,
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
        Self::with_replay(project, cached_assets, skins, None, || Ok(()))
    }

    pub(crate) fn with_replay(
        project: &StageProject,
        cached_assets: Option<(Arc<TextureAtlas>, Arc<BlockRegistryVisuals>)>,
        mut skins: PlayerSkinBank,
        player: Option<VirtualTimelinePlayer>,
        loading_assets: impl FnOnce() -> Result<()>,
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
        loading_assets()?;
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
            let (atlas, visuals) = match cached_assets {
                Some(assets) => assets,
                None => {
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
        let mut camera = project
            .active_camera_at(time)
            .map(|(_, camera)| CameraPose::from(camera))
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
                convert_entities(&replay.entities, time as f32, sub_alpha, project.visibility),
                replay.sky,
            )
        } else {
            (demo_entities(project, time as f32), None)
        };

        let mut look = project.effective_look_at(time, sky);
        look.exposure_ev += adjustments.exposure;
        if let Some(hours) = adjustments.time_of_day {
            look.time_of_day = hours.rem_euclid(24.0);
        }
        if let Some(rain) = adjustments.rain {
            look.weather_rain = rain.clamp(0.0, 1.0);
        }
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
