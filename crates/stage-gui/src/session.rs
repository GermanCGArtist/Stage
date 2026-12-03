//! `SessionEngine`: bridges `stage-replay` (`AsyncReplayStream`), `stage-assets`,
//! `stage-world`, `stage-render`, and `stage-encode` into Stage's live 100+ FPS
//! non-blocking studio viewport & deterministic video exporter.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, unbounded};
use glam::Vec3;
use parking_lot::Mutex;
use stage_assets::{
    AssetBuildConfig, BlockRegistryVisuals, PlayerSkinBank, TextureAtlas, load_default_assets,
    load_player_skins_from_packs,
};
use stage_encode::{
    EncoderCapabilityReport, ExportJobConfig, ExportProgress, ExportStatus, ResolvedBackend,
    VideoExporter,
};
use stage_render::{
    AtlasUpload, ChunkMeshUpload, EntityRenderInstance, EntityVisualKind, HeadlessGpuContext,
    MeshBufferData, MeshKind, PlayerSkinUpload, RenderFrameParams, StageRenderer, TerrainVertex,
    build_camera_gizmos, build_demo_citadel_chunks,
};
use stage_replay::{
    AsyncReplayEvent, AsyncReplayStream, EntityKind, EntitySnapshot, LocalPlayerPov,
    VirtualTimelinePlayer,
};
use stage_types::{CameraPose, ClipSourceKind, SceneVisibility, StageProject, output_time_to_replay_tick};
use stage_world::{SavedWorld, WorldMeshManager, WorldMeshUpdates};
use tracing::{info, warn};

/// Converts `stage_assets::TextureAtlas` into `stage_render::AtlasUpload`.
pub fn atlas_to_upload(atlas: &TextureAtlas) -> AtlasUpload {
    AtlasUpload {
        width: atlas.width,
        height: atlas.height,
        tile_size: atlas.tile_size,
        padding: atlas.padding,
        tile_stride: atlas.tile_stride,
        cols: atlas.cols,
        rows: atlas.rows,
        albedo_rgba: atlas.albedo_rgba.clone(),
        normal_rgba: atlas.normal_rgba.clone(),
        specular_rgba: atlas.specular_rgba.clone(),
    }
}

pub fn convert_mesh_kind(kind: stage_world::MeshKind) -> MeshKind {
    match kind {
        stage_world::MeshKind::Full => MeshKind::Full,
        stage_world::MeshKind::Lod(s) => MeshKind::Lod(s),
    }
}

/// Zero-overhead conversion from `stage_world::ChunkMeshUpload` to `stage_render::ChunkMeshUpload`
/// (both use the exact locked 32-byte `TerrainVertex` layout).
pub fn convert_chunk_upload(u: stage_world::ChunkMeshUpload) -> ChunkMeshUpload {
    fn conv_buf(b: stage_world::MeshBufferData) -> MeshBufferData {
        let vertices: Vec<TerrainVertex> = bytemuck::cast_slice(&b.vertices).to_vec();
        MeshBufferData {
            vertices,
            indices: b.indices,
        }
    }
    ChunkMeshUpload {
        cx: u.cx,
        cz: u.cz,
        kind: convert_mesh_kind(u.kind),
        aabb_min: u.aabb_min,
        aabb_max: u.aabb_max,
        opaque: conv_buf(u.opaque),
        cutout: conv_buf(u.cutout),
        translucent: conv_buf(u.translucent),
    }
}

fn skin_bank_to_uploads(bank: &PlayerSkinBank) -> Vec<PlayerSkinUpload> {
    bank.skins
        .iter()
        .map(|s| PlayerSkinUpload {
            key: s.key.clone(),
            rgba: s.rgba64x64.clone(),
        })
        .collect()
}

fn map_entity_kind(e: &EntitySnapshot) -> EntityVisualKind {
    if e.is_player || e.is_local_player {
        return EntityVisualKind::Player;
    }
    match e.kind {
        EntityKind::Player => EntityVisualKind::Player,
        EntityKind::Villager => EntityVisualKind::Villager,
        EntityKind::Zombie => EntityVisualKind::Zombie,
        EntityKind::Skeleton => EntityVisualKind::Skeleton,
        EntityKind::Creeper => EntityVisualKind::Creeper,
        EntityKind::Quadruped => EntityVisualKind::Quadruped,
        EntityKind::Minecart => EntityVisualKind::Minecart,
        EntityKind::Boat => EntityVisualKind::Boat,
        EntityKind::Item => EntityVisualKind::Item,
        EntityKind::GenericMob | EntityKind::Other => EntityVisualKind::GenericBox,
    }
}

fn entity_color(e: &EntitySnapshot) -> [u8; 4] {
    if e.is_local_player {
        return [56, 189, 248, 255];
    }
    if e.is_player {
        let h = (e.entity_id as u32).wrapping_mul(2654435761);
        let palette = [
            [192, 132, 252, 255],
            [34, 211, 126, 255],
            [249, 115, 22, 255],
            [129, 140, 248, 255],
        ];
        return palette[(h as usize) % palette.len()];
    }
    match e.kind {
        EntityKind::Villager => [156, 108, 72, 255],
        EntityKind::Zombie => [92, 148, 86, 255],
        EntityKind::Skeleton => [214, 214, 208, 255],
        EntityKind::Creeper => [68, 178, 76, 255],
        EntityKind::Quadruped => [196, 168, 134, 255],
        EntityKind::Minecart => [138, 144, 154, 255],
        EntityKind::Boat => [166, 124, 78, 255],
        EntityKind::Item => [248, 212, 92, 255],
        _ => [214, 188, 132, 255],
    }
}

pub fn convert_entities(
    snaps: &[EntitySnapshot],
    anim_secs: f32,
    sub_tick_alpha: f32,
    visibility: SceneVisibility,
) -> Vec<EntityRenderInstance> {
    let alpha = sub_tick_alpha.clamp(0.0, 1.0);
    snaps
        .iter()
        .filter(|entity| {
            if entity.is_player || entity.is_local_player {
                return visibility.players;
            }
            match entity.kind {
                EntityKind::Player => visibility.players,
                EntityKind::Villager | EntityKind::Zombie | EntityKind::Skeleton |
                EntityKind::Creeper | EntityKind::Quadruped | EntityKind::GenericMob => visibility.mobs,
                _ => visibility.other_entities,
            }
        })
        .map(|e| {
            let pos = e.interpolated_position(alpha);
            let yaw_deg = e.interpolated_yaw_deg(alpha);
            let speed = e.velocity.length();
            let step_dist = (e.position - e.prev_position).length() as f32;
            let motion = speed.max(step_dist * 4.0);
            EntityRenderInstance {
                id: e.entity_id,
                kind: map_entity_kind(e),
                position: [pos.x, pos.y, pos.z],
                yaw_rad: yaw_deg.to_radians(),
                pitch_rad: e.pitch_deg.to_radians(),
                body_yaw_rad: e.head_yaw_deg.to_radians(),
                limb_swing: anim_secs * 6.0 + (e.entity_id as f32 * 0.7),
                limb_swing_amount: (motion * 2.5).clamp(0.0, 1.0),
                scale: 1.0,
                color_rgba: entity_color(e),
                sneaking: false,
                skin_hash: e.skin_hash.clone(),
                slim_arms: e.slim_arms,
                username: e.username.clone().or_else(|| e.name.clone()),
            }
        })
        .collect()
}

fn demo_entities(project: &StageProject, anim_secs: f32) -> Vec<EntityRenderInstance> {
    if !project.clips.iter().any(|clip| clip.enabled) || !project.visibility.players {
        return Vec::new();
    }
    vec![EntityRenderInstance {
                id: 1,
                kind: EntityVisualKind::Player,
                position: [0.0, 68.0, 26.0],
                yaw_rad: 0.0,
                pitch_rad: 0.0,
                body_yaw_rad: 0.0,
                limb_swing: anim_secs * 4.0,
                limb_swing_amount: 0.45,
                scale: 1.0,
                color_rgba: [56, 189, 248, 255],
                sneaking: false,
                skin_hash: None,
                slim_arms: false,
                username: Some("Steve".into()),
            }]
}

pub struct ActiveExportJob {
    pub rx: Receiver<ExportProgress>,
    pub cancel: Arc<AtomicBool>,
    pub last_progress: ExportProgress,
}

pub struct SessionEngine {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub renderer: Arc<Mutex<StageRenderer>>,
    pub capabilities: EncoderCapabilityReport,

    // Active real-replay async session state (None when in synthetic Demo Citadel mode)
    stream: Option<AsyncReplayStream>,
    world: Option<WorldMeshManager>,
    pending_gpu_uploads: Vec<ChunkMeshUpload>,
    cached_assets: Option<(String, Arc<TextureAtlas>, Arc<BlockRegistryVisuals>)>,
    skin_bank: PlayerSkinBank,
    uploaded_skin_revision: u64,
    last_requested_tick: Option<u64>,
    live_entities: Vec<EntitySnapshot>,
    live_local_player: Option<LocalPlayerPov>,
    live_world_tod_hours: Option<f32>,
    live_rain_level: f32,
    last_world_settings_sig: (u32, u32, bool, bool, u32, u32),

    // FPS tracking
    last_frame_instant: Instant,
    smoothed_fps: f32,

    // Background export job handle
    pub active_export: Option<ActiveExportJob>,
}

impl SessionEngine {
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        target_format: wgpu::TextureFormat,
        progress: &impl Fn(&'static str),
    ) -> Self {
        let encoder_probe = std::thread::Builder::new()
            .name("stage-encoder-probe".into())
            .spawn(|| crate::video_tools::probe(None));
        let mut renderer = StageRenderer::new(&device, &queue, target_format);
        for chunk in build_demo_citadel_chunks() {
            renderer.upload_chunk(&device, chunk, Vec3::new(0.0, 90.0, 90.0));
        }

        let skin_bank = PlayerSkinBank::new_procedural();
        let skin_uploads = skin_bank_to_uploads(&skin_bank);
        renderer.upload_player_skins(&device, &queue, &skin_uploads);
        let uploaded_skin_revision = skin_bank.revision();

        progress("Checking video encoders");
        let capabilities = match encoder_probe {
            Ok(probe) => probe.join().expect("encoder probe stopped unexpectedly"),
            Err(_) => crate::video_tools::probe(None),
        };
        info!(
            "Stage encoder probe: gpu={:?}, ffmpeg={} ({:?})",
            capabilities.gpu_name, capabilities.ffmpeg_path, capabilities.ffmpeg_version
        );

        Self {
            device,
            queue,
            renderer: Arc::new(Mutex::new(renderer)),
            capabilities,
            stream: None,
            world: None,
            pending_gpu_uploads: Vec::new(),
            cached_assets: None,
            skin_bank,
            uploaded_skin_revision,
            last_requested_tick: None,
            live_entities: Vec::new(),
            live_local_player: None,
            live_world_tod_hours: None,
            live_rain_level: 0.0,
            last_world_settings_sig: (0, 0, false, false, 0, 0),
            last_frame_instant: Instant::now(),
            smoothed_fps: 120.0,
            active_export: None,
        }
    }

    pub fn is_real_replay_loaded(&self) -> bool {
        self.stream.is_some() && self.world.is_some()
    }

    pub fn has_loaded_world(&self) -> bool {
        self.world.is_some()
    }

    /// True while background replay decode, Rayon meshing, or budgeted GPU upload queue is active.
    pub fn is_streaming(&self) -> bool {
        if self.stream.as_ref().is_some_and(AsyncReplayStream::is_busy) {
            return true;
        }
        if !self.pending_gpu_uploads.is_empty() {
            return true;
        }
        self.world.as_ref().is_some_and(WorldMeshManager::has_pending_work)
    }

    pub fn is_exporting(&self) -> bool {
        self.active_export.as_ref().is_some_and(|job| matches!(
            job.last_progress.status,
            ExportStatus::Preparing | ExportStatus::Encoding | ExportStatus::Finalizing
        ))
    }

    pub fn reprobe_encoders(&mut self, custom_ffmpeg_path: Option<&str>) {
        self.capabilities = crate::video_tools::probe(custom_ffmpeg_path);
        info!(
            "Re-probed encoders: gpu={:?}, ffmpeg={} ({:?})",
            self.capabilities.gpu_name,
            self.capabilities.ffmpeg_path,
            self.capabilities.ffmpeg_version
        );
    }

    /// Cycles through known player entities (local player + remote players) in the active replay,
    /// returning `(display_label, world_position)`.
    pub fn cycle_player_target(&self, cursor: &mut usize) -> Option<(String, Vec3)> {
        let mut targets: Vec<(String, Vec3)> = Vec::new();
        if let Some(lp) = &self.live_local_player {
            targets.push((
                "LocalPlayer".into(),
                Vec3::new(lp.position.x as f32, lp.position.y as f32, lp.position.z as f32),
            ));
        }
        for e in &self.live_entities {
            if e.is_player || e.is_local_player {
                let p = Vec3::new(e.position.x as f32, e.position.y as f32, e.position.z as f32);
                let display_name = e
                    .username
                    .clone()
                    .or_else(|| e.name.clone())
                    .unwrap_or_else(|| format!("Player#{}", e.entity_id));
                if targets.iter().any(|(_, tp)| (*tp - p).length_squared() < 1.0) {
                    if let Some(first) = targets.first_mut()
                        && first.0 == "LocalPlayer"
                    {
                        first.0 = display_name;
                    }
                    continue;
                }
                targets.push((display_name, p));
            }
        }
        if targets.is_empty() {
            if !self.is_real_replay_loaded() {
                return Some(("DemoPlayer".into(), Vec3::new(0.0, 68.0, 26.0)));
            }
            return None;
        }
        let idx = *cursor % targets.len();
        *cursor = (*cursor + 1) % targets.len();
        Some(targets[idx].clone())
    }

    /// Computes `(camera_pos, look_target)` framing the loaded world cleanly.
    pub fn world_frame_camera_pose(&self) -> (Vec3, Vec3) {
        if let Some(world) = &self.world
            && let Some((bmin, bmax)) = world.store().world_bounds()
        {
            let vmin = Vec3::new(bmin[0] as f32, bmin[1] as f32, bmin[2] as f32);
            let vmax = Vec3::new(bmax[0] as f32, bmax[1] as f32, bmax[2] as f32);
            let center = (vmin + vmax) * 0.5;
            let span = (vmax - vmin).length().clamp(60.0, 260.0);
            let cam_pos = center + Vec3::new(-span * 0.42, span * 0.34, span * 0.48);
            return (cam_pos, center);
        }
        let anchor = self.world_spawn_or_center();
        (
            anchor + Vec3::new(-46.0, 38.0, 56.0),
            anchor + Vec3::new(0.0, 8.0, 0.0),
        )
    }

    pub fn world_spawn_or_center(&self) -> Vec3 {
        if let Some(lp) = &self.live_local_player {
            return Vec3::new(lp.position.x as f32, lp.position.y as f32, lp.position.z as f32);
        }
        if let Some(w) = &self.world
            && let Some(c) = w.saved_spawn().or_else(|| w.store().world_center())
        {
            return c;
        }
        Vec3::new(0.0, 68.0, 0.0)
    }

    fn sync_entity_skins_to_gpu(&mut self) {
        for e in &self.live_entities {
            if e.is_player || e.is_local_player {
                let uname = e.username.as_deref().or(e.name.as_deref());
                let _ = self
                    .skin_bank
                    .resolve_or_load(e.skin_hash.as_deref(), uname, e.slim_arms);
            }
        }
        let rev = self.skin_bank.revision();
        if rev != self.uploaded_skin_revision {
            let uploads = skin_bank_to_uploads(&self.skin_bank);
            self.renderer
                .lock()
                .upload_player_skins(&self.device, &self.queue, &uploads);
            self.uploaded_skin_revision = rev;
        }
    }

    fn ensure_assets_loaded(
        &mut self,
        mc_version: &str,
        extra_pack_paths: &[PathBuf],
        force_reload: bool,
    ) -> Result<(Arc<TextureAtlas>, Arc<BlockRegistryVisuals>)> {
        if !force_reload
            && let Some((ref ver, ref atlas, ref visuals)) = self.cached_assets
            && ver == mc_version
        {
            return Ok((Arc::clone(atlas), Arc::clone(visuals)));
        }
        info!(
            "Loading Minecraft vanilla assets for version '{}' (+ {} overlay pack(s))...",
            mc_version,
            extra_pack_paths.len()
        );
        let (atlas, visuals, stack) =
            load_default_assets(Some(mc_version), extra_pack_paths, &AssetBuildConfig::default())
                .with_context(|| format!("Failed to load Minecraft assets for {mc_version}"))?;
        let atlas = Arc::new(atlas);
        let visuals = Arc::new(visuals);
        let upload = atlas_to_upload(&atlas);

        self.skin_bank = load_player_skins_from_packs(&stack);
        let skin_uploads = skin_bank_to_uploads(&self.skin_bank);
        self.uploaded_skin_revision = self.skin_bank.revision();

        {
            let mut r = self.renderer.lock();
            r.upload_atlas(&self.device, &self.queue, &upload);
            r.upload_player_skins(&self.device, &self.queue, &skin_uploads);
        }

        self.cached_assets = Some((
            mc_version.to_string(),
            Arc::clone(&atlas),
            Arc::clone(&visuals),
        ));
        Ok((atlas, visuals))
    }

    /// Reloads enabled resource packs over the vanilla JAR and re-meshes all loaded chunks.
    pub fn reload_resource_packs(&mut self, project: &StageProject) -> Result<String> {
        let extra_packs = enabled_extra_pack_paths(project);
        let (_, visuals) = self.ensure_assets_loaded(&project.mc_version, &extra_packs, true)?;
        let cam = self.world_spawn_or_center();
        let updates = if let Some(world) = &mut self.world {
            world.set_registry(visuals);
            Some(world.flush_sync(cam))
        } else {
            None
        };
        if let Some(upd) = updates {
            self.apply_mesh_updates_immediate(upd, cam);
        }
        Ok(format!(
            "Reloaded {} overlay pack(s) over MC {}",
            extra_packs.len(),
            project.mc_version
        ))
    }

    /// Opens and virtually stitches all real clips in `project`, decodes the initial tick,
    /// meshes initial chunks synchronously, and hands the player off to `AsyncReplayStream`
    /// for 100% non-blocking background playback & segment prefetch!
    pub fn load_project_clips(
        &mut self,
        project: &mut StageProject,
        initialize_cameras: bool,
    ) -> Result<String> {
        let has_enabled_clips = project.clips.iter().any(|clip| clip.enabled);
        let has_replay = project.clips.iter().any(|clip| clip.enabled && clip.source_kind != ClipSourceKind::Demo);
        let saved = project.saved_world.as_deref().map(SavedWorld::open).transpose()?;
        if !has_replay {
            let saved_world = if let Some(saved) = saved {
                let version = saved.version.clone();
                let anchor = saved.spawn;
                let extra_packs = enabled_extra_pack_paths(project);
                let (_, visuals) = self.ensure_assets_loaded(&version, &extra_packs, false)?;
                let mut world = WorldMeshManager::new(visuals, project.world.clone());
                world.attach_saved_world(saved, &version);
                project.mc_version = version;
                if initialize_cameras { recenter_cameras_around(project, anchor); }
                world.load_saved_world_sync(anchor, 12, || false);
                Some((world, anchor))
            } else {
                None
            };
            self.stream = None;
            self.world = None;
            self.pending_gpu_uploads.clear();
            self.last_requested_tick = None;
            self.live_entities.clear();
            self.live_local_player = None;
            self.live_world_tod_hours = None;
            self.live_rain_level = 0.0;
            if let Some((mut world, anchor)) = saved_world {
                let updates = world.flush_sync(anchor);
                {
                    let mut renderer = self.renderer.lock();
                    renderer.clear_chunks();
                    renderer.set_vram_budget_mb(project.world.vram_budget_mb);
                }
                self.apply_mesh_updates_immediate(updates, anchor);
                self.world = Some(world);
                return Ok(format!("Opened Minecraft world · MC {}", project.mc_version));
            }
            let mut r = self.renderer.lock();
            r.clear_chunks();
            if has_enabled_clips {
            for chunk in build_demo_citadel_chunks() {
                r.upload_chunk(&self.device, chunk, Vec3::new(0.0, 90.0, 90.0));
            }
            }
            return Ok(if has_enabled_clips { "Loaded Demo Citadel 3D scene" } else { "Timeline has no enabled clips" }.into());
        }

        let mut player = VirtualTimelinePlayer::from_clip_refs(&project.clips)
            .context("Failed to open Flashback clip(s)")?;

        // A corrupt clip can be skipped while later clips still load. Match metadata to
        // the original project slots so timeline lengths always match the live stream.
        let mut accepted = player.clips().iter().peekable();
        let mut detected_ver = project.mc_version.clone();
        let mut skipped = 0;
        for (index, clip_ref) in project.clips.iter_mut().enumerate() {
            if !clip_ref.enabled || clip_ref.source_kind == ClipSourceKind::Demo {
                continue;
            }
            if !accepted.peek().is_some_and(|clip| clip.source_ref_idx == Some(index)) {
                clip_ref.enabled = false;
                skipped += 1;
                continue;
            }
            let clip = accepted.next().expect("the accepted clip was just matched");
            let meta = clip.archive.metadata();
            clip_ref.total_ticks = clip.archive.total_ticks().max(1);
            clip_ref.trim_in_ticks = clip.trim_in_ticks;
            clip_ref.trim_out_ticks = clip.trim_out_ticks.max(1);
            if !meta.version_string.is_empty() {
                clip_ref.mc_version = meta.version_string.clone();
                detected_ver = meta.version_string.clone();
            }
            if meta.data_version > 0 {
                clip_ref.data_version = meta.data_version as u32;
            }
        }
        project.mc_version = detected_ver.clone();

        let extra_packs = enabled_extra_pack_paths(project);
        let (_, visuals) = self.ensure_assets_loaded(&detected_ver, &extra_packs, false)?;

        let mut world = WorldMeshManager::new(visuals, project.world.clone());
        if let Some(saved) = saved {
            world.attach_saved_world(saved, &detected_ver);
        }
        let target_tick = output_time_to_replay_tick(
            project.timeline.playhead_secs,
            &project.timeline,
            player.total_ticks(),
        )
        .floor() as u64;

        let delta = player
            .seek_to_tick(target_tick)
            .context("Failed to decode initial replay frame")?;

        world.apply_frame_delta(&delta);
        self.live_entities = delta.entities.clone();
        self.live_local_player = delta.local_player;
        self.live_world_tod_hours = Some(mc_ticks_to_hours(delta.time_of_day_ticks));
        self.live_rain_level = delta.rain_level;
        self.last_requested_tick = Some(target_tick);
        self.sync_entity_skins_to_gpu();

        let anchor = delta
            .local_player
            .map(|p| Vec3::new(p.position.x as f32, p.position.y as f32, p.position.z as f32))
            .or_else(|| world.store().world_center())
            .or_else(|| world.saved_spawn())
            .unwrap_or(Vec3::new(0.0, 68.0, 0.0));

        if initialize_cameras {
            recenter_cameras_around(project, anchor);
        }

        // Synchronously mesh all initially loaded chunks so frame 1 is populated cleanly!
        world.load_saved_world_sync(anchor, 12, || false);
        let updates = world.flush_sync(anchor);
        self.pending_gpu_uploads.clear();
        {
            let mut r = self.renderer.lock();
            r.clear_chunks();
            r.set_vram_budget_mb(project.world.vram_budget_mb);
        }
        self.apply_mesh_updates_immediate(updates, anchor);

        let stats = world.stats();
        let clip_count = player.clip_count();
        let mut summary = format!(
            "Loaded {clip_count} clip(s) · {} chunks ({} full, {} LOD) · MC {detected_ver}",
            stats.loaded_chunks, stats.full_meshes, stats.lod_meshes
        );
        if skipped > 0 {
            use std::fmt::Write as _;
            let _ = write!(summary, " | {skipped} unreadable clip(s) disabled");
        }
        info!(
            "{summary} @ anchor=({:.1}, {:.1}, {:.1})",
            anchor.x, anchor.y, anchor.z
        );

        // Move the initialized player onto the dedicated non-blocking background streamer!
        self.stream = Some(AsyncReplayStream::spawn(player));
        self.world = Some(world);
        Ok(summary)
    }

    fn apply_mesh_updates_immediate(&self, updates: WorldMeshUpdates, cam_pos: Vec3) {
        if updates.is_empty() {
            return;
        }
        let mut r = self.renderer.lock();
        for (cx, cz, kind) in updates.removals {
            r.remove_chunk_kind(cx, cz, convert_mesh_kind(kind));
        }
        for up in updates.uploads {
            r.upload_chunk(&self.device, convert_chunk_upload(up), cam_pos);
        }
    }

    /// Time-budgeted GPU chunk upload drainer (`<= 24` uploads or `<= 2.5 ms` per frame),
    /// prioritizing chunks closest to the camera for smooth frame pacing while streaming!
    fn drain_budgeted_gpu_uploads(&mut self, cam_pos: Vec3) {
        if self.pending_gpu_uploads.is_empty() {
            return;
        }
        let cam_cx = cam_pos.x / 16.0;
        let cam_cz = cam_pos.z / 16.0;
        // Sort farthest-first so `pop()` uploads nearest chunks first!
        self.pending_gpu_uploads.sort_by(|a, b| {
            let da = (a.cx as f32 - cam_cx).hypot(a.cz as f32 - cam_cz);
            let db = (b.cx as f32 - cam_cx).hypot(b.cz as f32 - cam_cz);
            db.total_cmp(&da)
        });

        let start = Instant::now();
        let mut uploaded = 0usize;
        let mut r = self.renderer.lock();
        while let Some(up) = self.pending_gpu_uploads.pop() {
            r.upload_chunk(&self.device, up, cam_pos);
            uploaded += 1;
            if uploaded >= 24 || start.elapsed().as_secs_f32() >= 0.0025 {
                break;
            }
        }
    }

    /// Per-frame studio pump: sends non-blocking coalescing seek requests to `AsyncReplayStream`,
    /// polls completed deltas, runs O(1)/Rayon `WorldMeshManager`, drains budgeted GPU uploads,
    /// updates live `RenderTelemetry`, and builds `RenderFrameParams` with sub-tick interpolation.
    pub fn prepare_viewport_frame(
        &mut self,
        project: &mut StageProject,
        camera: CameraPose,
        orthographic_height: Option<f32>,
        show_splines: bool,
        show_frustum: bool,
        elapsed_secs: f32,
    ) -> RenderFrameParams {
        let now = Instant::now();
        let dt = now
            .duration_since(self.last_frame_instant)
            .as_secs_f32()
            .clamp(0.001, 0.25);
        self.last_frame_instant = now;
        let inst_fps = (1.0 / dt).clamp(1.0, 240.0);
        self.smoothed_fps = self.smoothed_fps * 0.88 + inst_fps * 0.12;

        // Sync world settings changes live
        let ws = &project.world;
        let sig = (
            ws.render_distance_chunks,
            ws.near_detail_chunks,
            ws.keep_unloaded_chunks,
            ws.distant_horizons_lods,
            ws.vram_budget_mb,
            ws.ram_budget_mb,
        );
        if sig != self.last_world_settings_sig {
            self.last_world_settings_sig = sig;
            self.renderer.lock().set_vram_budget_mb(ws.vram_budget_mb);
            if let Some(world) = &mut self.world {
                world.update_settings(ws.clone());
            }
        }

        // 1. Non-blocking async replay seek & delta drain (NEVER blocks the UI thread!)
        let mut skins_may_have_changed = false;
        let mut sub_tick_alpha = 1.0_f32;
        let mut polled_world_stats = None;

        if let (Some(stream), Some(world)) = (&self.stream, &mut self.world) {
            let exact_tick = output_time_to_replay_tick(
                project.timeline.playhead_secs,
                &project.timeline,
                stream.total_ticks(),
            );
            let target_tick = exact_tick.floor().max(0.0) as u64;
            sub_tick_alpha = (exact_tick - target_tick as f64).clamp(0.0, 1.0) as f32;

            if self.last_requested_tick != Some(target_tick) {
                stream.request_seek(target_tick);
                self.last_requested_tick = Some(target_tick);
            }

            while let Some(ev) = stream.poll_delta() {
                match ev {
                    AsyncReplayEvent::Delta(delta) => {
                        if delta.full_reset && project.saved_world.is_none() {
                            self.renderer.lock().clear_chunks();
                            self.pending_gpu_uploads.clear();
                        }
                        world.apply_frame_delta(&delta);
                        self.live_entities = delta.entities;
                        if delta.local_player.is_some() {
                            self.live_local_player = delta.local_player;
                        }
                        self.live_world_tod_hours =
                            Some(mc_ticks_to_hours(delta.time_of_day_ticks));
                        self.live_rain_level = delta.rain_level;
                        skins_may_have_changed = true;
                    }
                    AsyncReplayEvent::Error(err) => {
                        warn!("Async replay stream error: {err}");
                    }
                }
            }

        }
        if let Some(world) = &mut self.world {
            let updates = world.schedule_and_poll(camera.position, 32);
            if !updates.is_empty() {
                if !updates.removals.is_empty() {
                    let mut r = self.renderer.lock();
                    for (cx, cz, kind) in updates.removals {
                        let kind = convert_mesh_kind(kind);
                        self.pending_gpu_uploads.retain(|entry| (entry.cx, entry.cz, entry.kind) != (cx, cz, kind));
                        r.remove_chunk_kind(cx, cz, kind);
                    }
                }
                for up in updates.uploads {
                    let upload = convert_chunk_upload(up);
                    self.pending_gpu_uploads.retain(|entry| (entry.cx, entry.cz, entry.kind) != (upload.cx, upload.cz, upload.kind));
                    self.pending_gpu_uploads.push(upload);
                }
            }
            polled_world_stats = Some(world.stats());
        }

        // 2. Time-budgeted GPU chunk upload drain (<= 24 uploads or <= 2.5 ms/frame)
        self.drain_budgeted_gpu_uploads(camera.position);

        if let Some(stats) = polled_world_stats {
            let r_stats = self.renderer.lock().stats();
            let mut tel = stats.into_telemetry(
                self.smoothed_fps,
                1000.0 / self.smoothed_fps.max(1.0),
                &project.world,
            );
            tel.vram_used_mb = ((r_stats.vram_bytes / (1024 * 1024)) as u32).max(tel.vram_used_mb);
            project.telemetry = tel;
        } else {
            let r_stats = self.renderer.lock().stats();
            project.telemetry.fps = self.smoothed_fps;
            project.telemetry.frame_time_ms = 1000.0 / self.smoothed_fps.max(1.0);
            project.telemetry.chunks_full = r_stats.chunks_full;
            project.telemetry.chunks_lod = r_stats.chunks_lod;
            project.telemetry.vram_used_mb =
                ((r_stats.vram_bytes / (1024 * 1024)) as u32).max(16);
            project.telemetry.vram_budget_mb = project.world.vram_budget_mb;
            project.telemetry.ram_budget_mb = project.world.ram_budget_mb;
        }

        if skins_may_have_changed {
            self.sync_entity_skins_to_gpu();
        }

        let eff_look = project.effective_look_at(
            project.timeline.playhead_secs,
            self.live_world_tod_hours.map(|tod| (tod, self.live_rain_level)),
        );
        let entities = if self.is_real_replay_loaded() {
            convert_entities(&self.live_entities, elapsed_secs, sub_tick_alpha, project.visibility)
        } else if project.is_demo_project() {
            demo_entities(project, elapsed_secs)
        } else {
            Vec::new()
        };

        let active_eval = project
            .active_camera_at(project.timeline.playhead_secs)
            .map(|(_, e)| e);
        let gizmos = build_camera_gizmos(
            &project.camera_tracks,
            active_eval.as_ref(),
            show_splines,
            show_frustum,
        );

        let far_plane = (project.world.render_distance_chunks as f32 * 16.0 + 256.0).max(1024.0);
        RenderFrameParams {
            camera,
            orthographic_height,
            look: eff_look,
            time_secs: elapsed_secs,
            render_distance_chunks: project.world.render_distance_chunks,
            entities,
            gizmos,
            show_gizmos: show_splines || show_frustum,
            near_plane: 0.25,
            far_plane,
        }
    }

    /// Polls any in-flight real video export thread for live progress + preview frames.
    pub fn poll_export(&mut self) -> Option<ExportProgress> {
        let mut latest = None;
        if let Some(job) = &mut self.active_export {
            while let Ok(p) = job.rx.try_recv() {
                job.last_progress = p.clone();
                latest = Some(p);
            }
        }
        latest
    }

    /// Launches a real offscreen headless `wgpu` + `stage-encode` FFmpeg video export job!
    pub fn start_real_export(
        &mut self,
        project: &StageProject,
        custom_ffmpeg_path: Option<String>,
    ) -> Result<()> {
        let project_clone = project.clone();
        let caps_clone = self.capabilities.clone();
        let cached_assets = self.cached_assets.clone();
        let mut skin_bank_clone = self.skin_bank.clone();
        let has_enabled_clips = project.clips.iter().any(|clip| clip.enabled);
        let has_replay = project.clips.iter().any(|clip| clip.enabled && clip.source_kind != ClipSourceKind::Demo);
        let is_demo = project.saved_world.is_none() && !has_replay;

        let total_frames = (project.timeline.target_duration_secs
            * project.export.fps.max(1) as f64)
            .round()
            .max(1.0) as u64;

        let job_cfg = ExportJobConfig {
            settings: project.export.clone(),
            total_frames,
            peak_nits: project.look.peak_nits,
            tonemapper: project.look.tonemapper,
            contrast: project.look.contrast,
            vanilla: project.look.style == stage_types::VisualStyle::Vanilla,
            custom_ffmpeg_path,
        };

        let (tx, rx) = unbounded();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);

        let initial_progress = ExportProgress {
            frame: 0,
            total_frames,
            fps: 0.0,
            eta_secs: 0.0,
            encoder_name: String::new(),
            backend: ResolvedBackend::Software,
            status: ExportStatus::Preparing,
            preview_rgba: None,
        };

        std::thread::Builder::new()
            .name("stage-video-export".into())
            .spawn(move || {
                let run = || -> Result<()> {
                    let gpu = HeadlessGpuContext::for_mode(project_clone.look.renderer)
                        .context("Failed to initialize headless wgpu device for export")?;
                    let mut renderer = StageRenderer::new(
                        &gpu.device,
                        &gpu.queue,
                        wgpu::TextureFormat::Rgba8Unorm,
                    );
                    if project_clone.look.renderer == stage_types::RenderMode::RayTracing
                        && !renderer.supports_ray_tracing()
                    {
                        tracing::warn!(
                            "Export GPU does not support ray tracing. Using raster lighting."
                        );
                    }
                    renderer.set_vram_budget_mb(project_clone.world.vram_budget_mb);

                    let mut world_state = None;
                    if is_demo {
                        for chunk in build_demo_citadel_chunks().into_iter()
                            .filter(|_| has_enabled_clips)
                        {
                            renderer.upload_chunk(&gpu.device, chunk, Vec3::new(0.0, 90.0, 90.0));
                        }
                    } else {
                        let player = has_replay.then(|| VirtualTimelinePlayer::from_clip_refs(&project_clone.clips)).transpose()?;
                        let (atlas, visuals) = if let Some((_, a, v)) = cached_assets {
                            (a, v)
                        } else {
                            let extra = enabled_extra_pack_paths(&project_clone);
                            let (a, v, stack) = load_default_assets(
                                Some(&project_clone.mc_version),
                                &extra,
                                &AssetBuildConfig::default(),
                            )?;
                            skin_bank_clone = load_player_skins_from_packs(&stack);
                            (Arc::new(a), Arc::new(v))
                        };
                        renderer.upload_atlas(&gpu.device, &gpu.queue, &atlas_to_upload(&atlas));
                        let mut world = WorldMeshManager::new(visuals, project_clone.world.clone());
                        if let Some(path) = project_clone.saved_world.as_deref() {
                            world.attach_saved_world(SavedWorld::open(path)?, &project_clone.mc_version);
                        }
                        world_state = Some((player, world));
                    }

                    let mut uploaded_skin_rev = skin_bank_clone.revision();
                    renderer.upload_player_skins(
                        &gpu.device,
                        &gpu.queue,
                        &skin_bank_to_uploads(&skin_bank_clone),
                    );

                    let mut exporter = VideoExporter::begin(
                        &gpu.device,
                        &job_cfg,
                        &caps_clone,
                        Some(tx.clone()),
                        Arc::clone(&cancel_worker),
                    )?;
                    let (w, h) = exporter.dimensions();
                    let fps = project_clone.export.fps.max(1) as f64;
                    let mut raw_entities: Vec<EntitySnapshot> = Vec::new();
                    let mut last_tick: Option<u64> = None;
                    let mut replay_sky = None;

                    for f in 0..total_frames {
                        if cancel_worker.load(Ordering::Relaxed) {
                            break;
                        }
                        let t_secs = f as f64 / fps;
                        let cam_pose = project_clone
                            .active_camera_at(t_secs)
                            .map(|(_, e)| CameraPose::from(e))
                            .unwrap_or(CameraPose {
                                position: Vec3::new(-45.0, 96.0, 68.0),
                                yaw_deg: 34.0,
                                pitch_deg: -18.0,
                                roll_deg: 0.0,
                                fov_deg: 68.0,
                            });

                        let mut sub_alpha = 1.0_f32;
                        if let Some((player, world)) = &mut world_state {
                            if let Some(player) = player {
                                let exact_tick = output_time_to_replay_tick(
                                    t_secs,
                                    &project_clone.timeline,
                                    player.total_ticks(),
                                );
                                let tick = exact_tick.floor().max(0.0) as u64;
                                sub_alpha = (exact_tick - tick as f64).clamp(0.0, 1.0) as f32;
                                if last_tick != Some(tick) {
                                    let delta = player.seek_to_tick(tick)?;
                                    if delta.full_reset && project_clone.saved_world.is_none() {
                                        renderer.clear_chunks();
                                    }
                                    world.apply_frame_delta(&delta);
                                    for e in &delta.entities {
                                        if e.is_player || e.is_local_player {
                                            let uname = e.username.as_deref().or(e.name.as_deref());
                                            let _ = skin_bank_clone.resolve_or_load(
                                                e.skin_hash.as_deref(),
                                                uname,
                                                e.slim_arms,
                                            );
                                        }
                                    }
                                    if skin_bank_clone.revision() != uploaded_skin_rev {
                                        uploaded_skin_rev = skin_bank_clone.revision();
                                        renderer.upload_player_skins(
                                            &gpu.device,
                                            &gpu.queue,
                                            &skin_bank_to_uploads(&skin_bank_clone),
                                        );
                                    }
                                    raw_entities = delta.entities;
                                    replay_sky = Some((mc_ticks_to_hours(delta.time_of_day_ticks), delta.rain_level));
                                    last_tick = Some(tick);
                                }
                            }
                            world.load_saved_world_sync(cam_pose.position, usize::MAX, || cancel_worker.load(Ordering::Relaxed));
                            if cancel_worker.load(Ordering::Relaxed) { break; }
                            let upd = world.flush_sync(cam_pose.position);
                            for (cx, cz, kind) in upd.removals {
                                renderer.remove_chunk_kind(cx, cz, convert_mesh_kind(kind));
                            }
                            for upload in upd.uploads {
                                renderer.upload_chunk(&gpu.device, convert_chunk_upload(upload), cam_pose.position);
                            }
                        }

                        let eff_look = project_clone.effective_look_at(t_secs, replay_sky);
                        let entities = if is_demo {
                            demo_entities(&project_clone, t_secs as f32)
                        } else {
                            convert_entities(&raw_entities, t_secs as f32, sub_alpha, project_clone.visibility)
                        };
                        let frame = RenderFrameParams {
                            camera: cam_pose,
                            orthographic_height: None,
                            look: eff_look,
                            time_secs: t_secs as f32,
                            render_distance_chunks: project_clone.world.render_distance_chunks,
                            entities,
                            gizmos: Vec::new(),
                            show_gizmos: false,
                            near_plane: 0.25,
                            far_plane: (project_clone.world.render_distance_chunks as f32 * 16.0
                                + 256.0)
                                .max(1024.0),
                        };
                        let hdr_tex = renderer.render_offscreen_hdr(
                            &gpu.device,
                            &gpu.queue,
                            w,
                            h,
                            &frame,
                        );
                        exporter.submit_hdr_frame(&gpu.device, &gpu.queue, hdr_tex)?;
                    }

                    exporter.finish(&gpu.device)?;
                    Ok(())
                };

                if let Err(err) = run() {
                    let _ = tx.send(ExportProgress {
                        frame: 0,
                        total_frames,
                        fps: 0.0,
                        eta_secs: 0.0,
                        encoder_name: String::new(),
                        backend: ResolvedBackend::Unavailable,
                        status: ExportStatus::Failed(format!("{err:#}")),
                        preview_rgba: None,
                    });
                }
            })
            .context("Failed to spawn export worker thread")?;

        self.active_export = Some(ActiveExportJob {
            rx,
            cancel,
            last_progress: initial_progress,
        });
        Ok(())
    }

    pub fn cancel_export(&mut self) {
        if let Some(job) = &self.active_export {
            job.cancel.store(true, Ordering::Relaxed);
        }
    }
}

fn enabled_extra_pack_paths(project: &StageProject) -> Vec<PathBuf> {
    project
        .resource_packs
        .iter()
        .rev()
        .filter(|p| p.enabled && !p.is_vanilla)
        .map(|p| PathBuf::from(&p.filename))
        .filter(|p| p.exists())
        .collect()
}

fn mc_ticks_to_hours(time_of_day_ticks: i64) -> f32 {
    let wrapped = time_of_day_ticks.rem_euclid(24_000) as f32;
    ((wrapped / 1000.0) + 6.0).rem_euclid(24.0)
}

fn recenter_cameras_around(project: &mut StageProject, anchor: Vec3) {
    let target = anchor + Vec3::new(0.0, 12.0, 0.0);
    let dur = project.timeline.target_duration_secs;
    if let Some(track) = project.camera_tracks.first_mut() {
        let offsets = [
            Vec3::new(-44.0, 38.0, 52.0),
            Vec3::new(6.0, 48.0, 62.0),
            Vec3::new(54.0, 42.0, 38.0),
        ];
        track.keyframes.clear();
        for (i, off) in offsets.iter().enumerate() {
            let pos = anchor + *off;
            let dir = (target - pos).normalize_or_zero();
            let yaw_deg = dir.x.atan2(-dir.z).to_degrees();
            let pitch_deg = dir.y.clamp(-0.99, 0.99).asin().to_degrees();
            track.keyframes.push(stage_types::CameraKeyframe {
                id: format!("kf_{}", 101 + i),
                time_secs: dur * (i as f64 / 2.0),
                position: pos,
                yaw_deg,
                pitch_deg,
                roll_deg: 0.0,
                fov_deg: 68.0,
                focal_length_mm: 35.0,
                focus_distance: (target - pos).length(),
                aperture_fstop: 3.5,
                easing: stage_types::EasingKind::EaseInOut,
            });
        }
    }
}
