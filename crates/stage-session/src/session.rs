//! `SessionEngine`: bridges `stage-replay` (`AsyncReplayStream`), `stage-assets`,
//! `stage-world`, `stage-render`, and `stage-encode` into Stage's live 100+ FPS
//! non-blocking studio viewport & deterministic video exporter.

use std::collections::HashMap;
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
    AtlasUpload, ChunkMeshUpload, EntityRenderInstance, EntityVisualKind, MeshBufferData, MeshKind,
    PlayerSkinUpload, RenderFrameParams, StageRenderer, build_camera_gizmos,
    build_demo_citadel_chunks,
};
use stage_replay::{
    AsyncReplayStream, EntityKind, EntitySnapshot, LocalPlayerPov, ReplayFrameDelta,
    VirtualTimelinePlayer,
};
use stage_types::{
    CameraPose, ClipSourceKind, SceneVisibility, StageProject, output_time_to_replay_tick,
};
use stage_world::{PreparedChunk, SavedWorld, WorldMeshManager};
use tracing::{info, warn};

use crate::live_world::LiveWorld;
use crate::offscreen_scene::{FrameAdjustments, FrameSampling, OffscreenScene};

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

pub(crate) fn world_mesh_kind(kind: MeshKind) -> stage_world::MeshKind {
    match kind {
        MeshKind::Full => stage_world::MeshKind::Full,
        MeshKind::Lod(s) => stage_world::MeshKind::Lod(s),
    }
}

/// Zero-overhead conversion from `stage_world::ChunkMeshUpload` to `stage_render::ChunkMeshUpload`
/// (both use the exact locked 32-byte `TerrainVertex` layout).
pub fn convert_chunk_upload(u: stage_world::ChunkMeshUpload) -> ChunkMeshUpload {
    fn conv_buf(b: stage_world::MeshBufferData) -> MeshBufferData {
        MeshBufferData {
            vertices: bytemuck::allocation::cast_vec(b.vertices),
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

pub(crate) fn skin_bank_to_uploads(bank: &PlayerSkinBank) -> Vec<PlayerSkinUpload> {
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
                EntityKind::Villager
                | EntityKind::Zombie
                | EntityKind::Skeleton
                | EntityKind::Creeper
                | EntityKind::Quadruped
                | EntityKind::GenericMob => visibility.mobs,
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

pub(crate) fn demo_entities(project: &StageProject, anim_secs: f32) -> Vec<EntityRenderInstance> {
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

type ChunkUploadKey = (i32, i32, MeshKind);

struct PreparedReplayDelta {
    delta: ReplayFrameDelta,
    prepared: Vec<PreparedChunk>,
}

/// O(1)-indexed GPU upload queue keyed by `(cx, cz, kind)`.
///
/// Sorts keys farthest-first only when entries are added/removed or the camera crosses a chunk
/// boundary, avoiding per-frame `hypot()` sorting and O(M*N) `Vec::retain` pruning.
#[derive(Default)]
struct PendingGpuUploads {
    bytes: usize,
    entries: HashMap<ChunkUploadKey, ChunkMeshUpload>,
    order: Vec<ChunkUploadKey>,
    last_sort_cam_chunk: Option<(i32, i32)>,
    dirty: bool,
}

impl PendingGpuUploads {
    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
        self.order.clear();
        self.last_sort_cam_chunk = None;
        self.dirty = false;
    }

    fn insert(&mut self, upload: ChunkMeshUpload) {
        let key = (upload.cx, upload.cz, upload.kind);
        self.bytes += upload.mesh_bytes();
        if let Some(old) = self.entries.insert(key, upload) {
            self.bytes -= old.mesh_bytes();
        } else {
            self.order.push(key);
            self.dirty = true;
        }
    }

    fn remove(&mut self, key: &ChunkUploadKey) {
        if let Some(old) = self.entries.remove(key) {
            self.bytes -= old.mesh_bytes();
            // Stale keys in `order` are skipped lazily in `pop_nearest` and pruned on re-sort.
            self.dirty = true;
        }
    }

    fn ensure_sorted(&mut self, cam_chunk: (i32, i32)) {
        if !self.dirty && self.last_sort_cam_chunk == Some(cam_chunk) {
            return;
        }
        self.order.retain(|k| self.entries.contains_key(k));
        let (cam_cx, cam_cz) = cam_chunk;
        // Sort farthest-first so `pop()` yields the nearest chunk first.
        self.order.sort_unstable_by(|a, b| {
            let da_x = (a.0 - cam_cx) as i64;
            let da_z = (a.1 - cam_cz) as i64;
            let db_x = (b.0 - cam_cx) as i64;
            let db_z = (b.1 - cam_cz) as i64;
            let da_sq = da_x * da_x + da_z * da_z;
            let db_sq = db_x * db_x + db_z * db_z;
            db_sq.cmp(&da_sq)
        });
        self.last_sort_cam_chunk = Some(cam_chunk);
        self.dirty = false;
    }

    fn pop_nearest(&mut self, cam_pos: Vec3) -> Option<ChunkMeshUpload> {
        if self.entries.is_empty() {
            return None;
        }
        let cam_chunk = (
            (cam_pos.x / 16.0).floor() as i32,
            (cam_pos.z / 16.0).floor() as i32,
        );
        self.ensure_sorted(cam_chunk);
        while let Some(key) = self.order.pop() {
            if let Some(upload) = self.entries.remove(&key) {
                self.bytes -= upload.mesh_bytes();
                return Some(upload);
            }
        }
        None
    }
}

fn pending_encoder_capabilities() -> EncoderCapabilityReport {
    EncoderCapabilityReport {
        platform: std::env::consts::OS.to_string(),
        gpu_name: None,
        gpu_vram_mb: None,
        has_nvidia_gpu: false,
        has_nvenc_av1_hw: false,
        ffmpeg_path: "probing...".to_string(),
        ffmpeg_found: false,
        ffmpeg_version: None,
        ffmpeg_major: 0,
        ffmpeg_minor: 0,
        ffmpeg_gte_7: false,
        available_encoders: Vec::new(),
        codecs: Vec::new(),
    }
}

fn spawn_encoder_probe(custom_ffmpeg_path: Option<String>) -> Receiver<EncoderCapabilityReport> {
    let (tx, rx) = unbounded();
    let thread_tx = tx.clone();
    let spawned = std::thread::Builder::new()
        .name("stage-encoder-probe".into())
        .spawn(move || {
            let report = crate::video_tools::probe(custom_ffmpeg_path.as_deref());
            let _ = thread_tx.send(report);
        });
    if spawned.is_err() {
        let _ = tx.send(pending_encoder_capabilities());
    }
    rx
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
    encoder_probe_rx: Option<Receiver<EncoderCapabilityReport>>,

    // Active real-replay async session state (None when in synthetic Demo Citadel mode)
    stream: Option<AsyncReplayStream>,
    world: Option<LiveWorld>,
    live_pt: Option<bool>,
    pending_gpu_uploads: PendingGpuUploads,
    cached_assets: Option<(String, Arc<TextureAtlas>, Arc<BlockRegistryVisuals>)>,
    skin_bank: PlayerSkinBank,
    uploaded_skin_revision: u64,
    last_requested_tick: Option<u64>,
    live_entities: Vec<EntitySnapshot>,
    live_local_player: Option<LocalPlayerPov>,
    live_world_tod_hours: Option<f32>,
    live_rain_level: f32,
    last_world_settings_sig: (u32, u32, bool, bool, u32, u32, u32, u8),

    // FPS tracking
    last_frame_instant: Instant,
    smoothed_fps: f32,
    last_upload_ms: f32,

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
        let encoder_probe_rx = Some(spawn_encoder_probe(None));
        let mut renderer = StageRenderer::new(&device, &queue, target_format);
        for chunk in build_demo_citadel_chunks() {
            renderer.upload_chunk(&device, chunk, Vec3::new(0.0, 90.0, 90.0));
        }

        let skin_bank = PlayerSkinBank::new_procedural();
        let skin_uploads = skin_bank_to_uploads(&skin_bank);
        renderer.upload_player_skins(&device, &queue, &skin_uploads);
        let uploaded_skin_revision = skin_bank.revision();

        progress("Finalizing viewport");
        let capabilities = pending_encoder_capabilities();

        Self {
            device,
            queue,
            renderer: Arc::new(Mutex::new(renderer)),
            capabilities,
            encoder_probe_rx,
            stream: None,
            world: None,
            live_pt: None,
            pending_gpu_uploads: PendingGpuUploads::default(),
            cached_assets: None,
            skin_bank,
            uploaded_skin_revision,
            last_requested_tick: None,
            live_entities: Vec::new(),
            live_local_player: None,
            live_world_tod_hours: None,
            live_rain_level: 0.0,
            last_world_settings_sig: (0, 0, false, false, 0, 0, 0, 0),
            last_frame_instant: Instant::now(),
            smoothed_fps: 120.0,
            last_upload_ms: 0.0,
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
        self.world.as_ref().is_some_and(LiveWorld::active)
    }

    pub fn is_exporting(&self) -> bool {
        self.active_export.as_ref().is_some_and(|job| {
            matches!(
                job.last_progress.status,
                ExportStatus::Preparing | ExportStatus::Encoding | ExportStatus::Finalizing
            )
        })
    }

    /// Time spent draining GPU chunk uploads on the most recent frame (milliseconds).
    pub fn last_upload_ms(&self) -> f32 {
        self.last_upload_ms
    }

    /// Number of meshed chunks currently queued for GPU upload.
    pub fn pending_upload_count(&self) -> usize {
        self.pending_gpu_uploads.len()
    }

    /// Time spent rendering the most recent viewport frame (milliseconds).
    pub fn last_render_ms(&self) -> f32 {
        self.renderer.lock().last_render_ms()
    }

    /// Stats from the most recent hardware path-traced frame, if any.
    pub fn pt_stats(&self) -> Option<stage_render::PathTracerStats> {
        self.renderer.lock().pt_stats()
    }

    /// Cleanly detaches and drops the hardware path tracer backend before GPU shutdown.
    pub fn detach_path_tracer(&self) {
        self.renderer.lock().detach_path_tracer();
    }

    /// Returns `(loaded_chunks, target_chunks)` for world streaming progress UI.
    pub fn cached_regions(&self) -> usize {
        self.world
            .as_ref()
            .map_or(0, |w| w.read(|m| m.cached_regions()))
    }
    pub fn world_loading_progress(&self) -> (usize, usize) {
        self.world.as_ref().map_or((0, 0), LiveWorld::progress)
    }

    /// Number of background chunk meshing jobs still in flight.
    pub fn world_pending_mesh_jobs(&self) -> usize {
        self.world.as_ref().map_or(0, LiveWorld::pending)
    }

    /// Saved `.mca` region coordinates `(rx, rz)` discovered in the open world.
    pub fn world_saved_region_coords(&self) -> Vec<(i32, i32)> {
        self.world
            .as_ref()
            .map_or_else(Vec::new, |w| w.read(WorldMeshManager::saved_region_coords))
    }

    /// Summary of loaded chunks `(cx, cz, surface_y)` for minimap rendering.
    pub fn world_loaded_chunk_summary(&self) -> Vec<(i32, i32, i16)> {
        self.world
            .as_ref()
            .map_or_else(Vec::new, |w| w.read(WorldMeshManager::loaded_chunk_summary))
    }

    /// Non-blocking poll for a completed background FFmpeg/encoder probe.
    /// Returns `true` when new capability results were installed.
    pub fn poll_encoder_probe(&mut self) -> bool {
        let Some(rx) = &self.encoder_probe_rx else {
            return false;
        };
        match rx.try_recv() {
            Ok(report) => {
                self.capabilities = report;
                self.encoder_probe_rx = None;
                info!(
                    "Stage encoder probe: gpu={:?}, ffmpeg={} ({:?})",
                    self.capabilities.gpu_name,
                    self.capabilities.ffmpeg_path,
                    self.capabilities.ffmpeg_version
                );
                true
            }
            Err(crossbeam_channel::TryRecvError::Empty) => false,
            Err(crossbeam_channel::TryRecvError::Disconnected) => {
                self.encoder_probe_rx = None;
                false
            }
        }
    }

    /// Returns `true` while a background FFmpeg/encoder probe is still running.
    pub fn is_probing_encoders(&self) -> bool {
        self.encoder_probe_rx.is_some()
    }

    /// Lazily polls any pending background encoder probe and returns the current report.
    pub fn capabilities(&mut self) -> &EncoderCapabilityReport {
        self.poll_encoder_probe();
        &self.capabilities
    }

    /// Starts a non-blocking background re-probe of FFmpeg and hardware encoders.
    pub fn reprobe_encoders_async(&mut self, custom_ffmpeg_path: Option<String>) {
        self.encoder_probe_rx = Some(spawn_encoder_probe(custom_ffmpeg_path));
    }

    fn ensure_capabilities_ready(&mut self) {
        if let Some(rx) = self.encoder_probe_rx.take()
            && let Ok(report) = rx.recv()
        {
            self.capabilities = report;
            info!(
                "Stage encoder probe: gpu={:?}, ffmpeg={} ({:?})",
                self.capabilities.gpu_name,
                self.capabilities.ffmpeg_path,
                self.capabilities.ffmpeg_version
            );
        }
    }

    pub fn reprobe_encoders(&mut self, custom_ffmpeg_path: Option<&str>) {
        self.encoder_probe_rx = None;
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
                Vec3::new(
                    lp.position.x as f32,
                    lp.position.y as f32,
                    lp.position.z as f32,
                ),
            ));
        }
        for e in &self.live_entities {
            if e.is_player || e.is_local_player {
                let p = Vec3::new(
                    e.position.x as f32,
                    e.position.y as f32,
                    e.position.z as f32,
                );
                let display_name = e
                    .username
                    .clone()
                    .or_else(|| e.name.clone())
                    .unwrap_or_else(|| format!("Player#{}", e.entity_id));
                if targets
                    .iter()
                    .any(|(_, tp)| (*tp - p).length_squared() < 1.0)
                {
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
            && let Some((bmin, bmax)) = world.read(|w| w.store().world_bounds())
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
            return Vec3::new(
                lp.position.x as f32,
                lp.position.y as f32,
                lp.position.z as f32,
            );
        }
        if let Some(w) = &self.world
            && let Some(c) = w.read(|w| w.store().world_center().or_else(|| w.saved_spawn()))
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
        let (atlas, visuals, stack) = load_default_assets(
            Some(mc_version),
            extra_pack_paths,
            &AssetBuildConfig::default(),
        )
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
        if let Some(world) = &self.world {
            world.edit(|w| w.set_registry(visuals));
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
        let has_replay = project
            .clips
            .iter()
            .any(|clip| clip.enabled && clip.source_kind != ClipSourceKind::Demo);
        let saved = project
            .saved_world
            .as_deref()
            .map(SavedWorld::open)
            .transpose()?;
        if !has_replay {
            let saved_world = if let Some(saved) = saved {
                let version = saved.version.clone();
                let mut anchor = saved.spawn;
                let extra_packs = enabled_extra_pack_paths(project);
                let (_, visuals) = self.ensure_assets_loaded(&version, &extra_packs, false)?;
                let mut world = WorldMeshManager::new(visuals, project.world.clone());
                world.attach_saved_world(saved, &version);
                project.mc_version = version;
                world.load_saved_world_sync(anchor, 12, || false);
                if world.store().chunk_count() == 0 {
                    if let Some(err) = world.saved_last_error() {
                        anyhow::bail!(
                            "Loaded 0 chunks from Minecraft world ({} unreadable; first error: {err})",
                            world.saved_failed_chunks()
                        );
                    }
                    anyhow::bail!(
                        "Loaded 0 chunks from Minecraft world near ({:.0}, {:.0}, {:.0})",
                        anchor.x,
                        anchor.y,
                        anchor.z
                    );
                }
                if let Some((bmin, bmax)) = world.store().world_bounds() {
                    anchor = Vec3::new(
                        (bmin[0] + bmax[0]) as f32 * 0.5,
                        bmin[1] as f32 * 0.25 + bmax[1] as f32 * 0.75,
                        (bmin[2] + bmax[2]) as f32 * 0.5,
                    );
                }
                if initialize_cameras {
                    recenter_cameras_around(project, anchor);
                }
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
            if let Some((world, anchor)) = saved_world {
                self.start_live_world(world, anchor)?;
                return Ok(format!(
                    "Opened Minecraft world · MC {}",
                    project.mc_version
                ));
            }
            let mut r = self.renderer.lock();
            r.clear_chunks();
            if has_enabled_clips {
                for chunk in build_demo_citadel_chunks() {
                    r.upload_chunk(&self.device, chunk, Vec3::new(0.0, 90.0, 90.0));
                }
            }
            return Ok(if has_enabled_clips {
                "Loaded Demo Citadel 3D scene"
            } else {
                "Timeline has no enabled clips"
            }
            .into());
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
            if !accepted
                .peek()
                .is_some_and(|clip| clip.source_ref_idx == Some(index))
            {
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

        let mut delta = player
            .seek_to_tick(target_tick)
            .context("Failed to decode initial replay frame")?;

        world.take_frame_delta(&mut delta);
        self.live_entities = delta.entities;
        self.live_local_player = delta.local_player;
        self.live_world_tod_hours = Some(mc_ticks_to_hours(delta.time_of_day_ticks));
        self.live_rain_level = delta.rain_level;
        self.last_requested_tick = Some(target_tick);
        self.sync_entity_skins_to_gpu();

        let anchor = delta
            .local_player
            .map(|p| {
                Vec3::new(
                    p.position.x as f32,
                    p.position.y as f32,
                    p.position.z as f32,
                )
            })
            .or_else(|| world.store().world_center())
            .or_else(|| world.saved_spawn())
            .unwrap_or(Vec3::new(0.0, 68.0, 0.0));

        if initialize_cameras {
            recenter_cameras_around(project, anchor);
        }

        let loaded = world.store().chunk_count();
        self.start_live_world(world, anchor)?;
        let clip_count = player.clip_count();
        let mut summary =
            format!("Loaded {clip_count} clip(s) · {loaded} chunks · MC {detected_ver}",);
        if skipped > 0 {
            use std::fmt::Write as _;
            let _ = write!(summary, " | {skipped} unreadable clip(s) disabled");
        }
        info!(
            "{summary} @ anchor=({:.1}, {:.1}, {:.1})",
            anchor.x, anchor.y, anchor.z
        );

        // Move the initialized player onto the dedicated non-blocking background streamer,
        // running `PreparedChunk::prepare_all` inside the worker thread!
        self.stream = Some(AsyncReplayStream::spawn_with_prepare(
            player,
            |mut delta| {
                let prepared = PreparedChunk::prepare_all(std::mem::take(&mut delta.loaded_chunks));
                PreparedReplayDelta { delta, prepared }
            },
        ));
        Ok(summary)
    }

    fn start_live_world(&mut self, mut world: WorldMeshManager, anchor: Vec3) -> Result<()> {
        let budget = world.settings().vram_budget_mb;
        if let Some(queue) = crate::live_faces::spawn(&self.device, &self.queue) {
            world.set_face_queue(queue);
        }
        self.world = Some(LiveWorld::spawn(world, anchor)?);
        self.live_pt = None;
        self.pending_gpu_uploads.clear();
        let mut renderer = self.renderer.lock();
        renderer.clear_chunks();
        renderer.set_vram_budget_mb(budget);
        Ok(())
    }

    /// Time-budgeted GPU chunk upload drainer, prioritizing chunks closest to the camera.
    fn drain_budgeted_gpu_uploads(&mut self, cam_pos: Vec3) {
        if self.pending_gpu_uploads.is_empty() {
            self.last_upload_ms = 0.0;
            return;
        }
        let backlog = self.pending_gpu_uploads.len();
        // Estimate how much of a 60 Hz frame is available after rendering.
        // Allow larger bursts under memory pressure, and retain a minimum
        // service rate even when path tracing exceeds the frame target.
        let render_ms = 1000.0 / self.smoothed_fps.max(1.0) - self.last_upload_ms;
        let pressure = self.pending_gpu_uploads.bytes >= 64 << 20 || backlog >= 512;
        let (floor, ceiling) = if pressure { (4.0, 12.0) } else { (1.5, 6.0) };
        let budget_secs = (16.67 - render_ms).clamp(floor, ceiling) * 0.001;
        let max_uploads = if pressure { 512 } else { 256 };
        let start = Instant::now();
        let mut uploaded = 0usize;
        let mut r = self.renderer.lock();
        // The OptiX worker builds acceleration structures asynchronously.
        // Leave excess uploads in our bounded, replaceable priority queue.
        while r.pending_pt_bytes() < 128 << 20 {
            let Some(up) = self.pending_gpu_uploads.pop_nearest(cam_pos) else {
                break;
            };
            r.upload_live_chunk(&self.device, up, cam_pos, self.live_pt == Some(true));
            uploaded += 1;
            if uploaded >= max_uploads
                || (uploaded.is_multiple_of(4) && start.elapsed().as_secs_f32() >= budget_secs)
            {
                break;
            }
        }
        self.last_upload_ms = start.elapsed().as_secs_f32() * 1000.0;
    }

    /// Per-frame studio pump: sends non-blocking coalescing seek requests to `AsyncReplayStream`,
    /// polls completed deltas and background meshes, drains budgeted GPU uploads,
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

        // Lazily harvest completed background FFmpeg probe without blocking the UI thread.
        self.poll_encoder_probe();

        // Sync world settings changes live
        let ws = &project.world;
        let sig = (
            ws.render_distance_chunks,
            ws.near_detail_chunks,
            ws.keep_unloaded_chunks,
            ws.distant_horizons_lods,
            ws.vram_budget_mb,
            ws.ram_budget_mb,
            ws.shadow_resolution,
            ws.lod_quality,
        );
        if sig != self.last_world_settings_sig {
            self.last_world_settings_sig = sig;
            self.renderer
                .lock()
                .set_shadow_resolution(&self.device, ws.shadow_resolution);
            self.renderer.lock().set_vram_budget_mb(ws.vram_budget_mb);
            if let Some(world) = &mut self.world {
                world.edit(|w| w.update_settings(ws.clone()));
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

            while let Some(ev) = stream.poll_prepared::<PreparedReplayDelta>() {
                match ev {
                    Ok(step) => {
                        world.edit(|w| w.apply_prepared_delta(&step.delta, step.prepared));
                        self.live_entities = step.delta.entities;
                        if step.delta.local_player.is_some() {
                            self.live_local_player = step.delta.local_player;
                        }
                        self.live_world_tod_hours =
                            Some(mc_ticks_to_hours(step.delta.time_of_day_ticks));
                        self.live_rain_level = step.delta.rain_level;
                        skins_may_have_changed = true;
                    }
                    Err(err) => {
                        warn!("Async replay stream error: {err}");
                    }
                }
            }
        }
        if let Some(world) = &mut self.world {
            let pt = project.look.renderer == stage_types::RenderMode::PathTracing
                && self.renderer.lock().supports_path_tracing();
            if self
                .live_pt
                .replace(pt)
                .is_some_and(|previous| previous != pt)
            {
                // A renderer change invalidates only GPU geometry. Reuse the
                // decoded columns and feed the new backend nearest-first.
                self.renderer.lock().clear_chunks();
                self.pending_gpu_uploads.clear();
                world.edit(|w| w.invalidate_renderer());
            }
            let (budget, lost) = {
                let mut r = self.renderer.lock();
                (r.mesh_budget_bytes(pt), r.take_lost_chunks(pt))
            };
            world.set_mesh_budget(budget);
            if !lost.is_empty() {
                let lost: Vec<_> = lost
                    .into_iter()
                    .map(|(cx, cz, kind)| (cx, cz, world_mesh_kind(kind)))
                    .collect();
                world.edit(|w| w.restore_meshes(&lost));
            }
            let (stats, batches) = world.poll(camera.position);
            polled_world_stats = Some(stats);
            for updates in batches {
                if !updates.removals.is_empty() {
                    let mut r = self.renderer.lock();
                    for (cx, cz, kind) in updates.removals {
                        let kind = convert_mesh_kind(kind);
                        self.pending_gpu_uploads.remove(&(cx, cz, kind));
                        r.remove_chunk_kind(cx, cz, kind);
                    }
                }
                for up in updates.uploads {
                    self.pending_gpu_uploads.insert(convert_chunk_upload(up));
                }
            }
        }

        // 2. Time-budgeted GPU chunk upload drain.
        self.drain_budgeted_gpu_uploads(camera.position);
        if let Some(world) = &self.world {
            world.feedback(
                self.pending_gpu_uploads.len(),
                self.pending_gpu_uploads.bytes,
            );
        }

        if let Some(stats) = polled_world_stats {
            let r_stats = self.renderer.lock().stats();
            let mut tel = stats.into_telemetry(
                self.smoothed_fps,
                1000.0 / self.smoothed_fps.max(1.0),
                &project.world,
            );
            tel.vram_used_mb = match self.renderer.lock().pt_usage() {
                Some(usage) if self.live_pt == Some(true) => (usage.geometry_bytes >> 20) as u32,
                _ => ((r_stats.vram_bytes >> 20) as u32).max(tel.vram_used_mb),
            };
            project.telemetry = tel;
        } else {
            let r_stats = self.renderer.lock().stats();
            project.telemetry.fps = self.smoothed_fps;
            project.telemetry.frame_time_ms = 1000.0 / self.smoothed_fps.max(1.0);
            project.telemetry.chunks_full = r_stats.chunks_full;
            project.telemetry.chunks_lod = r_stats.chunks_lod;
            project.telemetry.vram_used_mb = ((r_stats.vram_bytes / (1024 * 1024)) as u32).max(16);
            project.telemetry.vram_budget_mb = project.world.vram_budget_mb;
            project.telemetry.ram_budget_mb = project.world.ram_budget_mb;
        }

        if skins_may_have_changed {
            self.sync_entity_skins_to_gpu();
        }

        let eff_look = project.effective_look_at(
            project.timeline.playhead_secs,
            self.live_world_tod_hours
                .map(|tod| (tod, self.live_rain_level)),
        );
        let entities = if self.is_real_replay_loaded() {
            convert_entities(
                &self.live_entities,
                elapsed_secs,
                sub_tick_alpha,
                project.visibility,
            )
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
            ..Default::default()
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
        self.ensure_capabilities_ready();
        let project_clone = project.clone();
        let caps_clone = self.capabilities.clone();
        let cached_assets = self
            .cached_assets
            .as_ref()
            .map(|(_, atlas, visuals)| (Arc::clone(atlas), Arc::clone(visuals)));
        let skins = self.skin_bank.clone();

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
                    let mut scene = OffscreenScene::new(&project_clone, cached_assets, skins)?;
                    let mut exporter = VideoExporter::begin(
                        &scene.gpu.device,
                        &job_cfg,
                        &caps_clone,
                        Some(tx.clone()),
                        Arc::clone(&cancel_worker),
                    )?;
                    let (w, h) = exporter.dimensions();
                    let fps = project_clone.export.fps.max(1) as f64;
                    let sampling = FrameSampling::for_export(&project_clone.export);
                    let cancelled = || cancel_worker.load(Ordering::Relaxed);

                    for f in 0..total_frames {
                        if cancelled() {
                            break;
                        }
                        let Some(frame) = scene.prepare_frame(
                            &project_clone,
                            f as f64 / fps,
                            FrameAdjustments::default(),
                            sampling,
                            cancelled,
                        )?
                        else {
                            break;
                        };
                        let hdr_tex = scene.renderer.render_offscreen_hdr(
                            &scene.gpu.device,
                            &scene.gpu.queue,
                            w,
                            h,
                            &frame,
                        );
                        exporter.submit_hdr_frame(&scene.gpu.device, &scene.gpu.queue, hdr_tex)?;
                    }

                    exporter.finish(&scene.gpu.device)?;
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

pub fn enabled_extra_pack_paths(project: &StageProject) -> Vec<PathBuf> {
    project
        .resource_packs
        .iter()
        .rev()
        .filter(|p| p.enabled && !p.is_vanilla)
        .map(|p| PathBuf::from(&p.filename))
        .filter(|p| p.exists())
        .collect()
}

pub(crate) fn mc_ticks_to_hours(time_of_day_ticks: i64) -> f32 {
    let wrapped = time_of_day_ticks.rem_euclid(24_000) as f32;
    ((wrapped / 1000.0) + 6.0).rem_euclid(24.0)
}

fn recenter_cameras_around(project: &mut StageProject, anchor: Vec3) {
    let target = anchor + Vec3::new(0.0, 12.0, 0.0);
    let dur = project.timeline.target_duration_secs;
    let track_offsets: &[&[Vec3]] = &[
        &[
            Vec3::new(-44.0, 38.0, 52.0),
            Vec3::new(6.0, 48.0, 62.0),
            Vec3::new(54.0, 42.0, 38.0),
        ],
        &[Vec3::new(-28.0, 18.0, 34.0), Vec3::new(24.0, 22.0, 30.0)],
        &[Vec3::new(18.0, 14.0, -22.0), Vec3::new(-14.0, 16.0, -18.0)],
    ];
    for (track_idx, track) in project.camera_tracks.iter_mut().enumerate() {
        let offsets = track_offsets[track_idx.min(track_offsets.len() - 1)];
        let denom = (offsets.len().saturating_sub(1)).max(1) as f64;
        track.keyframes.clear();
        for (i, off) in offsets.iter().enumerate() {
            let pos = anchor + *off;
            let dir = (target - pos).normalize_or_zero();
            let yaw_deg = dir.x.atan2(-dir.z).to_degrees();
            let pitch_deg = dir.y.clamp(-0.99, 0.99).asin().to_degrees();
            track.keyframes.push(stage_types::CameraKeyframe {
                id: format!("kf_{}", 101 + track_idx * 10 + i),
                time_secs: dur * (i as f64 / denom),
                position: pos,
                yaw_deg,
                pitch_deg,
                roll_deg: 0.0,
                fov_deg: if track_idx == 2 { 50.0 } else { 68.0 },
                focal_length_mm: if track_idx == 2 { 50.0 } else { 35.0 },
                focus_distance: (target - pos).length(),
                aperture_fstop: 3.5,
                easing: stage_types::EasingKind::EaseInOut,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_upload(cx: i32, cz: i32, kind: MeshKind, marker: f32) -> ChunkMeshUpload {
        ChunkMeshUpload {
            cx,
            cz,
            kind,
            aabb_min: [marker, 0.0, 0.0],
            aabb_max: [marker, 1.0, 1.0],
            opaque: MeshBufferData::default(),
            cutout: MeshBufferData::default(),
            translucent: MeshBufferData::default(),
        }
    }

    #[test]
    fn pending_gpu_uploads_pops_nearest_replaces_and_removes() {
        let mut q = PendingGpuUploads::default();
        assert!(q.is_empty());

        q.insert(dummy_upload(10, 0, MeshKind::Full, 1.0));
        q.insert(dummy_upload(1, 0, MeshKind::Full, 2.0));
        q.insert(dummy_upload(5, 0, MeshKind::Lod(1), 3.0));
        // Replace existing entry in place without duplicating it.
        q.insert(dummy_upload(1, 0, MeshKind::Full, 20.0));
        // Remove the middle entry.
        q.remove(&(5, 0, MeshKind::Lod(1)));

        let first = q.pop_nearest(Vec3::ZERO).expect("nearest chunk");
        assert_eq!((first.cx, first.cz, first.kind), (1, 0, MeshKind::Full));
        assert_eq!(first.aabb_min[0], 20.0);

        let second = q.pop_nearest(Vec3::ZERO).expect("remaining chunk");
        assert_eq!((second.cx, second.cz, second.kind), (10, 0, MeshKind::Full));
        assert!(q.is_empty());
        assert!(q.pop_nearest(Vec3::ZERO).is_none());
    }
}
