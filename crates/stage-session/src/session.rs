//! `SessionEngine`: bridges `stage-replay` (`AsyncReplayStream`), `stage-assets`,
//! `stage-world`, `stage-render`, and `stage-encode` into Stage's live 100+ FPS
//! non-blocking studio viewport & deterministic video exporter.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use crossbeam_channel::{Receiver, unbounded};
use glam::{Mat4, Vec3};
use parking_lot::Mutex;
use stage_assets::{PlayerSkinBank, TextureAtlas};
use stage_encode::EncoderCapabilityReport;
use stage_render::{
    AtlasUpload, ChunkMeshUpload, EntityRenderInstance, EntityVisualKind, MeshBufferData, MeshKind,
    ModelPart, PlayerSkinUpload, RenderFrameParams, StageRenderer, build_camera_gizmos,
    build_demo_citadel_chunks,
};
use stage_replay::{
    AsyncReplayStream, EntityKind, EntitySnapshot, LocalPlayerPov, ReplayFrameDelta,
};
use stage_types::{
    CameraPose, EvaluatedCamera, OverlayPicture, SceneVisibility, StageProject,
    output_time_to_replay_tick,
};
use stage_world::{PreparedChunk, WorldMeshManager, WorldStore};
use tracing::{info, warn};

use crate::live_preview::LivePreview;
use crate::live_world::LiveWorld;
use crate::loader::{LoadedScene, SceneAssets, SceneLoad};
use crate::lut_cache::LutCache;
use crate::overlay::{Canvas, OverlayPainter};
use crate::still::{CachedAssets, StillJob};
use crate::video_export::ExportInput;
use stage_types::RenderMode;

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
        EntityKind::ItemFrame => EntityVisualKind::Model,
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

/// How far arms and legs swing in a second.
pub(crate) const LIMB_SPEED: f32 = 6.0;

const fn is_mob(kind: EntityKind) -> bool {
    matches!(
        kind,
        EntityKind::Villager
            | EntityKind::Zombie
            | EntityKind::Skeleton
            | EntityKind::Creeper
            | EntityKind::Quadruped
            | EntityKind::GenericMob
    )
}

/// Reads the skins and item pictures that entities need.
pub(crate) fn load_pictures(bank: &mut PlayerSkinBank, entities: &[EntitySnapshot]) {
    for entity in entities {
        if entity.is_player || entity.is_local_player {
            let name = entity.username.as_deref().or(entity.name.as_deref());
            bank.resolve_or_load(entity.skin_hash.as_deref(), name, entity.slim_arms);
        }
        if entity.kind == EntityKind::ItemFrame {
            bank.model_shape(FRAME_MODEL);
        }
        if let Some(item) = &entity.item {
            bank.item_shape(item);
        }
    }
}

const FRAME_MODEL: &str = "block/item_frame";

fn dropped_item(entity: &EntitySnapshot, pictures: &PlayerSkinBank) -> Vec<ModelPart> {
    let Some(shape) = entity.item.as_ref().and_then(|item| pictures.shape(item)) else {
        return Vec::new();
    };
    let (scale, height) = if shape.flat {
        (0.5, 0.25)
    } else {
        (0.25, 0.19)
    };
    let transform = Mat4::from_translation(Vec3::Y * height)
        * Mat4::from_scale(Vec3::splat(scale))
        * Mat4::from_translation(Vec3::splat(-0.5));
    vec![ModelPart { shape, transform }]
}

/// Turns the model of a frame, whose back looks to +Z, to its wall.
fn frame_facing(facing: u8) -> Mat4 {
    let (pitch, yaw) = match facing {
        0 => (90.0, 180.0),
        1 => (-90.0, 180.0),
        2 => (0.0, 0.0),
        4 => (0.0, 90.0),
        5 => (0.0, -90.0),
        _ => (0.0, 180.0f32),
    };
    Mat4::from_rotation_x(f32::to_radians(pitch)) * Mat4::from_rotation_y(yaw.to_radians())
}

/// The wood against the wall and the item in front of it, as the game places them.
fn frame_parts(entity: &EntitySnapshot, pictures: &PlayerSkinBank) -> Vec<ModelPart> {
    let facing = frame_facing(entity.facing);
    let corner = Mat4::from_translation(Vec3::splat(-0.5));
    let mut parts = Vec::new();
    if !entity.invisible
        && let Some(shape) = pictures.shape(FRAME_MODEL)
    {
        let transform = facing * corner;
        parts.push(ModelPart { shape, transform });
    }
    if let Some(shape) = entity.item.as_ref().and_then(|item| pictures.shape(item)) {
        let depth = if entity.invisible { 0.5 } else { 0.4375 };
        let turn = f32::from(entity.item_rotation) * std::f32::consts::FRAC_PI_4;
        // Pictures look away from the wall, blocks are half as large.
        let (scale, about) = if shape.flat {
            (0.5, std::f32::consts::PI)
        } else {
            (0.25, 0.0)
        };
        let transform = facing
            * Mat4::from_translation(Vec3::Z * depth)
            * Mat4::from_rotation_z(turn)
            * Mat4::from_rotation_y(about)
            * Mat4::from_scale(Vec3::splat(scale))
            * corner;
        parts.push(ModelPart { shape, transform });
    }
    parts
}

pub fn convert_entities(
    snaps: &[EntitySnapshot],
    anim_secs: f32,
    sub_tick_alpha: f32,
    visibility: SceneVisibility,
    pictures: &PlayerSkinBank,
) -> Vec<EntityRenderInstance> {
    let alpha = sub_tick_alpha.clamp(0.0, 1.0);
    snaps
        .iter()
        .filter(|entity| {
            // An invisible frame still shows its item.
            if entity.invisible && entity.kind != EntityKind::ItemFrame {
                return false;
            }
            if entity.is_player || entity.is_local_player {
                return visibility.players;
            }
            match entity.kind {
                EntityKind::Player => visibility.players,
                kind if is_mob(kind) => visibility.mobs,
                _ => visibility.other_entities,
            }
        })
        .map(|e| {
            let pos = e.interpolated_position(alpha);
            let yaw_deg = e.interpolated_yaw_deg(alpha);
            let speed = e.velocity.length();
            let step_dist = (e.position - e.prev_position).length() as f32;
            let motion = speed.max(step_dist * 4.0);
            let is_frame = e.kind == EntityKind::ItemFrame;
            let pos = if is_frame {
                // Frames belong to a block, whichever place within it the packet names.
                e.position.as_vec3().floor() + Vec3::splat(0.5)
            } else {
                pos
            };
            EntityRenderInstance {
                id: e.entity_id,
                kind: map_entity_kind(e),
                position: [pos.x, pos.y, pos.z],
                yaw_rad: yaw_deg.to_radians(),
                pitch_rad: e.pitch_deg.to_radians(),
                body_yaw_rad: e.head_yaw_deg.to_radians(),
                limb_swing: anim_secs * LIMB_SPEED + (e.entity_id as f32 * 0.7),
                limb_swing_amount: (motion * 2.5).clamp(0.0, 1.0),
                scale: 1.0,
                color_rgba: entity_color(e),
                sneaking: e.sneaking,
                skin_hash: e.skin_hash.clone(),
                slim_arms: e.slim_arms,
                username: e.username.clone().or_else(|| e.name.clone()),
                is_mob: is_mob(e.kind),
                parts: if is_frame {
                    frame_parts(e, pictures)
                } else {
                    dropped_item(e, pictures)
                },
                ..Default::default()
            }
        })
        .collect()
}

/// Lights entities like the blocks around them.
pub(crate) fn light_entities(store: &WorldStore, entities: &mut [EntityRenderInstance]) {
    for entity in entities {
        let height = if entity.kind == EntityVisualKind::Model {
            0.0
        } else {
            0.9
        };
        let place = Vec3::from_array(entity.position) + Vec3::Y * height;
        if let Some(light) = store.light_at(place) {
            entity.light = light;
        }
    }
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
        is_mob: false,
        ..Default::default()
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
    coord_counts: HashMap<(i32, i32), u8>,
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
        self.coord_counts.clear();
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
            *self.coord_counts.entry((key.0, key.1)).or_insert(0) += 1;
            self.order.push(key);
            self.dirty = true;
        }
    }

    #[inline]
    fn has_coord(&self, cx: i32, cz: i32) -> bool {
        self.coord_counts.contains_key(&(cx, cz))
    }

    fn dec_coord(&mut self, cx: i32, cz: i32) {
        if let Some(count) = self.coord_counts.get_mut(&(cx, cz)) {
            if *count <= 1 {
                self.coord_counts.remove(&(cx, cz));
            } else {
                *count -= 1;
            }
        }
    }

    fn remove(&mut self, key: &ChunkUploadKey) {
        if let Some(old) = self.entries.remove(key) {
            self.bytes -= old.mesh_bytes();
            self.dec_coord(key.0, key.1);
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
                self.dec_coord(key.0, key.1);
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

pub struct SessionEngine {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub renderer: Arc<Mutex<StageRenderer>>,
    pub capabilities: EncoderCapabilityReport,
    encoder_probe_rx: Option<Receiver<EncoderCapabilityReport>>,

    // Active real-replay async session state (None when in synthetic Demo Citadel mode)
    stream: Option<AsyncReplayStream>,
    world: Option<LiveWorld>,
    live: LivePreview,
    pending_gpu_uploads: PendingGpuUploads,
    deferred_tier_removals: HashMap<(i32, i32), Vec<MeshKind>>,
    assets: Option<SceneAssets>,
    skin_bank: PlayerSkinBank,
    uploaded_skin_revision: u64,
    last_requested_tick: Option<u64>,
    live_entities: Vec<EntitySnapshot>,
    overlay: OverlayPainter,
    lut: LutCache,
    /// For frames in which the world is busy.
    entity_light: HashMap<i32, [f32; 2]>,
    live_local_player: Option<LocalPlayerPov>,
    live_world_tod_hours: Option<f32>,
    live_rain_level: f32,
    last_world_settings_sig: (u32, u32, bool, bool, u32, u32, u32, u8),

    // FPS tracking
    last_frame_instant: Instant,
    smoothed_fps: f32,
    last_upload_ms: f32,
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
            live: LivePreview::default(),
            pending_gpu_uploads: PendingGpuUploads::default(),
            deferred_tier_removals: HashMap::new(),
            assets: None,
            skin_bank,
            uploaded_skin_revision,
            last_requested_tick: None,
            live_entities: Vec::new(),
            overlay: OverlayPainter::default(),
            lut: LutCache::default(),
            entity_light: HashMap::new(),
            live_local_player: None,
            live_world_tod_hours: None,
            live_rain_level: 0.0,
            last_world_settings_sig: (0, 0, false, false, 0, 0, 0, 0),
            last_frame_instant: Instant::now(),
            smoothed_fps: 120.0,
            last_upload_ms: 0.0,
        }
    }

    /// The renderer of the last viewport frame.
    pub fn live_renderer(&self) -> RenderMode {
        self.live.renderer()
    }

    /// The viewport has to be drawn again although nothing in it changes.
    pub fn preview_pending(&self) -> bool {
        let renderer = self.renderer.lock();
        self.is_streaming()
            || self.live.waiting()
            || match self.live.renderer() {
                RenderMode::PathTracing => renderer
                    .pt_progress()
                    .is_some_and(|(done, total)| done < total),
                RenderMode::RayTracing => renderer.ray_build_pending(),
                RenderMode::Raster => false,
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
        load_pictures(&mut self.skin_bank, &self.live_entities);
        let rev = self.skin_bank.revision();
        if rev != self.uploaded_skin_revision {
            let uploads = skin_bank_to_uploads(&self.skin_bank);
            self.renderer
                .lock()
                .upload_player_skins(&self.device, &self.queue, &uploads);
            self.uploaded_skin_revision = rev;
        }
    }

    fn install_assets(&mut self, assets: SceneAssets) {
        if self
            .assets
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(&current.atlas, &assets.atlas))
        {
            return;
        }
        self.skin_bank = assets.skins.clone();
        self.uploaded_skin_revision = self.skin_bank.revision();
        let mut renderer = self.renderer.lock();
        renderer.upload_atlas(&self.device, &self.queue, &atlas_to_upload(&assets.atlas));
        renderer.upload_player_skins(
            &self.device,
            &self.queue,
            &skin_bank_to_uploads(&self.skin_bank),
        );
        drop(renderer);
        self.assets = Some(assets);
    }

    /// Reads the enabled resource packs of `project` in the background.
    pub fn begin_pack_reload(&self, project: &StageProject) -> Receiver<Result<SceneAssets>> {
        let (send, receive) = unbounded();
        let version = project.mc_version.clone();
        let packs = enabled_extra_pack_paths(project);
        let failed = send.clone();
        let spawned = std::thread::Builder::new()
            .name("stage-pack-reload".into())
            .spawn(move || {
                let _ = send.send(SceneAssets::load(&version, packs));
            });
        if let Err(error) = spawned {
            let _ = failed.send(Err(error.into()));
        }
        receive
    }

    /// Switches to reloaded resource packs and re-meshes the loaded chunks with them.
    pub fn finish_pack_reload(&mut self, assets: SceneAssets) {
        if let Some(world) = &self.world {
            let visuals = Arc::clone(&assets.visuals);
            world.edit(|w| w.set_registry(visuals));
        }
        self.install_assets(assets);
    }

    /// Opens the clips and terrain of `project` in the background. The current scene stays until
    /// the result is passed to [`Self::install_scene`].
    pub fn begin_load(&self, project: &StageProject, place_cameras: bool) -> Result<SceneLoad> {
        SceneLoad::spawn(project.clone(), place_cameras, self.assets.clone())
    }

    /// Replaces the current scene with a loaded one.
    pub fn install_scene(&mut self, scene: LoadedScene) -> Result<()> {
        if let Some(assets) = scene.assets {
            self.install_assets(assets);
        }
        self.stream = None;
        self.world = None;
        self.pending_gpu_uploads.clear();
        self.last_requested_tick = None;
        self.live_entities.clear();
        self.live_local_player = None;
        self.live_world_tod_hours = None;
        self.live_rain_level = 0.0;
        if let Some((world, anchor)) = scene.world {
            self.start_live_world(world, anchor)?;
        } else {
            let mut renderer = self.renderer.lock();
            renderer.clear_chunks();
            if scene.show_demo {
                for chunk in build_demo_citadel_chunks() {
                    renderer.upload_chunk(&self.device, chunk, Vec3::new(0.0, 90.0, 90.0));
                }
            }
        }
        if let Some(replay) = scene.replay {
            self.live_entities = replay.entities;
            self.live_local_player = replay.local_player;
            self.live_world_tod_hours = Some(replay.tod_hours);
            self.live_rain_level = replay.rain;
            self.last_requested_tick = Some(replay.tick);
            self.sync_entity_skins_to_gpu();
            // Chunks are prepared inside the worker, not on the UI thread.
            self.stream = Some(AsyncReplayStream::spawn_with_prepare(
                replay.player,
                |mut delta| {
                    let prepared =
                        PreparedChunk::prepare_all(std::mem::take(&mut delta.loaded_chunks));
                    PreparedReplayDelta { delta, prepared }
                },
            ));
        }
        Ok(())
    }

    fn start_live_world(&mut self, mut world: WorldMeshManager, anchor: Vec3) -> Result<()> {
        let budget = world.settings().vram_budget_mb;
        if let Some(queue) = crate::live_faces::spawn(&self.device, &self.queue) {
            world.set_face_queue(queue);
        }
        self.world = Some(LiveWorld::spawn(world, anchor)?);
        self.live.forget_terrain();
        self.pending_gpu_uploads.clear();
        self.deferred_tier_removals.clear();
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
            let (cx, cz, kind) = (up.cx, up.cz, up.kind);
            r.upload_live_chunk(&self.device, up, cam_pos, self.live.backends());
            if let Some(old_kinds) = self.deferred_tier_removals.remove(&(cx, cz)) {
                for old_kind in old_kinds {
                    if old_kind != kind {
                        r.remove_chunk_kind(cx, cz, old_kind);
                    }
                }
            }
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
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_viewport_frame(
        &mut self,
        project: &mut StageProject,
        camera: CameraPose,
        lens: Option<EvaluatedCamera>,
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
        let ws = &project.preview.world;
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
        let can_trace = self.renderer.lock().supports_path_tracing();
        if let Some(world) = &mut self.world {
            if let Some(change) = self.live.update_backends(&project.preview, can_trace, now) {
                self.renderer.lock().clear_backends(change.clear);
                if change.refill {
                    // Reuse the decoded columns and feed the new renderer nearest-first.
                    self.pending_gpu_uploads.clear();
                    self.deferred_tier_removals.clear();
                    world.edit(|w| w.invalidate_renderer());
                }
            }
            let backends = self.live.backends();
            let budget = project.preview.world.vram_budget_mb;
            let (budget, lost) = {
                let mut r = self.renderer.lock();
                r.set_vram_budget_mb(
                    // Both renderers keep a copy of the terrain on the graphics card.
                    if backends.raster && backends.path_tracer {
                        budget / 2
                    } else {
                        budget
                    },
                );
                (r.mesh_budget_bytes(backends), r.take_lost_chunks(backends))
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
                // Enqueue replacements first so LOD tier swaps can defer removing the old tier
                // until the new tier is actually uploaded (zero sky holes in PT and raster).
                for up in updates.uploads {
                    self.pending_gpu_uploads.insert(convert_chunk_upload(up));
                }
                if !updates.removals.is_empty() {
                    let mut r = self.renderer.lock();
                    for (cx, cz, kind) in updates.removals {
                        let kind = convert_mesh_kind(kind);
                        self.pending_gpu_uploads.remove(&(cx, cz, kind));
                        if self.pending_gpu_uploads.has_coord(cx, cz) {
                            let list = self.deferred_tier_removals.entry((cx, cz)).or_default();
                            if !list.contains(&kind) {
                                list.push(kind);
                            }
                        } else {
                            if let Some(old_kinds) = self.deferred_tier_removals.remove(&(cx, cz)) {
                                for old_kind in old_kinds {
                                    r.remove_chunk_kind(cx, cz, old_kind);
                                }
                            }
                            r.remove_chunk_kind(cx, cz, kind);
                        }
                    }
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
                &project.preview.world,
            );
            let traced = self.renderer.lock().pt_usage();
            tel.vram_used_mb = match traced.filter(|_| self.live.backends().path_tracer) {
                Some(usage) => ((usage.geometry_bytes + r_stats.vram_bytes) >> 20) as u32,
                None => ((r_stats.vram_bytes >> 20) as u32).max(tel.vram_used_mb),
            };
            project.telemetry = tel;
        } else {
            let r_stats = self.renderer.lock().stats();
            project.telemetry.fps = self.smoothed_fps;
            project.telemetry.frame_time_ms = 1000.0 / self.smoothed_fps.max(1.0);
            project.telemetry.chunks_full = r_stats.chunks_full;
            project.telemetry.chunks_lod = r_stats.chunks_lod;
            project.telemetry.vram_used_mb = ((r_stats.vram_bytes / (1024 * 1024)) as u32).max(16);
            project.telemetry.vram_budget_mb = project.preview.world.vram_budget_mb;
            project.telemetry.ram_budget_mb = project.preview.world.ram_budget_mb;
        }

        if skins_may_have_changed {
            self.sync_entity_skins_to_gpu();
        }

        let mut eff_look = project.effective_look_at(
            project.timeline.playhead_secs,
            self.live_world_tod_hours
                .map(|tod| (tod, self.live_rain_level)),
        );
        eff_look.focus_with(lens.as_ref());
        project
            .preview
            .path_tracer
            .apply_to(&mut eff_look.path_tracer);
        let streaming = self.is_streaming();
        eff_look.renderer = self.live.choose(
            &project.preview,
            can_trace,
            (camera, project.timeline.playhead_secs),
            streaming,
            now,
        );
        // As in exports. By the clock on the wall, limbs would swing on while the video stands
        // still, and the path tracer would mix all their positions.
        let anim_secs = project.timeline.playhead_secs as f32;
        let entities = if self.is_real_replay_loaded() {
            let mut entities = convert_entities(
                &self.live_entities,
                anim_secs,
                sub_tick_alpha,
                project.visibility,
                &self.skin_bank,
            );
            let light = |world: &WorldMeshManager| light_entities(world.store(), &mut entities);
            let read = self.world.as_ref().and_then(|world| world.try_read(light));
            if read.is_some() {
                self.entity_light = entities.iter().map(|e| (e.id, e.light)).collect();
            } else {
                for entity in &mut entities {
                    entity.light = *self.entity_light.get(&entity.id).unwrap_or(&entity.light);
                }
            }
            entities
        } else if project.is_demo_project() {
            demo_entities(project, anim_secs)
        } else {
            Vec::new()
        };

        let active_eval = project
            .active_camera_at(project.timeline.playhead_secs)
            .map(|(_, e)| e);
        let gizmos = build_camera_gizmos(project, active_eval.as_ref(), show_splines, show_frustum);

        let far_plane =
            (project.preview.world.render_distance_chunks as f32 * 16.0 + 256.0).max(1024.0);
        let lut = self.lut.get(project).and_then(Result::ok);
        RenderFrameParams {
            lut,
            camera,
            orthographic_height,
            look: eff_look,
            time_secs: elapsed_secs,
            sky_time: project.timeline.playhead_secs as f32,
            render_distance_chunks: project.preview.world.render_distance_chunks,
            entities,
            gizmos,
            show_gizmos: show_splines || show_frustum,
            near_plane: 0.25,
            far_plane,
            ..Default::default()
        }
    }

    /// Titles and names over a viewport frame.
    pub fn overlay(
        &mut self,
        project: &StageProject,
        frame: &RenderFrameParams,
        canvas: Canvas,
    ) -> Option<Arc<OverlayPicture>> {
        let time = project.timeline.playhead_secs;
        let (overlay, skins) = (&mut self.overlay, &self.skin_bank);
        let mut draw = |world: Option<&WorldMeshManager>| {
            overlay.draw(project, time, frame, canvas, world, skins)
        };
        match &self.world {
            Some(world) => match world.try_read(|world| draw(Some(world))) {
                Some(picture) => picture,
                None => draw(None),
            },
            None => draw(None),
        }
    }

    /// The loaded block textures, when they are the ones that `project` uses.
    pub fn cached_assets(&self, project: &StageProject) -> CachedAssets {
        self.assets
            .as_ref()
            .filter(|assets| assets.match_project(project))
            .map(|assets| (Arc::clone(&assets.atlas), Arc::clone(&assets.visuals)))
    }

    /// Renders one frame with the export settings, without touching the viewport.
    pub fn begin_still(
        &self,
        project: &StageProject,
        time: f64,
        size: Option<(u32, u32)>,
    ) -> Result<StillJob> {
        StillJob::spawn(
            project.clone(),
            self.cached_assets(project),
            self.skin_bank.clone(),
            time,
            size,
        )
    }

    /// What the render queue can reuse for an export of `project`.
    pub fn export_input(&self, project: &StageProject, ffmpeg: Option<String>) -> ExportInput {
        ExportInput {
            assets: self.cached_assets(project),
            skins: self.skin_bank.clone(),
            encoders: (!self.is_probing_encoders()).then(|| self.capabilities.clone()),
            ffmpeg,
        }
    }

    /// Unloads live viewport terrain and path-tracer scene memory from the GPU
    /// so a background export can use the available VRAM.
    pub fn unload_viewport(&mut self) {
        self.pending_gpu_uploads.clear();
        self.deferred_tier_removals.clear();
        self.live.forget_terrain();
        self.renderer.lock().clear_chunks();
    }

    /// Schedules the loaded world (or demo scene) to upload back to the GPU
    /// after [`Self::unload_viewport`].
    pub fn resume_viewport(&mut self, show_demo: bool) {
        if let Some(world) = &mut self.world {
            self.pending_gpu_uploads.clear();
            self.deferred_tier_removals.clear();
            world.edit(|w| w.invalidate_renderer());
        } else if show_demo {
            let mut renderer = self.renderer.lock();
            for chunk in build_demo_citadel_chunks() {
                renderer.upload_chunk(&self.device, chunk, Vec3::new(0.0, 90.0, 90.0));
            }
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

pub(crate) fn recenter_cameras_around(project: &mut StageProject, anchor: Vec3) {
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

    #[test]
    fn frames_face_away_from_the_wall() {
        // Down, up, north, south, west, east.
        let directions = [
            Vec3::NEG_Y,
            Vec3::Y,
            Vec3::NEG_Z,
            Vec3::Z,
            Vec3::NEG_X,
            Vec3::X,
        ];
        for (facing, direction) in directions.into_iter().enumerate() {
            // The wood lies at the end of the block model, against the wall.
            let back = frame_facing(facing as u8).transform_vector3(Vec3::Z);
            assert!(back.abs_diff_eq(-direction, 1e-5), "{facing}: {back}");
        }
    }
}
