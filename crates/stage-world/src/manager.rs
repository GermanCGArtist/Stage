//! Background Rayon `WorldMeshManager` prioritizing chunks nearest camera,
//! emitting `ChunkMeshUpload` batches for `stage-render`, and tracking live `WorldStats`.

use std::sync::Arc;

use glam::Vec3;
use hashbrown::HashMap;
use parking_lot::Mutex;
use rayon::prelude::*;
use stage_assets::BlockRegistryVisuals;
use stage_replay::{BlockUpdate, DecodedChunk, ReplayFrameDelta};
use stage_types::{RenderTelemetry, WorldRenderSettings};

use crate::anvil::SavedWorld;
use crate::budget::{self, DetailBudget};
use crate::lod::mesh_chunk_lod;
use crate::mesher::{ChunkMeshUpload, MeshKind, mesh_chunk_full};
use crate::saved_terrain::SavedTerrain;
use crate::store::{ChunkNeighborhood, PreparedChunk, WorldStore};

/// Batch of GPU mesh uploads and removals emitted each frame by [`WorldMeshManager`].
#[derive(Debug, Clone, Default)]
pub struct WorldMeshUpdates {
    pub uploads: Vec<ChunkMeshUpload>,
    pub removals: Vec<(i32, i32, MeshKind)>,
}

impl WorldMeshUpdates {
    pub fn is_empty(&self) -> bool {
        self.uploads.is_empty() && self.removals.is_empty()
    }

    /// Adds a later batch and drops uploads it replaces, so they never reach the GPU.
    fn supersede(&mut self, later: Self) {
        let gone: hashbrown::HashSet<_> = later
            .removals
            .iter()
            .copied()
            .chain(later.uploads.iter().map(|u| (u.cx, u.cz, u.kind)))
            .collect();
        self.uploads
            .retain(|u| !gone.contains(&(u.cx, u.cz, u.kind)));
        self.removals.extend(later.removals);
        self.uploads.extend(later.uploads);
    }
}

/// Live streaming & memory telemetry reported by [`WorldMeshManager`].
#[derive(Debug, Clone, Copy, Default)]
pub struct WorldStats {
    pub loaded_chunks: usize,
    pub full_meshes: usize,
    pub lod_meshes: usize,
    pub pending_jobs: usize,
    pub in_flight_jobs: usize,
    pub ram_used_bytes: usize,
    pub vram_estimated_bytes: usize,
    pub total_vertices: usize,
    pub total_indices: usize,
    /// Detail steps given up to fit the GPU budget (0 = the detail chosen in the settings).
    pub detail_level: u8,
}

impl WorldStats {
    pub fn ram_used_mb(&self) -> u32 {
        (self.ram_used_bytes / (1024 * 1024)) as u32
    }

    pub fn vram_used_mb(&self) -> u32 {
        (self.vram_estimated_bytes / (1024 * 1024)) as u32
    }

    /// Populates a [`RenderTelemetry`] snapshot for the Stage studio HUD.
    pub fn into_telemetry(
        &self,
        fps: f32,
        frame_time_ms: f32,
        settings: &WorldRenderSettings,
    ) -> RenderTelemetry {
        RenderTelemetry {
            fps,
            frame_time_ms,
            chunks_full: self.full_meshes as u32,
            chunks_lod: self.lod_meshes as u32,
            vram_used_mb: self.vram_used_mb(),
            vram_budget_mb: settings.vram_budget_mb,
            ram_used_mb: self.ram_used_mb(),
            ram_budget_mb: settings.ram_budget_mb,
            active_workers: recommended_worker_threads() as u32,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct UploadedMeshRecord {
    kind: MeshKind,
    revision: u64,
    vram_bytes: usize,
    vertices: usize,
    indices: usize,
}

struct CompletedMeshJob {
    cx: i32,
    cz: i32,
    revision: u64,
    upload: ChunkMeshUpload,
}

struct ScheduledJob {
    cx: i32,
    cz: i32,
    revision: u64,
    kind: MeshKind,
    hood: ChunkNeighborhood,
}

/// Scales world meshing and Anvil decode workers to all but one logical CPU core (min 2).
pub fn recommended_worker_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .saturating_sub(1)
        .max(2)
}

fn build_mesh_pool() -> Arc<rayon::ThreadPool> {
    let threads = recommended_worker_threads();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("stage-world-worker-{i}"))
        .build()
        .unwrap_or_else(|_| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .expect("fallback rayon worker pool")
        });
    Arc::new(pool)
}

type FaceCompletion = Box<dyn FnOnce(Option<Vec<u32>>) + Send>;

/// The compute worker returns compact face rows. Dropping a request
/// (shutdown, failed map or device loss) always schedules CPU fallback.
pub struct FaceJob {
    pub packed: Vec<u32>,
    finish: Option<FaceCompletion>,
}

impl FaceJob {
    pub fn complete(mut self, faces: Vec<u32>) {
        if let Some(finish) = self.finish.take() {
            finish(Some(faces));
        }
    }
}

impl Drop for FaceJob {
    fn drop(&mut self) {
        if let Some(finish) = self.finish.take() {
            finish(None);
        }
    }
}

/// Manages chunk storage, camera-prioritized Rayon background meshing, automatic far LODs,
/// RAM LRU eviction, and GPU upload batch generation.
pub struct WorldMeshManager {
    face_queue: Option<crossbeam_channel::Sender<FaceJob>>,
    store: WorldStore,
    horizon: crate::horizon::Horizon,
    saved_terrain: Option<SavedTerrain>,
    registry: Arc<BlockRegistryVisuals>,
    settings: WorldRenderSettings,
    budget: DetailBudget,
    /// Detail was restored at the end of a poll, so another poll has to load it.
    detail_restored: bool,
    mesh_pool: Arc<rayon::ThreadPool>,
    uploaded: HashMap<(i32, i32), UploadedMeshRecord>,
    mesh_totals: WorldStats,
    in_flight: HashMap<(i32, i32), MeshKind>,
    completed: Arc<Mutex<Vec<CompletedMeshJob>>>,
    pending_removals: Vec<(i32, i32, MeshKind)>,
    last_pending_count: usize,
    /// Cached camera chunk from the last full scan for O(1) steady-state polling.
    last_cam_chunk: Option<(i32, i32)>,
    /// True when settings, registry, or chunk set changed and requires a full tier scan.
    needs_full_scan: bool,
    /// Diagnostic counters for steady-state O(1) fast-path vs full coordinate scans.
    full_scan_count: u64,
    fast_path_count: u64,
}

impl WorldMeshManager {
    pub fn new(registry: Arc<BlockRegistryVisuals>, settings: WorldRenderSettings) -> Self {
        let store = WorldStore::new(settings.keep_unloaded_chunks, settings.ram_budget_mb);
        Self {
            face_queue: None,
            store,
            saved_terrain: None,
            horizon: Default::default(),
            registry,
            settings,
            budget: DetailBudget::default(),
            detail_restored: false,
            mesh_pool: build_mesh_pool(),
            uploaded: HashMap::new(),
            mesh_totals: WorldStats::default(),
            in_flight: HashMap::new(),
            completed: Arc::new(Mutex::new(Vec::new())),
            pending_removals: Vec::new(),
            last_pending_count: 0,
            last_cam_chunk: None,
            needs_full_scan: true,
            full_scan_count: 0,
            fast_path_count: 0,
        }
    }

    /// Number of full chunk-table scans performed by `plan_jobs`.
    pub fn full_scan_count(&self) -> u64 {
        self.full_scan_count
    }

    /// Number of O(1)/O(dirty) fast-path polls that skipped scanning all chunks.
    pub fn fast_path_count(&self) -> u64 {
        self.fast_path_count
    }

    pub fn store(&self) -> &WorldStore {
        &self.store
    }

    pub fn store_mut(&mut self) -> &mut WorldStore {
        &mut self.store
    }

    pub fn settings(&self) -> &WorldRenderSettings {
        &self.settings
    }

    /// Updates streaming/LOD/budget settings dynamically (e.g. from Stage's World Inspector).
    pub fn update_settings(&mut self, settings: WorldRenderSettings) {
        if self.settings.ram_budget_mb != settings.ram_budget_mb
            && let Some(saved) = &mut self.saved_terrain
        {
            saved.invalidate();
        }
        self.store.keep_unloaded_chunks = settings.keep_unloaded_chunks;
        self.store.set_ram_budget_mb(settings.ram_budget_mb);
        self.settings = settings;
        self.needs_full_scan = true;
    }

    /// Whether no solid block lies between two places.
    pub fn is_in_sight(&self, from: Vec3, to: Vec3) -> bool {
        let registry = &self.registry;
        self.store
            .is_free(from, to, |block| registry.get(block).occludes_neighbor())
    }

    /// Replaces the active block visual registry (e.g. after resource pack reload) and marks
    /// all loaded chunks dirty for background remeshing.
    pub fn set_registry(&mut self, registry: Arc<BlockRegistryVisuals>) {
        self.registry = registry;
        // Old pack workers may still finish after a reload. Detach their
        // results while retaining tier records for correct GPU removal.
        self.in_flight.clear();
        self.completed = Arc::default();
        self.invalidate_renderer();
        self.needs_full_scan = true;
    }

    /// Inserts a decoded chunk directly into the underlying [`WorldStore`].
    /// Returns `true` if the chunk was new or its content changed, `false` if deduplicated.
    pub fn insert_chunk(&mut self, chunk: DecodedChunk) -> bool {
        let changed = self.store.insert_chunk(chunk);
        if changed {
            self.horizon.invalidate();
            self.needs_full_scan = true;
        }
        changed
    }

    /// Applies live block updates directly to the underlying [`WorldStore`].
    pub fn apply_block_updates(&mut self, updates: &[BlockUpdate]) -> usize {
        self.store.apply_block_updates(updates)
    }

    /// Applies a [`ReplayFrameDelta`] from `stage-replay`.
    pub fn apply_frame_delta(&mut self, delta: &ReplayFrameDelta) {
        let had_dirty = self.store.dirty_count();
        self.store.apply_frame_delta(delta);
        self.after_frame_delta(delta, had_dirty);
    }

    /// Like [`Self::apply_frame_delta`], but moves the decoded chunks instead of copying them.
    pub fn take_frame_delta(&mut self, delta: &mut ReplayFrameDelta) {
        let had_dirty = self.store.dirty_count();
        self.store.take_frame_delta(delta);
        self.after_frame_delta(delta, had_dirty);
    }

    /// Applies a delta whose chunks were prepared earlier with [`PreparedChunk::prepare_all`].
    pub fn apply_prepared_delta(&mut self, delta: &ReplayFrameDelta, prepared: Vec<PreparedChunk>) {
        let had_dirty = self.store.dirty_count();
        self.store.apply_prepared_delta(delta, prepared);
        self.after_frame_delta(delta, had_dirty);
    }

    fn after_frame_delta(&mut self, delta: &ReplayFrameDelta, had_dirty: usize) {
        if delta.full_reset || !delta.unloaded_chunks.is_empty() || !delta.loaded_chunks.is_empty()
        {
            self.horizon.invalidate();
        }
        if (delta.full_reset
            || !self.settings.keep_unloaded_chunks && !delta.unloaded_chunks.is_empty())
            && let Some(saved) = &mut self.saved_terrain
        {
            saved.invalidate();
        }
        if delta.full_reset
            || !delta.unloaded_chunks.is_empty()
            || self.store.dirty_count() != had_dirty
        {
            self.needs_full_scan = true;
        }
    }

    /// Clears all chunks and queues GPU removals for every currently uploaded mesh.
    pub fn clear(&mut self) {
        self.horizon.invalidate();
        if let Some(saved) = &mut self.saved_terrain {
            saved.invalidate();
        }
        for (&(cx, cz), rec) in &self.uploaded {
            self.pending_removals.push((cx, cz, rec.kind));
        }
        self.uploaded.clear();
        self.mesh_totals = WorldStats::default();
        self.store.clear();
        self.store.take_evicted_chunks();
        self.in_flight.clear();
        // Old workers finish into their detached queue.
        self.completed = Arc::default();
        self.last_cam_chunk = None;
        self.last_pending_count = 0;
        self.needs_full_scan = true;
    }

    pub fn invalidate_renderer(&mut self) {
        self.store.mark_all_dirty();
        self.horizon.invalidate();
        self.needs_full_scan = true;
    }
    pub fn cached_regions(&self) -> usize {
        self.horizon.hits()
    }

    /// Limits the size of all meshes, measured like [`WorldStats::vram_estimated_bytes`].
    /// Returns true when the limit changed enough to need another poll.
    pub fn set_mesh_budget(&mut self, bytes: usize) -> bool {
        self.budget.set_limit(bytes)
    }

    /// Requests meshes again that the GPU could not keep.
    pub fn restore_meshes(&mut self, lost: &[(i32, i32, MeshKind)]) {
        if self.budget.level() == budget::MAX_LEVEL {
            // Nothing is left to simplify, so the same upload would fail again.
            tracing::warn!("{} terrain meshes do not fit into GPU memory", lost.len());
            return;
        }
        for &(cx, cz, kind) in lost {
            let key = (cx, cz);
            if !self.horizon.forget(key) && self.uploaded.get(&key).is_some_and(|r| r.kind == kind)
            {
                self.remove_record(&key);
                self.store.mark_dirty(cx, cz);
            }
        }
    }

    /// Radii of full detail and of the whole view at a budget level.
    fn radii(&self, level: u8) -> (u32, u32) {
        let mut radius = self.settings.render_distance_chunks.max(1);
        if !self.settings.distant_horizons_lods {
            // Without LODs the only way to save memory is a shorter view.
            radius = budget::scaled_radius(radius, level);
        }
        let near = budget::scaled_radius(self.settings.near_detail_chunks.max(1), level);
        (near.min(radius), radius)
    }

    /// Size of the current meshes once `level` has replaced the ones it makes coarser.
    fn projected_bytes(&self, camera: (i32, i32), level: u8) -> usize {
        let decoded: usize = self
            .uploaded
            .iter()
            .map(
                |(&(cx, cz), rec)| match self.mesh_kind_at(cx, cz, camera, level) {
                    Some(kind) if kind == rec.kind => rec.vram_bytes,
                    None if !self.settings.distant_horizons_lods => 0,
                    // Guess low: real sizes arrive with the new meshes and raise the level
                    // further, while a high guess would throw away detail that fits.
                    _ if rec.kind == MeshKind::Full => rec.vram_bytes / 16,
                    _ => rec.vram_bytes / 4,
                },
            )
            .sum();
        decoded + self.horizon.projected_bytes(level)
    }

    fn fit_budget(&mut self, camera: (i32, i32)) -> bool {
        let mut detail = std::mem::take(&mut self.budget);
        let raised = detail.raise(camera, |level| self.projected_bytes(camera, level));
        self.budget = detail;
        if raised {
            self.needs_full_scan = true;
            tracing::info!(
                level = self.budget.level(),
                full_detail_chunks = self.radii(self.budget.level()).0,
                "Terrain detail reduced to fit the GPU budget"
            );
        }
        raised
    }

    fn restore_detail(&mut self, camera: (i32, i32)) {
        let current = self.budget.level();
        if current == 0 {
            return;
        }
        let mut detail = std::mem::take(&mut self.budget);
        let area = |level| {
            let side = f64::from(self.radii(level).0) * 2.0 + 1.0;
            side * side
        };
        let lowered = detail.lower(camera, self.radii(current).0, |level| {
            let near = self.mesh_totals.vram_estimated_bytes as f64;
            (near * area(level) / area(current)) as usize + self.horizon.projected_bytes(level)
        });
        self.budget = detail;
        if lowered {
            self.needs_full_scan = true;
            self.detail_restored = true;
            tracing::info!(level = self.budget.level(), "Terrain detail restored");
        }
    }

    fn decoded_radius(&self) -> u32 {
        let (near, radius) = self.radii(self.budget.level());
        if self.settings.distant_horizons_lods {
            radius.min(near.saturating_add(1))
        } else {
            radius
        }
    }
    fn stream_far(
        &mut self,
        center: (i32, i32),
        out: &mut WorldMeshUpdates,
        sync: bool,
        drain: bool,
    ) {
        if let Some(saved) = &self.saved_terrain {
            let view = (
                center,
                self.decoded_radius(),
                self.radii(self.budget.level()).1,
                self.budget.level(),
            );
            // If a small movement was deferred, start its scan before the live worker parks.
            if drain {
                self.horizon.drain(out, sync);
            }
            self.horizon.start(
                view,
                saved,
                &self.store,
                self.registry.clone(),
                self.mesh_pool.clone(),
            );
            if sync {
                self.horizon.drain(out, true);
            }
        }
    }
    pub fn attach_saved_world(&mut self, world: SavedWorld, version: &str) {
        self.horizon.invalidate();
        self.saved_terrain = Some(SavedTerrain::new(
            world,
            version,
            Arc::clone(&self.mesh_pool),
        ));
    }

    /// Returns `(loaded_chunks, target_chunks)` for loading progress UI.
    pub fn loading_progress(&self) -> (usize, usize) {
        let loaded = self.store.chunk_count();
        let target = self
            .saved_terrain
            .as_ref()
            .map_or(loaded, SavedTerrain::target_chunks)
            .max(loaded);
        (
            loaded + self.horizon.count,
            target + self.horizon.count + self.horizon.failed,
        )
    }

    /// Returns total queued + in-flight background meshing jobs.
    pub fn pending_mesh_jobs(&self) -> usize {
        self.last_pending_count + self.in_flight.len()
    }

    pub fn set_face_queue(&mut self, queue: crossbeam_channel::Sender<FaceJob>) {
        self.face_queue = Some(queue);
    }

    pub fn in_flight_jobs(&self) -> usize {
        self.in_flight.len()
    }

    /// Returns all `.mca` region coordinates in the currently open `SavedWorld`.
    pub fn saved_region_coords(&self) -> Vec<(i32, i32)> {
        self.saved_terrain
            .as_ref()
            .map_or_else(Vec::new, SavedTerrain::region_coords)
    }

    /// Returns `(cx, cz, approx_surface_y)` for every currently loaded chunk for minimap rendering.
    pub fn loaded_chunk_summary(&self) -> Vec<(i32, i32, i16)> {
        let coords = self.store.chunk_coords();
        let mut out = Vec::with_capacity(coords.len());
        for (cx, cz) in coords {
            if let Some(col) = self.store.get_chunk(cx, cz) {
                let y = if col.min_non_air_y < col.max_non_air_y {
                    col.max_non_air_y.clamp(i16::MIN as i32, i16::MAX as i32) as i16
                } else {
                    0
                };
                out.push((cx, cz, y));
            }
        }
        out
    }

    pub fn saved_spawn(&self) -> Option<Vec3> {
        self.saved_terrain.as_ref().map(SavedTerrain::spawn)
    }

    pub fn saved_last_error(&self) -> Option<&str> {
        self.saved_terrain
            .as_ref()
            .and_then(SavedTerrain::last_error)
    }

    pub fn saved_failed_chunks(&self) -> usize {
        self.saved_terrain
            .as_ref()
            .map_or(0, SavedTerrain::failed_chunks)
            + self.horizon.failed
    }

    pub fn load_saved_world_sync(
        &mut self,
        camera: Vec3,
        limit: usize,
        cancelled: impl Fn() -> bool,
    ) {
        let radius = self.decoded_radius();
        if let Some(saved) = &mut self.saved_terrain {
            let center = (
                (camera.x / 16.0).floor() as i32,
                (camera.z / 16.0).floor() as i32,
            );
            self.needs_full_scan |=
                saved.load_sync(&mut self.store, center, radius, limit, cancelled);
        }
    }

    /// Non-blocking per-frame pump:
    /// 1. Collects finished background Rayon meshes.
    /// 2. Enforces RAM LRU eviction (protecting chunks near camera).
    /// 3. Emits removals for out-of-range or evicted chunks.
    /// 4. Dispatches up to `max_dispatch` nearest dirty/upgraded chunks onto Rayon workers.
    pub fn schedule_and_poll(&mut self, camera_pos: Vec3, max_dispatch: usize) -> WorldMeshUpdates {
        let mut updates = WorldMeshUpdates::default();

        // 1. Drain completed background jobs
        self.drain_completed(&mut updates);

        // 2. Enforce RAM budget + drain evictions
        let cam_cx = (camera_pos.x / 16.0).floor() as i32;
        let cam_cz = (camera_pos.z / 16.0).floor() as i32;
        self.detail_restored = false;
        self.fit_budget((cam_cx, cam_cz));
        let radius = self.decoded_radius();
        if let Some(saved) = &mut self.saved_terrain {
            self.needs_full_scan |= saved.poll(&mut self.store, (cam_cx, cam_cz), radius);
        }
        self.stream_far((cam_cx, cam_cz), &mut updates, false, max_dispatch > 0);
        let protected = i32::try_from(self.radii(self.budget.level()).0)
            .unwrap_or(i32::MAX)
            .max(2);
        self.store.evict_lru_to_budget((cam_cx, cam_cz), protected);
        self.drain_evictions(&mut updates);

        // 3. Plan jobs sorted nearest camera first
        let jobs = self.plan_jobs(camera_pos, max_dispatch, &mut updates);

        // 4. Spawn per-chunk tasks on the dedicated worker pool so finished meshes trickle
        //    back immediately without stalling behind a batch barrier.
        if !jobs.is_empty() {
            for job in jobs {
                self.in_flight.insert((job.cx, job.cz), job.kind);
                let registry = Arc::clone(&self.registry);
                let completed = Arc::clone(&self.completed);
                let gpu = self
                    .face_queue
                    .as_ref()
                    .filter(|q| job.kind == MeshKind::Full && !q.is_full())
                    .map(|q| (q.clone(), Arc::clone(&self.mesh_pool)));
                self.mesh_pool.spawn(move || {
                    let packed = gpu
                        .as_ref()
                        .filter(|(q, _)| !q.is_full())
                        .map(|_| crate::mesher::pack_sections(&job.hood, &registry))
                        .unwrap_or_default();
                    let finish = move |faces: Option<Vec<u32>>| {
                        let upload = match faces {
                            Some(rows) => {
                                crate::mesher::mesh_with_faces(&job.hood, &registry, Some(&rows))
                            }
                            None => execute_mesh_job(&job.hood, &registry, job.kind),
                        };
                        completed.lock().push(CompletedMeshJob {
                            cx: job.cx,
                            cz: job.cz,
                            revision: job.revision,
                            upload,
                        });
                    };
                    if let Some((queue, pool)) = gpu
                        && !packed.is_empty()
                    {
                        let request = FaceJob {
                            packed,
                            finish: Some(Box::new(move |rows| pool.spawn(move || finish(rows)))),
                        };
                        // Never block Rayon behind an overloaded GPU.
                        let _ = queue.try_send(request);
                    } else {
                        finish(None);
                    }
                });
            }
        }

        if !self.has_pending_work() {
            self.restore_detail((cam_cx, cam_cz));
        }
        updates
    }

    /// Synchronously meshes all pending chunks using Rayon's parallel iterator and returns
    /// every resulting upload/removal immediately (used for deterministic video export & tests).
    ///
    /// Reduces detail until the result fits the mesh budget. It never restores detail, so an
    /// export cannot switch back and forth between levels.
    pub fn flush_sync(&mut self, camera_pos: Vec3) -> WorldMeshUpdates {
        let camera = (
            (camera_pos.x / 16.0).floor() as i32,
            (camera_pos.z / 16.0).floor() as i32,
        );
        let mut updates = self.flush_level(camera_pos);
        while self.fit_budget(camera) {
            let radius = self.decoded_radius();
            if self.saved_terrain.is_some() {
                self.store.trim_saved(camera, radius);
            }
            updates.supersede(self.flush_level(camera_pos));
        }
        updates
    }

    fn flush_level(&mut self, camera_pos: Vec3) -> WorldMeshUpdates {
        let mut updates = WorldMeshUpdates::default();
        self.drain_completed(&mut updates);

        let cam_cx = (camera_pos.x / 16.0).floor() as i32;
        let cam_cz = (camera_pos.z / 16.0).floor() as i32;
        self.stream_far((cam_cx, cam_cz), &mut updates, true, true);
        let protected = i32::try_from(self.radii(self.budget.level()).0)
            .unwrap_or(i32::MAX)
            .max(2);
        self.store.evict_lru_to_budget((cam_cx, cam_cz), protected);
        self.drain_evictions(&mut updates);

        let jobs = self.plan_jobs(camera_pos, usize::MAX, &mut updates);
        if !jobs.is_empty() {
            let registry = Arc::clone(&self.registry);
            let results: Vec<CompletedMeshJob> = self.mesh_pool.install(|| {
                jobs.into_par_iter()
                    .map(|job| {
                        let upload = execute_mesh_job(&job.hood, &registry, job.kind);
                        CompletedMeshJob {
                            cx: job.cx,
                            cz: job.cz,
                            revision: job.revision,
                            upload,
                        }
                    })
                    .collect()
            });

            for job in results {
                self.integrate_completed(job, &mut updates);
            }
        }
        self.last_pending_count = 0;
        updates
    }

    /// Computes live world streaming, mesh count, and RAM/VRAM estimates.
    pub fn has_pending_work(&self) -> bool {
        self.detail_restored
            || self.horizon.active()
            || self.last_pending_count > 0
            || self
                .saved_terrain
                .as_ref()
                .is_some_and(SavedTerrain::active)
            || !self.in_flight.is_empty()
            || self.store.dirty_count() > 0
            || !self.completed.lock().is_empty()
    }

    pub fn stats(&self) -> WorldStats {
        WorldStats {
            loaded_chunks: self.store.chunk_count() + self.horizon.count,
            lod_meshes: self.mesh_totals.lod_meshes + self.horizon.count,
            total_vertices: self.mesh_totals.total_vertices + self.horizon.vertices,
            total_indices: self.mesh_totals.total_indices + self.horizon.indices,
            vram_estimated_bytes: self.mesh_totals.vram_estimated_bytes + self.horizon.bytes,
            pending_jobs: self.last_pending_count,
            in_flight_jobs: self.in_flight.len(),
            ram_used_bytes: self.store.total_ram_bytes(),
            detail_level: self.budget.level(),
            ..self.mesh_totals
        }
    }

    fn remove_record(&mut self, key: &(i32, i32)) -> Option<UploadedMeshRecord> {
        let rec = self.uploaded.remove(key)?;
        let totals = &mut self.mesh_totals;
        match rec.kind {
            MeshKind::Full => totals.full_meshes -= 1,
            MeshKind::Lod(_) => totals.lod_meshes -= 1,
        }
        totals.vram_estimated_bytes -= rec.vram_bytes;
        totals.total_vertices -= rec.vertices;
        totals.total_indices -= rec.indices;
        Some(rec)
    }

    /// Determines the desired mesh tier for chunk `(cx, cz)` relative to `camera_chunk`.
    pub fn desired_mesh_kind(
        &self,
        cx: i32,
        cz: i32,
        camera_chunk: (i32, i32),
    ) -> Option<MeshKind> {
        self.mesh_kind_at(cx, cz, camera_chunk, self.budget.level())
    }

    fn mesh_kind_at(
        &self,
        cx: i32,
        cz: i32,
        camera_chunk: (i32, i32),
        level: u8,
    ) -> Option<MeshKind> {
        self.mesh_kind_with_current(cx, cz, camera_chunk, level, None)
    }

    /// Picks the mesh tier with a small hysteresis band for already-uploaded chunks so
    /// moving back and forth across a ring boundary never thrashes Full/LOD transitions.
    fn mesh_kind_with_current(
        &self,
        cx: i32,
        cz: i32,
        camera_chunk: (i32, i32),
        level: u8,
        current: Option<MeshKind>,
    ) -> Option<MeshKind> {
        let dx = cx.abs_diff(camera_chunk.0);
        let dz = cz.abs_diff(camera_chunk.1);
        let dist = dx.max(dz);

        let (near, max_dist) = self.radii(level);
        if dist > max_dist {
            return None;
        }

        if dist <= near || !self.settings.distant_horizons_lods {
            return Some(MeshKind::Full);
        }

        // Quality bias (`1..=4`, default 3) scales the 2x / 4x transition rings smoothly.
        let q = (self.settings.lod_quality.clamp(1, 4)) as u32;
        let ring2 = near.saturating_mul(1 + q.min(2));
        let ring4 = ring2.saturating_mul(2);

        // Apply a 2-chunk hysteresis deadzone only when budget pressure is not active.
        let h = if level == 0 { 2u32 } else { 0u32 };
        if let Some(cur) = current {
            match cur {
                MeshKind::Full if dist <= near.saturating_add(h) => return Some(MeshKind::Full),
                MeshKind::Lod(2) if dist > near && dist <= ring2.saturating_add(h) => {
                    return Some(MeshKind::Lod(2));
                }
                MeshKind::Lod(4) if dist > ring2 && dist <= ring4.saturating_add(h) => {
                    return Some(MeshKind::Lod(4));
                }
                _ => {}
            }
        }

        if dist <= ring2 {
            Some(MeshKind::Lod(2))
        } else if dist <= ring4 {
            Some(MeshKind::Lod(4))
        } else {
            Some(MeshKind::Lod(8))
        }
    }

    fn drain_completed(&mut self, updates: &mut WorldMeshUpdates) {
        let finished: Vec<CompletedMeshJob> = {
            let mut guard = self.completed.lock();
            std::mem::take(&mut *guard)
        };
        for job in finished {
            // Reserve the key until integration. A worker can finish between
            // draining results and planning the next batch on the same frame.
            let key = (job.cx, job.cz);
            self.in_flight.remove(&key);
            if self
                .last_cam_chunk
                .is_some_and(|cam| self.desired_mesh_kind(job.cx, job.cz, cam).is_none())
            {
                continue;
            }
            self.integrate_completed(job, updates);
        }
    }

    fn integrate_completed(&mut self, job: CompletedMeshJob, updates: &mut WorldMeshUpdates) {
        let key = (job.cx, job.cz);
        // A replay edit or an eviction followed by reinsertion can reuse
        // the same coordinates before the old worker returns.
        if self
            .store
            .get_chunk(job.cx, job.cz)
            .is_none_or(|c| c.revision != job.revision)
        {
            return;
        }

        if let Some(prev) = self.remove_record(&key)
            && prev.kind != job.upload.kind
        {
            updates.removals.push((job.cx, job.cz, prev.kind));
        }

        let rec = UploadedMeshRecord {
            kind: job.upload.kind,
            revision: job.revision,
            vram_bytes: job.upload.estimated_gpu_bytes(),
            vertices: job.upload.total_vertices(),
            indices: job.upload.total_indices(),
        };
        let totals = &mut self.mesh_totals;
        match rec.kind {
            MeshKind::Full => totals.full_meshes += 1,
            MeshKind::Lod(_) => totals.lod_meshes += 1,
        }
        totals.vram_estimated_bytes += rec.vram_bytes;
        totals.total_vertices += rec.vertices;
        totals.total_indices += rec.indices;
        self.uploaded.insert(key, rec);
        updates.uploads.push(job.upload);
    }

    fn drain_evictions(&mut self, updates: &mut WorldMeshUpdates) {
        if !self.pending_removals.is_empty() {
            updates.removals.append(&mut self.pending_removals);
        }
        for (cx, cz) in self.store.take_evicted_chunks() {
            // Only remove from GPU if the chunk is truly absent (not immediately reloaded in the same delta).
            if !self.store.contains_chunk(cx, cz)
                && let Some(prev) = self.remove_record(&(cx, cz))
            {
                updates.removals.push((cx, cz, prev.kind));
            }
        }
    }

    fn plan_jobs(
        &mut self,
        camera_pos: Vec3,
        max_dispatch: usize,
        updates: &mut WorldMeshUpdates,
    ) -> Vec<ScheduledJob> {
        let cam_cx = (camera_pos.x / 16.0).floor() as i32;
        let cam_cz = (camera_pos.z / 16.0).floor() as i32;
        let cam_chunk = (cam_cx, cam_cz);

        let cam_moved = self.last_cam_chunk != Some(cam_chunk);
        let dirty_count = self.store.dirty_count();
        if max_dispatch == 0 && !cam_moved && !self.needs_full_scan {
            // An occupied worker pool cannot consume another candidate list.
            self.last_pending_count = dirty_count;
            return Vec::new();
        }

        // O(1) steady-state fast path: when camera hasn't crossed a chunk boundary,
        // no settings/topology changes occurred, no pending/dirty chunks exist, and no
        // jobs are in flight, skip scanning all 4,500+ chunks completely!
        if !cam_moved
            && !self.needs_full_scan
            && self.last_pending_count == 0
            && dirty_count == 0
            && self.in_flight.is_empty()
        {
            self.fast_path_count += 1;
            return Vec::new();
        }

        // CRITICAL: Do NOT drain all dirty flags upfront! Retain undispatched dirty flags in
        // `WorldStore` and only clear a chunk's dirty flag when it is actually dispatched to Rayon
        // (or removed for being out of render distance).
        // O(dirty) incremental fast path when camera is stationary and only specific chunks
        // became dirty (e.g. live block edits during steady playback).
        let doing_full_scan = cam_moved || self.needs_full_scan;
        let coords = if doing_full_scan {
            self.full_scan_count += 1;
            self.store.chunk_coords()
        } else {
            self.fast_path_count += 1;
            self.store.dirty_coords()
        };

        let mut candidates: Vec<(i32, i32, MeshKind, u64, i64, u8)> = Vec::new();
        let mut out_of_range: Vec<(i32, i32)> = Vec::new();

        for (cx, cz) in coords {
            let key = (cx, cz);
            let current_kind = self.uploaded.get(&key).map(|r| r.kind);
            let desired =
                self.mesh_kind_with_current(cx, cz, cam_chunk, self.budget.level(), current_kind);
            let Some(kind) = desired else {
                // Out of render distance: release GPU mesh if uploaded
                out_of_range.push(key);
                if let Some(prev) = self.remove_record(&key) {
                    updates.removals.push((cx, cz, prev.kind));
                }
                continue;
            };

            if let Some(&scheduled) = self.in_flight.get(&key) {
                if scheduled != kind {
                    self.store.mark_dirty(cx, cz);
                }
                continue;
            }

            let Some(col) = self.store.get_chunk(cx, cz) else {
                continue;
            };

            let is_dirty = self.store.is_dirty(cx, cz);
            let needs_mesh = match self.uploaded.get(&key) {
                None => true,
                Some(rec) => rec.kind != kind || rec.revision != col.revision || is_dirty,
            };

            if needs_mesh {
                let dx = (cx - cam_cx) as i64;
                let dz = (cz - cam_cz) as i64;
                let dist_sq = dx * dx + dz * dz;
                let tier_prio = match kind {
                    MeshKind::Full => 0u8,
                    MeshKind::Lod(2) => 1u8,
                    MeshKind::Lod(4) => 2u8,
                    MeshKind::Lod(_) => 3u8,
                };
                candidates.push((cx, cz, kind, col.revision, dist_sq, tier_prio));
            }
        }

        for (cx, cz) in out_of_range {
            self.store.clear_dirty(cx, cz);
        }

        let total_candidates = candidates.len();
        let dispatch_count = total_candidates.min(max_dispatch);
        // Partition once, then sort only the jobs we can actually submit.
        if dispatch_count < total_candidates {
            candidates.select_nth_unstable_by_key(dispatch_count, |c| (c.5, c.4));
            if doing_full_scan {
                // Tier changes can need a mesh even when block data is clean.
                for &(cx, cz, ..) in &candidates[dispatch_count..] {
                    self.store.mark_dirty(cx, cz);
                }
            }
        }
        candidates[..dispatch_count].sort_unstable_by_key(|c| (c.5, c.4));
        self.last_pending_count = total_candidates.saturating_sub(dispatch_count);
        self.last_cam_chunk = Some(cam_chunk);
        self.needs_full_scan = false;

        let mut jobs = Vec::with_capacity(dispatch_count);
        for (cx, cz, kind, revision, _, _) in candidates.into_iter().take(dispatch_count) {
            if let Some(hood) = self.store.neighborhood(cx, cz) {
                self.store.clear_dirty(cx, cz);
                self.store.touch_chunk(cx, cz);
                jobs.push(ScheduledJob {
                    cx,
                    cz,
                    revision,
                    kind,
                    hood,
                });
            }
        }
        jobs
    }
}

fn execute_mesh_job(
    hood: &ChunkNeighborhood,
    registry: &BlockRegistryVisuals,
    kind: MeshKind,
) -> ChunkMeshUpload {
    match kind {
        MeshKind::Full => mesh_chunk_full(hood, registry),
        MeshKind::Lod(step) => mesh_chunk_lod(hood, registry, step),
    }
}
