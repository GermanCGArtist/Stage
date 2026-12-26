//! Dedicated background worker thread for hardware path tracing (OptiX + CUDA).
//!
//! Owns the `Box<dyn PathTracerBackend>` on a single dedicated OS thread so:
//! 1. All CUDA/OptiX calls stay on one thread (clean context affinity).
//! 2. `prepare_viewport` on the egui UI thread never blocks on `optixLaunch` or
//!    `cudaStreamSynchronize`.
//! 3. Stale queued renders are coalesced automatically when sliders/camera move.
//! 4. `shutdown()` cleanly flushes and joins the thread before teardown.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{Result, anyhow};

use crate::entities::EntityVertex;
use crate::path_tracing::{
    EntityUpload, PathTracerBackend, PathTracerConfig, PathTracerFrameParams, PathTracerStats,
};
use crate::types::{AtlasUpload, ChunkMeshUpload, MeshKind};

/// Kept free for render targets, the denoiser and acceleration structure builds.
const RESERVE_BYTES: u64 = 512 << 20;
/// Device bytes per uploaded mesh byte, until enough terrain is loaded to measure it.
const DEFAULT_RATIO: f64 = 0.6;

/// A single asynchronous path-trace render job sent to the background worker.
pub struct PtRenderRequest {
    pub generation: u64,
    pub width: u32,
    pub height: u32,
    pub params: PathTracerFrameParams,
    pub config: PathTracerConfig,
    pub entities: Vec<EntityVertex>,
    pub entity_indices: Vec<u32>,
    pub skin_atlas_rgba: Option<Vec<u8>>,
    pub skin_count: u32,
    pub has_entities: bool,
    pub added_samples: u32,
    pub progressive: bool,
    pub readback: bool,
}

/// Completed path-traced HDR buffer returned by the background worker.
pub struct PtRenderResult {
    pub generation: u64,
    pub width: u32,
    pub height: u32,
    pub buf: Vec<u16>,
    pub stats: Option<PathTracerStats>,
    pub err: Option<String>,
    pub added_samples: u32,
    pub progressive: bool,
    pub render_ms: f32,
}

enum PtCommand {
    UploadAtlas(AtlasUpload),
    UpsertChunk(ChunkMeshUpload),
    RemoveChunk(i32, i32),
    ClearChunks,
    ClearEntities,
    Render(Box<PtRenderRequest>),
    Shutdown,
}

#[derive(Default)]
struct Work {
    chunks: AtomicUsize,
    failures: AtomicUsize,
    upload_us: AtomicUsize,
    render_us: AtomicUsize,
    frames: AtomicUsize,
}

/// What the terrain occupies on the GPU, published by the worker.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PtUsage {
    pub geometry_bytes: u64,
    /// Size of the same terrain as uploaded meshes (`ChunkMeshUpload::mesh_bytes`).
    pub mesh_bytes: u64,
    /// Terrain may grow to this size before other GPU users run out of memory.
    pub available_bytes: Option<u64>,
}

impl PtUsage {
    /// Largest total mesh size that keeps the terrain within `budget` and within what the
    /// device has left.
    pub fn mesh_budget(&self, budget: u64) -> usize {
        // Too little terrain gives no useful ratio. Real worlds measured close to this one.
        let ratio = if self.mesh_bytes >= 64 << 20 && self.geometry_bytes > 0 {
            self.geometry_bytes as f64 / self.mesh_bytes as f64
        } else {
            DEFAULT_RATIO
        };
        let budget = budget.min(self.available_bytes.unwrap_or(u64::MAX));
        ((budget as f64 / ratio) as usize).max(64 << 20)
    }
}

type LostChunks = Vec<(i32, i32, MeshKind)>;

/// Tracks terrain sizes on the worker thread.
#[derive(Default)]
struct Ledger {
    sizes: HashMap<(i32, i32), usize>,
    mesh_bytes: usize,
    /// Set by a failed allocation: the free memory reported by the driver was too optimistic.
    cap: Option<u64>,
}

impl Ledger {
    fn set(&mut self, key: (i32, i32), bytes: usize) {
        let old = if bytes == 0 {
            self.sizes.remove(&key)
        } else {
            self.sizes.insert(key, bytes)
        };
        self.mesh_bytes = self.mesh_bytes + bytes - old.unwrap_or(0);
    }

    fn clear(&mut self) {
        *self = Self::default();
    }

    /// Returns true if a failed upload was caused by full memory.
    fn upload_failed(&mut self, backend: &mut dyn PathTracerBackend) -> bool {
        let Some(m) = backend.memory().filter(|m| m.free_bytes < RESERVE_BYTES) else {
            return false;
        };
        let cap = m.geometry_bytes / 10 * 9;
        self.cap = Some(self.cap.map_or(cap, |old| old.min(cap)));
        true
    }

    fn usage(&mut self, backend: &mut dyn PathTracerBackend) -> PtUsage {
        let memory = backend.memory();
        if memory.is_some_and(|m| m.free_bytes > 2 * RESERVE_BYTES) {
            self.cap = None;
        }
        PtUsage {
            geometry_bytes: memory.map_or(0, |m| m.geometry_bytes),
            mesh_bytes: self.mesh_bytes as u64,
            available_bytes: memory.map(|m| {
                (m.geometry_bytes + m.free_bytes)
                    .saturating_sub(RESERVE_BYTES)
                    .min(self.cap.unwrap_or(u64::MAX))
            }),
        }
    }
}

/// Handle to the dedicated background path-tracer worker thread.
pub struct PtWorker {
    work: Arc<Work>,
    queued_bytes: Arc<AtomicUsize>,
    usage: Arc<Mutex<PtUsage>>,
    lost: Arc<Mutex<LostChunks>>,
    tx: Option<Sender<PtCommand>>,
    rx: Receiver<PtRenderResult>,
    handle: Option<JoinHandle<()>>,
}

impl PtWorker {
    /// Spawns a dedicated background thread that owns `backend`.
    pub fn spawn(mut backend: Box<dyn PathTracerBackend>) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<PtCommand>();
        let (res_tx, res_rx) = mpsc::channel::<PtRenderResult>();

        let queued_bytes = Arc::new(AtomicUsize::new(0));
        let work = Arc::new(Work::default());
        let stats = Arc::clone(&work);
        let pending = Arc::clone(&queued_bytes);
        let usage = Arc::new(Mutex::new(PtUsage::default()));
        let lost = Arc::new(Mutex::new(LostChunks::new()));
        let (shared_usage, shared_lost) = (Arc::clone(&usage), Arc::clone(&lost));
        let handle = std::thread::Builder::new()
            .name("stage-pt-worker".to_string())
            .spawn(move || {
                let mut ledger = Ledger::default();
                *shared_usage.lock().unwrap() = ledger.usage(&mut *backend);
                let mut entities_cleared = true;
                let mut reusable_buf: Vec<u16> = Vec::new();

                while let Ok(first_cmd) = cmd_rx.recv() {
                    let mut pending_render: Option<PtRenderRequest> = None;
                    let mut should_shutdown = false;

                    let mut cmd = first_cmd;
                    loop {
                        match cmd {
                            PtCommand::UploadAtlas(atlas) => {
                                if let Err(err) = backend.upload_atlas(&atlas) {
                                    tracing::warn!("Path tracer atlas upload failed: {err:#}");
                                }
                            }
                            PtCommand::UpsertChunk(upload) => {
                                let start = Instant::now();
                                let key = (upload.cx, upload.cz);
                                match backend.upsert_chunk(&upload) {
                                    Ok(()) => ledger.set(key, upload.mesh_bytes()),
                                    Err(err) => {
                                        ledger.set(key, 0);
                                        if ledger.upload_failed(&mut *backend) {
                                            shared_lost.lock().unwrap().push((
                                                upload.cx,
                                                upload.cz,
                                                upload.kind,
                                            ));
                                        }
                                        stats.failures.fetch_add(1, Ordering::Relaxed);
                                        tracing::warn!("Path tracer chunk upload failed: {err:#}");
                                    }
                                }
                                stats.chunks.fetch_add(1, Ordering::Relaxed);
                                stats.upload_us.fetch_add(
                                    start.elapsed().as_micros() as usize,
                                    Ordering::Relaxed,
                                );
                                pending.fetch_sub(upload.mesh_bytes(), Ordering::Relaxed);
                            }
                            PtCommand::RemoveChunk(cx, cz) => {
                                backend.remove_chunk(cx, cz);
                                ledger.set((cx, cz), 0);
                            }
                            PtCommand::ClearChunks => {
                                backend.clear_chunks();
                                ledger.clear();
                                shared_lost.lock().unwrap().clear();
                                backend.clear_entities();
                                entities_cleared = true;
                            }
                            PtCommand::ClearEntities => {
                                if !entities_cleared {
                                    backend.clear_entities();
                                    entities_cleared = true;
                                }
                            }
                            PtCommand::Render(req) => {
                                // Render exactly the geometry queued before this request.
                                // Draining later uploads here can starve previews for seconds.
                                pending_render = Some(*req);
                                break;
                            }
                            PtCommand::Shutdown => {
                                should_shutdown = true;
                                break;
                            }
                        }
                        match cmd_rx.try_recv() {
                            Ok(next) => cmd = next,
                            Err(_) => break,
                        }
                    }

                    if should_shutdown {
                        break;
                    }

                    if let Some(req) = pending_render {
                        if !req.has_entities {
                            if !entities_cleared {
                                backend.clear_entities();
                                entities_cleared = true;
                            }
                        } else if let Err(err) = backend.upload_entities(&EntityUpload {
                            vertices: &req.entities,
                            indices: &req.entity_indices,
                            skin_atlas_rgba: req.skin_atlas_rgba.as_deref(),
                            skin_count: req.skin_count,
                        }) {
                            tracing::warn!("Path tracer entity upload failed: {err:#}");
                        } else {
                            entities_cleared = false;
                        }

                        let needed = if req.readback {
                            (req.width as usize) * (req.height as usize) * 4
                        } else {
                            0
                        };
                        if req.readback {
                            reusable_buf.resize(needed, 0);
                        }

                        let t0 = Instant::now();
                        let res = backend.render_frame(
                            req.width,
                            req.height,
                            &req.params,
                            &req.config,
                            if req.readback {
                                &mut reusable_buf
                            } else {
                                &mut []
                            },
                        );
                        let render_ms = t0.elapsed().as_secs_f32() * 1000.0;

                        stats.frames.fetch_add(1, Ordering::Relaxed);
                        stats
                            .render_us
                            .fetch_add(t0.elapsed().as_micros() as usize, Ordering::Relaxed);
                        let out = match res {
                            Ok(stats) => PtRenderResult {
                                generation: req.generation,
                                width: req.width,
                                height: req.height,
                                buf: if req.readback {
                                    reusable_buf.clone()
                                } else {
                                    Vec::new()
                                },
                                stats: Some(stats),
                                err: None,
                                added_samples: req.added_samples,
                                progressive: req.progressive,
                                render_ms,
                            },
                            Err(err) => PtRenderResult {
                                generation: req.generation,
                                width: req.width,
                                height: req.height,
                                buf: Vec::new(),
                                stats: None,
                                err: Some(format!("{err:#}")),
                                added_samples: req.added_samples,
                                progressive: req.progressive,
                                render_ms,
                            },
                        };

                        // Publish first: an export reads the usage right after its frame.
                        *shared_usage.lock().unwrap() = ledger.usage(&mut *backend);
                        if res_tx.send(out).is_err() {
                            break;
                        }
                    } else {
                        *shared_usage.lock().unwrap() = ledger.usage(&mut *backend);
                    }
                }

                // Cleanly release GPU/OptiX resources on the worker thread before exiting.
                backend.clear_entities();
                backend.clear_chunks();
                drop(backend);
            })
            .expect("failed to spawn stage-pt-worker thread");

        Self {
            work,
            queued_bytes,
            usage,
            lost,
            tx: Some(cmd_tx),
            rx: res_rx,
            handle: Some(handle),
        }
    }

    pub fn upload_atlas(&self, atlas: AtlasUpload) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(PtCommand::UploadAtlas(atlas));
        }
    }

    pub fn upsert_chunk(&self, upload: ChunkMeshUpload) {
        if let Some(tx) = &self.tx {
            let size = upload.mesh_bytes();
            self.queued_bytes.fetch_add(size, Ordering::Relaxed);
            if tx.send(PtCommand::UpsertChunk(upload)).is_err() {
                self.queued_bytes.fetch_sub(size, Ordering::Relaxed);
            }
        }
    }

    pub fn usage(&self) -> PtUsage {
        *self.usage.lock().unwrap()
    }

    /// Chunks dropped because GPU memory was full, since the last call.
    pub fn take_lost(&self) -> LostChunks {
        std::mem::take(&mut *self.lost.lock().unwrap())
    }

    pub fn profile(&self) -> [usize; 5] {
        let w = &self.work;
        [
            &w.chunks,
            &w.failures,
            &w.upload_us,
            &w.frames,
            &w.render_us,
        ]
        .map(|v| v.load(Ordering::Relaxed))
    }

    pub fn pending_bytes(&self) -> usize {
        if self.handle.as_ref().is_some_and(|h| h.is_finished()) {
            return 0;
        }
        self.queued_bytes.load(Ordering::Relaxed)
    }

    pub fn remove_chunk(&self, cx: i32, cz: i32) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(PtCommand::RemoveChunk(cx, cz));
        }
    }

    pub fn clear_chunks(&self) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(PtCommand::ClearChunks);
        }
    }

    pub fn clear_entities(&self) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(PtCommand::ClearEntities);
        }
    }

    /// Non-blocking submission of a path-trace frame job.
    pub fn submit_render(&self, req: PtRenderRequest) -> bool {
        if let Some(tx) = &self.tx {
            tx.send(PtCommand::Render(Box::new(req))).is_ok()
        } else {
            false
        }
    }

    /// Non-blocking poll for any completed path-traced HDR frame.
    /// Drains all queued results and returns only the newest one.
    pub fn try_recv_latest(&self) -> Option<PtRenderResult> {
        let mut latest = None;
        while let Ok(res) = self.rx.try_recv() {
            latest = Some(res);
        }
        latest
    }

    /// Synchronous render helper used by offscreen export and CLI benchmarks.
    pub fn render_sync(&self, req: PtRenderRequest) -> Result<PtRenderResult> {
        let target_gen = req.generation;
        if !self.submit_render(req) {
            return Err(anyhow!("PT worker thread is no longer running"));
        }
        loop {
            let res = self
                .rx
                .recv()
                .map_err(|_| anyhow!("PT worker thread exited unexpectedly"))?;
            if res.generation == target_gen {
                return Ok(res);
            }
        }
    }

    /// Gracefully shuts down and joins the background worker thread.
    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(PtCommand::Shutdown);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for PtWorker {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::path_tracing::PtMemory;

    struct Fake {
        used: u64,
        capacity: u64,
        chunks: HashMap<(i32, i32), u64>,
    }

    impl PathTracerBackend for Fake {
        fn name(&self) -> &str {
            "fake"
        }
        fn upload_atlas(&mut self, _: &AtlasUpload) -> Result<()> {
            Ok(())
        }
        fn upsert_chunk(&mut self, upload: &ChunkMeshUpload) -> Result<()> {
            self.remove_chunk(upload.cx, upload.cz);
            let bytes = 400 << 20;
            anyhow::ensure!(self.used + bytes <= self.capacity, "out of memory");
            self.used += bytes;
            self.chunks.insert((upload.cx, upload.cz), bytes);
            Ok(())
        }
        fn remove_chunk(&mut self, cx: i32, cz: i32) {
            self.used -= self.chunks.remove(&(cx, cz)).unwrap_or(0);
        }
        fn clear_chunks(&mut self) {
            self.chunks.clear();
            self.used = 0;
        }
        fn memory(&mut self) -> Option<PtMemory> {
            Some(PtMemory {
                geometry_bytes: self.used,
                free_bytes: self.capacity - self.used,
            })
        }
        fn render_frame(
            &mut self,
            _: u32,
            _: u32,
            _: &PathTracerFrameParams,
            _: &PathTracerConfig,
            _: &mut [u16],
        ) -> Result<PathTracerStats> {
            anyhow::bail!("not used")
        }
    }

    #[test]
    fn full_memory_reports_the_lost_chunk_and_lowers_the_budget() {
        let worker = PtWorker::spawn(Box::new(Fake {
            used: 0,
            capacity: 1 << 30,
            chunks: HashMap::new(),
        }));
        for cx in 0..3 {
            worker.upsert_chunk(ChunkMeshUpload {
                cx,
                cz: 0,
                kind: MeshKind::Full,
                aabb_min: [0.0; 3],
                aabb_max: [16.0; 3],
                opaque: Default::default(),
                cutout: Default::default(),
                translucent: Default::default(),
            });
        }
        let wait = |f: &dyn Fn(PtUsage) -> bool| {
            let start = Instant::now();
            while !f(worker.usage()) {
                assert!(start.elapsed().as_secs() < 10, "{:?}", worker.usage());
                std::thread::yield_now();
            }
        };
        let two = 800 << 20;
        wait(&|u| u.geometry_bytes == two && u.available_bytes.is_some_and(|a| a < two));
        assert_eq!(worker.take_lost(), [(2, 0, MeshKind::Full)]);
        assert!(worker.take_lost().is_empty());
        worker.clear_chunks();
        // The whole device minus the reserve is usable again.
        wait(&|u| u.geometry_bytes == 0 && u.available_bytes == Some(512 << 20));
    }

    #[test]
    fn budget_uses_the_measured_ratio_and_the_smaller_limit() {
        let usage = PtUsage {
            geometry_bytes: 1 << 30,
            mesh_bytes: 2 << 30,
            available_bytes: Some(3 << 30),
        };
        assert_eq!(usage.mesh_budget(2 << 30), 4 << 30);
        assert_eq!(usage.mesh_budget(8 << 30), 6 << 30);
    }
}
