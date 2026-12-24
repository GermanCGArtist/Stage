//! Dedicated background worker thread for hardware path tracing (OptiX + CUDA).
//!
//! Owns the `Box<dyn PathTracerBackend>` on a single dedicated OS thread so:
//! 1. All CUDA/OptiX calls stay on one thread (clean context affinity).
//! 2. `prepare_viewport` on the egui UI thread never blocks on `optixLaunch` or
//!    `cudaStreamSynchronize`.
//! 3. Stale queued renders are coalesced automatically when sliders/camera move.
//! 4. `shutdown()` cleanly flushes and joins the thread before teardown.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{Result, anyhow};

use crate::entities::EntityVertex;
use crate::path_tracing::{
    EntityUpload, PathTracerBackend, PathTracerConfig, PathTracerFrameParams, PathTracerStats,
};
use crate::types::{AtlasUpload, ChunkMeshUpload};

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

/// Handle to the dedicated background path-tracer worker thread.
pub struct PtWorker {
    work: Arc<Work>,
    queued_bytes: Arc<AtomicUsize>,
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
        let handle = std::thread::Builder::new()
            .name("stage-pt-worker".to_string())
            .spawn(move || {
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
                                if let Err(err) = backend.upsert_chunk(&upload) {
                                    stats.failures.fetch_add(1, Ordering::Relaxed);
                                    tracing::warn!("Path tracer chunk upload failed: {err:#}");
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
                            }
                            PtCommand::ClearChunks => {
                                backend.clear_chunks();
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

                        let needed = (req.width as usize) * (req.height as usize) * 4;
                        reusable_buf.resize(needed, 0);

                        let t0 = Instant::now();
                        let res = backend.render_frame(
                            req.width,
                            req.height,
                            &req.params,
                            &req.config,
                            &mut reusable_buf,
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
                                buf: reusable_buf.clone(),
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

                        if res_tx.send(out).is_err() {
                            break;
                        }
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
