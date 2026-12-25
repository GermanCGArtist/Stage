use std::{sync::Arc, thread, time::Duration};

use glam::Vec3;
use parking_lot::Mutex;
use stage_world::{WorldMeshManager, WorldMeshUpdates, WorldStats};

struct Exchange {
    camera: Vec3,
    queued: usize,
    bytes: usize,
    mesh_budget: Option<usize>,
    ready: Vec<WorldMeshUpdates>,
    stats: WorldStats,
    progress: (usize, usize),
    active: bool,
    shutdown: bool,
}

/// Only the scheduler touches the world during ordinary frames. Camera and
/// upload feedback share a small mailbox; obsolete camera poses never queue.
pub(super) struct LiveWorld {
    manager: Arc<Mutex<WorldMeshManager>>,
    exchange: Arc<Mutex<Exchange>>,
    worker: thread::JoinHandle<()>,
}

impl LiveWorld {
    pub fn spawn(world: WorldMeshManager, camera: Vec3) -> std::io::Result<Self> {
        let exchange = Arc::new(Mutex::new(Exchange {
            camera,
            queued: 0,
            bytes: 0,
            mesh_budget: None,
            ready: Vec::new(),
            stats: world.stats(),
            progress: world.loading_progress(),
            active: true,
            shutdown: false,
        }));
        let manager = Arc::new(Mutex::new(world));
        let shared = Arc::clone(&exchange);
        let source = Arc::clone(&manager);
        let worker = thread::Builder::new()
            .name("stage-world-scheduler".into())
            .spawn(move || {
                loop {
                    let (camera, queued, bytes, mesh_budget) = {
                        let state = shared.lock();
                        if state.shutdown {
                            break;
                        }
                        (state.camera, state.queued, state.bytes, state.mesh_budget)
                    };
                    let mut world = source.lock();
                    if let Some(budget) = mesh_budget {
                        world.set_mesh_budget(budget);
                    }
                    let limit = (world.settings().ram_budget_mb as usize / 16).clamp(32, 256) << 20;
                    let slots = 1024usize.saturating_sub(queued + world.in_flight_jobs());
                    // Limit the overshoot from jobs whose mesh size is still unknown.
                    let slots = slots.min(256usize.saturating_sub(world.in_flight_jobs()));
                    let dispatch = if bytes >= limit { 0 } else { slots.min(256) };
                    let updates = world.schedule_and_poll(camera, dispatch);
                    let active = world.has_pending_work();
                    let progress = world.loading_progress();
                    let stats = world.stats();
                    let size = updates
                        .uploads
                        .iter()
                        .map(|u| u.estimated_gpu_bytes())
                        .sum::<usize>();
                    let mut state = shared.lock();
                    state.stats = stats;
                    state.progress = progress;
                    state.active = active || chunk(camera) != chunk(state.camera);
                    if !updates.is_empty() {
                        state.queued += updates.uploads.len();
                        state.bytes += size;
                        state.ready.push(updates);
                    }
                    let idle = !state.active
                        || ((state.queued >= 1024 || state.bytes >= limit)
                            && world.in_flight_jobs() == 0);
                    drop(state);
                    drop(world);
                    if idle {
                        thread::park();
                    } else {
                        thread::park_timeout(Duration::from_millis(2));
                    }
                }
            })?;
        Ok(Self {
            manager,
            exchange,
            worker,
        })
    }

    pub fn read<T>(&self, f: impl FnOnce(&WorldMeshManager) -> T) -> T {
        f(&self.manager.lock())
    }

    /// Does not wait while the scheduler works.
    pub fn try_read<T>(&self, f: impl FnOnce(&WorldMeshManager) -> T) -> Option<T> {
        self.manager.try_lock().map(|world| f(&world))
    }

    pub fn edit(&self, f: impl FnOnce(&mut WorldMeshManager)) {
        let mut world = self.manager.lock();
        f(&mut world);
        self.exchange.lock().active = true;
        self.worker.thread().unpark();
    }

    pub fn active(&self) -> bool {
        let state = self.exchange.lock();
        state.active || !state.ready.is_empty()
    }

    pub fn progress(&self) -> (usize, usize) {
        self.exchange.lock().progress
    }

    pub fn pending(&self) -> usize {
        let stats = self.exchange.lock().stats;
        stats.pending_jobs + stats.in_flight_jobs
    }

    pub fn poll(&self, camera: Vec3) -> (WorldStats, Vec<WorldMeshUpdates>) {
        let mut state = self.exchange.lock();
        if chunk(camera) != chunk(state.camera) {
            state.active = true;
            self.worker.thread().unpark();
        }
        state.camera = camera;
        (state.stats, std::mem::take(&mut state.ready))
    }

    /// Sets the total mesh size the GPU can hold. Wakes the scheduler for real changes only.
    pub fn set_mesh_budget(&self, bytes: usize) {
        let mut state = self.exchange.lock();
        if state
            .mesh_budget
            .is_none_or(|old| old.abs_diff(bytes) > old / 20)
        {
            state.mesh_budget = Some(bytes);
            self.worker.thread().unpark();
        }
    }

    // Account for batches produced concurrently while the viewport was uploading.
    pub fn feedback(&self, queued: usize, bytes: usize) {
        let mut state = self.exchange.lock();
        let count = queued + state.ready.iter().map(|u| u.uploads.len()).sum::<usize>();
        let size = bytes
            + state
                .ready
                .iter()
                .flat_map(|u| &u.uploads)
                .map(|u| u.estimated_gpu_bytes())
                .sum::<usize>();
        let resume = state.active && (count < state.queued || size < state.bytes);
        state.queued = count;
        state.bytes = size;
        if resume {
            self.worker.thread().unpark();
        }
    }
}

fn chunk(pos: Vec3) -> (i32, i32) {
    ((pos.x / 16.).floor() as i32, (pos.z / 16.).floor() as i32)
}

impl Drop for LiveWorld {
    fn drop(&mut self) {
        self.exchange.lock().shutdown = true;
        self.worker.thread().unpark();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stage_assets::BlockRegistryVisuals;
    use stage_replay::{ChunkSection, DecodedChunk};
    use stage_types::StageProject;

    #[test]
    fn scheduler_progresses_without_frames_then_resumes_after_backpressure() {
        let reg = Arc::new(BlockRegistryVisuals::from_raw(vec![], vec![], vec![]));
        let mut settings = StageProject::demo_citadel().world;
        settings.render_distance_chunks = 64;
        settings.distant_horizons_lods = false;
        let mut world = WorldMeshManager::new(reg, settings);
        for x in -16..=16 {
            for z in -16..=16 {
                world.insert_chunk(DecodedChunk {
                    cx: x,
                    cz: z,
                    min_y: 0,
                    sections: vec![ChunkSection::empty(0)],
                });
            }
        }
        let live = LiveWorld::spawn(world, Vec3::ZERO).unwrap();
        let start = std::time::Instant::now();
        for expected in [1024, 65] {
            while live.exchange.lock().queued < expected {
                assert!(start.elapsed().as_secs() < 15);
                thread::sleep(Duration::from_millis(5));
            }
            let (_, batches) = live.poll(Vec3::ZERO);
            assert_eq!(
                batches.iter().map(|u| u.uploads.len()).sum::<usize>(),
                expected
            );
            live.feedback(0, 0);
        }
        assert!(!live.active());
    }

    /// Reproducible loader benchmark with an optional simulated viewport cadence.
    /// No rendering or OptiX uploads are included in these timings.
    #[test]
    #[ignore = "set STAGE_BENCH_WORLD to a local Minecraft save"]
    fn saved_world_throughput() {
        let path = std::env::var_os("STAGE_BENCH_WORLD").unwrap();
        let save = stage_world::SavedWorld::open(std::path::Path::new(&path)).unwrap();
        let camera = save.spawn;
        let version = save.version.clone();
        let (_, registry, _) =
            stage_assets::load_default_assets(Some(&version), &[], &Default::default()).unwrap();
        let registry = Arc::new(registry);
        let gpu = stage_render::HeadlessGpuContext::new().unwrap();
        let mut settings = StageProject::demo_citadel().world;
        settings.render_distance_chunks = 64;
        for hybrid in [false, true, true, false] {
            let save = stage_world::SavedWorld::open(std::path::Path::new(&path)).unwrap();
            let mut world = WorldMeshManager::new(registry.clone(), settings.clone());
            world.attach_saved_world(save, &version);
            if hybrid {
                world.set_face_queue(crate::live_faces::spawn(&gpu.device, &gpu.queue).unwrap());
            }
            let start = std::time::Instant::now();
            let live = LiveWorld::spawn(world, camera).unwrap();
            while live.active() {
                thread::sleep(Duration::from_millis(16));
                drop(live.poll(camera));
                live.feedback(0, 0);
                assert!(start.elapsed().as_secs() < 300);
            }
            let stats = live.read(WorldMeshManager::stats);
            assert!(stats.loaded_chunks > 0);
            eprintln!(
                "hybrid={hybrid} elapsed={:?} stats={stats:?}",
                start.elapsed()
            );
        }
    }
}
