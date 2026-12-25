use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crossbeam_channel::{Receiver, TryRecvError, bounded};
use glam::Vec3;
use hashbrown::HashSet;
use rayon::prelude::*;

use crate::anvil::{ChunkKey, RegionFiles, SavedChunk, SavedWorld, StateIds, distance};
use crate::store::WorldStore;

type Search = (ChunkKey, u32);
/// Large decode batches keep all Rayon worker cores saturated while reading `.mca` regions.
const DECODE_BATCH: usize = 256;
/// Generous bounded channel prevents the background reader from stalling on main-thread frame time.
const CHANNEL_CAP: usize = 1024;
/// Maximum decoded chunks drained into `WorldStore` per frame tick.
const POLL_DRAIN_CAP: usize = 256;

pub(crate) struct SavedTerrain {
    pub(crate) world: Arc<SavedWorld>,
    pub(crate) states: Arc<StateIds>,
    pub(crate) cache_id: u64,
    pool: Arc<rayon::ThreadPool>,
    search: Option<Search>,
    pending: Option<Receiver<SavedChunk>>,
    target_chunks: Arc<AtomicUsize>,
    dirty: bool,
    last_error: Option<String>,
    failed_chunks: usize,
}

impl SavedTerrain {
    pub fn new(world: SavedWorld, version: &str, pool: Arc<rayon::ThreadPool>) -> Self {
        Self {
            cache_id: crate::horizon::cache_id(version),
            world: Arc::new(world),
            states: Arc::new(StateIds::new(version)),
            pool,
            search: None,
            pending: None,
            target_chunks: Arc::new(AtomicUsize::new(0)),
            dirty: true,
            last_error: None,
            failed_chunks: 0,
        }
    }

    pub fn invalidate(&mut self) {
        self.dirty = true;
    }
    pub fn active(&self) -> bool {
        self.dirty || self.pending.is_some()
    }
    pub fn spawn(&self) -> Vec3 {
        self.world.spawn
    }
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }
    pub fn failed_chunks(&self) -> usize {
        self.failed_chunks
    }
    pub fn target_chunks(&self) -> usize {
        self.target_chunks.load(Ordering::Relaxed)
    }
    pub fn region_coords(&self) -> Vec<(i32, i32)> {
        self.world.region_coords()
    }

    /// Returns `true` when the active search window restarted (requiring a full mesh tier scan).
    /// Newly streamed chunks are already marked dirty in `WorldStore` for O(dirty) meshing.
    pub fn poll(&mut self, store: &mut WorldStore, center: ChunkKey, radius: u32) -> bool {
        // Avoid restarting disk reads on every camera boundary crossing in flight.
        let moved = self.search.is_none_or(|(previous, previous_radius)| {
            let threshold = if self.pending.is_some() {
                (radius / 4).clamp(1, 4)
            } else {
                1
            };
            previous_radius != radius || distance(previous, center) >= threshold
        });
        let restart = self.dirty || moved;
        if restart {
            store.trim_saved(center, radius);
            self.search = Some((center, radius));
            self.dirty = false;
            let skip: HashSet<_> = store.chunk_coords().into_iter().collect();
            let already_loaded = skip.len();
            // An obsolete search may finish its index scan after a teleport.
            self.target_chunks = Arc::new(AtomicUsize::new(already_loaded));
            let (send, receive) = bounded(CHANNEL_CAP);
            let world = Arc::clone(&self.world);
            let states = Arc::clone(&self.states);
            let pool = Arc::clone(&self.pool);
            let target_chunks = Arc::clone(&self.target_chunks);
            match thread::Builder::new()
                .name("stage-world-reader".into())
                .spawn(move || {
                    let locations: Vec<_> = world
                        .nearby(center, radius)
                        .filter(|loc| !skip.contains(&loc.key))
                        .collect();
                    target_chunks.store(already_loaded + locations.len(), Ordering::Relaxed);
                    // Keep region handles across Rayon splits and decode batches.
                    // map_init alone creates fresh caches for each split.
                    let caches: Vec<_> = (0..pool.current_num_threads())
                        .map(|_| parking_lot::Mutex::new(RegionFiles::default()))
                        .collect();
                    for batch in locations.chunks(DECODE_BATCH) {
                        let decoded: Vec<SavedChunk> = pool.install(|| {
                            batch
                                .par_iter()
                                .filter_map(|&location| {
                                    let index = rayon::current_thread_index().unwrap_or(0);
                                    let mut files = caches[index].lock();
                                    read(&world, &states, &mut files, location).ok()
                                })
                                .collect()
                        });
                        for chunk in decoded {
                            if send.send(chunk).is_err() {
                                return;
                            }
                        }
                    }
                }) {
                Ok(_) => self.pending = Some(receive),
                Err(error) => {
                    tracing::warn!(%error, "Could not start Minecraft world reader");
                    self.pending = None;
                }
            }
        }
        let Some(pending) = &self.pending else {
            return restart;
        };
        for _ in 0..POLL_DRAIN_CAP {
            match pending.try_recv() {
                Ok(chunk) => {
                    if distance(center, chunk.key) > radius
                        || store.get_chunk(chunk.key.0, chunk.key.1).is_some()
                    {
                        continue;
                    }
                    if !store.insert_saved(chunk, center) {
                        self.pending = None;
                        break;
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    // Small camera moves were deferred while the reader ran.
                    // Schedule the missing outer strip even if the UI is idle.
                    self.dirty = self.search != Some((center, radius));
                    self.pending = None;
                    break;
                }
            }
        }
        restart
    }

    /// Deterministic loading for export. The first frame at a camera location
    /// waits for disk terrain instead of recording the viewport's load-in.
    pub fn load_sync(
        &mut self,
        store: &mut WorldStore,
        center: ChunkKey,
        radius: u32,
        limit: usize,
        cancelled: impl Fn() -> bool,
    ) -> bool {
        if !self.dirty && self.search == Some((center, radius)) {
            return false;
        }
        self.last_error = None;
        self.failed_chunks = 0;
        store.trim_saved(center, radius);
        let mut files = RegionFiles::default();
        let mut loaded = 0;
        // The small startup warmup should finish promptly even with unreadable chunks.
        let mut attempts = if limit == usize::MAX {
            limit
        } else {
            limit.saturating_mul(8)
        };
        for location in self.world.nearby(center, radius) {
            if cancelled() || loaded >= limit || attempts == 0 {
                break;
            }
            if store.get_chunk(location.key.0, location.key.1).is_some() {
                continue;
            }
            attempts -= 1;
            match read(&self.world, &self.states, &mut files, location) {
                Ok(chunk) => {
                    if !store.insert_saved(chunk, center) {
                        break;
                    }
                    loaded += 1;
                }
                Err(err) => {
                    self.failed_chunks += 1;
                    if self.last_error.is_none() {
                        self.last_error = Some(format!(
                            "chunk ({}, {}): {err:#}",
                            location.key.0, location.key.1
                        ));
                    }
                }
            }
        }
        if limit == usize::MAX {
            self.search = Some((center, radius));
            self.dirty = false;
        }
        true
    }
}

fn read(
    world: &SavedWorld,
    states: &StateIds,
    files: &mut RegionFiles,
    location: crate::anvil::ChunkLocation,
) -> anyhow::Result<SavedChunk> {
    world.read(location, states, files).inspect_err(|error| {
        tracing::debug!(cx = location.key.0, cz = location.key.1, %error, "Skipped unreadable saved Minecraft chunk");
    })
}
