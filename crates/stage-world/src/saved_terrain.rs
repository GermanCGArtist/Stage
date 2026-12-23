use std::sync::Arc;
use std::thread;

use crossbeam_channel::{Receiver, TryRecvError, bounded};
use glam::Vec3;
use hashbrown::HashSet;
use rayon::prelude::*;

use crate::anvil::{ChunkKey, RegionFiles, SavedChunk, SavedWorld, StateIds, distance};
use crate::store::WorldStore;

type Search = (ChunkKey, u32);
const VIEW_BATCH: usize = 32;

pub(crate) struct SavedTerrain {
    world: Arc<SavedWorld>,
    states: Arc<StateIds>,
    search: Option<Search>,
    pending: Option<Receiver<SavedChunk>>,
    dirty: bool,
    last_error: Option<String>,
    failed_chunks: usize,
}

impl SavedTerrain {
    pub fn new(world: SavedWorld, version: &str) -> Self {
        Self {
            world: Arc::new(world),
            states: Arc::new(StateIds::new(version)),
            search: None,
            pending: None,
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
            let (send, receive) = bounded(VIEW_BATCH);
            let world = Arc::clone(&self.world);
            let states = Arc::clone(&self.states);
            match thread::Builder::new()
                .name("stage-world-reader".into())
                .spawn(move || {
                    let locations: Vec<_> = world
                        .nearby(center, radius)
                        .filter(|loc| !skip.contains(&loc.key))
                        .collect();
                    // Decompress & decode Anvil chunks in parallel with per-thread RegionFiles caches.
                    for batch in locations.chunks(VIEW_BATCH) {
                        let decoded: Vec<SavedChunk> = batch
                            .par_iter()
                            .map_init(RegionFiles::default, |files, &location| {
                                read(&world, &states, files, location).ok()
                            })
                            .flatten()
                            .collect();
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
        let mut changed = restart;
        for _ in 0..VIEW_BATCH {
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
                    changed = true;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.pending = None;
                    break;
                }
            }
        }
        changed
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
