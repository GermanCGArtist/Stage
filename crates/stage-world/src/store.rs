//! Streaming voxel chunk store with live block mutations, `keep_unloaded_chunks`,
//! dirty tracking, world bounds, and camera-aware RAM LRU eviction.

use std::sync::Arc;

use glam::Vec3;
use hashbrown::{HashMap, HashSet};
use rayon::prelude::*;
use stage_replay::{BlockUpdate, ChunkSection, DecodedChunk, ReplayFrameDelta};

use crate::anvil::{ChunkKey, SavedChunk, distance};

#[derive(Debug, Clone)]
enum ChunkData {
    Replay(DecodedChunk),
    Saved(Arc<SavedChunk>),
}

/// Immutable-by-default chunk column stored inside [`WorldStore`].
/// Copy-on-write (`Arc::make_mut`) on live block mutations allows background Rayon
/// meshing threads to hold lock-free snapshots without stalling replay ingestion.
#[derive(Debug, Clone)]
pub struct ChunkColumn {
    data: ChunkData,
    /// Monotonic revision incremented on load or block mutation.
    pub revision: u64,
    /// Fast 64-bit content hash over `min_y`, `block_states`, and light arrays for zero-flicker dedup.
    pub content_hash: u64,
    /// Logical LRU clock timestamp of last access/touch.
    pub last_access: u64,
    /// Cached minimum world Y containing non-zero blocks (`max_y` if completely empty).
    pub min_non_air_y: i32,
    /// Cached exclusive maximum world Y containing non-zero blocks (`min_y` if completely empty).
    pub max_non_air_y: i32,
    /// Approximate heap RAM usage of this chunk column in bytes.
    pub estimated_bytes: usize,
}

impl ChunkColumn {
    pub fn from_decoded(chunk: DecodedChunk, revision: u64, last_access: u64) -> Self {
        let content_hash = compute_chunk_content_hash(&chunk);
        Self::from_decoded_with_hash(chunk, revision, content_hash, last_access)
    }

    pub fn from_decoded_with_hash(
        chunk: DecodedChunk,
        revision: u64,
        content_hash: u64,
        last_access: u64,
    ) -> Self {
        let (min_non_air_y, max_non_air_y) = compute_non_air_y_bounds(&chunk);
        let estimated_bytes = estimate_chunk_ram_bytes(&chunk);
        Self {
            data: ChunkData::Replay(chunk),
            revision,
            content_hash,
            last_access,
            min_non_air_y,
            max_non_air_y,
            estimated_bytes,
        }
    }

    #[inline]
    pub fn cx(&self) -> i32 {
        match &self.data { ChunkData::Replay(chunk) => chunk.cx, ChunkData::Saved(chunk) => chunk.key.0 }
    }

    #[inline]
    pub fn cz(&self) -> i32 {
        match &self.data { ChunkData::Replay(chunk) => chunk.cz, ChunkData::Saved(chunk) => chunk.key.1 }
    }

    #[inline]
    pub fn min_y(&self) -> i32 {
        match &self.data { ChunkData::Replay(chunk) => chunk.min_y, ChunkData::Saved(chunk) => chunk.min_section * 16 }
    }

    #[inline]
    pub fn max_y(&self) -> i32 {
        match &self.data { ChunkData::Replay(chunk) => chunk.max_y(), ChunkData::Saved(chunk) => chunk.max_y() }
    }

    #[inline]
    pub fn section_has_blocks(&self, y: i32) -> bool {
        match &self.data {
            ChunkData::Replay(chunk) => chunk.sections.get((y - chunk.min_y.div_euclid(16)) as usize)
                .is_some_and(|section| !section.is_empty()),
            ChunkData::Saved(chunk) => chunk.section_has_blocks(y),
        }
    }

    #[inline]
    pub fn get_block(&self, lx: usize, world_y: i32, lz: usize) -> u32 {
        match &self.data {
            ChunkData::Replay(chunk) => chunk.get_block(lx, world_y, lz),
            ChunkData::Saved(chunk) => chunk.get_block(lx, world_y, lz),
        }
    }

    /// Reads `(block_light, sky_light)` at chunk-local `(lx, world_y, lz)`.
    #[inline]
    pub fn get_light(&self, lx: usize, world_y: i32, lz: usize) -> (u8, u8) {
        let chunk = match &self.data {
            ChunkData::Replay(chunk) => chunk,
            ChunkData::Saved(chunk) => return chunk.get_light(lx, world_y, lz),
        };
        let rel_y = world_y - chunk.min_y;
        if rel_y < 0 {
            return (0, 0);
        }
        let sec_idx = (rel_y >> 4) as usize;
        if let Some(sec) = chunk.sections.get(sec_idx) {
            let ly = (rel_y & 0xF) as usize;
            (sec.block_light_at(lx, ly, lz), sec.sky_light_at(lx, ly, lz))
        } else {
            // Above top of world: full sky light, zero block light
            (0, 15)
        }
    }

    /// Mutates a single block and updates cached vertical bounds.
    pub fn set_block(&mut self, lx: usize, world_y: i32, lz: usize, state_id: u32) -> bool {
        let ChunkData::Replay(chunk) = &mut self.data else { return false };
        if !chunk.set_block(lx, world_y, lz, state_id) {
            return false;
        }
        if state_id != 0 {
            if self.min_non_air_y >= self.max_non_air_y {
                self.min_non_air_y = world_y;
                self.max_non_air_y = world_y + 1;
            } else {
                self.min_non_air_y = self.min_non_air_y.min(world_y);
                self.max_non_air_y = self.max_non_air_y.max(world_y + 1);
            }
        }
        true
    }

    fn is_saved(&self) -> bool { matches!(self.data, ChunkData::Saved(_)) }
}

/// Lock-free 3x3 chunk neighborhood snapshot for seamless cross-chunk culling and 4-corner AO.
#[derive(Clone)]
pub struct ChunkNeighborhood {
    pub cx: i32,
    pub cz: i32,
    /// 3x3 grid indexed by `(dz + 1) * 3 + (dx + 1)`; center is index `4`.
    pub grid: [Option<Arc<ChunkColumn>>; 9],
}

impl ChunkNeighborhood {
    #[inline]
    pub fn center(&self) -> &ChunkColumn {
        self.grid[4]
            .as_deref()
            .expect("ChunkNeighborhood always has center chunk")
    }

    #[inline]
    fn column_for_offset(&self, lx: i32, lz: i32) -> Option<(&ChunkColumn, usize, usize)> {
        let dx = if lx < 0 {
            -1
        } else if lx >= 16 {
            1
        } else {
            0
        };
        let dz = if lz < 0 {
            -1
        } else if lz >= 16 {
            1
        } else {
            0
        };
        let idx = ((dz + 1) * 3 + (dx + 1)) as usize;
        let col = self.grid[idx].as_deref()?;
        let nlx = (lx - dx * 16) as usize;
        let nlz = (lz - dz * 16) as usize;
        Some((col, nlx, nlz))
    }

    /// Reads block state ID at coordinates relative to center chunk (`lx, lz` in `-1..=16`).
    #[inline]
    pub fn get_block(&self, lx: i32, world_y: i32, lz: i32) -> u32 {
        self.column_for_offset(lx, lz)
            .map(|(col, nlx, nlz)| col.get_block(nlx, world_y, nlz))
            .unwrap_or(0)
    }

    /// Reads `(block_light, sky_light)` at coordinates relative to center chunk (`lx, lz` in `-1..=16`).
    #[inline]
    pub fn get_light(&self, lx: i32, world_y: i32, lz: i32) -> (u8, u8) {
        self.column_for_offset(lx, lz)
            .map(|(col, nlx, nlz)| col.get_light(nlx, world_y, nlz))
            .unwrap_or((0, 15))
    }
}

/// Central voxel chunk store supporting `keep_unloaded_chunks`, dirty tracking,
/// live block updates, world bounds, and RAM LRU budget eviction.
pub struct WorldStore {
    chunks: HashMap<(i32, i32), Arc<ChunkColumn>>,
    /// When `true`, `unload_chunk` retains previously loaded chunks so megabuilds stay visible.
    pub keep_unloaded_chunks: bool,
    dirty_chunks: HashSet<(i32, i32)>,
    evicted_chunks: Vec<(i32, i32)>,
    ram_budget_bytes: usize,
    total_ram_bytes: usize,
    next_revision: u64,
    access_clock: u64,
}

impl Default for WorldStore {
    fn default() -> Self {
        Self::new(true, 4096)
    }
}

impl WorldStore {
    pub fn new(keep_unloaded_chunks: bool, ram_budget_mb: u32) -> Self {
        Self {
            chunks: HashMap::new(),
            keep_unloaded_chunks,
            dirty_chunks: HashSet::new(),
            evicted_chunks: Vec::new(),
            ram_budget_bytes: (ram_budget_mb.max(1) as usize) * 1024 * 1024,
            total_ram_bytes: 0,
            next_revision: 1,
            access_clock: 1,
        }
    }

    /// Updates the RAM LRU eviction budget in megabytes.
    pub fn set_ram_budget_mb(&mut self, ram_budget_mb: u32) {
        self.ram_budget_bytes = (ram_budget_mb.max(1) as usize) * 1024 * 1024;
    }

    /// Updates the RAM LRU eviction budget directly in bytes (handy for fine-grained tests).
    pub fn set_ram_budget_bytes(&mut self, bytes: usize) {
        self.ram_budget_bytes = bytes;
    }

    pub fn ram_budget_bytes(&self) -> usize {
        self.ram_budget_bytes
    }

    pub fn total_ram_bytes(&self) -> usize {
        self.total_ram_bytes
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    pub fn contains_chunk(&self, cx: i32, cz: i32) -> bool {
        self.chunks.contains_key(&(cx, cz))
    }

    pub fn get_chunk(&self, cx: i32, cz: i32) -> Option<Arc<ChunkColumn>> {
        self.chunks.get(&(cx, cz)).cloned()
    }

    /// Returns all currently loaded chunk coordinates.
    pub fn chunk_coords(&self) -> Vec<(i32, i32)> {
        self.chunks.keys().copied().collect()
    }

    /// Clears every chunk in the store and records them as evicted so GPU buffers are released.
    pub fn clear(&mut self) {
        self.evicted_chunks.extend(self.chunks.keys().copied());
        self.chunks.clear();
        self.dirty_chunks.clear();
        self.total_ram_bytes = 0;
    }

    /// Inserts or replaces a decoded chunk, updating RAM accounting and marking the chunk
    /// and its 4 cardinal neighbors dirty for seamless border culling/AO.
    ///
    /// **Content-hash deduplication**: if `(cx, cz)` already exists with the exact same
    /// block states and light content hash, only `last_access` is refreshed and `false` is
    /// returned (no revision bump, no dirty flag, ZERO unnecessary remesh or flicker!).
    pub fn insert_chunk(&mut self, chunk: DecodedChunk) -> bool {
        let key = (chunk.cx, chunk.cz);
        self.access_clock += 1;
        let new_hash = compute_chunk_content_hash(&chunk);

        if let Some(existing_arc) = self.chunks.get_mut(&key)
            && !existing_arc.is_saved() && existing_arc.content_hash == new_hash
        {
            if let Some(col) = Arc::get_mut(existing_arc) {
                col.last_access = self.access_clock;
            }
            return false;
        }

        let rev = self.next_revision;
        self.next_revision += 1;

        let col = Arc::new(ChunkColumn::from_decoded_with_hash(
            chunk,
            rev,
            new_hash,
            self.access_clock,
        ));
        let new_bytes = col.estimated_bytes;
        if let Some(old) = self.chunks.insert(key, col) {
            self.total_ram_bytes = self.total_ram_bytes.saturating_sub(old.estimated_bytes);
        }
        self.total_ram_bytes += new_bytes;

        self.mark_dirty_with_cardinal_neighbors(key.0, key.1);
        true
    }

    /// Unloads a chunk unless `self.keep_unloaded_chunks` is enabled.
    /// Returns `true` if the chunk was actually removed.
    pub fn unload_chunk(&mut self, cx: i32, cz: i32) -> bool {
        if self.keep_unloaded_chunks || self.chunks.get(&(cx, cz)).is_some_and(|col| col.is_saved()) {
            return false;
        }
        self.force_remove_chunk(cx, cz)
    }

    fn force_remove_chunk(&mut self, cx: i32, cz: i32) -> bool {
        let key = (cx, cz);
        if let Some(old) = self.chunks.remove(&key) {
            self.total_ram_bytes = self.total_ram_bytes.saturating_sub(old.estimated_bytes);
            self.dirty_chunks.remove(&key);
            self.evicted_chunks.push(key);
            for (nx, nz) in [(cx - 1, cz), (cx + 1, cz), (cx, cz - 1), (cx, cz + 1)] {
                if self.chunks.contains_key(&(nx, nz)) {
                    self.dirty_chunks.insert((nx, nz));
                }
            }
            true
        } else {
            false
        }
    }

    /// Applies a single live block mutation in world coordinates.
    /// Uses copy-on-write on the owning chunk and marks border neighbors dirty when needed.
    pub fn set_block(&mut self, x: i32, y: i32, z: i32, state_id: u32) -> bool {
        let cx = x.div_euclid(16);
        let cz = z.div_euclid(16);
        let lx = x.rem_euclid(16) as usize;
        let lz = z.rem_euclid(16) as usize;

        let Some(arc_col) = self.chunks.get_mut(&(cx, cz)) else {
            return false;
        };

        let col = Arc::make_mut(arc_col);
        if col.get_block(lx, y, lz) == state_id {
            return false;
        }
        if !col.set_block(lx, y, lz, state_id) {
            return false;
        }
        self.access_clock += 1;
        self.next_revision += 1;
        col.last_access = self.access_clock;
        col.revision = self.next_revision;
        // Recompute exact content hash so a subsequent snapshot reload matches if identical.
        if let ChunkData::Replay(chunk) = &col.data {
            col.content_hash = compute_chunk_content_hash(chunk);
        }

        self.dirty_chunks.insert((cx, cz));
        if lx == 0 && self.chunks.contains_key(&(cx - 1, cz)) {
            self.dirty_chunks.insert((cx - 1, cz));
        } else if lx == 15 && self.chunks.contains_key(&(cx + 1, cz)) {
            self.dirty_chunks.insert((cx + 1, cz));
        }
        if lz == 0 && self.chunks.contains_key(&(cx, cz - 1)) {
            self.dirty_chunks.insert((cx, cz - 1));
        } else if lz == 15 && self.chunks.contains_key(&(cx, cz + 1)) {
            self.dirty_chunks.insert((cx, cz + 1));
        }
        // Diagonal corners affect 4-corner smooth AO
        if lx == 0 && lz == 0 && self.chunks.contains_key(&(cx - 1, cz - 1)) {
            self.dirty_chunks.insert((cx - 1, cz - 1));
        } else if lx == 15 && lz == 0 && self.chunks.contains_key(&(cx + 1, cz - 1)) {
            self.dirty_chunks.insert((cx + 1, cz - 1));
        } else if lx == 0 && lz == 15 && self.chunks.contains_key(&(cx - 1, cz + 1)) {
            self.dirty_chunks.insert((cx - 1, cz + 1));
        } else if lx == 15 && lz == 15 && self.chunks.contains_key(&(cx + 1, cz + 1)) {
            self.dirty_chunks.insert((cx + 1, cz + 1));
        }

        true
    }

    /// Convenience helper for applying a batch of [`BlockUpdate`] mutations.
    pub fn apply_block_updates(&mut self, updates: &[BlockUpdate]) -> usize {
        let mut applied = 0usize;
        for u in updates {
            if self.set_block(u.x, u.y, u.z, u.state_id) {
                applied += 1;
            }
        }
        applied
    }

    /// Applies an entire [`ReplayFrameDelta`] emitted by `stage-replay`.
    /// Note: `delta.full_reset` clears stale chunks (e.g. on backward seek), while
    /// `delta.unloaded_chunks` respects `self.keep_unloaded_chunks`.
    ///
    /// When `delta.loaded_chunks.len() >= 4`, content hashes and non-air Y bounds are computed
    /// in parallel via Rayon before deduplicating and inserting into the store (zero-clone on
    /// hash-matched unchanged chunks!).
    pub fn apply_frame_delta(&mut self, delta: &ReplayFrameDelta) {
        if delta.full_reset {
            if self.chunks.values().any(|col| col.is_saved()) {
                let replay = self.chunks.iter().filter_map(|(&key, col)| (!col.is_saved()).then_some(key))
                    .collect::<Vec<_>>();
                for (cx, cz) in replay { self.force_remove_chunk(cx, cz); }
            } else {
                self.clear();
            }
        }
        if delta.loaded_chunks.len() >= 4 {
            let prepared: Vec<(u64, (i32, i32), usize)> = delta
                .loaded_chunks
                .par_iter()
                .map(|chunk| {
                    let hash = compute_chunk_content_hash(chunk);
                    let bounds = compute_non_air_y_bounds(chunk);
                    let est_bytes = estimate_chunk_ram_bytes(chunk);
                    (hash, bounds, est_bytes)
                })
                .collect();

            for (chunk, (new_hash, (min_non_air_y, max_non_air_y), new_bytes)) in
                delta.loaded_chunks.iter().zip(prepared)
            {
                let key = (chunk.cx, chunk.cz);
                self.access_clock += 1;
                if let Some(existing_arc) = self.chunks.get_mut(&key)
                    && !existing_arc.is_saved() && existing_arc.content_hash == new_hash
                {
                    if let Some(col) = Arc::get_mut(existing_arc) {
                        col.last_access = self.access_clock;
                    }
                    continue;
                }

                let rev = self.next_revision;
                self.next_revision += 1;
                let col = Arc::new(ChunkColumn {
                    data: ChunkData::Replay(chunk.clone()),
                    revision: rev,
                    content_hash: new_hash,
                    last_access: self.access_clock,
                    min_non_air_y,
                    max_non_air_y,
                    estimated_bytes: new_bytes,
                });
                if let Some(old) = self.chunks.insert(key, col) {
                    self.total_ram_bytes = self.total_ram_bytes.saturating_sub(old.estimated_bytes);
                }
                self.total_ram_bytes += new_bytes;
                self.mark_dirty_with_cardinal_neighbors(key.0, key.1);
            }
        } else {
            for chunk in &delta.loaded_chunks {
                self.insert_chunk(chunk.clone());
            }
        }
        self.apply_block_updates(&delta.block_updates);
        if !self.keep_unloaded_chunks {
            for &(cx, cz) in &delta.unloaded_chunks {
                self.unload_chunk(cx, cz);
            }
        }
    }

    pub(crate) fn insert_saved(&mut self, chunk: SavedChunk, center: ChunkKey) -> bool {
        let key = chunk.key;
        if self.chunks.contains_key(&key) { return true; }
        let incoming_distance = distance(center, key);
        if self.total_ram_bytes.saturating_add(chunk.estimated_bytes) > self.ram_budget_bytes {
            let mut candidates: Vec<_> = self.chunks.iter().filter_map(|(&coord, column)| {
                let distance = distance(center, coord);
                (column.is_saved() && distance > incoming_distance).then_some((distance, coord))
            }).collect();
            candidates.sort_unstable_by(|a, b| b.cmp(a));
            let mut remaining = self.total_ram_bytes.saturating_add(chunk.estimated_bytes);
            let mut evict_count = 0;
            while remaining > self.ram_budget_bytes && evict_count < candidates.len() {
                remaining = remaining.saturating_sub(self.chunks[&candidates[evict_count].1].estimated_bytes);
                evict_count += 1;
            }
            if remaining > self.ram_budget_bytes { return false; }
            for &(_, (cx, cz)) in &candidates[..evict_count] { self.force_remove_chunk(cx, cz); }
        }
        let (min_non_air_y, max_non_air_y) = chunk.non_air_bounds;
        let estimated_bytes = chunk.estimated_bytes;
        self.access_clock += 1;
        let revision = self.next_revision;
        self.next_revision += 1;
        self.chunks.insert(key, Arc::new(ChunkColumn {
            data: ChunkData::Saved(Arc::new(chunk)), revision, content_hash: 0,
            last_access: self.access_clock, min_non_air_y, max_non_air_y, estimated_bytes,
        }));
        self.total_ram_bytes += estimated_bytes;
        self.mark_dirty_with_cardinal_neighbors(key.0, key.1);
        true
    }

    pub(crate) fn trim_saved(&mut self, center: ChunkKey, radius: u32) {
        let evicted: Vec<_> = self.chunks.iter().filter_map(|(&key, column)| {
            (column.is_saved() && distance(center, key) > radius).then_some(key)
        }).collect();
        for (x, z) in evicted { self.force_remove_chunk(x, z); }
    }

    /// Touches a chunk's LRU timestamp (e.g. when prioritized near camera).
    pub fn touch_chunk(&mut self, cx: i32, cz: i32) {
        if let Some(arc_col) = self.chunks.get_mut(&(cx, cz)) {
            self.access_clock += 1;
            if let Some(col) = Arc::get_mut(arc_col) {
                col.last_access = self.access_clock;
            }
        }
    }

    /// Evicts least-recently-used distant chunks until `total_ram_bytes <= ram_budget_bytes`.
    /// Chunks within `protected_radius_chunks` (Chebyshev distance) of `camera_chunk` are never evicted.
    pub fn evict_lru_to_budget(
        &mut self,
        camera_chunk: (i32, i32),
        protected_radius_chunks: i32,
    ) -> Vec<(i32, i32)> {
        if self.total_ram_bytes <= self.ram_budget_bytes {
            return Vec::new();
        }

        let mut candidates: Vec<((i32, i32), u64, i64)> = self
            .chunks
            .iter()
            .filter_map(|(&(cx, cz), col)| {
                let dx = (cx - camera_chunk.0).abs();
                let dz = (cz - camera_chunk.1).abs();
                if dx.max(dz) <= protected_radius_chunks {
                    return None;
                }
                let dist_sq = (dx as i64) * (dx as i64) + (dz as i64) * (dz as i64);
                Some(((cx, cz), col.last_access, dist_sq))
            })
            .collect();

        // Evict oldest LRU first; break ties by farthest distance from camera first.
        candidates.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| b.2.cmp(&a.2)));

        let mut evicted = Vec::new();
        for ((cx, cz), _, _) in candidates {
            if self.total_ram_bytes <= self.ram_budget_bytes {
                break;
            }
            if self.force_remove_chunk(cx, cz) {
                evicted.push((cx, cz));
            }
        }
        evicted
    }

    /// Drains the dirty chunk queue.
    pub fn take_dirty_chunks(&mut self) -> Vec<(i32, i32)> {
        self.dirty_chunks.drain().collect()
    }

    /// Returns `true` if `(cx, cz)` is currently marked dirty.
    #[inline]
    pub fn is_dirty(&self, cx: i32, cz: i32) -> bool {
        self.dirty_chunks.contains(&(cx, cz))
    }

    /// Marks `(cx, cz)` dirty if present in the store.
    #[inline]
    pub fn mark_dirty(&mut self, cx: i32, cz: i32) {
        if self.chunks.contains_key(&(cx, cz)) {
            self.dirty_chunks.insert((cx, cz));
        }
    }

    /// Clears the dirty flag for `(cx, cz)` once it has actually been dispatched for meshing.
    #[inline]
    pub fn clear_dirty(&mut self, cx: i32, cz: i32) -> bool {
        self.dirty_chunks.remove(&(cx, cz))
    }

    /// Peeks how many chunks are currently marked dirty.
    pub fn dirty_count(&self) -> usize {
        self.dirty_chunks.len()
    }

    /// Returns a snapshot of currently dirty chunk coordinates without draining them.
    pub fn dirty_coords(&self) -> Vec<(i32, i32)> {
        self.dirty_chunks.iter().copied().collect()
    }

    /// Marks every loaded chunk dirty (e.g. after switching resource packs or atlas).
    pub fn mark_all_dirty(&mut self) {
        self.dirty_chunks.extend(self.chunks.keys().copied());
    }

    /// Drains chunk coordinates that were removed/evicted since the last call.
    pub fn take_evicted_chunks(&mut self) -> Vec<(i32, i32)> {
        std::mem::take(&mut self.evicted_chunks)
    }

    /// Captures a lock-free 3x3 neighborhood snapshot centered on `(cx, cz)`.
    pub fn neighborhood(&self, cx: i32, cz: i32) -> Option<ChunkNeighborhood> {
        let center = self.chunks.get(&(cx, cz))?.clone();
        let mut grid: [Option<Arc<ChunkColumn>>; 9] = Default::default();
        for dz in -1..=1 {
            for dx in -1..=1 {
                let idx = ((dz + 1) * 3 + (dx + 1)) as usize;
                grid[idx] = if dx == 0 && dz == 0 {
                    Some(center.clone())
                } else {
                    self.chunks.get(&(cx + dx, cz + dz)).cloned()
                };
            }
        }
        Some(ChunkNeighborhood { cx, cz, grid })
    }

    /// Reads block state ID in world coordinates (`0` if chunk is not loaded).
    pub fn get_block(&self, x: i32, y: i32, z: i32) -> u32 {
        let cx = x.div_euclid(16);
        let cz = z.div_euclid(16);
        let lx = x.rem_euclid(16) as usize;
        let lz = z.rem_euclid(16) as usize;
        self.chunks
            .get(&(cx, cz))
            .map(|c| c.get_block(lx, y, lz))
            .unwrap_or(0)
    }

    /// Computes world-space axis-aligned bounding box `([min_x, min_y, min_z], [max_x, max_y, max_z])`
    /// across all loaded chunks.
    pub fn world_bounds(&self) -> Option<([i32; 3], [i32; 3])> {
        if self.chunks.is_empty() {
            return None;
        }
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut min_z = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        let mut max_z = i32::MIN;

        for (&(cx, cz), col) in &self.chunks {
            min_x = min_x.min(cx * 16);
            max_x = max_x.max(cx * 16 + 16);
            min_z = min_z.min(cz * 16);
            max_z = max_z.max(cz * 16 + 16);
            if col.min_non_air_y < col.max_non_air_y {
                min_y = min_y.min(col.min_non_air_y);
                max_y = max_y.max(col.max_non_air_y);
            } else {
                min_y = min_y.min(col.min_y());
                max_y = max_y.max(col.max_y());
            }
        }
        Some(([min_x, min_y, min_z], [max_x, max_y, max_z]))
    }

    /// Computes the geometric center of the loaded world in world-space coordinates.
    pub fn world_center(&self) -> Option<Vec3> {
        let (min, max) = self.world_bounds()?;
        Some(Vec3::new(
            (min[0] + max[0]) as f32 * 0.5,
            (min[1] + max[1]) as f32 * 0.5,
            (min[2] + max[2]) as f32 * 0.5,
        ))
    }

    fn mark_dirty_with_cardinal_neighbors(&mut self, cx: i32, cz: i32) {
        self.dirty_chunks.insert((cx, cz));
        for (nx, nz) in [(cx - 1, cz), (cx + 1, cz), (cx, cz - 1), (cx, cz + 1)] {
            if self.chunks.contains_key(&(nx, nz)) {
                self.dirty_chunks.insert((nx, nz));
            }
        }
    }
}

fn compute_non_air_y_bounds(chunk: &DecodedChunk) -> (i32, i32) {
    let mut min_y = chunk.max_y();
    let mut max_y = chunk.min_y;
    for sec in &chunk.sections {
        if sec.is_empty() {
            continue;
        }
        let base_y = sec.section_y * 16;
        for ly in 0..16usize {
            let slice_start = ly << 8;
            if sec.block_states[slice_start..slice_start + 256]
                .iter()
                .any(|&id| id != 0)
            {
                let wy = base_y + ly as i32;
                min_y = min_y.min(wy);
                max_y = max_y.max(wy + 1);
            }
        }
    }
    (min_y, max_y)
}

/// Computes a fast deterministic 64-bit content hash over a chunk's block states and light arrays.
pub fn compute_chunk_content_hash(chunk: &DecodedChunk) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |acc: &mut u64, val: u64| {
        *acc = acc.rotate_left(5).wrapping_add(*acc) ^ val;
        *acc = acc.wrapping_mul(K);
    };

    mix(&mut h, chunk.min_y as u64);
    mix(&mut h, chunk.sections.len() as u64);

    for sec in &chunk.sections {
        mix(&mut h, sec.section_y as u64);
        if sec.is_empty() && sec.sky_light.is_none() && sec.block_light.is_none() {
            mix(&mut h, 0xA5A5_5A5A);
            continue;
        }
        // Hash 4096 u32 block states as 2048 u64 pairs for high throughput
        for pair in sec.block_states.as_chunks::<2>().0 {
            let word = (pair[0] as u64) | ((pair[1] as u64) << 32);
            h = (h ^ word).wrapping_mul(K);
        }
        if let Some(sky) = &sec.sky_light {
            mix(&mut h, 1);
            for chunk8 in sky.as_chunks::<8>().0 {
                h = (h ^ u64::from_le_bytes(*chunk8)).wrapping_mul(K);
            }
        } else {
            mix(&mut h, 0);
        }
        if let Some(blk) = &sec.block_light {
            mix(&mut h, 2);
            for chunk8 in blk.as_chunks::<8>().0 {
                h = (h ^ u64::from_le_bytes(*chunk8)).wrapping_mul(K);
            }
        } else {
            mix(&mut h, 0);
        }
    }

    h ^ (h >> 33)
}

fn estimate_chunk_ram_bytes(chunk: &DecodedChunk) -> usize {
    let mut bytes = std::mem::size_of::<ChunkColumn>();
    for sec in &chunk.sections {
        // 4096 * u32 = 16384 bytes + 64 * u32 biomes = 256 bytes + struct overhead
        bytes += std::mem::size_of::<ChunkSection>() + 4096 * 4;
        if sec.sky_light.is_some() {
            bytes += 2048;
        }
        if sec.block_light.is_some() {
            bytes += 2048;
        }
    }
    bytes
}
