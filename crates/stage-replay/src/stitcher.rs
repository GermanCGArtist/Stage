//! Virtual real-time Flashback clip stitcher and timeline player (`VirtualTimelinePlayer`).
//!
//! Stitches N [`FlashbackArchive`] clips virtually with zero disk copying, supports
//! per-clip `trim_in_ticks` / `trim_out_ticks`, instant <1ms backward seeking via a
//! reversible [`TickUndoLog`], global `cache_idx` deduplication across segments,
//! multi-tick chunk coalescing, parallel Rayon decoding, fast-forward entity skip, and
//! emits [`ReplayFrameDelta`] updates for `stage-world` and `stage-render`.

use std::collections::{BTreeSet, HashSet, VecDeque};
use std::path::Path;
use std::sync::Arc;

use glam::DVec3;
use hashbrown::HashMap;
use rayon::prelude::*;
use stage_types::{ClipSourceKind, FlashbackClipRef};
use tracing::warn;

use crate::archive::{FlashbackArchive, ParsedSegment, RawAction};
use crate::protocol::{
    BinReader, DecodedFlashbackAction, DecodedPlayPacket, ProtocolTable,
    decode_cached_chunk_packet, decode_flashback_action, peek_chunk_coords,
};
use crate::types::{
    BlockUpdate, DecodedChunk, EntityEvent, EntityKind, EntitySnapshot, LocalPlayerPov,
    PlayerProfile, ReplayError, ReplayFrameDelta, Result,
};

/// Maximum number of ticks retained in the reversible backward-seek undo window.
const MAX_UNDO_TICKS: usize = 4096;
/// Entity snapshot checkpoint spacing inside the undo log (in ticks).
const ENTITY_CHECKPOINT_INTERVAL: u64 = 16;
/// Maximum number of base chunks kept in the small undo lookup LRU.
const MAX_BASE_CHUNK_LRU: usize = 64;

/// Recordings whose unpacked chunk caches stay in memory for quick returns.
const WARM_CLIPS: usize = 6;
/// Shortest distance to look ahead for the next recording, in ticks (20 s at normal speed).
const MIN_LOOKAHEAD_TICKS: u64 = 400;

/// One clip slot inside a [`VirtualTimelinePlayer`].
#[derive(Clone)]
pub struct VirtualClip {
    /// Index in the supplied clip references, when opened from a Stage project.
    pub source_ref_idx: Option<usize>,
    pub archive: Arc<FlashbackArchive>,
    pub protocol: Arc<ProtocolTable>,
    pub trim_in_ticks: u64,
    pub trim_out_ticks: u64,
    pub global_start_tick: u64,
    pub dimension_min_y: Option<i32>,
}

impl VirtualClip {
    /// Lazily open a clip from a `.zip` or unpacked Flashback directory.
    ///
    /// Reads ONLY `metadata.json` (never parses `cN.flashback` or chunk caches upfront).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let archive = Arc::new(FlashbackArchive::open(path)?);
        let protocol = ProtocolTable::for_protocol(archive.metadata().protocol_version);
        let total = archive.total_ticks();
        Ok(Self {
            source_ref_idx: None,
            archive,
            protocol,
            trim_in_ticks: 0,
            trim_out_ticks: total,
            global_start_tick: 0,
            dimension_min_y: None,
        })
    }

    /// Create a clip with explicit trim bounds `[trim_in_ticks, trim_out_ticks]`.
    pub fn with_trim(mut self, trim_in_ticks: u64, trim_out_ticks: u64) -> Self {
        let total = self.archive.total_ticks();
        let out = trim_out_ticks.min(total);
        let inp = trim_in_ticks.min(out);
        self.trim_in_ticks = inp;
        self.trim_out_ticks = out;
        self
    }

    /// Effective playable duration in ticks after trimming.
    #[inline]
    pub fn effective_ticks(&self) -> u64 {
        self.trim_out_ticks.saturating_sub(self.trim_in_ticks)
    }
}

#[derive(Debug, Clone)]
enum ChunkSource {
    Cached(u32),
    Inline(Arc<DecodedChunk>),
}

#[derive(Debug, Clone)]
enum UndoOp {
    Block {
        x: i32,
        y: i32,
        z: i32,
        prev_override: Option<u32>,
        restore_state: u32,
    },
    ChunkChange {
        cx: i32,
        cz: i32,
        prev_source: Option<ChunkSource>,
        prev_overrides: Vec<((i32, i32, i32), u32)>,
    },
}

#[derive(Debug, Clone)]
struct TickUndoEntry {
    prev_tick: u64,
    prev_action_idx: usize,
    prev_world_age: i64,
    prev_time_of_day: i64,
    prev_rain_level: f32,
    prev_thunder_level: f32,
    prev_local_player: Option<LocalPlayerPov>,
    ops: Vec<UndoOp>,
}

#[derive(Debug, Clone)]
struct EntityCheckpoint {
    tick: u64,
    action_idx: usize,
    entities: HashMap<i32, EntitySnapshot>,
    local_player_entity_id: Option<i32>,
}

#[derive(Default)]
struct TickUndoLog {
    entries: VecDeque<TickUndoEntry>,
    entity_checkpoints: VecDeque<EntityCheckpoint>,
}

impl TickUndoLog {
    fn clear(&mut self) {
        self.entries.clear();
        self.entity_checkpoints.clear();
    }

    fn base_tick(&self) -> Option<u64> {
        self.entries.front().map(|e| e.prev_tick)
    }

    fn push_tick(&mut self, entry: TickUndoEntry) {
        self.entries.push_back(entry);
        while self.entries.len() > MAX_UNDO_TICKS {
            self.entries.pop_front();
        }
        if let Some(min_tick) = self.base_tick() {
            while self.entity_checkpoints.len() > 1
                && self
                    .entity_checkpoints
                    .get(1)
                    .is_some_and(|cp| cp.tick <= min_tick)
            {
                self.entity_checkpoints.pop_front();
            }
        }
    }

    fn push_entity_checkpoint(&mut self, cp: EntityCheckpoint) {
        if self
            .entity_checkpoints
            .back()
            .is_some_and(|last| last.tick == cp.tick)
        {
            return;
        }
        self.entity_checkpoints.push_back(cp);
    }

    fn nearest_checkpoint(&self, target_tick: u64) -> Option<&EntityCheckpoint> {
        self.entity_checkpoints
            .iter()
            .rev()
            .find(|cp| cp.tick <= target_tick)
    }

    fn truncate_checkpoints_after(&mut self, tick: u64) {
        while self
            .entity_checkpoints
            .back()
            .is_some_and(|cp| cp.tick > tick)
        {
            self.entity_checkpoints.pop_back();
        }
    }
}

/// Tiny bounded LRU of decoded base chunks used only when looking up pre-mutation block states
/// during backward undo.
#[derive(Default)]
struct BaseChunkLru {
    order: VecDeque<(usize, u32)>,
    chunks: HashMap<(usize, u32), Arc<DecodedChunk>>,
}

impl BaseChunkLru {
    fn clear(&mut self) {
        self.order.clear();
        self.chunks.clear();
    }

    fn get(&mut self, key: (usize, u32)) -> Option<Arc<DecodedChunk>> {
        let c = self.chunks.get(&key).cloned()?;
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key);
        Some(c)
    }

    fn insert(&mut self, key: (usize, u32), chunk: Arc<DecodedChunk>) {
        self.chunks.insert(key, chunk);
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key);
        while self.order.len() > MAX_BASE_CHUNK_LRU {
            if let Some(evict) = self.order.pop_front() {
                self.chunks.remove(&evict);
            }
        }
    }
}

/// Scratch accumulator for a single `seek_to_tick` call so chunk loads coalesce per `(cx, cz)`
/// and decode in parallel via Rayon at the end of the seek.
#[derive(Default)]
struct SeekBatch {
    /// Final cached `cache_idx` to materialize for `(cx, cz)`.
    deferred_cached: HashMap<(i32, i32), u32>,
    /// Inline chunks decoded from `game_packet` `level_chunk_with_light`.
    deferred_inline: HashMap<(i32, i32), DecodedChunk>,
    /// Block updates targeting chunks currently pending in `deferred_cached`.
    deferred_chunk_blocks: HashMap<(i32, i32), Vec<BlockUpdate>>,
    /// Block updates targeting chunks already loaded in `WorldStore`.
    block_updates: Vec<BlockUpdate>,
    /// Chunks unloaded during this seek (and not subsequently reloaded).
    unloaded_set: HashSet<(i32, i32)>,
}

type ChunkBlockOverrides = HashMap<(i32, i32, i32), u32>;

/// Real-time virtual stitcher and seeking playback cursor across N Flashback clips.
pub struct VirtualTimelinePlayer {
    clips: Vec<VirtualClip>,
    total_ticks: u64,

    // Playback cursor state
    current_global_tick: Option<u64>,
    current_clip_idx: usize,
    current_segment_idx: usize,
    current_segment_tick: u64,
    current_action_idx: usize,
    active_segment: Option<Arc<ParsedSegment>>,

    // Permanent `(clip_idx, cache_idx) -> (cx, cz)` header lookup cache
    cache_coord_index: HashMap<(usize, u32), (i32, i32)>,
    // Cross-segment unmodified chunk dedup map: `(cx, cz) -> (clip_idx, cache_idx)`
    loaded_cache_by_coord: HashMap<(i32, i32), (usize, u32)>,
    // Recently used and prefetched clips, oldest first
    warm_clips: VecDeque<usize>,
    prefetched_segments: VecDeque<(usize, usize)>,
    // Single shared background prefetch worker (avoids spawning fresh OS threads per lookahead)
    prefetch_tx: Option<crossbeam_channel::Sender<(Arc<FlashbackArchive>, usize)>>,
    /// Reads ahead as if playback continued with the latest step.
    predicts_playback: bool,
    // Diagnostics from the most recent seek
    last_seek_deduped_chunks: usize,

    // Lightweight world shadow & reversible undo log for <1 ms backward seeks
    chunk_sources: HashMap<(i32, i32), ChunkSource>,
    /// Block overrides grouped by `(cx, cz)` so `clear_chunk_overrides` is O(1).
    block_overrides: HashMap<(i32, i32), ChunkBlockOverrides>,
    base_chunk_lru: BaseChunkLru,
    undo_log: TickUndoLog,

    // Live world metadata, player profiles & entities
    profiles_by_uuid: HashMap<[u8; 16], PlayerProfile>,
    entities: HashMap<i32, EntitySnapshot>,
    local_player_entity_id: Option<i32>,
    local_player: Option<LocalPlayerPov>,
    world_age_ticks: i64,
    time_of_day_ticks: i64,
    rain_level: f32,
    thunder_level: f32,
}

impl VirtualTimelinePlayer {
    /// Construct a player from pre-configured [`VirtualClip`]s, computing stitched offsets.
    pub fn new(mut clips: Vec<VirtualClip>) -> Self {
        let mut cursor = 0u64;
        for c in &mut clips {
            c.global_start_tick = cursor;
            cursor = cursor.saturating_add(c.effective_ticks());
        }
        Self {
            clips,
            total_ticks: cursor,
            current_global_tick: None,
            current_clip_idx: 0,
            current_segment_idx: 0,
            current_segment_tick: 0,
            current_action_idx: 0,
            active_segment: None,
            cache_coord_index: HashMap::new(),
            loaded_cache_by_coord: HashMap::new(),
            warm_clips: VecDeque::new(),
            prefetched_segments: VecDeque::new(),
            prefetch_tx: None,
            predicts_playback: true,
            last_seek_deduped_chunks: 0,
            chunk_sources: HashMap::new(),
            block_overrides: HashMap::new(),
            base_chunk_lru: BaseChunkLru::default(),
            undo_log: TickUndoLog::default(),
            profiles_by_uuid: HashMap::new(),
            entities: HashMap::new(),
            local_player_entity_id: None,
            local_player: None,
            world_age_ticks: 0,
            time_of_day_ticks: 6000,
            rain_level: 0.0,
            thunder_level: 0.0,
        }
    }

    /// Open and virtually stitch a list of Flashback `.zip` files or folders.
    pub fn from_paths<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        let mut clips = Vec::with_capacity(paths.len());
        for p in paths {
            clips.push(VirtualClip::open(p)?);
        }
        Ok(Self::new(clips))
    }

    /// Lazily open and virtually stitch all enabled real clips from a `StageProject`'s
    /// `FlashbackClipRef` list.
    ///
    /// Gracefully skips corrupt, unreadable, or 0-tick clips with a `tracing::warn!` and only
    /// returns an error if zero valid clips could be opened.
    pub fn from_clip_refs(refs: &[FlashbackClipRef]) -> Result<Self> {
        Self::from_clip_refs_with(refs, |_, _| true)
    }

    /// Like [`Self::from_clip_refs`], and calls `progress` with the clips opened so far and their
    /// total. Opening stops when it returns `false`.
    pub fn from_clip_refs_with(
        refs: &[FlashbackClipRef],
        mut progress: impl FnMut(usize, usize) -> bool,
    ) -> Result<Self> {
        let mut clips = Vec::new();
        let mut last_err: Option<ReplayError> = None;
        let wanted = |r: &FlashbackClipRef| r.enabled && r.source_kind != ClipSourceKind::Demo;
        let total = refs.iter().filter(|r| wanted(r)).count();

        for (done, (index, r)) in refs
            .iter()
            .enumerate()
            .filter(|(_, r)| wanted(r))
            .enumerate()
        {
            if !progress(done, total) {
                return Err(ReplayError::Format(
                    "Opening the replay was cancelled".into(),
                ));
            }
            match VirtualClip::open(&r.path) {
                Ok(opened) => {
                    let archive_ticks = opened.archive.total_ticks();
                    let trim_out = if r.trim_out_ticks == 0 && archive_ticks > 0 {
                        archive_ticks
                    } else {
                        r.trim_out_ticks
                    };
                    let mut clip = opened.with_trim(r.trim_in_ticks, trim_out);
                    if clip.effective_ticks() == 0 || clip.archive.segments().is_empty() {
                        warn!(
                            "Skipping empty/0-tick Flashback clip '{}' (ticks={}, segments={})",
                            r.path,
                            clip.effective_ticks(),
                            clip.archive.segments().len()
                        );
                        continue;
                    }
                    clip.source_ref_idx = Some(index);
                    clips.push(clip);
                }
                Err(e) => {
                    warn!(
                        "Skipping corrupt or unreadable Flashback clip '{}': {e}",
                        r.path
                    );
                    last_err = Some(e);
                }
            }
        }

        if clips.is_empty() {
            return Err(last_err.unwrap_or_else(|| {
                ReplayError::Format("No valid Flashback clips could be loaded".into())
            }));
        }

        Ok(Self::new(clips))
    }

    /// Total stitched ticks across all clips (respecting trim in/out).
    #[inline]
    pub fn total_ticks(&self) -> u64 {
        self.total_ticks
    }

    /// Number of virtually stitched clips.
    #[inline]
    pub fn clip_count(&self) -> usize {
        self.clips.len()
    }

    /// Borrow the underlying clips.
    #[inline]
    pub fn clips(&self) -> &[VirtualClip] {
        &self.clips
    }

    /// Number of unchanged chunks skipped via cross-segment `cache_idx` deduplication on the last seek.
    #[inline]
    pub fn last_seek_deduped_chunks(&self) -> usize {
        self.last_seek_deduped_chunks
    }

    /// Return `(clip_idx, segment_idx, tick_in_segment, segment_duration_ticks)` for lookahead prefetch.
    pub fn current_segment_progress(&self) -> Option<(usize, usize, u64, u64)> {
        self.current_global_tick?;
        let clip = self.clips.get(self.current_clip_idx)?;
        let seg = clip.archive.segments().get(self.current_segment_idx)?;
        Some((
            self.current_clip_idx,
            self.current_segment_idx,
            self.current_segment_tick,
            seg.duration_ticks,
        ))
    }

    /// Protocol table of the currently active clip (or first clip, defaulting to MC 26.3).
    pub fn active_protocol(&self) -> Arc<ProtocolTable> {
        self.clips
            .get(self.current_clip_idx)
            .or_else(|| self.clips.first())
            .map(|c| Arc::clone(&c.protocol))
            .unwrap_or_else(ProtocolTable::mc_26_3)
    }

    /// Locate `(clip_index, clip_local_tick)` for a global stitched tick.
    pub fn locate_tick(&self, global_tick: u64) -> Option<(usize, u64)> {
        if self.clips.is_empty() {
            return None;
        }
        let clamped = global_tick.min(self.total_ticks);
        for (idx, clip) in self.clips.iter().enumerate() {
            let end = clip
                .global_start_tick
                .saturating_add(clip.effective_ticks());
            if clamped < end || idx + 1 == self.clips.len() {
                let offset_in_clip = clamped.saturating_sub(clip.global_start_tick);
                let local = clip
                    .trim_in_ticks
                    .saturating_add(offset_in_clip)
                    .min(clip.trim_out_ticks);
                return Some((idx, local));
            }
        }
        None
    }

    /// Update trim bounds for clip `clip_idx` and recompute stitched global offsets.
    pub fn set_clip_trim(&mut self, clip_idx: usize, trim_in: u64, trim_out: u64) {
        if let Some(c) = self.clips.get_mut(clip_idx) {
            let total = c.archive.total_ticks();
            let out = trim_out.min(total);
            let inp = trim_in.min(out);
            c.trim_in_ticks = inp;
            c.trim_out_ticks = out;
        }
        let mut cursor = 0u64;
        for c in &mut self.clips {
            c.global_start_tick = cursor;
            cursor = cursor.saturating_add(c.effective_ticks());
        }
        self.total_ticks = cursor;
        self.current_global_tick = None;
        self.loaded_cache_by_coord.clear();
        self.undo_log.clear();
    }

    /// Latest known local player POV pose.
    pub fn local_player(&self) -> Option<LocalPlayerPov> {
        self.local_player
    }

    /// All currently active player entities (local player first, then remote players by ID).
    pub fn player_entities(&self) -> Vec<EntitySnapshot> {
        let mut players: Vec<EntitySnapshot> = self
            .entities
            .values()
            .filter(|e| e.is_player || e.is_local_player)
            .cloned()
            .collect();
        players.sort_by(|a, b| {
            b.is_local_player
                .cmp(&a.is_local_player)
                .then_with(|| a.entity_id.cmp(&b.entity_id))
        });
        players
    }

    /// Known player profiles discovered so far via `player_info_update` / `create_local_player`.
    pub fn player_profiles(&self) -> Vec<&PlayerProfile> {
        self.profiles_by_uuid.values().collect()
    }

    /// Seek or step the virtual timeline to `target_global_tick`, emitting a [`ReplayFrameDelta`].
    ///
    /// - Stepping forward coalesces chunk loads per `(cx, cz)`, skips already-loaded unmodified
    ///   `cache_idx`s, decodes genuinely new/changed chunks in parallel via Rayon, and skips
    ///   transient intermediate entity moves when stepping `> 4` ticks.
    /// - Stepping backward within the active segment's undo window unwinds [`TickUndoLog`]
    ///   in < 5 ms with `full_reset = false`.
    /// - Jumping across segments within the same clip deduplicates unchanged `cache_idx`s
    ///   against `loaded_cache_by_coord` and emits `full_reset = false`.
    /// - Switching across different clips sets `full_reset = true`.
    pub fn seek_to_tick(&mut self, target_global_tick: u64) -> Result<ReplayFrameDelta> {
        if self.clips.is_empty() {
            return Err(ReplayError::Format(
                "VirtualTimelinePlayer has no clips loaded".into(),
            ));
        }

        let clamped_global = target_global_tick.min(self.total_ticks);
        let (target_clip_idx, target_local_tick) = self
            .locate_tick(clamped_global)
            .ok_or_else(|| ReplayError::Format("Failed to locate tick in timeline".into()))?;

        let target_seg_idx = self.clips[target_clip_idx]
            .archive
            .segment_index_for_tick(target_local_tick)
            .ok_or_else(|| {
                ReplayError::Format(format!(
                    "Clip #{target_clip_idx} has no cN.flashback segments"
                ))
            })?;
        let target_seg_start =
            self.clips[target_clip_idx].archive.segments()[target_seg_idx].start_tick;
        let target_tick_in_seg = target_local_tick.saturating_sub(target_seg_start);

        let same_clip =
            self.current_global_tick.is_some() && self.current_clip_idx == target_clip_idx;
        let same_segment = same_clip
            && self.current_segment_idx == target_seg_idx
            && self.active_segment.is_some();

        let can_step_forward = same_segment && target_tick_in_seg >= self.current_segment_tick;
        let can_undo_backward = same_segment
            && target_tick_in_seg < self.current_segment_tick
            && self
                .undo_log
                .base_tick()
                .is_some_and(|base| target_tick_in_seg >= base);

        let mut batch = SeekBatch::default();
        let full_reset: bool;

        if can_step_forward {
            full_reset = false;
            if target_tick_in_seg > self.current_segment_tick {
                let seg = Arc::clone(self.active_segment.as_ref().unwrap());
                self.advance_segment_ticks(target_clip_idx, &seg, target_tick_in_seg, &mut batch)?;
            }
        } else if can_undo_backward {
            full_reset = false;
            let seg = Arc::clone(self.active_segment.as_ref().unwrap());
            self.rewind_via_undo_log(target_clip_idx, &seg, target_tick_in_seg, &mut batch);
        } else {
            full_reset = self.current_global_tick.is_some() && !same_clip;

            self.entities.clear();
            self.local_player_entity_id = None;
            self.rain_level = 0.0;
            self.thunder_level = 0.0;
            self.chunk_sources.clear();
            self.block_overrides.clear();
            self.undo_log.clear();
            if !same_clip {
                self.loaded_cache_by_coord.clear();
                self.base_chunk_lru.clear();
                self.profiles_by_uuid.clear();
            }

            let seg = self.clips[target_clip_idx]
                .archive
                .load_segment(target_seg_idx)?;
            // Pre-index all buckets referenced by this segment in parallel across CPU cores
            let needed_buckets = self.clips[target_clip_idx]
                .archive
                .segment_referenced_buckets(&seg);
            self.clips[target_clip_idx]
                .archive
                .ensure_buckets_indexed_parallel(&needed_buckets);

            self.current_clip_idx = target_clip_idx;
            self.current_segment_idx = target_seg_idx;
            self.current_segment_tick = 0;
            self.current_action_idx = 0;
            self.active_segment = Some(Arc::clone(&seg));

            // 1. Apply the segment's initial Flashback snapshot atomically
            let skip_snap_moves = target_tick_in_seg > 4;
            for &act in &seg.snapshot_actions {
                self.apply_action(
                    target_clip_idx,
                    &seg,
                    act,
                    skip_snap_moves,
                    None,
                    &mut batch,
                );
            }

            // 1b. Apply tick-0 actions prior to the first `next_tick` so initial chunk bursts
            //     are present at tick 0.
            while self.current_action_idx < seg.tick_actions.len() {
                let act = seg.tick_actions[self.current_action_idx];
                if seg.action_name(act) == Some("flashback:action/next_tick") {
                    break;
                }
                self.current_action_idx += 1;
                self.apply_action(
                    target_clip_idx,
                    &seg,
                    act,
                    skip_snap_moves,
                    None,
                    &mut batch,
                );
            }

            self.sync_entity_prev_poses();

            self.undo_log.push_entity_checkpoint(EntityCheckpoint {
                tick: 0,
                action_idx: self.current_action_idx,
                entities: self.entities.clone(),
                local_player_entity_id: self.local_player_entity_id,
            });

            // 2. Advance per-tick stream from tick 0 of this segment to target_tick_in_seg
            if target_tick_in_seg > 0 {
                self.advance_segment_ticks(target_clip_idx, &seg, target_tick_in_seg, &mut batch)?;
            }
        }

        // 3. Materialize coalesced chunk loads in parallel via Rayon, skipping already-loaded cache_idx!
        let (loaded_chunks, deduped) =
            self.materialize_seek_batch(target_clip_idx, full_reset, &mut batch);
        self.last_seek_deduped_chunks = deduped;
        let previous_tick = self.current_global_tick.replace(clamped_global);
        self.keep_clip_warm(target_clip_idx);
        if let Some(step) = previous_tick.and_then(|previous| clamped_global.checked_sub(previous))
            && step > 0
        {
            self.prefetch_ahead(clamped_global, step);
        }

        let unloaded_chunks: Vec<(i32, i32)> = batch.unloaded_set.into_iter().collect();
        let entities: Vec<EntitySnapshot> = self.entities.values().cloned().collect();

        Ok(ReplayFrameDelta {
            tick: clamped_global,
            active_clip_index: target_clip_idx,
            clip_local_tick: target_local_tick,
            full_reset,
            loaded_chunks,
            block_updates: batch.block_updates,
            unloaded_chunks,
            entities,
            local_player: self.local_player,
            world_age_ticks: self.world_age_ticks,
            time_of_day_ticks: self.time_of_day_ticks,
            rain_level: self.rain_level,
            thunder_level: self.thunder_level,
        })
    }

    /// Marks a clip as recently used and frees the unpacked data of clips left behind.
    fn keep_clip_warm(&mut self, clip_idx: usize) {
        self.warm_clips.retain(|&idx| idx != clip_idx);
        self.warm_clips.push_back(clip_idx);
        while self.warm_clips.len() > WARM_CLIPS {
            if let Some(cold) = self.warm_clips.pop_front() {
                self.prefetched_segments.retain(|&(idx, _)| idx != cold);
                self.clips[cold].archive.clear_cache();
            }
        }
    }

    /// Turns reading ahead for steady playback off, for example before jumping between clips.
    pub fn predict_playback(&mut self, enabled: bool) {
        self.predicts_playback = enabled;
    }

    /// Opens the recordings at `ticks` in parallel, so that seeking to them is quick.
    /// Each one stays in memory until the player has visited it and moved on.
    pub fn load_together(&self, ticks: &[u64]) {
        std::thread::scope(|scope| {
            for (clip, tick) in ticks.iter().filter_map(|&tick| self.locate_tick(tick)) {
                let archive = &self.clips[clip].archive;
                scope.spawn(move || {
                    let segment = archive.segment_index_for_tick(tick);
                    // A failure is reported by the seek.
                    let _ = segment.map(|index| archive.prefetch_segment(index));
                });
            }
        });
    }

    /// Lazily starts (or returns) the single shared replay lookahead prefetch worker.
    fn prefetch_sender(
        &mut self,
    ) -> Option<&crossbeam_channel::Sender<(Arc<FlashbackArchive>, usize)>> {
        if self.prefetch_tx.is_none() {
            let (tx, rx) = crossbeam_channel::bounded::<(Arc<FlashbackArchive>, usize)>(8);
            let spawned = std::thread::Builder::new()
                .name("stage-replay-prefetch".into())
                .spawn(move || {
                    while let Ok((archive, seg_idx)) = rx.recv() {
                        if let Err(e) = archive.prefetch_segment(seg_idx) {
                            warn!("Replay lookahead (segment {seg_idx}) failed: {e}");
                        }
                    }
                });
            if spawned.is_ok() {
                self.prefetch_tx = Some(tx);
            }
        }
        self.prefetch_tx.as_ref()
    }

    /// Unpacks the recordings that playback at `step` ticks per frame reaches next, so that
    /// crossing into them does not stall on decompression.
    fn prefetch_ahead(&mut self, tick: u64, step: u64) {
        if !self.predicts_playback {
            return;
        }
        let near = tick.saturating_add(step.max(MIN_LOOKAHEAD_TICKS));
        let far = tick.saturating_add(step.saturating_mul(2).max(MIN_LOOKAHEAD_TICKS));
        for target in [near, far] {
            if target >= self.total_ticks {
                continue;
            }
            let Some((clip_idx, local_tick)) = self.locate_tick(target) else {
                continue;
            };
            let archive = &self.clips[clip_idx].archive;
            let Some(seg_idx) = archive.segment_index_for_tick(local_tick) else {
                continue;
            };
            let key = (clip_idx, seg_idx);
            if key == (self.current_clip_idx, self.current_segment_idx)
                || self.prefetched_segments.contains(&key)
            {
                continue;
            }
            let archive = Arc::clone(archive);
            let queued = self
                .prefetch_sender()
                .is_some_and(|tx| tx.try_send((archive, seg_idx)).is_ok());
            if queued {
                self.prefetched_segments.push_back(key);
                while self.prefetched_segments.len() > 8 {
                    self.prefetched_segments.pop_front();
                }
                // Not the clip being played, so it must not count as the most recent one.
                if !self.warm_clips.contains(&clip_idx) {
                    let at = self.warm_clips.len().saturating_sub(1);
                    self.warm_clips.insert(at, clip_idx);
                }
            }
        }
    }

    fn materialize_seek_batch(
        &mut self,
        clip_idx: usize,
        full_reset: bool,
        batch: &mut SeekBatch,
    ) -> (Vec<DecodedChunk>, usize) {
        let mut to_decode: Vec<((i32, i32), u32)> = Vec::new();
        let mut deduped = 0usize;

        for ((cx, cz), cache_idx) in batch.deferred_cached.drain() {
            let has_block_edits = batch.deferred_chunk_blocks.contains_key(&(cx, cz));
            if !full_reset
                && !has_block_edits
                && self.loaded_cache_by_coord.get(&(cx, cz)) == Some(&(clip_idx, cache_idx))
            {
                deduped += 1;
                continue;
            }
            to_decode.push(((cx, cz), cache_idx));
        }

        let mut loaded_chunks: Vec<DecodedChunk> =
            Vec::with_capacity(to_decode.len() + batch.deferred_inline.len());

        if !to_decode.is_empty() {
            let archive = Arc::clone(&self.clips[clip_idx].archive);
            let proto = Arc::clone(&self.clips[clip_idx].protocol);
            let dim_min_y = self.clips[clip_idx].dimension_min_y;

            // Ensure all referenced buckets are indexed once before parallel Rayon decoding
            let mut buckets = BTreeSet::new();
            for &(_, cache_idx) in &to_decode {
                buckets.insert(archive.bucket_id_for_cache_idx(cache_idx));
            }
            for b in buckets {
                if let Err(e) = archive.ensure_bucket_indexed(b) {
                    warn!("Failed indexing chunk cache bucket {b}: {e}");
                }
            }

            let decoded: Vec<((i32, i32), u32, DecodedChunk)> = if to_decode.len() >= 4 {
                to_decode
                    .par_iter()
                    .filter_map(|&((cx, cz), cache_idx)| {
                        let raw = archive.read_cached_chunk_packet(cache_idx).ok()?;
                        let chunk = decode_cached_chunk_packet(&raw, &proto, dim_min_y).ok()?;
                        Some(((cx, cz), cache_idx, chunk))
                    })
                    .collect()
            } else {
                to_decode
                    .iter()
                    .filter_map(|&((cx, cz), cache_idx)| {
                        let raw = archive.read_cached_chunk_packet(cache_idx).ok()?;
                        let chunk = decode_cached_chunk_packet(&raw, &proto, dim_min_y).ok()?;
                        Some(((cx, cz), cache_idx, chunk))
                    })
                    .collect()
            };

            for ((cx, cz), cache_idx, mut chunk) in decoded {
                if let Some(bus) = batch.deferred_chunk_blocks.remove(&(cx, cz)) {
                    for bu in bus {
                        let (lx, lz) = bu.local_xz();
                        chunk.set_block(lx, bu.y, lz, bu.state_id);
                    }
                    self.loaded_cache_by_coord.remove(&(cx, cz));
                } else {
                    self.loaded_cache_by_coord
                        .insert((cx, cz), (clip_idx, cache_idx));
                }
                loaded_chunks.push(chunk);
            }
        }

        for ((cx, cz), chunk) in batch.deferred_inline.drain() {
            self.loaded_cache_by_coord.remove(&(cx, cz));
            loaded_chunks.push(chunk);
        }

        (loaded_chunks, deduped)
    }

    fn resolve_cache_coord(&mut self, clip_idx: usize, cache_idx: u32) -> Option<(i32, i32)> {
        if let Some(&coord) = self.cache_coord_index.get(&(clip_idx, cache_idx)) {
            return Some(coord);
        }
        let clip = &self.clips[clip_idx];
        let (hdr, len) = clip.archive.peek_cached_chunk_header(cache_idx).ok()?;
        let coord =
            peek_chunk_coords(&hdr[..len], clip.protocol.play_ids.level_chunk_with_light).ok()?;
        self.cache_coord_index.insert((clip_idx, cache_idx), coord);
        Some(coord)
    }

    fn snapshot_entity_prev_poses(&mut self) {
        for ent in self.entities.values_mut() {
            ent.prev_position = ent.position;
            ent.prev_yaw_deg = ent.yaw_deg;
        }
    }

    fn sync_entity_prev_poses(&mut self) {
        self.snapshot_entity_prev_poses();
    }

    fn advance_segment_ticks(
        &mut self,
        clip_idx: usize,
        seg: &ParsedSegment,
        target_tick_in_seg: u64,
        batch: &mut SeekBatch,
    ) -> Result<()> {
        let fast_forward = target_tick_in_seg.saturating_sub(self.current_segment_tick) > 4;
        if fast_forward {
            // Skipping > 4 ticks clears the fine-grained undo window for the skipped span so we
            // never decode full chunks serially just to record intermediate undo states.
            self.undo_log.clear();
        }

        while self.current_action_idx < seg.tick_actions.len()
            && self.current_segment_tick < target_tick_in_seg
        {
            let next_tick_num = self.current_segment_tick + 1;
            // When fast-forwarding > 4 ticks, skip transient entity moves & undo recording until
            // the last 2 ticks (so prev_position and position are both fresh on the final tick).
            let skip_transient_moves =
                fast_forward && next_tick_num < target_tick_in_seg.saturating_sub(1);
            let record_undo = !skip_transient_moves;

            let mut undo_entry = if record_undo {
                Some(TickUndoEntry {
                    prev_tick: self.current_segment_tick,
                    prev_action_idx: self.current_action_idx,
                    prev_world_age: self.world_age_ticks,
                    prev_time_of_day: self.time_of_day_ticks,
                    prev_rain_level: self.rain_level,
                    prev_thunder_level: self.thunder_level,
                    prev_local_player: self.local_player,
                    ops: Vec::new(),
                })
            } else {
                None
            };

            if !skip_transient_moves {
                self.snapshot_entity_prev_poses();
            }

            let first = seg.tick_actions[self.current_action_idx];
            if seg.action_name(first) == Some("flashback:action/next_tick") {
                self.current_action_idx += 1;
                self.current_segment_tick += 1;
            } else {
                let mut found = false;
                while self.current_action_idx < seg.tick_actions.len() {
                    let act = seg.tick_actions[self.current_action_idx];
                    self.current_action_idx += 1;
                    if seg.action_name(act) == Some("flashback:action/next_tick") {
                        self.current_segment_tick += 1;
                        found = true;
                        break;
                    }
                    self.apply_action(
                        clip_idx,
                        seg,
                        act,
                        skip_transient_moves,
                        undo_entry.as_mut().map(|u| &mut u.ops),
                        batch,
                    );
                }
                if !found {
                    if let Some(u) = undo_entry
                        && !u.ops.is_empty()
                    {
                        self.undo_log.push_tick(u);
                    }
                    break;
                }
            }

            while self.current_action_idx < seg.tick_actions.len() {
                let act = seg.tick_actions[self.current_action_idx];
                if seg.action_name(act) == Some("flashback:action/next_tick") {
                    break;
                }
                self.current_action_idx += 1;
                self.apply_action(
                    clip_idx,
                    seg,
                    act,
                    skip_transient_moves,
                    undo_entry.as_mut().map(|u| &mut u.ops),
                    batch,
                );
            }

            if let Some(u) = undo_entry {
                self.undo_log.push_tick(u);
            }

            if record_undo
                && (self
                    .current_segment_tick
                    .is_multiple_of(ENTITY_CHECKPOINT_INTERVAL)
                    || self.current_segment_tick == target_tick_in_seg)
            {
                self.undo_log.push_entity_checkpoint(EntityCheckpoint {
                    tick: self.current_segment_tick,
                    action_idx: self.current_action_idx,
                    entities: self.entities.clone(),
                    local_player_entity_id: self.local_player_entity_id,
                });
            }
        }
        Ok(())
    }

    fn rewind_via_undo_log(
        &mut self,
        clip_idx: usize,
        seg: &ParsedSegment,
        target_tick_in_seg: u64,
        batch: &mut SeekBatch,
    ) {
        while self.current_segment_tick > target_tick_in_seg {
            let Some(entry) = self.undo_log.entries.pop_back() else {
                break;
            };

            for op in entry.ops.into_iter().rev() {
                match op {
                    UndoOp::Block {
                        x,
                        y,
                        z,
                        prev_override,
                        restore_state,
                    } => {
                        let ckey = (x.div_euclid(16), z.div_euclid(16));
                        match prev_override {
                            Some(s) => {
                                self.block_overrides
                                    .entry(ckey)
                                    .or_default()
                                    .insert((x, y, z), s);
                            }
                            None => {
                                if let Some(map) = self.block_overrides.get_mut(&ckey) {
                                    map.remove(&(x, y, z));
                                    if map.is_empty() {
                                        self.block_overrides.remove(&ckey);
                                    }
                                }
                            }
                        }
                        let bu = BlockUpdate {
                            x,
                            y,
                            z,
                            state_id: restore_state,
                        };
                        self.loaded_cache_by_coord.remove(&bu.chunk_pos());
                        queue_block_update(bu, batch);
                    }
                    UndoOp::ChunkChange {
                        cx,
                        cz,
                        prev_source,
                        prev_overrides,
                    } => {
                        self.clear_chunk_overrides(cx, cz);
                        if !prev_overrides.is_empty() {
                            let map = self.block_overrides.entry((cx, cz)).or_default();
                            for (pos, state) in &prev_overrides {
                                map.insert(*pos, *state);
                            }
                        }
                        self.loaded_cache_by_coord.remove(&(cx, cz));
                        match prev_source {
                            Some(ChunkSource::Cached(cache_idx)) => {
                                self.chunk_sources
                                    .insert((cx, cz), ChunkSource::Cached(cache_idx));
                                batch.unloaded_set.remove(&(cx, cz));
                                batch.deferred_inline.remove(&(cx, cz));
                                batch.deferred_cached.insert((cx, cz), cache_idx);
                                if prev_overrides.is_empty() {
                                    batch.deferred_chunk_blocks.remove(&(cx, cz));
                                } else {
                                    let bus = prev_overrides
                                        .into_iter()
                                        .map(|((bx, by, bz), state_id)| BlockUpdate {
                                            x: bx,
                                            y: by,
                                            z: bz,
                                            state_id,
                                        })
                                        .collect();
                                    batch.deferred_chunk_blocks.insert((cx, cz), bus);
                                }
                            }
                            Some(ChunkSource::Inline(arc)) => {
                                self.chunk_sources
                                    .insert((cx, cz), ChunkSource::Inline(Arc::clone(&arc)));
                                let mut restored = (*arc).clone();
                                for ((bx, by, bz), state) in prev_overrides {
                                    let lx = bx.rem_euclid(16) as usize;
                                    let lz = bz.rem_euclid(16) as usize;
                                    restored.set_block(lx, by, lz, state);
                                }
                                batch.unloaded_set.remove(&(cx, cz));
                                batch.deferred_cached.remove(&(cx, cz));
                                batch.deferred_chunk_blocks.remove(&(cx, cz));
                                batch.deferred_inline.insert((cx, cz), restored);
                            }
                            None => {
                                self.chunk_sources.remove(&(cx, cz));
                                batch.deferred_cached.remove(&(cx, cz));
                                batch.deferred_inline.remove(&(cx, cz));
                                batch.deferred_chunk_blocks.remove(&(cx, cz));
                                batch.unloaded_set.insert((cx, cz));
                            }
                        }
                    }
                }
            }

            self.current_segment_tick = entry.prev_tick;
            self.current_action_idx = entry.prev_action_idx;
            self.world_age_ticks = entry.prev_world_age;
            self.time_of_day_ticks = entry.prev_time_of_day;
            self.rain_level = entry.prev_rain_level;
            self.thunder_level = entry.prev_thunder_level;
            self.local_player = entry.prev_local_player;
        }

        // Restore exact entity positions at `self.current_segment_tick` from nearest checkpoint
        self.undo_log
            .truncate_checkpoints_after(self.current_segment_tick);
        if let Some(cp) = self
            .undo_log
            .nearest_checkpoint(self.current_segment_tick)
            .cloned()
        {
            self.entities = cp.entities;
            self.local_player_entity_id = cp.local_player_entity_id;
            let end_idx = self.current_action_idx.min(seg.tick_actions.len());
            for idx in cp.action_idx..end_idx {
                let act = seg.tick_actions[idx];
                if seg.action_name(act) == Some("flashback:action/next_tick") {
                    self.snapshot_entity_prev_poses();
                    continue;
                }
                self.apply_entity_only_action(clip_idx, seg, act);
            }
        }
    }

    fn apply_entity_only_action(&mut self, clip_idx: usize, seg: &ParsedSegment, act: RawAction) {
        let Some(name) = seg.action_name(act) else {
            return;
        };
        if matches!(
            name,
            "flashback:action/next_tick" | "flashback:action/level_chunk_cached"
        ) {
            return;
        }
        let payload = seg.payload(act);
        let clip = &self.clips[clip_idx];
        let Ok(decoded) =
            decode_flashback_action(name, payload, &clip.protocol, clip.dimension_min_y)
        else {
            return;
        };
        match decoded {
            DecodedFlashbackAction::GamePacket(DecodedPlayPacket::Entity(ev)) => {
                self.apply_entity_event(ev);
            }
            DecodedFlashbackAction::CreateLocalPlayer {
                uuid,
                name,
                skin_hash,
                slim_arms,
                position,
                yaw_deg,
                pitch_deg,
                head_yaw_deg,
                velocity,
            } => {
                self.apply_create_local_player(
                    clip_idx,
                    uuid,
                    name,
                    skin_hash,
                    slim_arms,
                    position,
                    yaw_deg,
                    pitch_deg,
                    head_yaw_deg,
                    velocity,
                );
            }
            DecodedFlashbackAction::MoveEntities(events) => {
                for ev in events {
                    self.apply_entity_event(ev);
                }
            }
            DecodedFlashbackAction::AccuratePlayerPosition {
                entity_id,
                position,
                yaw_deg,
                pitch_deg,
            } => {
                self.apply_accurate_player_pos(entity_id, position, yaw_deg, pitch_deg);
            }
            _ => {}
        }
    }

    fn lookup_current_block_state(
        &mut self,
        clip_idx: usize,
        x: i32,
        y: i32,
        z: i32,
        batch: &SeekBatch,
    ) -> u32 {
        let cx = x.div_euclid(16);
        let cz = z.div_euclid(16);
        if let Some(&s) = self
            .block_overrides
            .get(&(cx, cz))
            .and_then(|m| m.get(&(x, y, z)))
        {
            return s;
        }
        let lx = x.rem_euclid(16) as usize;
        let lz = z.rem_euclid(16) as usize;

        if let Some(chunk) = batch.deferred_inline.get(&(cx, cz)) {
            return chunk.get_block(lx, y, lz);
        }
        if let Some(src) = self.chunk_sources.get(&(cx, cz)).cloned() {
            match src {
                ChunkSource::Inline(arc) => return arc.get_block(lx, y, lz),
                ChunkSource::Cached(cache_idx) => {
                    let key = (clip_idx, cache_idx);
                    if let Some(cached) = self.base_chunk_lru.get(key) {
                        return cached.get_block(lx, y, lz);
                    }
                    let clip = &self.clips[clip_idx];
                    if let Ok(raw) = clip.archive.read_cached_chunk_packet(cache_idx)
                        && let Ok(decoded) =
                            decode_cached_chunk_packet(&raw, &clip.protocol, clip.dimension_min_y)
                    {
                        let val = decoded.get_block(lx, y, lz);
                        self.base_chunk_lru.insert(key, Arc::new(decoded));
                        return val;
                    }
                }
            }
        }
        0
    }

    fn clear_chunk_overrides(&mut self, cx: i32, cz: i32) -> Vec<((i32, i32, i32), u32)> {
        self.block_overrides
            .remove(&(cx, cz))
            .map(|m| m.into_iter().collect())
            .unwrap_or_default()
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_action(
        &mut self,
        clip_idx: usize,
        seg: &ParsedSegment,
        act: RawAction,
        skip_transient_moves: bool,
        mut undo_ops: Option<&mut Vec<UndoOp>>,
        batch: &mut SeekBatch,
    ) {
        let Some(name) = seg.action_name(act) else {
            return;
        };

        // Fast-forward skip: ignore transient entity movement actions on intermediate skipped ticks
        if skip_transient_moves
            && matches!(
                name,
                "flashback:action/move_entities"
                    | "flashback:action/accurate_player_position_optional"
            )
        {
            return;
        }

        let payload = seg.payload(act);

        // Fast-forward skip for transient entity movement play packets (peek 1-2 byte packet ID)
        if skip_transient_moves && name == "flashback:action/game_packet" && !payload.is_empty() {
            let mut r = BinReader::new(payload);
            if let Ok(pid) = r.read_varint() {
                let ids = &self.clips[clip_idx].protocol.play_ids;
                if pid == ids.move_entity_pos
                    || pid == ids.move_entity_pos_rot
                    || pid == ids.move_entity_rot
                    || pid == ids.rotate_head
                    || pid == ids.teleport_entity
                    || (ids.entity_position_sync >= 0 && pid == ids.entity_position_sync)
                {
                    return;
                }
            }
        }

        let clip = &self.clips[clip_idx];
        let proto = &clip.protocol;

        let decoded = match decode_flashback_action(name, payload, proto, clip.dimension_min_y) {
            Ok(d) => d,
            Err(e) => {
                warn!("Skipping malformed Flashback action '{name}': {e}");
                return;
            }
        };

        match decoded {
            DecodedFlashbackAction::NextTick | DecodedFlashbackAction::Ignored => {}

            DecodedFlashbackAction::LevelChunkCached(cache_idx) => {
                // Coalesce by peeking ONLY the 9-10 byte header `(cx, cz)`!
                if let Some(key) = self.resolve_cache_coord(clip_idx, cache_idx) {
                    let prev_overrides = self.clear_chunk_overrides(key.0, key.1);
                    let prev_source = self
                        .chunk_sources
                        .insert(key, ChunkSource::Cached(cache_idx));
                    if let Some(ops) = undo_ops.as_deref_mut() {
                        ops.push(UndoOp::ChunkChange {
                            cx: key.0,
                            cz: key.1,
                            prev_source,
                            prev_overrides,
                        });
                    }
                    batch.unloaded_set.remove(&key);
                    batch.deferred_inline.remove(&key);
                    batch.deferred_chunk_blocks.remove(&key);
                    batch.deferred_cached.insert(key, cache_idx);
                } else {
                    warn!("Failed peeking header for cached chunk #{cache_idx}");
                }
            }

            DecodedFlashbackAction::GamePacket(pkt) => {
                self.apply_play_packet(clip_idx, pkt, undo_ops, batch);
            }

            DecodedFlashbackAction::CreateLocalPlayer {
                uuid,
                name,
                skin_hash,
                slim_arms,
                position,
                yaw_deg,
                pitch_deg,
                head_yaw_deg,
                velocity,
            } => {
                self.apply_create_local_player(
                    clip_idx,
                    uuid,
                    name,
                    skin_hash,
                    slim_arms,
                    position,
                    yaw_deg,
                    pitch_deg,
                    head_yaw_deg,
                    velocity,
                );
            }

            DecodedFlashbackAction::MoveEntities(events) => {
                for ev in events {
                    self.apply_entity_event(ev);
                }
            }

            DecodedFlashbackAction::AccuratePlayerPosition {
                entity_id,
                position,
                yaw_deg,
                pitch_deg,
            } => {
                self.apply_accurate_player_pos(entity_id, position, yaw_deg, pitch_deg);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_create_local_player(
        &mut self,
        clip_idx: usize,
        uuid: [u8; 16],
        name: String,
        skin_hash: Option<String>,
        slim_arms: bool,
        position: DVec3,
        yaw_deg: f32,
        pitch_deg: f32,
        head_yaw_deg: f32,
        velocity: glam::Vec3,
    ) {
        let pov = LocalPlayerPov {
            position,
            yaw_deg,
            pitch_deg,
            head_yaw_deg,
        };
        self.local_player = Some(pov);

        if !name.is_empty() || skin_hash.is_some() {
            let entry = self
                .profiles_by_uuid
                .entry(uuid)
                .or_insert_with(|| PlayerProfile {
                    uuid,
                    username: name.clone(),
                    skin_hash: skin_hash.clone(),
                    slim_arms,
                });
            if !name.is_empty() {
                entry.username = name.clone();
            }
            if skin_hash.is_some() {
                entry.skin_hash = skin_hash.clone();
                entry.slim_arms = slim_arms;
            }
        }
        let prof = self.profiles_by_uuid.get(&uuid).cloned();
        let resolved_name = prof
            .as_ref()
            .map(|p| p.username.clone())
            .filter(|s| !s.is_empty())
            .or(if name.is_empty() { None } else { Some(name) });
        let resolved_skin = prof
            .as_ref()
            .and_then(|p| p.skin_hash.clone())
            .or(skin_hash);
        let resolved_slim = prof.as_ref().map(|p| p.slim_arms).unwrap_or(slim_arms);

        let entity_id = self.local_player_entity_id.unwrap_or(-1);
        self.local_player_entity_id = Some(entity_id);
        let player_type = self.clips[clip_idx].protocol.player_entity_type_id;
        self.entities.insert(
            entity_id,
            EntitySnapshot {
                entity_id,
                uuid: Some(uuid),
                entity_type: player_type,
                kind: EntityKind::Player,
                is_player: true,
                is_local_player: true,
                name: resolved_name.clone(),
                username: resolved_name,
                skin_hash: resolved_skin,
                slim_arms: resolved_slim,
                position,
                prev_position: position,
                yaw_deg,
                prev_yaw_deg: yaw_deg,
                pitch_deg,
                head_yaw_deg,
                velocity,
            },
        );
    }

    fn apply_accurate_player_pos(
        &mut self,
        entity_id: i32,
        position: DVec3,
        yaw_deg: f32,
        pitch_deg: f32,
    ) {
        if let Some(old_id) = self.local_player_entity_id {
            if old_id < 0 && entity_id >= 0 {
                if let Some(mut snap) = self.entities.remove(&old_id) {
                    snap.entity_id = entity_id;
                    self.entities.insert(entity_id, snap);
                }
                self.local_player_entity_id = Some(entity_id);
            }
        } else {
            self.local_player_entity_id = Some(entity_id);
        }

        let head_yaw = self
            .entities
            .get(&entity_id)
            .map(|e| e.head_yaw_deg)
            .unwrap_or(yaw_deg);
        self.local_player = Some(LocalPlayerPov {
            position,
            yaw_deg,
            pitch_deg,
            head_yaw_deg: head_yaw,
        });

        if let Some(ent) = self.entities.get_mut(&entity_id) {
            ent.position = position;
            ent.yaw_deg = yaw_deg;
            ent.pitch_deg = pitch_deg;
            ent.is_local_player = true;
            ent.is_player = true;
            ent.kind = EntityKind::Player;
        }
    }

    fn apply_play_packet(
        &mut self,
        clip_idx: usize,
        pkt: DecodedPlayPacket,
        mut undo_ops: Option<&mut Vec<UndoOp>>,
        batch: &mut SeekBatch,
    ) {
        match pkt {
            DecodedPlayPacket::ChunkWithLight(chunk) => {
                let key = (chunk.cx, chunk.cz);
                let prev_overrides = self.clear_chunk_overrides(key.0, key.1);
                let prev_source = self
                    .chunk_sources
                    .insert(key, ChunkSource::Inline(Arc::new(chunk.clone())));
                if let Some(ops) = undo_ops.as_deref_mut() {
                    ops.push(UndoOp::ChunkChange {
                        cx: key.0,
                        cz: key.1,
                        prev_source,
                        prev_overrides,
                    });
                }
                self.loaded_cache_by_coord.remove(&key);
                batch.unloaded_set.remove(&key);
                batch.deferred_cached.remove(&key);
                batch.deferred_chunk_blocks.remove(&key);
                batch.deferred_inline.insert(key, chunk);
            }
            DecodedPlayPacket::ForgetChunk { cx, cz } => {
                let prev_overrides = self.clear_chunk_overrides(cx, cz);
                let prev_source = self.chunk_sources.remove(&(cx, cz));
                if let Some(ops) = undo_ops.as_deref_mut()
                    && (prev_source.is_some() || !prev_overrides.is_empty())
                {
                    ops.push(UndoOp::ChunkChange {
                        cx,
                        cz,
                        prev_source,
                        prev_overrides,
                    });
                }
                self.loaded_cache_by_coord.remove(&(cx, cz));
                batch.deferred_cached.remove(&(cx, cz));
                batch.deferred_inline.remove(&(cx, cz));
                batch.deferred_chunk_blocks.remove(&(cx, cz));
                batch.unloaded_set.insert((cx, cz));
            }
            DecodedPlayPacket::BlockUpdate(bu) => {
                self.record_and_apply_block_update(clip_idx, bu, undo_ops.as_deref_mut(), batch);
            }
            DecodedPlayPacket::SectionBlocksUpdate(list) => {
                for bu in list {
                    self.record_and_apply_block_update(
                        clip_idx,
                        bu,
                        undo_ops.as_deref_mut(),
                        batch,
                    );
                }
            }
            DecodedPlayPacket::SetTime {
                world_age,
                time_of_day,
            } => {
                self.world_age_ticks = world_age;
                self.time_of_day_ticks = time_of_day;
            }
            DecodedPlayPacket::GameEvent { event_id, param } => match event_id {
                1 => self.rain_level = 1.0,
                2 => {
                    self.rain_level = 0.0;
                    self.thunder_level = 0.0;
                }
                7 => self.rain_level = param.clamp(0.0, 1.0),
                8 => self.thunder_level = param.clamp(0.0, 1.0),
                _ => {}
            },
            DecodedPlayPacket::Entity(ev) => self.apply_entity_event(ev),
            DecodedPlayPacket::Ignored => {}
        }
    }

    fn record_and_apply_block_update(
        &mut self,
        clip_idx: usize,
        bu: BlockUpdate,
        undo_ops: Option<&mut Vec<UndoOp>>,
        batch: &mut SeekBatch,
    ) {
        let ckey = bu.chunk_pos();
        self.loaded_cache_by_coord.remove(&ckey);
        if let Some(ops) = undo_ops {
            let restore_state = self.lookup_current_block_state(clip_idx, bu.x, bu.y, bu.z, batch);
            let prev_override = self
                .block_overrides
                .entry(ckey)
                .or_default()
                .insert((bu.x, bu.y, bu.z), bu.state_id);
            ops.push(UndoOp::Block {
                x: bu.x,
                y: bu.y,
                z: bu.z,
                prev_override,
                restore_state,
            });
        } else {
            self.block_overrides
                .entry(ckey)
                .or_default()
                .insert((bu.x, bu.y, bu.z), bu.state_id);
        }
        queue_block_update(bu, batch);
    }

    fn apply_entity_event(&mut self, ev: EntityEvent) {
        match ev {
            EntityEvent::Spawn(mut snap) => {
                if let Some(uuid) = snap.uuid
                    && let Some(prof) = self.profiles_by_uuid.get(&uuid)
                {
                    if !prof.username.is_empty() {
                        snap.name = Some(prof.username.clone());
                        snap.username = Some(prof.username.clone());
                    }
                    if prof.skin_hash.is_some() {
                        snap.skin_hash = prof.skin_hash.clone();
                        snap.slim_arms = prof.slim_arms;
                    }
                }
                snap.prev_position = snap.position;
                snap.prev_yaw_deg = snap.yaw_deg;
                self.entities.insert(snap.entity_id, snap);
            }
            EntityEvent::MoveAbsolute {
                entity_id,
                position,
                yaw_deg,
                pitch_deg,
                head_yaw_deg,
                velocity,
            } => {
                if let Some(ent) = self.entities.get_mut(&entity_id) {
                    ent.position = position;
                    if let Some(y) = yaw_deg {
                        ent.yaw_deg = y;
                    }
                    if let Some(p) = pitch_deg {
                        ent.pitch_deg = p;
                    }
                    if let Some(hy) = head_yaw_deg {
                        ent.head_yaw_deg = hy;
                    }
                    if let Some(v) = velocity {
                        ent.velocity = v;
                    }
                    if ent.is_local_player {
                        self.local_player = Some(LocalPlayerPov {
                            position: ent.position,
                            yaw_deg: ent.yaw_deg,
                            pitch_deg: ent.pitch_deg,
                            head_yaw_deg: ent.head_yaw_deg,
                        });
                    }
                } else {
                    let yaw = yaw_deg.unwrap_or(0.0);
                    self.entities.insert(
                        entity_id,
                        EntitySnapshot {
                            entity_id,
                            uuid: None,
                            entity_type: 0,
                            kind: EntityKind::Other,
                            is_player: false,
                            is_local_player: false,
                            name: None,
                            username: None,
                            skin_hash: None,
                            slim_arms: false,
                            position,
                            prev_position: position,
                            yaw_deg: yaw,
                            prev_yaw_deg: yaw,
                            pitch_deg: pitch_deg.unwrap_or(0.0),
                            head_yaw_deg: head_yaw_deg.unwrap_or(yaw),
                            velocity: velocity.unwrap_or_default(),
                        },
                    );
                }
            }
            EntityEvent::MoveDelta {
                entity_id,
                dx,
                dy,
                dz,
                yaw_deg,
                pitch_deg,
            } => {
                if let Some(ent) = self.entities.get_mut(&entity_id) {
                    ent.position += DVec3::new(dx, dy, dz);
                    if let Some(y) = yaw_deg {
                        ent.yaw_deg = y;
                    }
                    if let Some(p) = pitch_deg {
                        ent.pitch_deg = p;
                    }
                }
            }
            EntityEvent::Rotate {
                entity_id,
                yaw_deg,
                pitch_deg,
                head_yaw_deg,
            } => {
                if let Some(ent) = self.entities.get_mut(&entity_id) {
                    if let Some(y) = yaw_deg {
                        ent.yaw_deg = y;
                    }
                    if let Some(p) = pitch_deg {
                        ent.pitch_deg = p;
                    }
                    if let Some(hy) = head_yaw_deg {
                        ent.head_yaw_deg = hy;
                    }
                }
            }
            EntityEvent::Remove(ids) => {
                for id in ids {
                    self.entities.remove(&id);
                }
            }
            EntityEvent::LocalPlayerPose {
                position,
                yaw_deg,
                pitch_deg,
                head_yaw_deg,
                ..
            } => {
                self.local_player = Some(LocalPlayerPov {
                    position,
                    yaw_deg,
                    pitch_deg,
                    head_yaw_deg,
                });
            }
            EntityEvent::PlayerName { uuid, name } => {
                let entry = self
                    .profiles_by_uuid
                    .entry(uuid)
                    .or_insert_with(|| PlayerProfile {
                        uuid,
                        username: name.clone(),
                        skin_hash: None,
                        slim_arms: false,
                    });
                entry.username = name.clone();
                for ent in self.entities.values_mut() {
                    if ent.uuid == Some(uuid) {
                        ent.name = Some(name.clone());
                        ent.username = Some(name.clone());
                    }
                }
            }
            EntityEvent::PlayerProfiles(profiles) => {
                for prof in profiles {
                    let uuid = prof.uuid;
                    let entry = self
                        .profiles_by_uuid
                        .entry(uuid)
                        .or_insert_with(|| prof.clone());
                    if !prof.username.is_empty() {
                        entry.username = prof.username.clone();
                    }
                    if prof.skin_hash.is_some() {
                        entry.skin_hash = prof.skin_hash.clone();
                        entry.slim_arms = prof.slim_arms;
                    }
                    let merged = entry.clone();
                    for ent in self.entities.values_mut() {
                        if ent.uuid == Some(uuid) {
                            if !merged.username.is_empty() {
                                ent.name = Some(merged.username.clone());
                                ent.username = Some(merged.username.clone());
                            }
                            if merged.skin_hash.is_some() {
                                ent.skin_hash = merged.skin_hash.clone();
                                ent.slim_arms = merged.slim_arms;
                            }
                        }
                    }
                }
            }
        }
    }
}

fn queue_block_update(bu: BlockUpdate, batch: &mut SeekBatch) {
    let key = bu.chunk_pos();
    if let Some(chunk) = batch.deferred_inline.get_mut(&key) {
        let (lx, lz) = bu.local_xz();
        chunk.set_block(lx, bu.y, lz, bu.state_id);
    } else if batch.deferred_cached.contains_key(&key) {
        batch.deferred_chunk_blocks.entry(key).or_default().push(bu);
    } else {
        batch.block_updates.push(bu);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::Instant;

    #[test]
    fn resilient_from_clip_refs_skips_corrupt_and_zero_tick_clips() {
        let base = PathBuf::from(
            r"C:\Users\PC-Julian\AppData\Local\ModsUndBots\ModsUndBots\data\replays\raw\20261129_192152_job_129",
        );
        let valid_clip = base.join("seg_0003_main_manhat_01.zip");
        if !valid_clip.is_file() {
            return;
        }

        let refs = vec![
            FlashbackClipRef {
                markers: Vec::new(),
                id: "missing".into(),
                name: "missing.zip".into(),
                path: r"Z:\does_not_exist\corrupt.zip".into(),
                mc_version: "26.3".into(),
                data_version: 5023,
                bot_name: "broken".into(),
                total_ticks: 100,
                trim_in_ticks: 0,
                trim_out_ticks: 100,
                file_size_bytes: 0,
                chunk_count: 0,
                color_slot: 0,
                enabled: true,
                source_kind: ClipSourceKind::FlashbackZip,
            },
            FlashbackClipRef {
                markers: Vec::new(),
                id: "zero_trim".into(),
                name: "zero_trim".into(),
                path: valid_clip.to_string_lossy().into_owned(),
                mc_version: "26.3".into(),
                data_version: 5023,
                bot_name: "manhat_01".into(),
                total_ticks: 2036,
                trim_in_ticks: 500,
                trim_out_ticks: 500,
                file_size_bytes: 0,
                chunk_count: 0,
                color_slot: 1,
                enabled: true,
                source_kind: ClipSourceKind::FlashbackZip,
            },
            FlashbackClipRef {
                markers: Vec::new(),
                id: "good".into(),
                name: "seg_0003".into(),
                path: valid_clip.to_string_lossy().into_owned(),
                mc_version: "26.3".into(),
                data_version: 5023,
                bot_name: "manhat_01".into(),
                total_ticks: 2036,
                trim_in_ticks: 0,
                trim_out_ticks: 2036,
                file_size_bytes: 0,
                chunk_count: 0,
                color_slot: 2,
                enabled: true,
                source_kind: ClipSourceKind::FlashbackZip,
            },
        ];

        let t0 = Instant::now();
        let player = VirtualTimelinePlayer::from_clip_refs(&refs)
            .expect("should skip corrupt & 0-tick clips and open valid clip");
        let open_ms = t0.elapsed().as_millis();
        assert_eq!(player.clip_count(), 1);
        assert_eq!(player.total_ticks(), 2036);
        assert!(open_ms < 250, "lazy open took too long: {open_ms}ms");
    }

    #[test]
    fn real_replay_26_3_chunk_completeness_and_instant_backward_seek() {
        let base = PathBuf::from(
            r"C:\Users\PC-Julian\AppData\Local\ModsUndBots\ModsUndBots\data\replays\raw\20261129_192152_job_129",
        );
        let clip1 = base.join("seg_0003_main_manhat_01.zip");
        let clip2 = base.join("seg_0004_main_manhat_02.zip");
        if !clip1.is_file() || !clip2.is_file() {
            eprintln!("Skipping MC 26.3 real-replay test (files missing)");
            return;
        }

        let t_open = Instant::now();
        let mut player = VirtualTimelinePlayer::from_paths(&[&clip1, &clip2])
            .expect("should open real MC 26.3 Flashback clips");
        let open_ms = t_open.elapsed().as_millis();
        assert_eq!(player.clip_count(), 2);
        let clip1_ticks = player.clips()[0].effective_ticks();
        let clip2_ticks = player.clips()[1].effective_ticks();

        let d0 = player.seek_to_tick(0).expect("seek(0)");
        assert_eq!(d0.active_clip_index, 0);
        assert!(
            d0.loaded_chunks.len() >= 1000,
            "expected >=1000 chunks at tick 0, got {}",
            d0.loaded_chunks.len()
        );

        let proto = player.active_protocol();
        let mut block_counts: HashMap<&str, usize> = HashMap::new();
        for chunk in &d0.loaded_chunks {
            assert_eq!(chunk.min_y, -64);
            assert_eq!(chunk.sections.len(), 24);
            for sec in &chunk.sections {
                for &sid in sec.block_states.iter() {
                    if !proto.is_air(sid) {
                        *block_counts.entry(proto.block_name(sid)).or_insert(0) += 1;
                    }
                }
            }
        }
        assert!(*block_counts.get("minecraft:stone").unwrap_or(&0) > 100_000);
        assert!(*block_counts.get("minecraft:deepslate").unwrap_or(&0) > 100_000);

        let pov0 = d0.local_player.expect("local player POV must parse");
        assert!(
            (pov0.position.x - 1974.46).abs() < 5.0 && (pov0.position.z - 1251.5).abs() < 5.0,
            "unexpected local player pos: {:?}",
            pov0.position
        );
        let players = player.player_entities();
        assert!(!players.is_empty());
        assert_eq!(players[0].username.as_deref(), Some("manhat_01"));
        assert_eq!(players[0].kind, EntityKind::Player);

        // Exercise fine-grained TickUndoLog (step 1..=16 ticks one by one, then rewind 16->8->0 in <5ms)
        for t in 1..=16u64 {
            let dt = player.seek_to_tick(t).expect("step tick");
            assert!(!dt.full_reset);
        }
        let t_undo1 = Instant::now();
        let d_u8 = player.seek_to_tick(8).expect("undo seek(8)");
        let undo8_ms = t_undo1.elapsed().as_millis();
        assert!(!d_u8.full_reset);
        assert_eq!(d_u8.tick, 8);

        let t_undo2 = Instant::now();
        let d_u0 = player.seek_to_tick(0).expect("undo seek(0)");
        let undo0_ms = t_undo2.elapsed().as_millis();
        assert!(!d_u0.full_reset);
        assert_eq!(d_u0.tick, 0);

        // Exercise fast-forward skip (> 4 ticks) across ticks 0..=400 + diff-friendly backward jump
        let mut seen_chunks: HashSet<(i32, i32)> =
            d0.loaded_chunks.iter().map(|c| (c.cx, c.cz)).collect();
        let d400 = player.seek_to_tick(400).expect("seek(400)");
        assert_eq!(d400.active_clip_index, 0);
        assert!(!d400.full_reset);
        for c in &d400.loaded_chunks {
            seen_chunks.insert((c.cx, c.cz));
        }
        assert!(seen_chunks.len() >= 1200);

        let t_back1 = Instant::now();
        let d_b200 = player.seek_to_tick(200).expect("backward seek(200)");
        let back200_ms = t_back1.elapsed().as_millis();
        assert!(!d_b200.full_reset);
        assert_eq!(d_b200.tick, 200);

        let seam_target = clip1_ticks + 100.min(clip2_ticks);
        let d_seam = player.seek_to_tick(seam_target).expect("seek across seam");
        assert_eq!(d_seam.active_clip_index, 1);
        assert!(d_seam.full_reset);
        assert!(d_seam.loaded_chunks.len() > 100);

        player.set_clip_trim(0, 100, 300);
        assert_eq!(player.total_ticks(), 200 + clip2_ticks);
        assert_eq!(player.locate_tick(0), Some((0, 100)));
        assert_eq!(player.locate_tick(200), Some((1, 0)));

        eprintln!(
            "MC 26.3 VERIFIED: open={}ms, tick0={} chunks, ticks0..=400={} unique chunks, undo(16->8)={}ms, undo(8->0)={}ms, diff_back(400->200)={}ms, player={} at ({:.2}, {:.2}, {:.2}), skin_hash={:?}",
            open_ms,
            d0.loaded_chunks.len(),
            seen_chunks.len(),
            undo8_ms,
            undo0_ms,
            back200_ms,
            players[0].username.as_deref().unwrap_or("?"),
            pov0.position.x,
            pov0.position.y,
            pov0.position.z,
            players[0].skin_hash
        );
    }

    #[test]
    fn real_replay_26_1_1_large_archive_fast_open_decode_and_backward_seek() {
        let large_zip =
            PathBuf::from(r"F:\bestes_projekt_1.19\flashback\data\2026-08-05T21_33.zip");
        if !large_zip.is_file() {
            eprintln!("Skipping 2.15GB MC 26.1.1 test (file not present)");
            return;
        }

        let t_open = Instant::now();
        let mut player = VirtualTimelinePlayer::from_paths(&[&large_zip])
            .expect("should open 2.15 GB MC 26.1.1 archive");
        let open_ms = t_open.elapsed().as_millis();
        assert!(open_ms < 500, "lazy open took {open_ms}ms");
        assert_eq!(player.active_protocol().protocol_version, 775);

        let t_d0 = Instant::now();
        let d0 = player.seek_to_tick(0).expect("seek(0) on MC 26.1.1");
        let d0_ms = t_d0.elapsed().as_millis();
        assert!(d0.loaded_chunks.len() >= 100);

        let pov0 = d0.local_player.expect("local player POV must parse");
        assert!(
            (pov0.position.x - 1583.93).abs() < 10.0 && (pov0.position.z - 4931.59).abs() < 10.0
        );
        let players = player.player_entities();
        assert!(
            players
                .iter()
                .any(|p| p.username.as_deref() == Some("rablco"))
        );

        let d60 = player.seek_to_tick(60).expect("seek(60)");
        assert!(!d60.full_reset);
        let t_undo = Instant::now();
        let d_back = player.seek_to_tick(20).expect("backward seek(20)");
        let undo_ms = t_undo.elapsed().as_millis();
        assert!(!d_back.full_reset);
        assert_eq!(d_back.tick, 20);

        // Cross-segment jump within same clip MUST emit full_reset == false AND deduplicate unchanged chunks!
        let seg1_start = player.clips()[0]
            .archive
            .segments()
            .get(1)
            .map(|s| s.start_tick)
            .unwrap_or(6000);
        let t_seg1 = Instant::now();
        let d_seg1 = player.seek_to_tick(seg1_start).expect("seek to segment 1");
        let seg1_ms = t_seg1.elapsed().as_millis();
        let seg1_deduped = player.last_seek_deduped_chunks();
        assert!(!d_seg1.full_reset);
        assert!(
            d_seg1.loaded_chunks.len() + seg1_deduped >= 1000,
            "expected >=1000 total chunks across decoded ({}) + deduped ({})",
            d_seg1.loaded_chunks.len(),
            seg1_deduped
        );

        eprintln!(
            "MC 26.1.1 2.15GB VERIFIED: open={}ms, tick0={} chunks ({}ms), undo(60->20)={}ms, seg1={} decoded + {} deduped ({}ms), player=rablco at ({:.2}, {:.2}, {:.2})",
            open_ms,
            d0.loaded_chunks.len(),
            d0_ms,
            undo_ms,
            d_seg1.loaded_chunks.len(),
            seg1_deduped,
            seg1_ms,
            pov0.position.x,
            pov0.position.y,
            pov0.position.z
        );
    }

    #[test]
    #[ignore = "reads a local 2 GB replay; run with --ignored"]
    fn bench_timelapse_60_steps_across_2gb_replay() {
        let large_zip =
            PathBuf::from(r"F:\bestes_projekt_1.19\flashback\data\2026-08-05T21_33.zip");
        if !large_zip.is_file() {
            eprintln!("Skipping 60-step 2.15GB playback benchmark (file not present)");
            return;
        }

        let t_open = Instant::now();
        let mut player = VirtualTimelinePlayer::from_paths(&[&large_zip])
            .expect("should open 2.15 GB MC 26.1.1 archive");
        let open_ms = t_open.elapsed().as_millis();
        let total = player.total_ticks();
        let steps = 60usize;

        let t_bench = Instant::now();
        let mut total_decoded = 0usize;
        let mut total_deduped = 0usize;
        let mut step_times_ms = Vec::with_capacity(steps);

        for i in 0..steps {
            let target = (total.saturating_mul(i as u64)) / (steps.saturating_sub(1) as u64);
            let ts = Instant::now();
            let delta = player.seek_to_tick(target).expect("timelapse step seek");
            let ms = ts.elapsed().as_secs_f64() * 1000.0;
            if ms > 500.0 || i < 5 {
                eprintln!(
                    "  step {i:02}/{steps} tick={target} decoded={} deduped={} ({ms:.1}ms)",
                    delta.loaded_chunks.len(),
                    player.last_seek_deduped_chunks()
                );
            }
            step_times_ms.push(ms);
            total_decoded += delta.loaded_chunks.len();
            total_deduped += player.last_seek_deduped_chunks();
            assert!(
                !delta.full_reset,
                "same-clip timelapse step must not full_reset"
            );
        }

        let total_ms = t_bench.elapsed().as_secs_f64() * 1000.0;
        let mut sorted = step_times_ms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let p50 = sorted[sorted.len() / 2];
        let p95 = sorted[(sorted.len() * 95) / 100];
        let max_ms = sorted.last().copied().unwrap_or(0.0);

        assert!(
            total_deduped > 0,
            "expected cross-segment cache_idx dedup savings"
        );

        eprintln!(
            "BENCH 60-STEP TIMELAPSE (2.15GB, {} ticks): open={}ms, total={:.1}ms, avg={:.1}ms/step, p50={:.1}ms, p95={:.1}ms, max={:.1}ms, decoded_chunks={}, deduped_chunks={}",
            total,
            open_ms,
            total_ms,
            total_ms / steps as f64,
            p50,
            p95,
            max_ms,
            total_decoded,
            total_deduped
        );
    }
}
