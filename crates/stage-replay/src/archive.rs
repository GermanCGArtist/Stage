//! Lazy disk-indexed Flashback archive reader supporting `.zip` and unpacked folders.
//!
//! Large multi-hour Flashback replays can contain gigabytes of chunk packets spread across
//! `level_chunk_caches/{0,1,2,...}` buckets and dozens of `cN.flashback` snapshot segments.
//! [`FlashbackArchive`] avoids loading the entire archive into RAM:
//! - For unpacked folders (and uncompressed ZIP entries), bucket packet `(offset, len)` tables
//!   are indexed by skipping over packet payloads on disk and read on demand via `Seek`.
//! - For compressed ZIP buckets, each bucket is decompressed lazily on first access and kept
//!   in a byte-budgeted LRU cache.
//! - `.flashback` segments store a single backing byte buffer with zero-copy `(offset, len)`
//!   action slices instead of allocating a `Vec<u8>` per action.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use hashbrown::HashMap;
use parking_lot::{Condvar, Mutex};
use rayon::prelude::*;
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use zip::{CompressionMethod, ZipArchive};

use crate::types::{FlashbackMetadata, ReplayError, ReplayMarker, Result, SegmentInfo};

/// Flashback binary stream magic header (`0xD780E884` = `-679417724` as signed BE i32).
pub const FLASHBACK_MAGIC: i32 = -679417724;
/// Number of cached chunk packets per `level_chunk_caches/{bucket}` file.
pub const CACHE_BUCKET_SIZE: u32 = 10_000;
/// Safety cap on a single packet payload (64 MiB).
const MAX_PACKET_BYTES: usize = 64 * 1024 * 1024;
/// Safety cap on an action identifier string (1 MiB).
const MAX_ACTION_NAME_BYTES: usize = 1024 * 1024;
/// Default memory budget for cached decompressed chunk buckets (256 MiB).
pub const DEFAULT_BUCKET_CACHE_BYTES: usize = 256 * 1024 * 1024;
/// Deflated ZIP buckets larger than this threshold (64 MiB uncompressed) are streamed once to a
/// temporary disk file and indexed by byte offset to prevent multi-hundred-MB RAM spikes and LRU
/// thrashing on huge multi-hour replays (e.g. 2+ GB archives with 34+ buckets).
const LARGE_DEFLATED_BUCKET_SPILL_BYTES: u64 = 64 * 1024 * 1024;

static NEXT_SPILL_ID: AtomicU64 = AtomicU64::new(1);

/// A single raw action slice inside a [`ParsedSegment`].
#[derive(Debug, Clone, Copy)]
pub struct RawAction {
    /// Index into [`ParsedSegment::action_table`].
    pub action_id: u32,
    /// Byte offset into [`ParsedSegment::raw_bytes`].
    pub offset: u32,
    /// Byte length of the action payload.
    pub len: u32,
}

/// Zero-copy parsed view of a single `cN.flashback` segment file.
#[derive(Debug, Clone)]
pub struct ParsedSegment {
    pub segment_index: usize,
    pub action_table: Vec<String>,
    pub raw_bytes: Arc<Vec<u8>>,
    pub snapshot_actions: Vec<RawAction>,
    pub tick_actions: Vec<RawAction>,
}

impl ParsedSegment {
    /// Resolve the action name for `action`.
    #[inline]
    pub fn action_name(&self, action: RawAction) -> Option<&str> {
        self.action_table
            .get(action.action_id as usize)
            .map(String::as_str)
    }

    /// Borrow the raw payload bytes of `action`.
    #[inline]
    pub fn payload(&self, action: RawAction) -> &[u8] {
        let start = action.offset as usize;
        let end = start + action.len as usize;
        &self.raw_bytes[start..end]
    }
}

/// Parse a raw `.flashback` binary segment stream into its action table, snapshot actions,
/// and per-tick delta actions.
pub fn parse_flashback_segment(segment_index: usize, raw: Vec<u8>) -> Result<ParsedSegment> {
    if raw.len() < 4 {
        return Err(ReplayError::Format(
            "Flashback segment shorter than 4 bytes".into(),
        ));
    }

    let mut pos = 0usize;
    let magic = read_i32_be(&raw, &mut pos)?;
    if magic != FLASHBACK_MAGIC {
        return Err(ReplayError::Format(format!(
            "Invalid Flashback magic: expected 0x{:08X}, got 0x{:08X}",
            FLASHBACK_MAGIC as u32, magic as u32
        )));
    }

    let action_count = read_varint(&raw, &mut pos)?;
    if !(0..=100_000).contains(&action_count) {
        return Err(ReplayError::Format(format!(
            "Invalid Flashback action_count: {action_count}"
        )));
    }

    let mut action_table = Vec::with_capacity(action_count as usize);
    for _ in 0..action_count {
        let str_len = read_varint(&raw, &mut pos)?;
        if str_len < 0 || (str_len as usize) > MAX_ACTION_NAME_BYTES {
            return Err(ReplayError::Format(format!(
                "Invalid action name length: {str_len}"
            )));
        }
        let end = pos
            .checked_add(str_len as usize)
            .filter(|&e| e <= raw.len())
            .ok_or_else(|| ReplayError::Format("Truncated action name in header".into()))?;
        let name = std::str::from_utf8(&raw[pos..end])
            .map_err(|e| ReplayError::Format(format!("Invalid UTF-8 action name: {e}")))?
            .to_string();
        action_table.push(name);
        pos = end;
    }

    let snapshot_size = read_i32_be(&raw, &mut pos)?;
    if snapshot_size < 0 {
        return Err(ReplayError::Format(format!(
            "Negative snapshot_size: {snapshot_size}"
        )));
    }
    let snapshot_end = pos
        .checked_add(snapshot_size as usize)
        .filter(|&e| e <= raw.len())
        .ok_or_else(|| {
            ReplayError::Format(format!(
                "snapshot_size ({snapshot_size}) exceeds stream length ({})",
                raw.len()
            ))
        })?;

    let mut snapshot_actions = Vec::new();
    let mut tick_actions = Vec::new();

    while pos < raw.len() {
        let in_snapshot = pos < snapshot_end;
        let action_id_i32 = read_varint(&raw, &mut pos)?;
        if action_id_i32 < 0 || (action_id_i32 as usize) >= action_table.len() {
            return Err(ReplayError::Format(format!(
                "Action ID {action_id_i32} out of bounds (table len {})",
                action_table.len()
            )));
        }
        let payload_len = read_i32_be(&raw, &mut pos)?;
        if payload_len < 0 || (payload_len as usize) > MAX_PACKET_BYTES {
            return Err(ReplayError::Format(format!(
                "Invalid action payload length: {payload_len}"
            )));
        }
        let payload_end = pos
            .checked_add(payload_len as usize)
            .filter(|&e| e <= raw.len())
            .ok_or_else(|| ReplayError::Format("Truncated action payload".into()))?;

        let act = RawAction {
            action_id: action_id_i32 as u32,
            offset: pos as u32,
            len: payload_len as u32,
        };
        if in_snapshot {
            snapshot_actions.push(act);
        } else {
            tick_actions.push(act);
        }
        pos = payload_end;
    }

    Ok(ParsedSegment {
        segment_index,
        action_table,
        raw_bytes: Arc::new(raw),
        snapshot_actions,
        tick_actions,
    })
}

#[derive(Debug, Clone)]
enum ArchiveBacking {
    Zip(PathBuf),
    Dir(PathBuf),
}

/// Cached packet metadata inside a bucket: byte offset, length, and first 16 bytes
/// (so `(cx, cz)` header peeks require ZERO disk I/O syscalls).
#[derive(Debug, Clone, Copy)]
struct DiskEntry {
    rel_offset: u64,
    len: u32,
    header: [u8; 16],
    header_len: u8,
}

/// On-disk packet offset index for unpacked folders, stored ZIP entries, or spilled large buckets.
/// Holds an open `Arc<File>` so parallel Rayon workers can read via lock-free positional I/O
/// (`FileExt::seek_read` on Windows / `FileExt::read_at` on Unix) with zero `File::open` syscalls.
#[derive(Debug, Clone)]
struct DiskBucketIndex {
    /// Open read-only handle used for lock-free positional reads.
    file: Arc<File>,
    /// Absolute byte offset in the file where this bucket begins.
    base_offset: u64,
    /// Per-packet offset, length, and 16-byte header preview.
    entries: Arc<Vec<DiskEntry>>,
}

/// Decompressed bucket kept in the bounded LRU cache.
#[derive(Debug, Clone)]
struct MemoryBucket {
    data: Arc<Vec<u8>>,
    /// `(payload_offset, payload_len)` inside `data`.
    entries: Vec<(u32, u32)>,
}

struct BucketCacheState {
    max_bytes: usize,
    current_bytes: usize,
    /// Decompressed ZIP buckets in LRU order (front = oldest, back = most recent).
    lru_order: VecDeque<u32>,
    mem_buckets: HashMap<u32, MemoryBucket>,
    /// Lightweight on-disk offset indexes (for unpacked folders, stored ZIP entries & spilled buckets).
    disk_indexes: HashMap<u32, DiskBucketIndex>,
    /// Temporary spilled files owned by this archive and cleaned up on `Drop`.
    spill_files: Vec<PathBuf>,
    /// Cache of parsed `.flashback` segments (usually tiny, keep up to 4 most recent).
    segment_lru: VecDeque<usize>,
    segments: HashMap<usize, Arc<ParsedSegment>>,
}

impl BucketCacheState {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(1024 * 1024),
            current_bytes: 0,
            lru_order: VecDeque::new(),
            mem_buckets: HashMap::new(),
            disk_indexes: HashMap::new(),
            spill_files: Vec::new(),
            segment_lru: VecDeque::new(),
            segments: HashMap::new(),
        }
    }

    fn touch_bucket(&mut self, bucket_id: u32) {
        if let Some(pos) = self.lru_order.iter().position(|&id| id == bucket_id) {
            self.lru_order.remove(pos);
        }
        self.lru_order.push_back(bucket_id);
    }

    fn insert_mem_bucket(&mut self, bucket_id: u32, bucket: MemoryBucket) {
        let added = bucket.data.len();
        if let Some(old) = self.mem_buckets.insert(bucket_id, bucket) {
            self.current_bytes = self.current_bytes.saturating_sub(old.data.len());
        }
        self.current_bytes = self.current_bytes.saturating_add(added);
        self.touch_bucket(bucket_id);

        // Evict oldest buckets while over budget, always retaining the newly inserted bucket.
        while self.current_bytes > self.max_bytes && self.lru_order.len() > 1 {
            if let Some(evict_id) = self.lru_order.pop_front() {
                if evict_id == bucket_id {
                    self.lru_order.push_back(evict_id);
                    break;
                }
                if let Some(removed) = self.mem_buckets.remove(&evict_id) {
                    self.current_bytes = self.current_bytes.saturating_sub(removed.data.len());
                }
            }
        }
    }

    fn get_segment(&mut self, seg_idx: usize) -> Option<Arc<ParsedSegment>> {
        let seg = self.segments.get(&seg_idx).cloned()?;
        if let Some(pos) = self.segment_lru.iter().position(|&i| i == seg_idx) {
            self.segment_lru.remove(pos);
        }
        self.segment_lru.push_back(seg_idx);
        Some(seg)
    }

    fn insert_segment(&mut self, seg_idx: usize, seg: Arc<ParsedSegment>) {
        self.segments.insert(seg_idx, seg);
        if let Some(pos) = self.segment_lru.iter().position(|&i| i == seg_idx) {
            self.segment_lru.remove(pos);
        }
        self.segment_lru.push_back(seg_idx);
        while self.segment_lru.len() > 4 {
            if let Some(evict) = self.segment_lru.pop_front() {
                self.segments.remove(&evict);
            }
        }
    }
}

/// Statistics about the archive's lazy LRU cache.
#[derive(Debug, Clone, Copy, Default)]
pub struct ArchiveCacheStats {
    pub cached_memory_buckets: usize,
    pub indexed_disk_buckets: usize,
    pub cached_bytes: usize,
    pub cached_segments: usize,
}

/// Lazy, memory-bounded reader for a Flashback replay (`.zip` file or unpacked folder).
pub struct FlashbackArchive {
    backing: ArchiveBacking,
    metadata: FlashbackMetadata,
    /// `true` when the archive uses the single legacy `level_chunk_cache` file.
    is_legacy_cache: bool,
    /// Maps bucket index (`0`, `1`, ...) to archive entry name (`level_chunk_caches/{idx}` or `level_chunk_cache`).
    bucket_entries: BTreeMap<u32, String>,
    /// File size on disk (ZIP size or total folder bytes).
    file_size_bytes: u64,
    cache: Mutex<BucketCacheState>,
    /// Per-bucket in-flight indexing coordinator: allows DIFFERENT buckets to spill/index in
    /// parallel across CPU cores while preventing duplicate work on the SAME bucket.
    inflight_buckets: Mutex<HashSet<u32>>,
    inflight_cv: Condvar,
}

impl FlashbackArchive {
    /// Open a Flashback archive from a `.zip` file or an unpacked replay directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_cache_budget(path, DEFAULT_BUCKET_CACHE_BYTES)
    }

    /// Open a Flashback archive with a custom decompressed bucket LRU cache byte budget.
    pub fn open_with_cache_budget(path: impl AsRef<Path>, max_cache_bytes: usize) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if path.is_dir() {
            Self::open_dir(path, max_cache_bytes)
        } else if path.is_file() {
            Self::open_zip(path, max_cache_bytes)
        } else {
            Err(ReplayError::Format(format!(
                "Flashback path does not exist: {}",
                path.display()
            )))
        }
    }

    fn open_zip(path: PathBuf, max_cache_bytes: usize) -> Result<Self> {
        let file_size_bytes = std::fs::metadata(&path)?.len();
        let file = File::open(&path)?;
        let mut archive = ZipArchive::new(BufReader::new(file))?;

        let meta_raw: RawFlashbackMetadata = {
            let entry = archive.by_name("metadata.json").map_err(|e| {
                ReplayError::Format(format!(
                    "Missing metadata.json in '{}': {e}",
                    path.display()
                ))
            })?;
            serde_json::from_reader(BufReader::new(entry))?
        };

        let mut bucket_entries = BTreeMap::new();
        let mut is_legacy_cache = false;
        let mut discovered_segments = Vec::new();

        for i in 0..archive.len() {
            let name = archive.name_for_index(i).unwrap_or("").to_string();
            if name == "level_chunk_cache" {
                is_legacy_cache = true;
                bucket_entries.insert(0, name);
            } else if let Some(rest) = name.strip_prefix("level_chunk_caches/") {
                if !rest.is_empty()
                    && let Ok(idx) = rest.parse::<u32>()
                {
                    bucket_entries.insert(idx, name);
                }
            } else if parse_segment_index(&name).is_some() {
                discovered_segments.push(name);
            }
        }

        // If `level_chunk_caches/*` exists alongside legacy, prefer numbered buckets.
        if bucket_entries
            .values()
            .any(|v| v.starts_with("level_chunk_caches/"))
        {
            is_legacy_cache = false;
        }

        let metadata = finalize_metadata(meta_raw, &discovered_segments);

        Ok(Self {
            backing: ArchiveBacking::Zip(path),
            metadata,
            is_legacy_cache,
            bucket_entries,
            file_size_bytes,
            cache: Mutex::new(BucketCacheState::new(max_cache_bytes)),
            inflight_buckets: Mutex::new(HashSet::new()),
            inflight_cv: Condvar::new(),
        })
    }

    fn open_dir(dir: PathBuf, max_cache_bytes: usize) -> Result<Self> {
        let meta_path = if dir.join("metadata.json").is_file() {
            dir.join("metadata.json")
        } else if dir.join("metadata.json.old").is_file() {
            dir.join("metadata.json.old")
        } else {
            return Err(ReplayError::Format(format!(
                "Missing metadata.json in folder '{}'",
                dir.display()
            )));
        };

        let meta_str = std::fs::read_to_string(&meta_path)?;
        let meta_raw: RawFlashbackMetadata = serde_json::from_str(&meta_str)?;

        let mut bucket_entries = BTreeMap::new();
        let mut is_legacy_cache = false;
        let mut discovered_segments = Vec::new();
        let mut file_size_bytes = 0u64;

        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if let Ok(m) = entry.metadata()
                    && m.is_file()
                {
                    file_size_bytes = file_size_bytes.saturating_add(m.len());
                }
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    if p.is_file() && name == "level_chunk_cache" {
                        is_legacy_cache = true;
                        bucket_entries.insert(0, name.to_string());
                    } else if p.is_file() && parse_segment_index(name).is_some() {
                        discovered_segments.push(name.to_string());
                    }
                }
            }
        }

        let caches_dir = dir.join("level_chunk_caches");
        if caches_dir.is_dir()
            && let Ok(entries) = std::fs::read_dir(&caches_dir)
        {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file() {
                    if let Ok(m) = entry.metadata() {
                        file_size_bytes = file_size_bytes.saturating_add(m.len());
                    }
                    if let Some(name) = p.file_name().and_then(|s| s.to_str())
                        && let Ok(idx) = name.parse::<u32>()
                    {
                        is_legacy_cache = false;
                        bucket_entries.insert(idx, format!("level_chunk_caches/{name}"));
                    }
                }
            }
        }

        let metadata = finalize_metadata(meta_raw, &discovered_segments);

        Ok(Self {
            backing: ArchiveBacking::Dir(dir),
            metadata,
            is_legacy_cache,
            bucket_entries,
            file_size_bytes,
            cache: Mutex::new(BucketCacheState::new(max_cache_bytes)),
            inflight_buckets: Mutex::new(HashSet::new()),
            inflight_cv: Condvar::new(),
        })
    }

    /// Source path on disk (`.zip` or directory).
    pub fn path(&self) -> &Path {
        match &self.backing {
            ArchiveBacking::Zip(p) | ArchiveBacking::Dir(p) => p,
        }
    }

    /// Returns `true` if backed by a `.zip` file (`false` for an unpacked folder).
    pub fn is_zip(&self) -> bool {
        matches!(self.backing, ArchiveBacking::Zip(_))
    }

    /// Parsed metadata from `metadata.json`.
    pub fn metadata(&self) -> &FlashbackMetadata {
        &self.metadata
    }

    /// Ordered `cN.flashback` segments with cumulative `start_tick` offsets.
    pub fn segments(&self) -> &[SegmentInfo] {
        &self.metadata.segments
    }

    /// Total duration of this clip in ticks.
    pub fn total_ticks(&self) -> u64 {
        self.metadata.total_ticks
    }

    /// Archive size in bytes on disk.
    pub fn file_size_bytes(&self) -> u64 {
        self.file_size_bytes
    }

    /// Number of `level_chunk_caches/{bucket}` files discovered in the archive.
    pub fn bucket_count(&self) -> usize {
        self.bucket_entries.len()
    }

    /// Find the segment index covering `local_tick` (clamped to the last segment).
    pub fn segment_index_for_tick(&self, local_tick: u64) -> Option<usize> {
        if self.metadata.segments.is_empty() {
            return None;
        }
        let pos = self
            .metadata
            .segments
            .partition_point(|s| s.start_tick <= local_tick);
        Some(pos.saturating_sub(1).min(self.metadata.segments.len() - 1))
    }

    /// Read and parse `segments()[segment_idx]` (cached in a small 4-entry LRU).
    pub fn load_segment(&self, segment_idx: usize) -> Result<Arc<ParsedSegment>> {
        if let Some(cached) = self.cache.lock().get_segment(segment_idx) {
            return Ok(cached);
        }

        let seg_info = self.metadata.segments.get(segment_idx).ok_or_else(|| {
            ReplayError::Format(format!("Segment index {segment_idx} out of bounds"))
        })?;

        let raw = self.read_entry_bytes(&seg_info.file_name)?;
        let parsed = Arc::new(parse_flashback_segment(segment_idx, raw)?);
        self.cache
            .lock()
            .insert_segment(segment_idx, Arc::clone(&parsed));
        Ok(parsed)
    }

    /// Return the owning bucket ID for a global `level_chunk_cached` index.
    #[inline]
    pub fn bucket_id_for_cache_idx(&self, cache_idx: u32) -> u32 {
        if self.is_legacy_cache {
            0
        } else {
            cache_idx / CACHE_BUCKET_SIZE
        }
    }

    /// Ensure `bucket_id` is indexed in memory or on disk (spilling large deflated buckets once).
    /// Safe to call concurrently from multiple threads; different buckets index in parallel while
    /// duplicate requests for the same bucket wait cleanly without double work.
    pub fn ensure_bucket_indexed(&self, bucket_id: u32) -> Result<()> {
        loop {
            {
                let guard = self.cache.lock();
                if guard.mem_buckets.contains_key(&bucket_id)
                    || guard.disk_indexes.contains_key(&bucket_id)
                {
                    return Ok(());
                }
            }

            let mut inflight = self.inflight_buckets.lock();
            if inflight.contains(&bucket_id) {
                self.inflight_cv.wait(&mut inflight);
                continue;
            }
            // Re-check cache before claiming
            {
                let guard = self.cache.lock();
                if guard.mem_buckets.contains_key(&bucket_id)
                    || guard.disk_indexes.contains_key(&bucket_id)
                {
                    return Ok(());
                }
            }
            inflight.insert(bucket_id);
            break;
        }

        let res = self.index_bucket_uncached(bucket_id);

        {
            let mut inflight = self.inflight_buckets.lock();
            inflight.remove(&bucket_id);
            self.inflight_cv.notify_all();
        }
        res
    }

    /// Ensure a set of bucket IDs are indexed, decompressing/spilling missing buckets in parallel.
    pub fn ensure_buckets_indexed_parallel(&self, bucket_ids: &[u32]) {
        let missing: Vec<u32> = {
            let guard = self.cache.lock();
            bucket_ids
                .iter()
                .copied()
                .filter(|b| {
                    self.bucket_entries.contains_key(b)
                        && !guard.mem_buckets.contains_key(b)
                        && !guard.disk_indexes.contains_key(b)
                })
                .collect()
        };
        if missing.len() <= 1 {
            for b in missing {
                let _ = self.ensure_bucket_indexed(b);
            }
        } else {
            missing.par_iter().for_each(|&b| {
                let _ = self.ensure_bucket_indexed(b);
            });
        }
    }

    fn index_bucket_uncached(&self, bucket_id: u32) -> Result<()> {
        let entry_name = self
            .bucket_entries
            .get(&bucket_id)
            .ok_or(ReplayError::MissingCachedChunk(
                bucket_id.saturating_mul(CACHE_BUCKET_SIZE),
            ))?
            .clone();

        match &self.backing {
            ArchiveBacking::Dir(dir) => {
                let file_path = dir.join(&entry_name);
                let idx = index_bucket_on_disk(&file_path, 0, None)?;
                self.cache.lock().disk_indexes.insert(bucket_id, idx);
            }
            ArchiveBacking::Zip(zip_path) => {
                let file = File::open(zip_path)?;
                let mut archive = ZipArchive::new(BufReader::new(file))?;
                let entry = archive.by_name(&entry_name)?;

                if entry.compression() == CompressionMethod::Stored {
                    let base_offset = entry.data_start();
                    let size = entry.size();
                    drop(entry);
                    drop(archive);
                    let idx = index_bucket_on_disk(zip_path, base_offset, Some(size))?;
                    self.cache.lock().disk_indexes.insert(bucket_id, idx);
                } else if entry.size() > LARGE_DEFLATED_BUCKET_SPILL_BYTES {
                    let spill_path = std::env::temp_dir().join(format!(
                        "stage_replay_spill_{}_{}_b{}.bin",
                        std::process::id(),
                        NEXT_SPILL_ID.fetch_add(1, Ordering::Relaxed),
                        bucket_id
                    ));
                    let mut buffered = BufReader::with_capacity(256 * 1024, entry);
                    let idx = spill_and_index_bucket(&mut buffered, &spill_path)?;
                    drop(buffered);
                    drop(archive);
                    let mut guard = self.cache.lock();
                    guard.spill_files.push(spill_path);
                    guard.disk_indexes.insert(bucket_id, idx);
                } else {
                    let mut entry = entry;
                    let mut buf = Vec::with_capacity(entry.size() as usize);
                    entry.read_to_end(&mut buf)?;
                    let entries = index_bucket_in_memory(&buf)?;
                    let mem = MemoryBucket {
                        data: Arc::new(buf),
                        entries,
                    };
                    self.cache.lock().insert_mem_bucket(bucket_id, mem);
                }
            }
        }
        Ok(())
    }

    /// Pre-load `c{seg_idx}.flashback` AND pre-spill/index any unindexed `level_chunk_caches/{bucket}`
    /// referenced by that segment in parallel so crossing into `seg_idx` is instantaneous.
    pub fn prefetch_segment(&self, seg_idx: usize) -> Result<()> {
        if seg_idx >= self.metadata.segments.len() {
            return Ok(());
        }
        let seg = self.load_segment(seg_idx)?;
        let buckets = self.segment_referenced_buckets(&seg);
        self.ensure_buckets_indexed_parallel(&buckets);
        Ok(())
    }

    /// Collect all unique `bucket_id`s referenced by `level_chunk_cached` actions in `seg`.
    pub fn segment_referenced_buckets(&self, seg: &ParsedSegment) -> Vec<u32> {
        let Some(cached_action_id) = seg
            .action_table
            .iter()
            .position(|a| a == "flashback:action/level_chunk_cached")
            .map(|i| i as u32)
        else {
            return Vec::new();
        };

        let mut needed_buckets = std::collections::BTreeSet::new();
        for &act in seg.snapshot_actions.iter().chain(seg.tick_actions.iter()) {
            if act.action_id == cached_action_id {
                let payload = seg.payload(act);
                let mut pos = 0usize;
                if let Ok(idx) = read_varint(payload, &mut pos)
                    && idx >= 0
                {
                    needed_buckets.insert(self.bucket_id_for_cache_idx(idx as u32));
                }
            }
        }
        needed_buckets.into_iter().collect()
    }

    /// Peek up to the first 16 bytes of a cached chunk packet (for fast `(cx, cz)` header lookup).
    /// Served directly from the in-memory bucket entry table with ZERO disk I/O syscalls!
    pub fn peek_cached_chunk_header(&self, cache_idx: u32) -> Result<([u8; 16], usize)> {
        let (bucket_id, local_idx) = if self.is_legacy_cache {
            (0u32, cache_idx as usize)
        } else {
            (
                cache_idx / CACHE_BUCKET_SIZE,
                (cache_idx % CACHE_BUCKET_SIZE) as usize,
            )
        };

        self.ensure_bucket_indexed(bucket_id)?;

        let mut guard = self.cache.lock();
        if let Some(mem) = guard.mem_buckets.get(&bucket_id) {
            let Some(&(off, len)) = mem.entries.get(local_idx) else {
                return Err(ReplayError::MissingCachedChunk(cache_idx));
            };
            let n = (len as usize).min(16);
            let mut out = [0u8; 16];
            out[..n].copy_from_slice(&mem.data[off as usize..off as usize + n]);
            guard.touch_bucket(bucket_id);
            return Ok((out, n));
        }
        if let Some(disk_idx) = guard.disk_indexes.get(&bucket_id) {
            let Some(entry) = disk_idx.entries.get(local_idx) else {
                return Err(ReplayError::MissingCachedChunk(cache_idx));
            };
            return Ok((entry.header, entry.header_len as usize));
        }
        Err(ReplayError::MissingCachedChunk(cache_idx))
    }

    /// Read raw packet bytes for a `flashback:action/level_chunk_cached` index.
    ///
    /// Thread-safe and lock-free on indexed disk buckets (`seek_read`/`read_at`) for parallel
    /// Rayon decoding.
    pub fn read_cached_chunk_packet(&self, cache_idx: u32) -> Result<Vec<u8>> {
        let (bucket_id, local_idx) = if self.is_legacy_cache {
            (0u32, cache_idx as usize)
        } else {
            (
                cache_idx / CACHE_BUCKET_SIZE,
                (cache_idx % CACHE_BUCKET_SIZE) as usize,
            )
        };

        // Fast path: already indexed
        let disk_idx_opt = {
            let mut guard = self.cache.lock();
            if let Some(mem) = guard.mem_buckets.get(&bucket_id) {
                let Some(&(off, len)) = mem.entries.get(local_idx) else {
                    return Err(ReplayError::MissingCachedChunk(cache_idx));
                };
                let slice = mem.data[off as usize..(off + len) as usize].to_vec();
                guard.touch_bucket(bucket_id);
                return Ok(slice);
            }
            guard.disk_indexes.get(&bucket_id).cloned()
        };

        if let Some(disk_idx) = disk_idx_opt {
            return read_packet_from_disk_index(&disk_idx, local_idx, cache_idx);
        }

        // Slow path: index/spill once, then read
        self.ensure_bucket_indexed(bucket_id)?;

        let disk_idx_opt = {
            let mut guard = self.cache.lock();
            if let Some(mem) = guard.mem_buckets.get(&bucket_id) {
                let Some(&(off, len)) = mem.entries.get(local_idx) else {
                    return Err(ReplayError::MissingCachedChunk(cache_idx));
                };
                let slice = mem.data[off as usize..(off + len) as usize].to_vec();
                guard.touch_bucket(bucket_id);
                return Ok(slice);
            }
            guard.disk_indexes.get(&bucket_id).cloned()
        };

        let Some(disk_idx) = disk_idx_opt else {
            return Err(ReplayError::MissingCachedChunk(cache_idx));
        };
        read_packet_from_disk_index(&disk_idx, local_idx, cache_idx)
    }

    /// Read optional `icon.png` bytes from the archive.
    pub fn read_icon_png(&self) -> Option<Vec<u8>> {
        self.read_entry_bytes("icon.png")
            .ok()
            .filter(|b| !b.is_empty())
    }

    /// Current LRU bucket cache statistics.
    pub fn cache_stats(&self) -> ArchiveCacheStats {
        let g = self.cache.lock();
        ArchiveCacheStats {
            cached_memory_buckets: g.mem_buckets.len(),
            indexed_disk_buckets: g.disk_indexes.len(),
            cached_bytes: g.current_bytes,
            cached_segments: g.segments.len(),
        }
    }

    /// Clear all cached decompressed buckets and parsed segments to free memory immediately.
    pub fn clear_cache(&self) {
        let mut g = self.cache.lock();
        g.mem_buckets.clear();
        g.lru_order.clear();
        g.current_bytes = 0;
        g.segments.clear();
        g.segment_lru.clear();
    }

    fn read_entry_bytes(&self, entry_name: &str) -> Result<Vec<u8>> {
        match &self.backing {
            ArchiveBacking::Dir(dir) => Ok(std::fs::read(dir.join(entry_name))?),
            ArchiveBacking::Zip(zip_path) => {
                let file = File::open(zip_path)?;
                let mut archive = ZipArchive::new(BufReader::new(file))?;
                let mut entry = archive.by_name(entry_name)?;
                let mut buf = Vec::with_capacity(entry.size() as usize);
                entry.read_to_end(&mut buf)?;
                Ok(buf)
            }
        }
    }
}

fn index_bucket_in_memory(buf: &[u8]) -> Result<Vec<(u32, u32)>> {
    let mut entries = Vec::new();
    let mut pos = 0usize;
    while pos < buf.len() {
        if pos + 4 > buf.len() {
            return Err(ReplayError::Format(
                "Truncated 4-byte length prefix in chunk cache bucket".into(),
            ));
        }
        let pkt_len =
            u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        pos += 4;
        if pkt_len > MAX_PACKET_BYTES {
            return Err(ReplayError::Format(format!(
                "Chunk cache packet length {pkt_len} exceeds limit"
            )));
        }
        if pos + pkt_len > buf.len() {
            return Err(ReplayError::Format(
                "Truncated chunk cache packet payload".into(),
            ));
        }
        entries.push((pos as u32, pkt_len as u32));
        pos += pkt_len;
    }
    Ok(entries)
}

fn index_bucket_on_disk(
    path: &Path,
    base_offset: u64,
    byte_limit: Option<u64>,
) -> Result<DiskBucketIndex> {
    let mut file = File::open(path)?;
    let total_len = match byte_limit {
        Some(limit) => limit,
        None => file.metadata()?.len().saturating_sub(base_offset),
    };

    let mut entries = Vec::new();
    let mut rel_pos = 0u64;
    let mut len_buf = [0u8; 4];

    file.seek(SeekFrom::Start(base_offset))?;
    while rel_pos < total_len {
        if rel_pos + 4 > total_len {
            return Err(ReplayError::Format(
                "Truncated 4-byte length prefix in disk chunk cache bucket".into(),
            ));
        }
        file.read_exact(&mut len_buf)?;
        rel_pos += 4;
        let pkt_len = u32::from_be_bytes(len_buf);
        if (pkt_len as usize) > MAX_PACKET_BYTES {
            return Err(ReplayError::Format(format!(
                "Disk chunk cache packet length {pkt_len} exceeds limit"
            )));
        }
        if rel_pos + (pkt_len as u64) > total_len {
            return Err(ReplayError::Format(
                "Truncated disk chunk cache packet payload".into(),
            ));
        }
        let mut header = [0u8; 16];
        let hlen = (pkt_len as usize).min(16);
        if hlen > 0 {
            file.read_exact(&mut header[..hlen])?;
        }
        let skip_rem = (pkt_len as usize).saturating_sub(hlen);
        if skip_rem > 0 {
            file.seek(SeekFrom::Current(skip_rem as i64))?;
        }
        entries.push(DiskEntry {
            rel_offset: rel_pos,
            len: pkt_len,
            header,
            header_len: hlen as u8,
        });
        rel_pos += pkt_len as u64;
    }

    Ok(DiskBucketIndex {
        file: Arc::new(file),
        base_offset,
        entries: Arc::new(entries),
    })
}

/// Positional exact read using `FileExt::seek_read` (Windows) or `FileExt::read_at` (Unix).
/// Thread-safe on shared `Arc<File>` handles without mutexes or `File::open` syscalls.
#[cfg(windows)]
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF in seek_read",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF in read_at",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

fn read_packet_from_disk_index(
    disk_idx: &DiskBucketIndex,
    local_idx: usize,
    cache_idx: u32,
) -> Result<Vec<u8>> {
    let Some(entry) = disk_idx.entries.get(local_idx) else {
        return Err(ReplayError::MissingCachedChunk(cache_idx));
    };
    let mut buf = vec![0u8; entry.len as usize];
    read_exact_at(
        &disk_idx.file,
        disk_idx.base_offset + entry.rel_offset,
        &mut buf,
    )?;
    Ok(buf)
}

/// Stream-decompress a large deflated ZIP chunk-cache bucket directly to a temp file while
/// recording every packet's `(offset, len, header[0..16])` on the fly using constant memory.
fn spill_and_index_bucket<R: Read>(reader: &mut R, spill_path: &Path) -> Result<DiskBucketIndex> {
    let mut writer = BufWriter::with_capacity(256 * 1024, File::create(spill_path)?);
    let mut entries = Vec::with_capacity(CACHE_BUCKET_SIZE as usize);
    let mut offset = 0u64;
    let mut len_buf = [0u8; 4];
    let mut copy_buf = vec![0u8; 64 * 1024];

    loop {
        let mut got = 0usize;
        while got < 4 {
            let n = reader.read(&mut len_buf[got..])?;
            if n == 0 {
                if got == 0 {
                    writer.flush()?;
                    drop(writer);
                    let read_file = Arc::new(File::open(spill_path)?);
                    return Ok(DiskBucketIndex {
                        file: read_file,
                        base_offset: 0,
                        entries: Arc::new(entries),
                    });
                }
                drop(writer);
                let _ = std::fs::remove_file(spill_path);
                return Err(ReplayError::Format(
                    "Truncated 4-byte length prefix while spilling chunk cache bucket".into(),
                ));
            }
            got += n;
        }
        writer.write_all(&len_buf)?;
        offset += 4;

        let pkt_len = u32::from_be_bytes(len_buf);
        if (pkt_len as usize) > MAX_PACKET_BYTES {
            drop(writer);
            let _ = std::fs::remove_file(spill_path);
            return Err(ReplayError::Format(format!(
                "Spilled chunk cache packet length {pkt_len} exceeds limit"
            )));
        }

        let entry_offset = offset;
        let mut header = [0u8; 16];
        let mut header_got = 0usize;
        let mut remaining = pkt_len as usize;
        while remaining > 0 {
            let want = remaining.min(copy_buf.len());
            let n = reader.read(&mut copy_buf[..want])?;
            if n == 0 {
                drop(writer);
                let _ = std::fs::remove_file(spill_path);
                return Err(ReplayError::Format(
                    "Unexpected EOF while spilling chunk cache packet".into(),
                ));
            }
            if header_got < 16 {
                let take = (16 - header_got).min(n);
                header[header_got..header_got + take].copy_from_slice(&copy_buf[..take]);
                header_got += take;
            }
            writer.write_all(&copy_buf[..n])?;
            remaining -= n;
        }
        entries.push(DiskEntry {
            rel_offset: entry_offset,
            len: pkt_len,
            header,
            header_len: header_got as u8,
        });
        offset += pkt_len as u64;
    }
}

impl Drop for FlashbackArchive {
    fn drop(&mut self) {
        let mut g = self.cache.lock();
        // Close all Arc<File> handles first so Windows permits deleting spilled temp files.
        g.disk_indexes.clear();
        for p in g.spill_files.drain(..) {
            let _ = std::fs::remove_file(p);
        }
    }
}

// ---------------------------------------------------------------------------
// metadata.json serde (supports both snake_case and camelCase)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize)]
struct RawChunkEntry {
    #[serde(default)]
    duration: u64,
    #[serde(default, alias = "forcePlaySnapshot", alias = "force_play_snapshot")]
    force_play_snapshot: bool,
}

#[derive(Debug, Clone, Default)]
struct OrderedRawChunks(Vec<(String, RawChunkEntry)>);

impl<'de> Deserialize<'de> for OrderedRawChunks {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct OrderedVisitor;
        impl<'de> Visitor<'de> for OrderedVisitor {
            type Value = OrderedRawChunks;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a map of segment filenames to metadata")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<OrderedRawChunks, A::Error> {
                let mut entries = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, RawChunkEntry>()? {
                    entries.push((k, v));
                }
                Ok(OrderedRawChunks(entries))
            }
        }
        deserializer.deserialize_map(OrderedVisitor)
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
struct RawMarkerEntry {
    #[serde(default, alias = "color")]
    colour: i64,
    #[serde(default)]
    description: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct RawFlashbackMetadata {
    #[serde(default)]
    uuid: String,
    #[serde(default)]
    name: String,
    #[serde(default, alias = "versionString")]
    version_string: String,
    #[serde(default, alias = "dataVersion")]
    data_version: i64,
    #[serde(default, alias = "protocolVersion")]
    protocol_version: i32,
    #[serde(default, alias = "totalTicks")]
    total_ticks: u64,
    #[serde(default)]
    chunks: OrderedRawChunks,
    /// Flashback itself writes `markers`.
    #[serde(default, alias = "replayMarkers", alias = "markers")]
    replay_markers: BTreeMap<String, RawMarkerEntry>,
    #[serde(default, alias = "modVersions")]
    mod_versions: BTreeMap<String, String>,
}

fn finalize_metadata(
    raw: RawFlashbackMetadata,
    discovered_segments: &[String],
) -> FlashbackMetadata {
    let mut entries = raw.chunks.0;
    if entries.is_empty() && !discovered_segments.is_empty() {
        entries = discovered_segments
            .iter()
            .map(|name| (name.clone(), RawChunkEntry::default()))
            .collect();
    }

    entries.sort_by(
        |(a, _), (b, _)| match (parse_segment_index(a), parse_segment_index(b)) {
            (Some(ia), Some(ib)) => ia.cmp(&ib),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.cmp(b),
        },
    );

    let mut segments = Vec::with_capacity(entries.len());
    let mut cursor = 0u64;
    for (idx, (file_name, entry)) in entries.into_iter().enumerate() {
        segments.push(SegmentInfo {
            file_name,
            index: idx,
            start_tick: cursor,
            duration_ticks: entry.duration,
            force_play_snapshot: entry.force_play_snapshot,
        });
        cursor = cursor.saturating_add(entry.duration);
    }

    let total_ticks = if raw.total_ticks > 0 {
        raw.total_ticks
    } else {
        cursor
    };

    let version_string = if !raw.version_string.is_empty() {
        raw.version_string
    } else if let Some(mc) = raw.mod_versions.get("minecraft") {
        mc.clone()
    } else {
        infer_version_from_data_version(raw.data_version).to_string()
    };

    let protocol_version = if raw.protocol_version > 0 {
        raw.protocol_version
    } else {
        infer_protocol_version(raw.data_version, &version_string)
    };

    let mut markers: Vec<ReplayMarker> = raw
        .replay_markers
        .into_iter()
        .filter_map(|(tick_str, m)| {
            let tick = tick_str.trim().parse::<u64>().ok()?;
            Some(ReplayMarker {
                tick,
                colour: m.colour,
                description: m.description.unwrap_or_default(),
            })
        })
        .collect();
    markers.sort_by_key(|m| m.tick);

    FlashbackMetadata {
        uuid: raw.uuid,
        name: raw.name,
        version_string,
        data_version: raw.data_version,
        protocol_version,
        total_ticks,
        segments,
        markers,
        mod_versions: raw.mod_versions,
    }
}

/// Infer Minecraft protocol version when `metadata.json` omits `protocol_version`.
pub fn infer_protocol_version(data_version: i64, version_string: &str) -> i32 {
    if data_version >= 5000 || version_string.starts_with("26.3") {
        777
    } else if data_version >= 4700 || version_string.starts_with("26.1") {
        775
    } else if data_version == 4189 || version_string.starts_with("1.21.4") {
        769
    } else if data_version == 4082
        || version_string.starts_with("1.21.3")
        || version_string.starts_with("1.21.2")
    {
        768
    } else if data_version == 3955
        || version_string.starts_with("1.21.1")
        || version_string == "1.21"
    {
        767
    } else {
        777
    }
}

fn infer_version_from_data_version(data_version: i64) -> &'static str {
    match data_version {
        5023 => "26.3",
        4788 => "26.1.1",
        4189 => "1.21.4",
        4082 => "1.21.3",
        3955 => "1.21.1",
        _ => "unknown",
    }
}

fn parse_segment_index(name: &str) -> Option<u64> {
    name.strip_prefix('c')
        .and_then(|s| s.strip_suffix(".flashback"))
        .and_then(|n| n.parse::<u64>().ok())
}

fn read_i32_be(data: &[u8], pos: &mut usize) -> Result<i32> {
    if *pos + 4 > data.len() {
        return Err(ReplayError::Format("Unexpected EOF reading i32_be".into()));
    }
    let val = i32::from_be_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos += 4;
    Ok(val)
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<i32> {
    let mut value: u32 = 0;
    let mut shift: u32 = 0;
    loop {
        if *pos >= data.len() {
            return Err(ReplayError::Format("Unexpected EOF reading VarInt".into()));
        }
        let b = data[*pos];
        *pos += 1;
        value |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            return Ok(value as i32);
        }
        shift += 7;
        if shift >= 35 {
            return Err(ReplayError::Format("VarInt exceeds 5 bytes".into()));
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Write;
    use zip::ZipWriter;
    use zip::write::SimpleFileOptions;

    fn write_varint(out: &mut Vec<u8>, value: i32) {
        let mut v = value as u32;
        loop {
            if (v & !0x7Fu32) == 0 {
                out.push(v as u8);
                return;
            }
            out.push(((v & 0x7F) | 0x80) as u8);
            v >>= 7;
        }
    }

    pub(crate) fn build_segment(
        actions: &[&str],
        snap: &[(i32, &[u8])],
        ticks: &[(i32, &[u8])],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&FLASHBACK_MAGIC.to_be_bytes());
        write_varint(&mut out, actions.len() as i32);
        for a in actions {
            write_varint(&mut out, a.len() as i32);
            out.extend_from_slice(a.as_bytes());
        }
        let mut snap_buf = Vec::new();
        for (id, payload) in snap {
            write_varint(&mut snap_buf, *id);
            snap_buf.extend_from_slice(&(payload.len() as i32).to_be_bytes());
            snap_buf.extend_from_slice(payload);
        }
        out.extend_from_slice(&(snap_buf.len() as i32).to_be_bytes());
        out.extend_from_slice(&snap_buf);
        for (id, payload) in ticks {
            write_varint(&mut out, *id);
            out.extend_from_slice(&(payload.len() as i32).to_be_bytes());
            out.extend_from_slice(payload);
        }
        out
    }

    fn build_bucket(packets: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for p in packets {
            out.extend_from_slice(&(p.len() as u32).to_be_bytes());
            out.extend_from_slice(p);
        }
        out
    }

    #[test]
    fn markers_are_read_the_way_flashback_writes_them() {
        let raw: RawFlashbackMetadata = serde_json::from_str(
            r#"{"uuid":"a","total_ticks":100,"markers":{
                "40":{"colour":16711680,"position":{"position":[1,2,3],"dimension":"minecraft:overworld"},"description":"Roof"},
                "7":{"colour":255},"9":{"colour":1,"description":null}}}"#,
        )
        .unwrap();
        let markers = finalize_metadata(raw, &[]).markers;
        let found: Vec<_> = markers
            .iter()
            .map(|marker| (marker.tick, marker.colour, marker.description.as_str()))
            .collect();
        assert_eq!(found, [(7, 255, ""), (9, 1, ""), (40, 0xFF0000, "Roof")]);
    }

    #[test]
    fn parses_snake_and_camel_metadata_and_reads_zip_and_dir_buckets() {
        let tmp = std::env::temp_dir().join(format!("stage_replay_arch_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("unpacked/level_chunk_caches")).unwrap();

        let meta_camel = r#"{
            "uuid": "test-uuid",
            "name": "Camel Clip",
            "versionString": "1.21.4",
            "dataVersion": 4189,
            "protocolVersion": 769,
            "totalTicks": 250,
            "chunks": {
                "c1.flashback": { "duration": 150, "forcePlaySnapshot": true },
                "c0.flashback": { "duration": 100, "forcePlaySnapshot": false }
            },
            "replayMarkers": {
                "120": { "colour": 12345, "description": "mid" }
            }
        }"#;
        let seg0 = build_segment(
            &[
                "flashback:action/level_chunk_cached",
                "flashback:action/next_tick",
            ],
            &[(0, &[0x00])],
            &[(1, &[])],
        );
        let seg1 = build_segment(&["flashback:action/next_tick"], &[], &[(0, &[])]);
        let b0 = build_bucket(&[b"pkt_zero", b"pkt_one"]);
        let b1 = build_bucket(&[b"pkt_ten_thousand"]);

        // Write unpacked folder
        let dir = tmp.join("unpacked");
        std::fs::write(dir.join("metadata.json"), meta_camel).unwrap();
        std::fs::write(dir.join("c0.flashback"), &seg0).unwrap();
        std::fs::write(dir.join("c1.flashback"), &seg1).unwrap();
        std::fs::write(dir.join("level_chunk_caches/0"), &b0).unwrap();
        std::fs::write(dir.join("level_chunk_caches/1"), &b1).unwrap();

        let dir_arch = FlashbackArchive::open(&dir).unwrap();
        assert!(!dir_arch.is_zip());
        assert_eq!(dir_arch.metadata().version_string, "1.21.4");
        assert_eq!(dir_arch.metadata().protocol_version, 769);
        assert_eq!(dir_arch.segments().len(), 2);
        assert_eq!(dir_arch.segments()[0].file_name, "c0.flashback");
        assert_eq!(dir_arch.segments()[0].start_tick, 0);
        assert_eq!(dir_arch.segments()[1].file_name, "c1.flashback");
        assert_eq!(dir_arch.segments()[1].start_tick, 100);
        assert_eq!(dir_arch.segment_index_for_tick(0), Some(0));
        assert_eq!(dir_arch.segment_index_for_tick(99), Some(0));
        assert_eq!(dir_arch.segment_index_for_tick(100), Some(1));
        assert_eq!(dir_arch.read_cached_chunk_packet(0).unwrap(), b"pkt_zero");
        assert_eq!(dir_arch.read_cached_chunk_packet(1).unwrap(), b"pkt_one");
        assert_eq!(
            dir_arch.read_cached_chunk_packet(10_000).unwrap(),
            b"pkt_ten_thousand"
        );
        assert_eq!(dir_arch.cache_stats().indexed_disk_buckets, 2);

        // Write deflated zip with snake_case metadata
        let zip_path = tmp.join("snake.zip");
        let meta_snake = r#"{
            "uuid": "snake-uuid",
            "name": "Snake Clip",
            "version_string": "26.3",
            "data_version": 5023,
            "protocol_version": 777,
            "total_ticks": 100,
            "chunks": { "c0.flashback": { "duration": 100 } }
        }"#;
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            zw.start_file("metadata.json", opts).unwrap();
            zw.write_all(meta_snake.as_bytes()).unwrap();
            zw.start_file("c0.flashback", opts).unwrap();
            zw.write_all(&seg0).unwrap();
            zw.start_file("level_chunk_caches/0", opts).unwrap();
            zw.write_all(&b0).unwrap();
            zw.finish().unwrap();
        }
        let zip_arch = FlashbackArchive::open(&zip_path).unwrap();
        assert!(zip_arch.is_zip());
        assert_eq!(zip_arch.metadata().protocol_version, 777);
        assert_eq!(zip_arch.read_cached_chunk_packet(1).unwrap(), b"pkt_one");
        let parsed = zip_arch.load_segment(0).unwrap();
        assert_eq!(parsed.snapshot_actions.len(), 1);
        assert_eq!(parsed.tick_actions.len(), 1);
        assert_eq!(
            parsed.action_name(parsed.snapshot_actions[0]),
            Some("flashback:action/level_chunk_cached")
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
