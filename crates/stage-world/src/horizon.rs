//! Stream saved terrain outside the decoded chunk store in bounded region batches.
use crate::{
    anvil::{ChunkKey, ChunkLocation, RegionFiles, SavedChunk, SavedWorld, StateIds, distance},
    budget::{detail_distance, rescaled},
    manager::WorldMeshUpdates,
    mesher::{ChunkMeshUpload, MeshKind, TerrainVertex},
    saved_terrain::SavedTerrain,
    store::WorldStore,
};
use bytemuck::{Pod, Zeroable};
use crossbeam_channel::{Receiver, bounded};
use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};
use hashbrown::{HashMap, HashSet};
use rayon::prelude::*;
use stage_assets::{BLOCK_FLAG_LOD, BLOCK_FLAG_WATER, BlockRegistryVisuals, FaceDir, TILE_WHITE};
use std::{
    fs::File,
    hash::{DefaultHasher, Hash, Hasher},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

fn hash(value: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}
pub(crate) fn cache_id(version: &str) -> u64 {
    hash((
        "stage-columns-v2",
        stage_assets::builtin_blockstates_tsv(version),
    ))
}
fn cache_dir() -> Option<PathBuf> {
    let env = |k| std::env::var_os(k).map(PathBuf::from);
    env("STAGE_TERRAIN_CACHE").or_else(|| {
        env("LOCALAPPDATA")
            .or_else(|| env("XDG_CACHE_HOME"))
            .or_else(|| env("HOME").map(|p| p.join(".cache")))
            .map(|p| p.join("Stage/terrain"))
    })
}

// One surface probe per 2x2 footprint and 128 four-block occupancy slices.
// Empty columns use zero state IDs. Heights are exclusive.
#[repr(C)]
#[derive(Default, Copy, Clone, Pod, Zeroable)]
struct Column {
    bits: u128,
    solid: u32,
    water: u32,
    top: i16,
    level: i16,
    /// Bits `0..8` = solid `(block | sky << 4)`, bits `8..16` = water `(block | sky << 4)`.
    light: u32,
}
impl Column {
    fn sample(c: &SavedChunk, r: &BlockRegistryVisuals, x: usize, z: usize) -> Self {
        let mut s = Self::default();
        let (low, high) = c.non_air_bounds;
        for y in (low..high).rev() {
            let id = c.get_block(x, y, z);
            let v = r.get(id);
            if v.is_air() {
                continue;
            }
            if v.is_water() {
                if s.water == 0 {
                    s.water = id;
                    s.level = (y + 1) as i16;
                    let (b, l) = c.get_light(x, y + 1, z);
                    s.light = (s.light & 0xff) | ((u32::from(b) | (u32::from(l) << 4)) << 8);
                }
                continue;
            }
            s.solid = id;
            s.top = (y + 1) as i16;
            let (b, l) = c.get_light(x, y + 1, z);
            s.light = (s.light & !0xff) | u32::from(b) | (u32::from(l) << 4);
            for yy in (low.max(-128)..=y.min(383)).rev().step_by(4) {
                let v = r.get(c.get_block(x, yy, z));
                if !v.is_air() && !v.is_water() {
                    s.bits |= 1u128 << ((yy + 128) / 4)
                }
            }
            break;
        }
        s
    }
    fn merge(&mut self, s: Self) {
        self.bits |= s.bits;
        if s.solid != 0 && (self.solid == 0 || s.top > self.top) {
            self.solid = s.solid;
            self.top = s.top;
            self.light = (self.light & !0xff) | (s.light & 0xff);
        }
        if s.water != 0 && (self.water == 0 || s.level > self.level) {
            self.water = s.water;
            self.level = s.level;
            self.light = (self.light & 0xff) | (s.light & !0xff);
        }
    }
}

fn read_cache(path: &Path, key: u64, n: usize) -> Option<Vec<Column>> {
    let mut f = File::open(path).ok()?;
    let mut header = [0; 8];
    f.read_exact(&mut header).ok()?;
    if u64::from_le_bytes(header) != key {
        return None;
    }
    let mut data = vec![Column::default(); n];
    let mut decoder = ZlibDecoder::new(f.take(4 << 20));
    decoder
        .read_exact(bytemuck::cast_slice_mut(&mut data))
        .ok()?;
    (decoder.read(&mut [0]).ok()? == 0).then_some(data)
}
fn write_cache(path: &Path, key: u64, data: &[Column]) -> std::io::Result<()> {
    let dir = path.parent().unwrap();
    std::fs::create_dir_all(dir)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    tmp.write_all(&key.to_le_bytes())?;
    let mut out = ZlibEncoder::new(&mut tmp, Compression::fast());
    out.write_all(bytemuck::cast_slice(data))?;
    out.finish()?;
    tmp.persist(path)?;
    Ok(())
}

struct Source {
    world: Arc<SavedWorld>,
    states: Arc<StateIds>,
    registry: Arc<BlockRegistryVisuals>,
    pool: Arc<rayon::ThreadPool>,
    cache_id: u64,
}
impl Source {
    fn columns(
        &self,
        locs: &[ChunkLocation],
        file: &Path,
        header: &[u8],
        cache: Option<&Path>,
    ) -> (Vec<Column>, bool, HashSet<ChunkKey>) {
        let stamp = || {
            let m = file.metadata().ok()?;
            Some(hash((m.len(), m.modified().ok()?, header)))
        };
        let before = stamp();
        if let (Some(path), Some(key)) = (cache, before)
            && let Some(data) = read_cache(path, key, locs.len() * 64)
        {
            return (data, true, HashSet::new());
        }
        // Read a normal region once. Large/custom files retain the seek-based path.
        let bytes = file
            .metadata()
            .ok()
            .filter(|m| m.len() <= 32 << 20)
            .and_then(|_| {
                let mut bytes = Vec::new();
                File::open(file)
                    .ok()?
                    .take(32 << 20)
                    .read_to_end(&mut bytes)
                    .ok()?;
                Some(bytes)
            });
        let mut data = vec![Column::default(); locs.len() * 64];
        let failures = self.pool.install(|| {
            data.par_chunks_mut(64)
                .zip(locs)
                .map_init(RegionFiles::default, |files, (out, &loc)| {
                    let chunk = if let Some(bytes) = &bytes {
                        self.world.read_from(
                            loc,
                            &self.states,
                            file,
                            &mut std::io::Cursor::new(bytes),
                        )
                    } else {
                        self.world.read(loc, &self.states, files)
                    };
                    match chunk {
                        Ok(c) => {
                            for (i, s) in out.iter_mut().enumerate() {
                                *s = Column::sample(
                                    &c,
                                    &self.registry,
                                    (i % 8) * 2 + 1,
                                    (i / 8) * 2 + 1,
                                )
                            }
                            None
                        }
                        Err(e) => {
                            tracing::warn!("terrain {:?}: {e}", loc.key);
                            Some(loc.key)
                        }
                    }
                })
                .flatten()
                .collect::<Vec<_>>()
        });
        if failures.is_empty()
            && let (Some(path), Some(key)) = (cache, before)
            && stamp() == before
            && let Err(e) = write_cache(path, key, &data)
        {
            tracing::debug!("terrain cache: {e}")
        }
        (data, false, failures.into_iter().collect())
    }
}

const KIND: MeshKind = MeshKind::Lod(16);
// Reserve upload IDs outside Minecraft's +/-1,875,000 chunk world border.
// Geometry and culling bounds remain in actual world space.
const REGION_IDS: i32 = 8_000_000;
fn upload_id((x, z): ChunkKey) -> ChunkKey {
    (REGION_IDS + x, z)
}
fn step(d: u32) -> usize {
    match d {
        0..=32 => 2,
        33..=64 => 4,
        65..=128 => 8,
        129..=256 => 16,
        _ => 32 << ((d - 1).ilog2() - 8).min(4),
    }
}

struct Surface<'a> {
    mesh: &'a mut ChunkMeshUpload,
    registry: &'a BlockRegistryVisuals,
}
impl Surface<'_> {
    fn face(&mut self, c: Column, dir: FaceDir, water: bool, points: [[f32; 3]; 4]) {
        let state = if water { c.water } else { c.solid };
        let v = self.registry.get(state);
        let flags = BLOCK_FLAG_LOD | if water { BLOCK_FLAG_WATER } else { 0 };
        let light = if water {
            (c.light >> 8) & 0xff
        } else {
            c.light & 0xff
        };
        let top_face = dir == FaceDir::Up;
        let emissive = if !water && top_face { v.emissive } else { 0 };
        let emitter = if emissive > 0 {
            self.registry.light_source(state)
        } else {
            stage_types::SceneLight::Other
        };
        let ao = match dir {
            FaceDir::Up => 255,
            FaceDir::Down => 180,
            _ => 220,
        };
        let tint = TerrainVertex::pack_tint_emissive(
            [v.lod_color[0], v.lod_color[1], v.lod_color[2]],
            emissive,
        );
        let block_light = ((light & 15) as u8).max(emissive >> 4);
        let nl = TerrainVertex::with_light_sources(
            TerrainVertex::pack_normal_ao_light(
                dir as u8,
                ao,
                block_light,
                (light >> 4) as u8,
                flags,
            ),
            emitter,
            emitter,
        );
        let verts = points.map(|pos| TerrainVertex {
            pos,
            normal_ao_light: nl,
            uv_tile: [0., 0., TILE_WHITE as f32],
            tint_emissive: tint,
        });
        let buffer = if water {
            &mut self.mesh.translucent
        } else {
            &mut self.mesh.opaque
        };
        buffer.push_quad(verts, false)
    }
    fn cell(&mut self, c: Column, x: f32, z: f32, size: usize, neighbors: [Column; 4]) {
        let a = x + size as f32;
        let b = z + size as f32;
        let plane = |y| [[x, y, z], [x, y, b], [a, y, b], [a, y, z]];
        if c.water != 0 && (c.solid == 0 || c.level > c.top) {
            self.face(c, FaceDir::Up, true, plane(c.level as f32 - 0.12))
        }
        if c.solid == 0 {
            return;
        }
        let top = c.top as f32;
        self.face(c, FaceDir::Up, false, plane(top));
        let edges = [
            (FaceDir::East, a, b, a, z),
            (FaceDir::West, x, z, x, b),
            (FaceDir::South, x, b, a, b),
            (FaceDir::North, a, z, x, z),
        ];
        if matches!(size, 8 | 16) && (-128.0..=384.0).contains(&top) && c.bits != 0 {
            let group = size / 4;
            let mask = |s: Column| {
                let mut bits = s.bits;
                let mut result = 0u64;
                while bits != 0 {
                    let i = bits.trailing_zeros() as usize / group;
                    result |= 1u64 << i;
                    bits &= bits - 1
                }
                result
            };
            let bits = mask(c);
            let height = |i: u32| (-128.0 + i as f32 * size as f32).min(top);
            let mut bottoms = bits & !(bits << 1);
            while bottoms != 0 {
                let i = bottoms.trailing_zeros();
                bottoms &= bottoms - 1;
                let mut p = plane(height(i));
                p.reverse();
                self.face(c, FaceDir::Down, false, p);
            }
            let mut tops = bits & !(bits >> 1);
            tops &= !(1u64 << (63 - bits.leading_zeros()));
            while tops != 0 {
                let i = tops.trailing_zeros();
                tops &= tops - 1;
                self.face(c, FaceDir::Up, false, plane(height(i + 1)))
            }
            for ((dir, x0, z0, x1, z1), n) in edges.into_iter().zip(neighbors) {
                let wall = |lo, hi| [[x0, lo, z0], [x1, lo, z1], [x1, hi, z1], [x0, hi, z0]];
                let mut exposed = bits & !mask(n);
                while exposed != 0 {
                    let start = exposed.trailing_zeros();
                    let end = start + (exposed >> start).trailing_ones();
                    exposed &= u64::MAX.checked_shl(end).unwrap_or(0);
                    self.face(c, dir, false, wall(height(start), height(end)));
                }
                if n.solid != 0 && n.top < c.top && n.top > -128 {
                    let i = (i32::from(n.top) + 127) as u32 / size as u32;
                    if bits & mask(n) & (1u64 << i) != 0 {
                        self.face(c, dir, false, wall(n.top as f32, height(i + 1)))
                    }
                }
            }
            return;
        }
        for ((dir, x0, z0, x1, z1), n) in edges.into_iter().zip(neighbors) {
            let low = if n.solid == 0 { -128.0 } else { n.top as f32 };
            if low < top {
                self.face(
                    c,
                    dir,
                    false,
                    [[x0, low, z0], [x1, low, z1], [x1, top, z1], [x0, top, z0]],
                )
            }
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Meta {
    signature: u64,
    count: usize,
    bytes: usize,
    vertices: usize,
    indices: usize,
    hit: bool,
    failed: usize,
    level: u8,
}
/// Camera chunk, inner radius, outer radius and detail level of the budget.
type View = (ChunkKey, u32, u32, u8);
struct Tile {
    key: ChunkKey,
    meta: Meta,
    mesh: Option<ChunkMeshUpload>,
}
impl Source {
    fn tile(
        &self,
        key: ChunkKey,
        path: &Path,
        view: View,
        skip: &HashSet<ChunkKey>,
        old: Option<Meta>,
        external: bool,
    ) -> std::io::Result<Option<Tile>> {
        let mut header = [0; 8192];
        let mut region = File::open(path)?;
        // Minecraft can leave zero-byte placeholders for regions with no generated chunks.
        if region.metadata()?.len() == 0 {
            return Ok(None);
        }
        region.read_exact(&mut header)?;
        let (center, inner, radius, level) = view;
        let mut locs = Vec::new();
        let mut sizes = Vec::new();
        for (i, w) in header[..4096].as_chunks::<4>().0.iter().enumerate() {
            let sector = u32::from_be_bytes(*w) >> 8;
            if sector < 2 || w[3] == 0 {
                continue;
            }
            let k = (key.0 * 32 + i as i32 % 32, key.1 * 32 + i as i32 / 32);
            let d = distance(k, center);
            locs.push(ChunkLocation {
                key: k,
                sector,
                sectors: w[3],
            });
            sizes.push(if d > inner && d <= radius && !skip.contains(&k) {
                step(detail_distance(d, level))
            } else {
                0
            });
        }
        let count = sizes.iter().filter(|&&s| s != 0).count();
        if count == 0 {
            return Ok(None);
        }
        let signature = hash((&sizes, header.as_slice(), path.metadata()?.modified().ok()));
        if !external
            && let Some(meta) = old
            && meta.signature == signature
            && meta.failed == 0
        {
            return Ok(Some(Tile {
                key,
                // The same cells are current at the new level too.
                meta: Meta { level, ..meta },
                mesh: None,
            }));
        }
        let cache = cache_dir()
            .filter(|_| !external)
            .map(|p| p.join(format!("{:016x}", hash((path, self.cache_id)))));
        let (cols, hit, errors) = self.columns(&locs, path, &header, cache.as_deref());
        let failed = locs
            .iter()
            .zip(&sizes)
            .filter(|(l, s)| **s != 0 && errors.contains(&l.key))
            .count();
        let (cx, cz) = upload_id(key);
        let mut mesh = ChunkMeshUpload::empty(cx, cz, KIND, -128., 384.);
        let x = (key.0 * 512) as f32;
        let z = (key.1 * 512) as f32;
        mesh.aabb_min = [x, -128., z];
        mesh.aabb_max = [x + 512., 384., z + 512.];
        let mut surface = Surface {
            mesh: &mut mesh,
            registry: &self.registry,
        };
        // Never extend a coarse cell over an ungenerated chunk or replay override.
        for level in (5..=9).rev() {
            let size = 1 << level;
            let span = size / 16;
            let mut counts = [0usize; 1024];
            let group = |k: ChunkKey| {
                k.0.rem_euclid(32) as usize / span + 32 * (k.1.rem_euclid(32) as usize / span)
            };
            for (l, &s) in locs.iter().zip(&sizes) {
                if s == size {
                    counts[group(l.key)] += 1
                }
            }
            for (l, s) in locs.iter().zip(&mut sizes) {
                if *s == size && counts[group(l.key)] < span * span {
                    *s /= 2
                }
            }
        }
        for size in [2, 4, 8, 16, 32, 64, 128, 256, 512] {
            if !sizes.contains(&size) {
                continue;
            }
            let width = 512 / size + 2;
            let mut grid = vec![Column::default(); width * width];
            for ((loc, &s), samples) in locs.iter().zip(&sizes).zip(cols.as_chunks::<64>().0) {
                if s != size {
                    continue;
                }
                let bx = loc.key.0.rem_euclid(32) as usize * 16;
                let bz = loc.key.1.rem_euclid(32) as usize * 16;
                for (i, &sample) in samples.iter().enumerate() {
                    let ix = (bx + i % 8 * 2) / size + 1;
                    let iz = (bz + i / 8 * 2) / size + 1;
                    grid[iz * width + ix].merge(sample);
                }
            }
            for j in 1..width - 1 {
                for i in 1..width - 1 {
                    let idx = j * width + i;
                    let c = grid[idx];
                    if c.solid == 0 && c.water == 0 {
                        continue;
                    }
                    surface.cell(
                        c,
                        x + ((i - 1) * size) as f32,
                        z + ((j - 1) * size) as f32,
                        size,
                        [
                            grid[idx + 1],
                            grid[idx - 1],
                            grid[idx + width],
                            grid[idx - width],
                        ],
                    );
                }
            }
        }
        let meta = Meta {
            signature,
            count: count - failed,
            failed,
            hit,
            bytes: mesh.estimated_gpu_bytes(),
            vertices: mesh.total_vertices(),
            indices: mesh.total_indices(),
            level,
        };
        Ok(Some(Tile {
            key,
            meta,
            mesh: Some(mesh),
        }))
    }
}

#[derive(Default)]
pub(crate) struct Horizon {
    view: Option<View>,
    pending: Option<Receiver<Tile>>,
    resident: HashMap<ChunkKey, Meta>,
    seen: HashSet<ChunkKey>,
    pub count: usize,
    pub failed: usize,
    pub bytes: usize,
    pub vertices: usize,
    pub indices: usize,
}
impl Horizon {
    pub fn active(&self) -> bool {
        self.pending.is_some()
    }
    /// Size of the resident regions once they are rebuilt at `level`.
    pub fn projected_bytes(&self, level: u8) -> usize {
        self.resident
            .values()
            .map(|m| rescaled(m.bytes, m.level, level))
            .sum()
    }
    /// Loads a region again that the GPU lost. Returns false for ordinary chunk keys.
    pub fn forget(&mut self, (cx, cz): ChunkKey) -> bool {
        if cx < REGION_IDS / 2 {
            return false;
        }
        if let Some(meta) = self.resident.get_mut(&(cx - REGION_IDS, cz)) {
            meta.signature = 0;
            self.view = None;
        }
        true
    }
    pub fn hits(&self) -> usize {
        self.resident.values().filter(|m| m.hit).count()
    }
    pub fn invalidate(&mut self) {
        self.view = None;
        self.pending = None;
        for m in self.resident.values_mut() {
            m.signature = 0
        }
    }
    pub fn start(
        &mut self,
        view: View,
        saved: &SavedTerrain,
        store: &WorldStore,
        registry: Arc<BlockRegistryVisuals>,
        pool: Arc<rayon::ThreadPool>,
    ) {
        if self.view == Some(view) {
            return;
        }
        if self.pending.is_some()
            && self.view.is_some_and(|v| {
                v.1 == view.1 && v.2 == view.2 && v.3 == view.3 && distance(v.0, view.0) < 4
            })
        {
            return;
        }
        self.view = Some(view);
        self.seen.clear();
        let classification = hash(
            (0..registry.len())
                .map(|i| {
                    let v = registry.get(i as u32);
                    (v.is_air(), v.is_water())
                })
                .collect::<Vec<_>>(),
        );
        let source = Source {
            world: saved.world.clone(),
            states: saved.states.clone(),
            registry,
            pool,
            cache_id: hash((saved.cache_id, classification)),
        };
        let skip = store.replay_coords();
        let old = self.resident.clone();
        let (tx, rx) = bounded(2);
        self.pending = Some(rx);
        std::thread::spawn(move || {
            let (center, inner, radius, _) = view;
            if inner >= radius {
                return;
            }
            let mut regions = Vec::new();
            for (&k, p) in &source.world.regions {
                if k.0.unsigned_abs() > 60000 || k.1.unsigned_abs() > 60000 {
                    continue;
                }
                let x = k.0 * 32;
                let z = k.1 * 32;
                let d = distance(
                    center,
                    (center.0.clamp(x, x + 31), center.1.clamp(z, z + 31)),
                );
                if d <= radius && d.saturating_add(31) > inner {
                    regions.push((d, k, p))
                }
            }
            regions.sort_unstable_by_key(|r| r.0);
            let mut external = HashSet::new();
            if let Some(dir) = regions.first().and_then(|r| r.2.parent())
                && let Ok(entries) = dir.read_dir()
            {
                for f in entries.flatten() {
                    let name = f.file_name();
                    let Some(name) = name.to_str() else { continue };
                    if let Some((x, z)) = name
                        .strip_prefix("c.")
                        .and_then(|s| s.strip_suffix(".mcc"))
                        .and_then(|s| s.split_once('.'))
                        && let (Ok(x), Ok(z)) = (x.parse::<i32>(), z.parse::<i32>())
                    {
                        external.insert((x.div_euclid(32), z.div_euclid(32)));
                    }
                }
            }
            // Bound outstanding region buffers and keep blocking sends off Rayon workers.
            for batch in regions.chunks(4) {
                let tiles = source.pool.install(|| {
                    batch
                        .par_iter()
                        .filter_map(|&(_, key, path)| {
                            let tile = match source.tile(
                                key,
                                path,
                                view,
                                &skip,
                                old.get(&key).copied(),
                                external.contains(&key),
                            ) {
                                Ok(Some(t)) => t,
                                Ok(None) => return None,
                                Err(e) => {
                                    tracing::warn!("region {key:?}: {e}");
                                    Tile {
                                        key,
                                        mesh: None,
                                        meta: Meta {
                                            failed: 1,
                                            ..Default::default()
                                        },
                                    }
                                }
                            };
                            Some(tile)
                        })
                        .collect::<Vec<_>>()
                });
                for tile in tiles {
                    if tx.send(tile).is_err() {
                        return;
                    }
                }
            }
        });
    }
    pub fn drain(&mut self, out: &mut WorldMeshUpdates, sync: bool) {
        while let Some(rx) = &self.pending {
            let next = if sync {
                rx.recv().ok()
            } else {
                match rx.try_recv() {
                    Ok(t) => Some(t),
                    Err(crossbeam_channel::TryRecvError::Empty) => return,
                    Err(_) => None,
                }
            };
            if let Some(t) = next {
                self.seen.insert(t.key);
                let old = self.resident.insert(t.key, t.meta).unwrap_or_default();
                self.count = self.count - old.count + t.meta.count;
                self.failed = self.failed - old.failed + t.meta.failed;
                self.vertices = self.vertices - old.vertices + t.meta.vertices;
                self.indices = self.indices - old.indices + t.meta.indices;
                self.bytes = self.bytes - old.bytes + t.meta.bytes;
                if t.meta.failed > 0 && t.mesh.is_none() {
                    let (x, z) = upload_id(t.key);
                    out.removals.push((x, z, KIND));
                }
                if let Some(m) = t.mesh {
                    if m.total_indices() == 0 {
                        out.removals.push((m.cx, m.cz, KIND));
                    } else {
                        out.uploads.push(m)
                    }
                }
            } else {
                self.pending = None;
                self.resident.retain(|&key, _| {
                    if self.seen.contains(&key) {
                        true
                    } else {
                        let (x, z) = upload_id(key);
                        out.removals.push((x, z, KIND));
                        false
                    }
                });
                self.count = 0;
                self.failed = 0;
                self.bytes = 0;
                self.vertices = 0;
                self.indices = 0;
                for m in self.resident.values() {
                    self.count += m.count;
                    self.failed += m.failed;
                    self.bytes += m.bytes;
                    self.vertices += m.vertices;
                    self.indices += m.indices
                }
            }
            if !sync {
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_rejects_stale_truncated_and_corrupt_data() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("region");
        let data = [Column {
            solid: 7,
            bits: 1 << 120,
            top: 356,
            ..Default::default()
        }];
        write_cache(&p, 17, &data).unwrap();
        assert_eq!(read_cache(&p, 17, 1).unwrap()[0].bits, 1 << 120);
        assert!(read_cache(&p, 18, 1).is_none());
        assert!(read_cache(&p, 17, 2).is_none());
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[10] ^= 255;
        std::fs::write(&p, bytes).unwrap();
        assert!(read_cache(&p, 17, 1).is_none());
        write_cache(&p, 18, &data).unwrap();
        assert_eq!(read_cache(&p, 18, 1).unwrap()[0].solid, 7);
    }
    #[test]
    fn tier_boundaries() {
        assert_eq!(
            [18, 33, 65, 129, 257, 513, 4097].map(step),
            [2, 4, 8, 16, 32, 64, 512]
        );
    }
    #[test]
    fn separated_voxels_preserve_air_gap() {
        let registry = crate::tests::synthetic_registry();
        let mut mesh = ChunkMeshUpload::empty(0, 0, KIND, -128., 384.);
        Surface {
            mesh: &mut mesh,
            registry: &registry,
        }
        .cell(
            Column {
                solid: 1,
                top: 32,
                bits: (1 << 32) | (1 << 39),
                ..Default::default()
            },
            0.,
            0.,
            8,
            [Column::default(); 4],
        );
        assert_eq!(mesh.total_vertices(), 48);
    }
}
