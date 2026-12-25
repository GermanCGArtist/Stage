//! High-FPS GPU Chunk Arena with paged per-layer mega-buffers (sub-allocated with coalescing
//! free-lists), persistent zero-allocation scratch buffers for 4,500+ chunk worlds, VRAM budget
//! tracking, and 6-plane frustum culling.

use glam::Vec3;
use hashbrown::HashMap;
use wgpu::util::DeviceExt;

use crate::types::{
    ChunkMeshUpload, Frustum, MeshBufferData, MeshKind, RendererStats, TerrainVertex,
};

/// Sentinel `page_id` used for standalone non-pooled buffers (e.g. hardware RT `BLAS_INPUT` opaque meshes).
pub const STANDALONE_PAGE_ID: u32 = u32::MAX;

/// Default vertices per mega-buffer page (256K verts ≈ 8–12 MB per page depending on vertex stride).
const DEFAULT_PAGE_VERTICES: u32 = 262_144;
/// Default indices per mega-buffer page (384K indices ≈ 1.5 MB per page).
const DEFAULT_PAGE_INDICES: u32 = 393_216;

/// Render pass layer owning an independent paged mega-buffer pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MeshLayer {
    Opaque,
    Cutout,
    Translucent,
}

impl MeshLayer {
    #[inline]
    fn idx(self) -> usize {
        match self {
            Self::Opaque => 0,
            Self::Cutout => 1,
            Self::Translucent => 2,
        }
    }

    #[inline]
    fn label(self) -> &'static str {
        match self {
            Self::Opaque => "op",
            Self::Cutout => "cut",
            Self::Translucent => "tr",
        }
    }
}

/// Pure-Rust coalescing free-list sub-allocator over `[0, capacity)`.
#[derive(Debug, Clone)]
pub struct RangeAllocator {
    capacity: u32,
    used: u32,
    /// Sorted, non-overlapping, non-adjacent free intervals `(start, len)`.
    free: Vec<(u32, u32)>,
}

impl RangeAllocator {
    pub fn new(capacity: u32) -> Self {
        Self {
            capacity,
            used: 0,
            free: if capacity > 0 {
                vec![(0, capacity)]
            } else {
                Vec::new()
            },
        }
    }

    #[inline]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    #[inline]
    pub fn used(&self) -> u32 {
        self.used
    }

    /// Allocates a contiguous slice of `len` elements, returning its `start` offset.
    /// Returns `None` if no free span fits `len`.
    pub fn alloc(&mut self, len: u32) -> Option<u32> {
        if len == 0 {
            return Some(0);
        }
        // First-fit scan (fast for small free lists).
        let pos = self.free.iter().position(|&(_, flen)| flen >= len)?;
        let (start, flen) = self.free[pos];
        if flen == len {
            self.free.remove(pos);
        } else {
            self.free[pos] = (start + len, flen - len);
        }
        self.used += len;
        Some(start)
    }

    /// Frees `[start, start + len)` and coalesces with adjacent free intervals.
    pub fn free(&mut self, start: u32, len: u32) {
        if len == 0 {
            return;
        }
        self.used = self.used.saturating_sub(len);
        let end = start + len;
        let insert_at = self.free.partition_point(|&(s, _)| s < start);
        self.free.insert(insert_at, (start, len));

        // Merge with next interval if adjacent.
        if insert_at + 1 < self.free.len() {
            let (ns, nlen) = self.free[insert_at + 1];
            if end >= ns {
                let merged_end = end.max(ns + nlen);
                self.free[insert_at].1 = merged_end - self.free[insert_at].0;
                self.free.remove(insert_at + 1);
            }
        }
        // Merge with previous interval if adjacent.
        if insert_at > 0 {
            let (ps, plen) = self.free[insert_at - 1];
            let (cs, clen) = self.free[insert_at];
            if ps + plen >= cs {
                let merged_end = (ps + plen).max(cs + clen);
                self.free[insert_at - 1].1 = merged_end - ps;
                self.free.remove(insert_at);
            }
        }
    }

    /// Number of disjoint free spans (1 when completely empty or contiguous).
    pub fn free_span_count(&self) -> usize {
        self.free.len()
    }
}

struct MegaPage {
    id: u32,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    v_alloc: RangeAllocator,
    i_alloc: RangeAllocator,
}

struct PendingPageWrite {
    buffer: wgpu::Buffer,
    offset_bytes: u64,
    data: Vec<u8>,
}

struct MegaBufferPool {
    next_page_id: u32,
    pages_by_layer: [Vec<MegaPage>; 3],
    pending_writes: Vec<PendingPageWrite>,
}

impl MegaBufferPool {
    fn new() -> Self {
        Self {
            next_page_id: 0,
            pages_by_layer: [Vec::new(), Vec::new(), Vec::new()],
            pending_writes: Vec::new(),
        }
    }

    fn alloc_slice(
        &mut self,
        device: &wgpu::Device,
        layer: MeshLayer,
        data: &MeshBufferData,
    ) -> Option<GpuMeshSlice> {
        if data.is_empty() {
            return None;
        }
        let v_count = data.vertices.len() as u32;
        let i_count = data.indices.len() as u32;
        let v_stride = std::mem::size_of::<TerrainVertex>() as u64;
        let i_stride = std::mem::size_of::<u32>() as u64;

        let pages = &mut self.pages_by_layer[layer.idx()];
        let mut chosen = None;
        for (pi, page) in pages.iter_mut().enumerate() {
            if let Some(first_v) = page.v_alloc.alloc(v_count) {
                if let Some(first_i) = page.i_alloc.alloc(i_count) {
                    chosen = Some((pi, first_v, first_i));
                    break;
                }
                page.v_alloc.free(first_v, v_count);
            }
        }

        let (page_idx, first_vertex, first_index) = match chosen {
            Some(c) => c,
            None => {
                let page_v_cap = DEFAULT_PAGE_VERTICES.max(v_count.next_power_of_two());
                let page_i_cap = DEFAULT_PAGE_INDICES.max(i_count.next_power_of_two());
                let page_id = self.next_page_id;
                self.next_page_id = self.next_page_id.wrapping_add(1);
                if self.next_page_id == STANDALONE_PAGE_ID {
                    self.next_page_id = 0;
                }
                let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("mega_{}_p{}_vb", layer.label(), page_id)),
                    size: page_v_cap as u64 * v_stride,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("mega_{}_p{}_ib", layer.label(), page_id)),
                    size: page_i_cap as u64 * i_stride,
                    usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut v_alloc = RangeAllocator::new(page_v_cap);
                let mut i_alloc = RangeAllocator::new(page_i_cap);
                let first_v = v_alloc.alloc(v_count).expect("fresh page fits vertices");
                let first_i = i_alloc.alloc(i_count).expect("fresh page fits indices");
                pages.push(MegaPage {
                    id: page_id,
                    vertex_buffer,
                    index_buffer,
                    v_alloc,
                    i_alloc,
                });
                (pages.len() - 1, first_v, first_i)
            }
        };

        let page = &pages[page_idx];
        let v_bytes = bytemuck::cast_slice(&data.vertices);
        let i_bytes = bytemuck::cast_slice(&data.indices);

        self.pending_writes.push(PendingPageWrite {
            buffer: page.vertex_buffer.clone(),
            offset_bytes: first_vertex as u64 * v_stride,
            data: v_bytes.to_vec(),
        });
        self.pending_writes.push(PendingPageWrite {
            buffer: page.index_buffer.clone(),
            offset_bytes: first_index as u64 * i_stride,
            data: i_bytes.to_vec(),
        });

        Some(GpuMeshSlice {
            vertex_buffer: page.vertex_buffer.clone(),
            index_buffer: page.index_buffer.clone(),
            page_id: page.id,
            first_vertex,
            vertex_count: v_count,
            first_index,
            index_count: i_count,
            bytes: (v_bytes.len() + i_bytes.len()) as u64,
        })
    }

    fn free_slice(&mut self, layer: MeshLayer, slice: &GpuMeshSlice) {
        if slice.page_id == STANDALONE_PAGE_ID {
            return;
        }
        if let Some(page) = self.pages_by_layer[layer.idx()]
            .iter_mut()
            .find(|p| p.id == slice.page_id)
        {
            page.v_alloc.free(slice.first_vertex, slice.vertex_count);
            page.i_alloc.free(slice.first_index, slice.index_count);
        }
    }

    fn flush_writes(&mut self, queue: &wgpu::Queue) {
        for w in self.pending_writes.drain(..) {
            queue.write_buffer(&w.buffer, w.offset_bytes, &w.data);
        }
    }

    fn clear(&mut self) {
        for pages in &mut self.pages_by_layer {
            pages.clear();
        }
        self.pending_writes.clear();
    }
}

/// Single GPU vertex/index slice for one render pass layer of a chunk.
/// When sub-allocated in a paged mega-buffer, `vertex_buffer`/`index_buffer` are cloned handles
/// to the owning page and draws must pass `first_index..first_index + index_count` and
/// `base_vertex = first_vertex as i32`.
pub struct GpuMeshSlice {
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub page_id: u32,
    pub first_vertex: u32,
    pub vertex_count: u32,
    pub first_index: u32,
    pub index_count: u32,
    pub bytes: u64,
}

impl GpuMeshSlice {
    fn from_data_standalone(
        device: &wgpu::Device,
        label: &str,
        data: &MeshBufferData,
        ray_input: wgpu::BufferUsages,
    ) -> Option<Self> {
        if data.is_empty() {
            return None;
        }
        let v_bytes = bytemuck::cast_slice(&data.vertices);
        let i_bytes = bytemuck::cast_slice(&data.indices);

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_vb")),
            contents: v_bytes,
            usage: wgpu::BufferUsages::VERTEX | ray_input,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_ib")),
            contents: i_bytes,
            usage: wgpu::BufferUsages::INDEX | ray_input,
        });

        Some(Self {
            vertex_buffer,
            index_buffer,
            page_id: STANDALONE_PAGE_ID,
            first_vertex: 0,
            vertex_count: data.vertices.len() as u32,
            first_index: 0,
            index_count: data.indices.len() as u32,
            bytes: (v_bytes.len() + i_bytes.len()) as u64,
        })
    }
}

/// GPU-resident chunk entry containing opaque, cutout, and translucent layers.
pub struct GpuChunkEntry {
    pub cx: i32,
    pub cz: i32,
    pub kind: MeshKind,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub opaque: Option<GpuMeshSlice>,
    pub cutout: Option<GpuMeshSlice>,
    pub translucent: Option<GpuMeshSlice>,
    pub total_bytes: u64,
    pub last_used_frame: u64,
}

impl GpuChunkEntry {
    #[inline]
    pub fn center_xz(&self) -> (f32, f32) {
        (
            0.5 * (self.aabb_min[0] + self.aabb_max[0]),
            0.5 * (self.aabb_min[2] + self.aabb_max[2]),
        )
    }
}

/// Handle referencing a chunk inside `ChunkGpuArena` (`is_full == true` -> `full_chunks`, else `lod_chunks`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkDrawRef {
    pub key: (i32, i32),
    pub is_full: bool,
}

/// Summary counts from a frustum-cull pass (actual draw slices live in persistent arena scratch buffers).
#[derive(Debug, Clone, Copy, Default)]
pub struct VisibleCullSummary {
    pub drawn_chunks: u32,
    pub culled_chunks: u32,
    pub drawn_triangles: u64,
}

/// Manages GPU chunk buffers with paged per-layer mega-buffers, separate full-detail and far-LOD
/// maps, persistent scratch buffers (zero per-frame heap allocations for 4,500+ chunks), VRAM
/// budget enforcement, and 6-plane frustum culling.
pub struct ChunkGpuArena {
    pool: MegaBufferPool,
    full_chunks: HashMap<(i32, i32), GpuChunkEntry>,
    lod_chunks: HashMap<(i32, i32), GpuChunkEntry>,
    vram_bytes: u64,
    vram_budget_bytes: u64,
    frame_counter: u64,

    // Persistent scratch buffers reused every frame (zero per-frame Vec allocation!)
    opaque_scratch: Vec<(f32, ChunkDrawRef)>,
    trans_scratch: Vec<(f32, ChunkDrawRef)>,
    shadow_scratch: Vec<ChunkDrawRef>,
    evict_scratch: Vec<(bool, (i32, i32), f32)>,
    /// Chunks dropped for the budget. Their owner has to upload them again.
    evicted: Vec<(i32, i32, MeshKind)>,
}

impl ChunkGpuArena {
    pub fn new(vram_budget_mb: u32) -> Self {
        Self {
            pool: MegaBufferPool::new(),
            full_chunks: HashMap::new(),
            lod_chunks: HashMap::new(),
            vram_bytes: 0,
            vram_budget_bytes: (vram_budget_mb.max(256) as u64) * 1024 * 1024,
            frame_counter: 0,
            opaque_scratch: Vec::with_capacity(1024),
            trans_scratch: Vec::with_capacity(512),
            shadow_scratch: Vec::with_capacity(256),
            evict_scratch: Vec::with_capacity(512),
            evicted: Vec::new(),
        }
    }

    /// Flushes any queued mega-buffer page writes to the GPU queue.
    pub fn flush_pending_writes(&mut self, queue: &wgpu::Queue) {
        self.pool.flush_writes(queue);
    }

    pub fn set_vram_budget_mb(&mut self, mb: u32) {
        self.vram_budget_bytes = (mb.max(256) as u64) * 1024 * 1024;
    }

    pub fn take_evicted(&mut self) -> Vec<(i32, i32, MeshKind)> {
        std::mem::take(&mut self.evicted)
    }

    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    pub fn vram_budget_bytes(&self) -> u64 {
        self.vram_budget_bytes
    }

    pub fn full_chunk_count(&self) -> u32 {
        self.full_chunks.len() as u32
    }

    pub fn lod_chunk_count(&self) -> u32 {
        self.lod_chunks.len() as u32
    }

    #[inline]
    pub fn get_entry(&self, r: ChunkDrawRef) -> Option<&GpuChunkEntry> {
        if r.is_full {
            self.full_chunks.get(&r.key)
        } else {
            self.lod_chunks.get(&r.key)
        }
    }

    #[inline]
    pub fn opaque_draw_list(&self) -> &[(f32, ChunkDrawRef)] {
        &self.opaque_scratch
    }

    #[inline]
    pub fn translucent_draw_list(&self) -> &[(f32, ChunkDrawRef)] {
        &self.trans_scratch
    }

    #[inline]
    pub fn shadow_draw_list(&self) -> &[ChunkDrawRef] {
        &self.shadow_scratch
    }

    pub(crate) fn chunks(&self) -> impl Iterator<Item = &GpuChunkEntry> {
        self.full_chunks.values().chain(
            self.lod_chunks
                .iter()
                .filter(|(key, _)| !self.full_chunks.contains_key(*key))
                .map(|(_, entry)| entry),
        )
    }

    pub(crate) fn chunk_at(&self, key: (i32, i32)) -> Option<&GpuChunkEntry> {
        self.full_chunks
            .get(&key)
            .or_else(|| self.lod_chunks.get(&key))
    }

    fn release_entry_slices(&mut self, entry: &GpuChunkEntry) {
        if let Some(ref s) = entry.opaque {
            self.pool.free_slice(MeshLayer::Opaque, s);
        }
        if let Some(ref s) = entry.cutout {
            self.pool.free_slice(MeshLayer::Cutout, s);
        }
        if let Some(ref s) = entry.translucent {
            self.pool.free_slice(MeshLayer::Translucent, s);
        }
    }

    /// Uploads (or replaces) a chunk mesh into the GPU arena and evicts distant chunks if over VRAM budget.
    pub fn upload_chunk(&mut self, device: &wgpu::Device, upload: ChunkMeshUpload, cam_pos: Vec3) {
        self.upload_ref(device, &upload, cam_pos);
    }

    pub(crate) fn upload_ref(
        &mut self,
        device: &wgpu::Device,
        upload: &ChunkMeshUpload,
        cam_pos: Vec3,
    ) {
        let key = (upload.cx, upload.cz);
        let tag = match upload.kind {
            MeshKind::Full => format!("chunk_{}_{}", upload.cx, upload.cz),
            MeshKind::Lod(lvl) => format!("lod{lvl}_{}_{}", upload.cx, upload.cz),
        };

        let rt_supported = crate::ray_tracing::supported(device.features());
        // Hardware RT BLAS expects standalone vertex/index buffers with zero base offsets.
        // All other layers (and opaque when RT is unavailable) sub-allocate into paged mega-buffers.
        let opaque = if rt_supported {
            GpuMeshSlice::from_data_standalone(
                device,
                &format!("{tag}_op"),
                &upload.opaque,
                wgpu::BufferUsages::BLAS_INPUT,
            )
        } else {
            self.pool
                .alloc_slice(device, MeshLayer::Opaque, &upload.opaque)
        };
        let cutout = self
            .pool
            .alloc_slice(device, MeshLayer::Cutout, &upload.cutout);
        let translucent =
            self.pool
                .alloc_slice(device, MeshLayer::Translucent, &upload.translucent);

        let total_bytes = opaque.as_ref().map_or(0, |s| s.bytes)
            + cutout.as_ref().map_or(0, |s| s.bytes)
            + translucent.as_ref().map_or(0, |s| s.bytes);

        let old = match upload.kind {
            MeshKind::Full => self.full_chunks.remove(&key),
            MeshKind::Lod(_) => self.lod_chunks.remove(&key),
        };
        if let Some(old) = old {
            self.vram_bytes = self.vram_bytes.saturating_sub(old.total_bytes);
            self.release_entry_slices(&old);
        }

        if total_bytes > 0 {
            let entry = GpuChunkEntry {
                cx: upload.cx,
                cz: upload.cz,
                kind: upload.kind,
                aabb_min: upload.aabb_min,
                aabb_max: upload.aabb_max,
                opaque,
                cutout,
                translucent,
                total_bytes,
                last_used_frame: self.frame_counter,
            };
            self.vram_bytes = self.vram_bytes.saturating_add(total_bytes);
            match upload.kind {
                MeshKind::Full => self.full_chunks.insert(key, entry),
                MeshKind::Lod(_) => self.lod_chunks.insert(key, entry),
            };
        }

        if self.vram_bytes > self.vram_budget_bytes {
            self.evict_over_budget(cam_pos);
        }
    }

    pub fn remove_chunk(&mut self, cx: i32, cz: i32) {
        if let Some(old) = self.full_chunks.remove(&(cx, cz)) {
            self.vram_bytes = self.vram_bytes.saturating_sub(old.total_bytes);
            self.release_entry_slices(&old);
        }
        if let Some(old) = self.lod_chunks.remove(&(cx, cz)) {
            self.vram_bytes = self.vram_bytes.saturating_sub(old.total_bytes);
            self.release_entry_slices(&old);
        }
    }

    /// Removes only the specified mesh tier (`Full` or `Lod`) for `(cx, cz)` so retiring an
    /// outdated LOD never deletes an active full-detail chunk mesh (and vice versa).
    pub fn remove_chunk_kind(&mut self, cx: i32, cz: i32, kind: MeshKind) {
        let removed = match kind {
            MeshKind::Full => self.full_chunks.remove(&(cx, cz)),
            MeshKind::Lod(_) => self.lod_chunks.remove(&(cx, cz)),
        };
        if let Some(old) = removed {
            self.vram_bytes = self.vram_bytes.saturating_sub(old.total_bytes);
            self.release_entry_slices(&old);
        }
    }

    pub fn clear(&mut self) {
        self.full_chunks.clear();
        self.lod_chunks.clear();
        self.pool.clear();
        self.opaque_scratch.clear();
        self.trans_scratch.clear();
        self.shadow_scratch.clear();
        self.evicted.clear();
        self.vram_bytes = 0;
    }

    fn evict_over_budget(&mut self, cam_pos: Vec3) {
        let target = (self.vram_budget_bytes as f64 * 0.88) as u64;
        if self.vram_bytes <= target {
            return;
        }
        self.evict_scratch.clear();
        for (&key, entry) in &self.full_chunks {
            let (x, z) = entry.center_xz();
            let d2 = (x - cam_pos.x).powi(2) + (z - cam_pos.z).powi(2);
            self.evict_scratch.push((true, key, d2));
        }
        for (&key, entry) in &self.lod_chunks {
            let (x, z) = entry.center_xz();
            let d2 = (x - cam_pos.x).powi(2) + (z - cam_pos.z).powi(2);
            self.evict_scratch.push((false, key, d2 * 0.5));
        }
        self.evict_scratch
            .sort_unstable_by(|a, b| b.2.total_cmp(&a.2));

        let mut to_release: Vec<GpuChunkEntry> = Vec::new();
        for &(is_full, key, _) in &self.evict_scratch {
            if self.vram_bytes <= target {
                break;
            }
            let removed = if is_full {
                self.full_chunks.remove(&key)
            } else {
                self.lod_chunks.remove(&key)
            };
            if let Some(entry) = removed {
                self.vram_bytes = self.vram_bytes.saturating_sub(entry.total_bytes);
                self.evicted.push((entry.cx, entry.cz, entry.kind));
                to_release.push(entry);
            }
        }
        for entry in &to_release {
            self.release_entry_slices(entry);
        }
    }

    /// Performs CPU 6-plane frustum culling + render distance filtering + depth sorting
    /// directly into persistent `opaque_scratch` and `trans_scratch` buffers (0 heap allocations).
    pub fn cull_visible_into_scratch(
        &mut self,
        frustum: &Frustum,
        cam_pos: Vec3,
        render_distance_chunks: u32,
    ) -> VisibleCullSummary {
        self.frame_counter = self.frame_counter.wrapping_add(1);
        let frame = self.frame_counter;
        let max_dist_blocks = (render_distance_chunks.max(4) as f32) * 16.0 + 32.0;
        let max_dist_sq = max_dist_blocks * max_dist_blocks;

        self.opaque_scratch.clear();
        self.trans_scratch.clear();
        let mut culled = 0u32;
        let mut drawn_chunks = 0u32;
        let mut drawn_triangles = 0u64;

        // Gather LOD chunks only where no Full chunk is present
        for (&key, entry) in &mut self.lod_chunks {
            if self.full_chunks.contains_key(&key) {
                continue;
            }
            let (cx_w, cz_w) = entry.center_xz();
            let d2 = (cx_w - cam_pos.x).powi(2) + (cz_w - cam_pos.z).powi(2);
            if d2 > max_dist_sq || !frustum.intersects_aabb(entry.aabb_min, entry.aabb_max) {
                culled += 1;
                continue;
            }
            entry.last_used_frame = frame;
            drawn_chunks += 1;
            let draw_ref = ChunkDrawRef {
                key,
                is_full: false,
            };
            if entry.opaque.is_some() || entry.cutout.is_some() {
                self.opaque_scratch.push((d2, draw_ref));
            }
            if entry.translucent.is_some() {
                self.trans_scratch.push((d2, draw_ref));
            }
            drawn_triangles += (entry.opaque.as_ref().map_or(0, |s| s.index_count) as u64
                + entry.cutout.as_ref().map_or(0, |s| s.index_count) as u64
                + entry.translucent.as_ref().map_or(0, |s| s.index_count) as u64)
                / 3;
        }

        // Gather all Full-detail chunks
        for (&key, entry) in &mut self.full_chunks {
            let (cx_w, cz_w) = entry.center_xz();
            let d2 = (cx_w - cam_pos.x).powi(2) + (cz_w - cam_pos.z).powi(2);
            if d2 > max_dist_sq || !frustum.intersects_aabb(entry.aabb_min, entry.aabb_max) {
                culled += 1;
                continue;
            }
            entry.last_used_frame = frame;
            drawn_chunks += 1;
            let draw_ref = ChunkDrawRef { key, is_full: true };
            if entry.opaque.is_some() || entry.cutout.is_some() {
                self.opaque_scratch.push((d2, draw_ref));
            }
            if entry.translucent.is_some() {
                self.trans_scratch.push((d2, draw_ref));
            }
            drawn_triangles += (entry.opaque.as_ref().map_or(0, |s| s.index_count) as u64
                + entry.cutout.as_ref().map_or(0, |s| s.index_count) as u64
                + entry.translucent.as_ref().map_or(0, |s| s.index_count) as u64)
                / 3;
        }

        // Front-to-back for opaque/cutout (early-Z efficiency)
        self.opaque_scratch
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        // Back-to-front for translucent water/glass
        self.trans_scratch
            .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.key.cmp(&b.1.key)));

        VisibleCullSummary {
            drawn_chunks,
            culled_chunks: culled,
            drawn_triangles,
        }
    }

    /// Includes off-camera casters whose bounds intersect the light volume.
    pub fn collect_shadow_casters_into_scratch(&mut self, light_frustum: &Frustum) {
        self.shadow_scratch.clear();
        let full = self
            .full_chunks
            .iter()
            .map(|(key, entry)| (key, entry, true));
        let lod = self
            .lod_chunks
            .iter()
            .filter(|(key, _)| !self.full_chunks.contains_key(*key))
            .map(|(key, entry)| (key, entry, false));

        for (&key, entry, is_full) in full.chain(lod) {
            if (entry.opaque.is_some() || entry.cutout.is_some())
                && light_frustum.intersects_aabb(entry.aabb_min, entry.aabb_max)
            {
                self.shadow_scratch.push(ChunkDrawRef { key, is_full });
            }
        }
    }

    pub fn stats(&self, summary: VisibleCullSummary) -> RendererStats {
        RendererStats {
            vram_bytes: self.vram_bytes,
            vram_budget_bytes: self.vram_budget_bytes,
            chunks_full: self.full_chunks.len() as u32,
            chunks_lod: self.lod_chunks.len() as u32,
            drawn_chunks: summary.drawn_chunks,
            culled_chunks: summary.culled_chunks,
            drawn_triangles: summary.drawn_triangles,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RangeAllocator;

    #[test]
    fn range_allocator_suballoc_free_and_coalesce() {
        let mut alloc = RangeAllocator::new(100);
        let a = alloc.alloc(30).unwrap();
        let b = alloc.alloc(20).unwrap();
        let c = alloc.alloc(50).unwrap();
        assert_eq!((a, b, c), (0, 30, 50));
        assert_eq!(alloc.used(), 100);
        assert_eq!(alloc.alloc(1), None);

        // Free middle and right — should coalesce into a single [30, 100) span.
        alloc.free(b, 20);
        assert_eq!(alloc.free_span_count(), 1);
        alloc.free(c, 50);
        assert_eq!(alloc.free_span_count(), 1);
        assert_eq!(alloc.used(), 30);

        // Should be able to allocate full 70-element span from coalesced region.
        let d = alloc.alloc(70).unwrap();
        assert_eq!(d, 30);
        assert_eq!(alloc.used(), 100);

        // Free both in reverse order — must coalesce back to a single [0, 100) span.
        alloc.free(d, 70);
        alloc.free(a, 30);
        assert_eq!(alloc.used(), 0);
        assert_eq!(alloc.free_span_count(), 1);
    }
}
