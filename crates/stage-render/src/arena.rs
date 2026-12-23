//! High-FPS GPU Chunk Arena with per-layer vertex/index buffers, persistent zero-allocation
//! scratch buffers for 4,500+ chunk worlds, VRAM budget tracking, and 6-plane frustum culling.

use glam::Vec3;
use hashbrown::HashMap;
use wgpu::util::DeviceExt;

use crate::types::{ChunkMeshUpload, Frustum, MeshBufferData, MeshKind, RendererStats};

/// Single GPU vertex/index buffer pair for one render pass layer of a chunk.
pub struct GpuMeshSlice {
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub vertex_count: u32,
    pub index_count: u32,
    pub bytes: u64,
}

impl GpuMeshSlice {
    fn from_data(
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
            vertex_count: data.vertices.len() as u32,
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

/// Manages GPU chunk buffers with separate full-detail and far-LOD maps, persistent scratch
/// buffers (zero per-frame heap allocations for 4,500+ chunks), VRAM budget enforcement,
/// and 6-plane frustum culling.
pub struct ChunkGpuArena {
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
}

impl ChunkGpuArena {
    pub fn new(vram_budget_mb: u32) -> Self {
        Self {
            full_chunks: HashMap::new(),
            lod_chunks: HashMap::new(),
            vram_bytes: 0,
            vram_budget_bytes: (vram_budget_mb.max(256) as u64) * 1024 * 1024,
            frame_counter: 0,
            opaque_scratch: Vec::with_capacity(1024),
            trans_scratch: Vec::with_capacity(512),
            shadow_scratch: Vec::with_capacity(256),
            evict_scratch: Vec::with_capacity(512),
        }
    }

    pub fn set_vram_budget_mb(&mut self, mb: u32) {
        self.vram_budget_bytes = (mb.max(256) as u64) * 1024 * 1024;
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

    /// Uploads (or replaces) a chunk mesh into the GPU arena and evicts distant chunks if over VRAM budget.
    pub fn upload_chunk(&mut self, device: &wgpu::Device, upload: ChunkMeshUpload, cam_pos: Vec3) {
        let key = (upload.cx, upload.cz);
        let tag = match upload.kind {
            MeshKind::Full => format!("chunk_{}_{}", upload.cx, upload.cz),
            MeshKind::Lod(lvl) => format!("lod{lvl}_{}_{}", upload.cx, upload.cz),
        };

        let empty = wgpu::BufferUsages::empty();
        let ray_input = if crate::ray_tracing::supported(device.features()) {
            wgpu::BufferUsages::BLAS_INPUT
        } else {
            empty
        };
        let opaque =
            GpuMeshSlice::from_data(device, &format!("{tag}_op"), &upload.opaque, ray_input);
        let cutout = GpuMeshSlice::from_data(device, &format!("{tag}_cut"), &upload.cutout, empty);
        let translucent =
            GpuMeshSlice::from_data(device, &format!("{tag}_tr"), &upload.translucent, empty);

        let total_bytes = opaque.as_ref().map_or(0, |s| s.bytes)
            + cutout.as_ref().map_or(0, |s| s.bytes)
            + translucent.as_ref().map_or(0, |s| s.bytes);

        let map = match upload.kind {
            MeshKind::Full => &mut self.full_chunks,
            MeshKind::Lod(_) => &mut self.lod_chunks,
        };

        if let Some(old) = map.remove(&key) {
            self.vram_bytes = self.vram_bytes.saturating_sub(old.total_bytes);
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
            map.insert(key, entry);
        }

        if self.vram_bytes > self.vram_budget_bytes {
            self.evict_over_budget(cam_pos);
        }
    }

    pub fn remove_chunk(&mut self, cx: i32, cz: i32) {
        if let Some(old) = self.full_chunks.remove(&(cx, cz)) {
            self.vram_bytes = self.vram_bytes.saturating_sub(old.total_bytes);
        }
        if let Some(old) = self.lod_chunks.remove(&(cx, cz)) {
            self.vram_bytes = self.vram_bytes.saturating_sub(old.total_bytes);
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
        }
    }

    pub fn clear(&mut self) {
        self.full_chunks.clear();
        self.lod_chunks.clear();
        self.opaque_scratch.clear();
        self.trans_scratch.clear();
        self.shadow_scratch.clear();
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
            }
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
