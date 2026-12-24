//! Greedy voxel mesher with cross-chunk neighbor culling, smooth 4-corner voxel AO,
//! anisotropy-correct quad flipping, custom baked block models, and separate
//! opaque/cutout/translucent mesh buffers.

use bytemuck::{Pod, Zeroable};
use stage_assets::{
    BLOCK_FLAG_LOD, BakedQuad, BlockRegistryVisuals, BlockVisual, FaceDir, NORMAL_UP_FOLIAGE,
    RenderLayer,
};

use stage_types::SceneLight;

use crate::lighting::LightSources;
use crate::store::ChunkNeighborhood;

/// 32-byte GPU terrain vertex matching the locked `stage-render` contract (#30/#33).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TerrainVertex {
    /// World-space XYZ position.
    pub pos: [f32; 3],
    /// Bit-packed normal, AO, light, and material flags:
    /// - bits `0..3`: `normal_id` (`0=+Y, 1=-Y, 2=+X, 3=-X, 4=+Z, 5=-Z, 6=up-foliage`)
    /// - bits `4..7`: emitting block source
    /// - bits `8..15`: `ao` (`0..=255`)
    /// - bits `16..19`: `block_light` (`0..=15`)
    /// - bits `20..23`: `sky_light` (`0..=15`)
    /// - bits `24..31`: `flags` (`bit0=water, bit1=foliage, bit2=lod, bit3=glass, high nibble = recorded block-light source`)
    pub normal_ao_light: u32,
    /// `[u, v, tile_id as f32]`: local repeating UV in block units + atlas tile index.
    pub uv_tile: [f32; 3],
    /// Packed `R | (G << 8) | (B << 16) | (emissive << 24)`.
    pub tint_emissive: u32,
}

impl TerrainVertex {
    #[inline]
    pub fn pack_normal_ao_light(
        normal_id: u8,
        ao: u8,
        block_light: u8,
        sky_light: u8,
        flags: u8,
    ) -> u32 {
        ((normal_id as u32) & 0x0F)
            | ((ao as u32) << 8)
            | (((block_light as u32) & 0x0F) << 16)
            | (((sky_light as u32) & 0x0F) << 20)
            | ((flags as u32) << 24)
    }

    #[inline]
    pub(crate) fn with_light_sources(packed: u32, emitter: SceneLight, baked: SceneLight) -> u32 {
        packed | ((emitter as u32) << 4) | ((baked as u32) << 28)
    }

    #[inline]
    pub fn pack_tint_emissive(rgb: [u8; 3], emissive: u8) -> u32 {
        (rgb[0] as u32)
            | ((rgb[1] as u32) << 8)
            | ((rgb[2] as u32) << 16)
            | ((emissive as u32) << 24)
    }

    #[inline]
    pub fn ao_byte(&self) -> u8 {
        ((self.normal_ao_light >> 8) & 0xFF) as u8
    }

    #[inline]
    pub fn normal_id(&self) -> u8 {
        (self.normal_ao_light & 0x0F) as u8
    }

    #[inline]
    pub fn flags(&self) -> u8 {
        ((self.normal_ao_light >> 24) & 0xFF) as u8
    }
}

/// Detail tier of a chunk mesh upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MeshKind {
    Full,
    Lod(u8),
}

/// CPU-side vertex/index buffer pair for one render layer.
#[derive(Debug, Clone, Default)]
pub struct MeshBufferData {
    pub vertices: Vec<TerrainVertex>,
    pub indices: Vec<u32>,
}

impl MeshBufferData {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    #[inline]
    pub fn estimated_gpu_bytes(&self) -> usize {
        self.vertices.len() * std::mem::size_of::<TerrainVertex>()
            + self.indices.len() * std::mem::size_of::<u32>()
    }

    #[inline]
    pub fn push_quad(&mut self, verts: [TerrainVertex; 4], flip_diagonal: bool) {
        let base = self.vertices.len() as u32;
        self.vertices.extend_from_slice(&verts);
        if flip_diagonal {
            self.indices.extend_from_slice(&[
                base + 1,
                base + 2,
                base + 3,
                base + 1,
                base + 3,
                base,
            ]);
        } else {
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
}

/// Completed chunk mesh batch handed to `stage-render` for GPU upload.
#[derive(Debug, Clone)]
pub struct ChunkMeshUpload {
    pub cx: i32,
    pub cz: i32,
    pub kind: MeshKind,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub opaque: MeshBufferData,
    pub cutout: MeshBufferData,
    pub translucent: MeshBufferData,
}

impl ChunkMeshUpload {
    pub fn empty(cx: i32, cz: i32, kind: MeshKind, min_y: f32, max_y: f32) -> Self {
        let bx = (cx * 16) as f32;
        let bz = (cz * 16) as f32;
        Self {
            cx,
            cz,
            kind,
            aabb_min: [bx, min_y, bz],
            aabb_max: [bx + 16.0, max_y, bz + 16.0],
            opaque: MeshBufferData::default(),
            cutout: MeshBufferData::default(),
            translucent: MeshBufferData::default(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.opaque.is_empty() && self.cutout.is_empty() && self.translucent.is_empty()
    }

    pub fn total_vertices(&self) -> usize {
        self.opaque.vertices.len() + self.cutout.vertices.len() + self.translucent.vertices.len()
    }

    pub fn total_indices(&self) -> usize {
        self.opaque.indices.len() + self.cutout.indices.len() + self.translucent.indices.len()
    }

    pub fn estimated_gpu_bytes(&self) -> usize {
        self.opaque.estimated_gpu_bytes()
            + self.cutout.estimated_gpu_bytes()
            + self.translucent.estimated_gpu_bytes()
    }

    #[inline]
    pub fn buffer_mut(&mut self, layer: RenderLayer) -> Option<&mut MeshBufferData> {
        match layer {
            RenderLayer::Air => None,
            RenderLayer::Opaque => Some(&mut self.opaque),
            RenderLayer::Cutout => Some(&mut self.cutout),
            RenderLayer::Translucent => Some(&mut self.translucent),
        }
    }
}

/// AO curve mapping `(0..=3)` visibility levels to smooth `[0..=255]` brightness weights.
const AO_TABLE: [u8; 4] = [92, 148, 202, 255];

/// Merge key for one cell in a 16x16 greedy face slice.
#[derive(Clone, Copy, PartialEq, Eq)]
struct GreedyCell {
    layer: RenderLayer,
    tile_id: u16,
    tint_emissive: u32,
    block_light: u8,
    sky_light: u8,
    flags: u8,
    emitter: SceneLight,
    baked_source: SceneLight,
    /// 4 corners AO level (`0..=3`), 2 bits each: `c0 | (c1<<2) | (c2<<4) | (c3<<6)`.
    ao4: u8,
    /// True if top face of water with air above (lowered slightly by 0.12 blocks).
    water_surface: bool,
}

/// Builds a full-detail chunk mesh using coplanar greedy meshing for full cubes,
/// smooth 4-corner voxel AO with anisotropy-correct quad flipping, cross-chunk neighbor
/// culling, and custom [`BakedQuad`] geometry for non-cube blocks.
pub fn mesh_chunk_full(
    hood: &ChunkNeighborhood,
    registry: &BlockRegistryVisuals,
) -> ChunkMeshUpload {
    mesh_with_faces(hood, registry, None)
}

/// One packed quad row per (direction, depth, v): a 16-bit occupancy
/// mask and four words containing the four-corner AO byte of each quad.
pub const FACE_WORDS: usize = 6 * 16 * 16 * 5;
pub const PADDED_WORDS: usize = 18 * 18 * 18;

pub fn pack_sections(hood: &ChunkNeighborhood, registry: &BlockRegistryVisuals) -> Vec<u32> {
    let center = hood.center();
    let mut packed = Vec::new();
    for sy in center.min_y().div_euclid(16)..center.max_y().div_euclid(16) {
        if !center.section_has_blocks(sy) {
            continue;
        }
        packed.reserve(PADDED_WORDS);
        for y in -1..=16 {
            for z in -1..=16 {
                for x in -1..=16 {
                    let sid = hood.get_block(x, sy * 16 + y, z);
                    let vis = registry.get(sid);
                    if sid == 0 || vis.is_air() {
                        packed.push(0);
                        continue;
                    }
                    // Six low bits are consumed by live_faces.wgsl. Preserve
                    // identity for shared glass and translucent boundaries.
                    if sid > u32::MAX >> 6 {
                        return Vec::new();
                    }
                    packed.push(
                        (sid << 6)
                            | u32::from(vis.is_full_cube())
                            | (u32::from(vis.occludes_neighbor()) << 1)
                            | (u32::from(vis.is_water()) << 2)
                            | (u32::from(vis.is_water_or_waterlogged()) << 3)
                            | (u32::from(
                                vis.is_glass() || vis.render_layer == RenderLayer::Translucent,
                            ) << 4)
                            | (u32::from(vis.emissive > 0) << 5),
                    );
                }
            }
        }
    }
    packed
}

pub fn mesh_with_faces(
    hood: &ChunkNeighborhood,
    registry: &BlockRegistryVisuals,
    faces: Option<&[u32]>,
) -> ChunkMeshUpload {
    let mut sections = faces.map(|words| {
        words
            .as_chunks::<FACE_WORDS>()
            .0
            .iter()
            .map(|row| row.as_slice())
    });
    let center = hood.center();
    let cx = center.cx();
    let cz = center.cz();
    let origin_x = cx * 16;
    let origin_z = cz * 16;

    let min_y_bound = if center.min_non_air_y < center.max_non_air_y {
        center.min_non_air_y as f32
    } else {
        center.min_y() as f32
    };
    let max_y_bound = if center.min_non_air_y < center.max_non_air_y {
        center.max_non_air_y as f32
    } else {
        center.max_y() as f32
    };

    let mut upload = ChunkMeshUpload::empty(cx, cz, MeshKind::Full, min_y_bound, max_y_bound);

    // Reusable 16x16 slice mask (256 cells)
    let mut mask: [Option<GreedyCell>; 256] = [None; 256];
    let mut light_sources = LightSources::new(hood, registry);

    for section_y in center.min_y().div_euclid(16)..center.max_y().div_euclid(16) {
        if !center.section_has_blocks(section_y) {
            continue;
        }
        let sec_base_y = section_y * 16;

        let section = sections.as_mut().and_then(Iterator::next);
        // 1. Greedy pass across all 6 cardinal face directions for full-cube blocks.
        for dir in FaceDir::ALL {
            mesh_section_direction_greedy(
                hood,
                registry,
                sec_base_y,
                origin_x,
                origin_z,
                dir,
                section,
                &mut mask,
                &mut upload,
                &mut light_sources,
            );
        }

        // 2. Custom BakedQuad pass for non-cube blocks (stairs, slabs, fences, torches,
        //    carpets, cross-plants, rails, grass_block overlay, chests, etc.).
        for ly in 0..16usize {
            let wy = sec_base_y + ly as i32;
            for lz in 0..16usize {
                for lx in 0..16usize {
                    let sid = center.get_block(lx, wy, lz);
                    if sid == 0 {
                        continue;
                    }
                    let vis = registry.get(sid);
                    if vis.is_air() || vis.is_full_cube() || vis.quad_count == 0 {
                        continue;
                    }
                    let quads = registry.baked_quads(vis);
                    emit_custom_block_quads(
                        hood,
                        registry,
                        sid,
                        lx as i32,
                        wy,
                        lz as i32,
                        origin_x,
                        origin_z,
                        vis,
                        quads,
                        registry.light_source(sid),
                        &mut upload,
                        &mut light_sources,
                    );
                }
            }
        }
    }

    upload
}

#[allow(clippy::too_many_arguments)]
fn mesh_section_direction_greedy(
    hood: &ChunkNeighborhood,
    registry: &BlockRegistryVisuals,
    sec_base_y: i32,
    origin_x: i32,
    origin_z: i32,
    dir: FaceDir,
    section: Option<&[u32]>,
    mask: &mut [Option<GreedyCell>; 256],
    upload: &mut ChunkMeshUpload,
    sources: &mut LightSources<'_>,
) {
    let [nx, ny, nz] = dir.offset();
    let dir_idx = dir as usize;

    // Sweep 16 slices along the face normal axis (`d` in 0..16),
    // with 2D slice coordinates `(u, v)` in `0..16 x 0..16` aligned with face texture U, V.
    for d in 0..16i32 {
        mask.fill(None);
        let mut any = false;

        for v in 0..16i32 {
            let start = ((dir_idx * 16 + d as usize) * 16 + v as usize) * 5;
            let row = section.map(|words| &words[start..start + 5]);
            let mut visible = row.map_or(0xffff, |r| r[0] & 0xffff);
            while visible != 0 {
                let u = visible.trailing_zeros() as i32;
                visible &= visible - 1;
                let (lx, ly, lz) = slice_to_local(dir, d, u, v);
                let wy = sec_base_y + ly;
                let sid = hood.center().get_block(lx as usize, wy, lz as usize);
                if sid == 0 {
                    continue;
                }
                let vis = registry.get(sid);
                if vis.is_air() || !vis.is_full_cube() {
                    continue;
                }

                // Cross-chunk neighbor culling check
                if row.is_none() {
                    let n_sid = hood.get_block(lx + nx, wy + ny, lz + nz);
                    if should_cull_face(sid, vis, n_sid, registry.get(n_sid)) {
                        continue;
                    }
                }

                // Sample light from adjacent empty/non-opaque voxel
                let pos = [lx + nx, wy + ny, lz + nz];
                let (recorded, sky_light) = hood.get_light(pos[0], pos[1], pos[2]);
                let emitter = registry.light_source(sid);
                let emission = vis.emissive >> 4;
                let block_light = recorded.max(emission);
                let baked_source = if emission > 0 && emission >= recorded {
                    emitter
                } else {
                    sources.at(pos, recorded)
                };

                // Compute smooth 4-corner AO for corners [v0, v1, v2, v3]
                let ao4 = if let Some(row) = row {
                    (row[1 + u as usize / 4] >> ((u % 4) * 8)) as u8
                } else if vis.emissive > 0 || vis.is_water() {
                    0xFF // all 4 corners = level 3 (no dark AO on water or glowing blocks)
                } else {
                    compute_face_ao4(hood, registry, dir, lx, wy, lz)
                };

                let tint_rgb = if vis.face_is_tinted(dir) {
                    vis.tint_kind.default_rgb()
                } else {
                    [255, 255, 255]
                };
                let tint_emissive = TerrainVertex::pack_tint_emissive(tint_rgb, vis.emissive);

                let water_surface = if vis.is_water() && dir != FaceDir::Down {
                    let above_sid = hood.get_block(lx, wy + 1, lz);
                    !registry.get(above_sid).is_water_or_waterlogged()
                } else {
                    false
                };

                mask[(v as usize) * 16 + (u as usize)] = Some(GreedyCell {
                    layer: vis.render_layer,
                    tile_id: vis.face_textures[dir_idx],
                    tint_emissive,
                    block_light,
                    sky_light,
                    flags: vis.shader_flags(),
                    emitter,
                    baked_source,
                    ao4,
                    water_surface,
                });
                any = true;
            }
        }

        if !any {
            continue;
        }

        // Greedy 2D rectangle merging across `(u, v)`
        for v in 0..16usize {
            let mut u = 0usize;
            while u < 16 {
                let Some(cell) = mask[v * 16 + u] else {
                    u += 1;
                    continue;
                };

                // Expand width along `u`
                let mut w = 1usize;
                while u + w < 16 && mask[v * 16 + (u + w)] == Some(cell) {
                    w += 1;
                }

                // Expand height along `v`
                let mut h = 1usize;
                'expand_h: while v + h < 16 {
                    for du in 0..w {
                        if mask[(v + h) * 16 + (u + du)] != Some(cell) {
                            break 'expand_h;
                        }
                    }
                    h += 1;
                }

                // Clear merged rectangle from mask
                for dv in 0..h {
                    for du in 0..w {
                        mask[(v + dv) * 16 + (u + du)] = None;
                    }
                }

                emit_greedy_quad(
                    dir, d, u as i32, v as i32, w as i32, h as i32, origin_x, sec_base_y, origin_z,
                    cell, upload,
                );

                u += w;
            }
        }
    }
}

/// Maps `(dir, slice_d, u, v)` into section-local `(lx, ly, lz)` in `0..16`.
/// `(u, v)` are chosen to align directly with the face's texture `(U right, V down)` axes!
#[inline]
fn slice_to_local(dir: FaceDir, d: i32, u: i32, v: i32) -> (i32, i32, i32) {
    match dir {
        FaceDir::Up => (u, d, v),              // +U=+X, +V=+Z
        FaceDir::Down => (u, d, 15 - v),       // +U=+X, +V=-Z
        FaceDir::South => (u, 15 - v, d),      // +U=+X, +V=-Y
        FaceDir::North => (15 - u, 15 - v, d), // +U=-X, +V=-Y
        FaceDir::East => (d, 15 - v, 15 - u),  // +U=-Z, +V=-Y
        FaceDir::West => (d, 15 - v, u),       // +U=+Z, +V=-Y
    }
}

/// Returns `(du_vec, dv_vec)` in world XYZ corresponding to stepping `+1` along face `(u, v)`.
#[inline]
fn face_uv_axes(dir: FaceDir) -> ([i32; 3], [i32; 3]) {
    match dir {
        FaceDir::Up => ([1, 0, 0], [0, 0, 1]),
        FaceDir::Down => ([1, 0, 0], [0, 0, -1]),
        FaceDir::South => ([1, 0, 0], [0, -1, 0]),
        FaceDir::North => ([-1, 0, 0], [0, -1, 0]),
        FaceDir::East => ([0, 0, -1], [0, -1, 0]),
        FaceDir::West => ([0, 0, 1], [0, -1, 0]),
    }
}

/// Computes packed 4-corner voxel AO (`c0 | c1<<2 | c2<<4 | c3<<6`) for corners:
/// - `c0` = `(u0, v0)` (top-left)
/// - `c1` = `(u0, v1)` (bottom-left)
/// - `c2` = `(u1, v1)` (bottom-right)
/// - `c3` = `(u1, v0)` (top-right)
#[inline]
fn compute_face_ao4(
    hood: &ChunkNeighborhood,
    registry: &BlockRegistryVisuals,
    dir: FaceDir,
    lx: i32,
    wy: i32,
    lz: i32,
) -> u8 {
    let [nx, ny, nz] = dir.offset();
    let (du, dv) = face_uv_axes(dir);
    let px = lx + nx;
    let py = wy + ny;
    let pz = lz + nz;

    let occ = |su: i32, sv: i32| -> bool {
        let sid = hood.get_block(
            px + du[0] * su + dv[0] * sv,
            py + du[1] * su + dv[1] * sv,
            pz + du[2] * su + dv[2] * sv,
        );
        sid != 0 && registry.get(sid).occludes_neighbor()
    };

    // Sample the 8 surrounding voxels in the neighbor plane
    let u_neg = occ(-1, 0);
    let u_pos = occ(1, 0);
    let v_neg = occ(0, -1);
    let v_pos = occ(0, 1);

    let c0 = vertex_ao(u_neg, v_neg, occ(-1, -1)); // top-left (-u, -v)
    let c1 = vertex_ao(u_neg, v_pos, occ(-1, 1)); // bottom-left (-u, +v)
    let c2 = vertex_ao(u_pos, v_pos, occ(1, 1)); // bottom-right (+u, +v)
    let c3 = vertex_ao(u_pos, v_neg, occ(1, -1)); // top-right (+u, -v)

    c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)
}

#[inline]
const fn vertex_ao(side1: bool, side2: bool, corner: bool) -> u8 {
    if side1 && side2 {
        0
    } else {
        3 - (side1 as u8 + side2 as u8 + corner as u8)
    }
}

#[inline]
fn should_cull_face(
    sid: u32,
    vis: &BlockVisual,
    neighbor_sid: u32,
    neighbor_vis: &BlockVisual,
) -> bool {
    if neighbor_sid == 0 || neighbor_vis.is_air() {
        return false;
    }
    if neighbor_vis.occludes_neighbor() {
        return true;
    }
    if vis.is_water() && neighbor_vis.is_water_or_waterlogged() {
        return true;
    }
    if vis.render_layer == RenderLayer::Translucent && neighbor_sid == sid {
        return true;
    }
    if vis.is_glass() && neighbor_vis.is_glass() && neighbor_sid == sid {
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn emit_greedy_quad(
    dir: FaceDir,
    d: i32,
    u: i32,
    v: i32,
    w: i32,
    h: i32,
    origin_x: i32,
    sec_base_y: i32,
    origin_z: i32,
    cell: GreedyCell,
    upload: &mut ChunkMeshUpload,
) {
    let Some(buf) = upload.buffer_mut(cell.layer) else {
        return;
    };

    let ox = origin_x as f32;
    let oy = sec_base_y as f32;
    let oz = origin_z as f32;
    let wf = w as f32;
    let hf = h as f32;

    // 4 corners in exact CCW winding order:
    // v0 = top-left (u0, v0), v1 = bottom-left (u0, v1),
    // v2 = bottom-right (u1, v1), v3 = top-right (u1, v0).
    let positions: [[f32; 3]; 4] = match dir {
        FaceDir::Up => {
            let y = oy + (d + 1) as f32 - if cell.water_surface { 0.12 } else { 0.0 };
            let x0 = ox + u as f32;
            let x1 = ox + (u + w) as f32;
            let z0 = oz + v as f32;
            let z1 = oz + (v + h) as f32;
            [[x0, y, z0], [x0, y, z1], [x1, y, z1], [x1, y, z0]]
        }
        FaceDir::Down => {
            let y = oy + d as f32;
            let x0 = ox + u as f32;
            let x1 = ox + (u + w) as f32;
            let z_top = oz + (16 - v) as f32;
            let z_bot = oz + (16 - v - h) as f32;
            [
                [x0, y, z_top],
                [x0, y, z_bot],
                [x1, y, z_bot],
                [x1, y, z_top],
            ]
        }
        FaceDir::South => {
            let z = oz + (d + 1) as f32;
            let x0 = ox + u as f32;
            let x1 = ox + (u + w) as f32;
            let y_top = oy + (16 - v) as f32 - if cell.water_surface { 0.12 } else { 0.0 };
            let y_bot = oy + (16 - v - h) as f32;
            [
                [x0, y_top, z],
                [x0, y_bot, z],
                [x1, y_bot, z],
                [x1, y_top, z],
            ]
        }
        FaceDir::North => {
            let z = oz + d as f32;
            let x_left = ox + (16 - u) as f32;
            let x_right = ox + (16 - u - w) as f32;
            let y_top = oy + (16 - v) as f32 - if cell.water_surface { 0.12 } else { 0.0 };
            let y_bot = oy + (16 - v - h) as f32;
            [
                [x_left, y_top, z],
                [x_left, y_bot, z],
                [x_right, y_bot, z],
                [x_right, y_top, z],
            ]
        }
        FaceDir::East => {
            let x = ox + (d + 1) as f32;
            let z_left = oz + (16 - u) as f32;
            let z_right = oz + (16 - u - w) as f32;
            let y_top = oy + (16 - v) as f32 - if cell.water_surface { 0.12 } else { 0.0 };
            let y_bot = oy + (16 - v - h) as f32;
            [
                [x, y_top, z_left],
                [x, y_bot, z_left],
                [x, y_bot, z_right],
                [x, y_top, z_right],
            ]
        }
        FaceDir::West => {
            let x = ox + d as f32;
            let z0 = oz + u as f32;
            let z1 = oz + (u + w) as f32;
            let y_top = oy + (16 - v) as f32 - if cell.water_surface { 0.12 } else { 0.0 };
            let y_bot = oy + (16 - v - h) as f32;
            [
                [x, y_top, z0],
                [x, y_bot, z0],
                [x, y_bot, z1],
                [x, y_top, z1],
            ]
        }
    };

    let uvs = [[0.0, 0.0], [0.0, hf], [wf, hf], [wf, 0.0]];
    let ao_levels = [
        cell.ao4 & 0x03,
        (cell.ao4 >> 2) & 0x03,
        (cell.ao4 >> 4) & 0x03,
        (cell.ao4 >> 6) & 0x03,
    ];

    let tile_f = cell.tile_id as f32;
    let normal_id = dir as u8;
    let verts = [0usize, 1, 2, 3].map(|i| TerrainVertex {
        pos: positions[i],
        normal_ao_light: TerrainVertex::with_light_sources(
            TerrainVertex::pack_normal_ao_light(
                normal_id,
                AO_TABLE[ao_levels[i] as usize],
                cell.block_light,
                cell.sky_light,
                cell.flags,
            ),
            cell.emitter,
            cell.baked_source,
        ),
        uv_tile: [uvs[i][0], uvs[i][1], tile_f],
        tint_emissive: cell.tint_emissive,
    });

    // Anisotropy-correct quad diagonal flipping:
    // split along the diagonal with higher AO sum to avoid dark diagonal interpolation artifacts.
    let flip = (ao_levels[0] + ao_levels[2]) < (ao_levels[1] + ao_levels[3]);
    buf.push_quad(verts, flip);
}

/// Deterministic per-voxel XZ/Y jitter (`OffsetType::XZ`) for grass, flowers, ferns,
/// and bamboo so fields look organic rather than grid-locked.
///
/// Intentionally hashes `(wx, wz)` without `wy` so stacked multi-block plants
/// (tall grass, large ferns, sunflowers, bamboo columns) stay aligned vertically.
#[inline]
pub fn voxel_foliage_offset(wx: i32, wz: i32) -> [f32; 3] {
    let mut seed = (wx.wrapping_mul(3_129_871) as i64) ^ ((wz as i64).wrapping_mul(116_129_781));
    seed = seed
        .wrapping_mul(seed)
        .wrapping_mul(42_317_861)
        .wrapping_add(seed.wrapping_mul(11));
    let ox = (((seed >> 16) & 0xF) as f32 / 15.0 - 0.5) * 0.5; // [-0.25, 0.25]
    let oy = (((seed >> 20) & 0xF) as f32 / 15.0 - 1.0) * 0.06; // [-0.06, 0.0]
    let oz = (((seed >> 24) & 0xF) as f32 / 15.0 - 0.5) * 0.5; // [-0.25, 0.25]
    [ox, oy, oz]
}

fn should_jitter_foliage(vis: &BlockVisual, block_name: Option<&str>, quads: &[BakedQuad]) -> bool {
    if !vis.is_foliage() && block_name.is_none() {
        return false;
    }
    if let Some(full_name) = block_name {
        let short = full_name.strip_prefix("minecraft:").unwrap_or(full_name);
        return short.ends_with("_tulip")
            || short.ends_with("_sapling")
            || matches!(
                short,
                "short_grass"
                    | "tall_grass"
                    | "fern"
                    | "large_fern"
                    | "bamboo"
                    | "bamboo_sapling"
                    | "dandelion"
                    | "poppy"
                    | "blue_orchid"
                    | "allium"
                    | "azure_bluet"
                    | "oxeye_daisy"
                    | "cornflower"
                    | "lily_of_the_valley"
                    | "wither_rose"
                    | "torchflower"
                    | "sunflower"
                    | "lilac"
                    | "rose_bush"
                    | "peony"
                    | "pitcher_plant"
                    | "dead_bush"
                    | "sweet_berry_bush"
                    | "bush"
                    | "firefly_bush"
                    | "wildflowers"
                    | "closed_eyeblossom"
                    | "open_eyeblossom"
                    | "seagrass"
                    | "tall_seagrass"
                    | "kelp"
                    | "kelp_plant"
                    | "sugar_cane"
                    | "spore_blossom"
            );
    }
    // Synthetic test fallback when block_name is unset: jitter non-cube up-foliage cross quads.
    vis.is_foliage()
        && !vis.is_full_cube()
        && quads
            .iter()
            .any(|q| q.normal_id == NORMAL_UP_FOLIAGE && q.cull_face.is_none())
}

#[allow(clippy::too_many_arguments)]
fn emit_custom_block_quads(
    hood: &ChunkNeighborhood,
    registry: &BlockRegistryVisuals,
    sid: u32,
    lx: i32,
    wy: i32,
    lz: i32,
    origin_x: i32,
    origin_z: i32,
    vis: &BlockVisual,
    quads: &[BakedQuad],
    emitter: SceneLight,
    upload: &mut ChunkMeshUpload,
    sources: &mut LightSources<'_>,
) {
    let Some(buf) = upload.buffer_mut(vis.render_layer) else {
        return;
    };

    let wx = origin_x + lx;
    let wz = origin_z + lz;
    let jitter = if should_jitter_foliage(vis, registry.block_name(sid), quads) {
        voxel_foliage_offset(wx, wz)
    } else {
        [0.0, 0.0, 0.0]
    };

    let bx = wx as f32 + jitter[0];
    let by = wy as f32 + jitter[1];
    let bz = wz as f32 + jitter[2];
    let grounded = if vis.is_foliage() && vis.emissive == 0 {
        let below_sid = hood.get_block(lx, wy - 1, lz);
        below_sid != 0 && registry.get(below_sid).occludes_neighbor()
    } else {
        false
    };
    let (self_bl, self_sl) = hood.get_light(lx, wy, lz);
    let emissive_light = vis.emissive >> 4;
    let flags = vis.shader_flags();
    let tint_rgb = vis.tint_kind.default_rgb();

    for q in quads {
        let (mut bl, mut sl) = (self_bl, self_sl);
        let mut light_pos = [lx, wy, lz];
        if let Some(cdir_u8) = q.cull_face
            && let Some(cdir) = face_dir_from_u8(cdir_u8)
        {
            let [nx, ny, nz] = cdir.offset();
            let n_sid = hood.get_block(lx + nx, wy + ny, lz + nz);
            if n_sid != 0
                && (registry.get(n_sid).occludes_neighbor() || (vis.is_foliage() && n_sid == sid))
            {
                continue;
            }
            let (nbl, nsl) = hood.get_light(lx + nx, wy + ny, lz + nz);
            if nbl > bl {
                bl = nbl;
                light_pos = [lx + nx, wy + ny, lz + nz];
            }
            sl = sl.max(nsl);
        }
        let baked_source = if emissive_light > 0 && emissive_light >= bl {
            bl = emissive_light;
            emitter
        } else {
            sources.at(light_pos, bl)
        };

        let rgb = if q.tint_index >= 0 {
            tint_rgb
        } else {
            [255, 255, 255]
        };
        let tint_emissive = TerrainVertex::pack_tint_emissive(rgb, vis.emissive);

        // Compute per-corner AO for axis-aligned shaded faces, else full bright AO
        let mut ao_bytes: [u8; 4] = if q.shade && vis.emissive == 0 {
            if let Some(dir) = face_dir_from_u8(q.normal_id) {
                let ao4 = compute_face_ao4(hood, registry, dir, lx, wy, lz);
                [
                    AO_TABLE[(ao4 & 0x03) as usize],
                    AO_TABLE[((ao4 >> 2) & 0x03) as usize],
                    AO_TABLE[((ao4 >> 4) & 0x03) as usize],
                    AO_TABLE[((ao4 >> 6) & 0x03) as usize],
                ]
            } else {
                [240; 4]
            }
        } else {
            [255; 4]
        };

        // Subtle grounding AO for bottom vertices (`local_y <= 0.12`) on foliage quads
        // resting on an occluding block so 3D plants sit naturally on terrain.
        if grounded && q.cull_face.is_none() {
            for i in 0..4 {
                if q.positions[i][1] <= 0.12 {
                    ao_bytes[i] = ((ao_bytes[i] as u16 * 184) / 255) as u8;
                }
            }
        }

        let tile_f = q.tile_id as f32;
        let verts = [0usize, 1, 2, 3].map(|i| TerrainVertex {
            pos: [
                bx + q.positions[i][0],
                by + q.positions[i][1],
                bz + q.positions[i][2],
            ],
            normal_ao_light: TerrainVertex::with_light_sources(
                TerrainVertex::pack_normal_ao_light(q.normal_id, ao_bytes[i], bl, sl, flags),
                emitter,
                baked_source,
            ),
            uv_tile: [q.uvs[i][0], q.uvs[i][1], tile_f],
            tint_emissive,
        });

        let flip =
            (ao_bytes[0] as u16 + ao_bytes[2] as u16) < (ao_bytes[1] as u16 + ao_bytes[3] as u16);
        buf.push_quad(verts, flip);
    }
}

#[inline]
fn face_dir_from_u8(id: u8) -> Option<FaceDir> {
    match id {
        0 => Some(FaceDir::Up),
        1 => Some(FaceDir::Down),
        2 => Some(FaceDir::East),
        3 => Some(FaceDir::West),
        4 => Some(FaceDir::South),
        5 => Some(FaceDir::North),
        _ => None,
    }
}

/// Helper flag re-export so LOD mesher can tag LOD vertices cleanly.
pub const VERTEX_FLAG_LOD: u8 = BLOCK_FLAG_LOD;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::WorldStore;
    use stage_assets::{BLOCK_FLAG_FOLIAGE, BLOCK_FLAG_FULL_CUBE, BLOCK_FLAG_OCCLUDES, TintKind};
    use stage_replay::{ChunkSection, DecodedChunk};

    #[test]
    fn deterministic_foliage_jitter_is_bounded_and_vertical_safe() {
        let a = voxel_foliage_offset(10, -4);
        let b = voxel_foliage_offset(10, -4);
        assert_eq!(a, b, "offset must be deterministic");

        let mut saw_distinct = false;
        for wx in -8..=8 {
            for wz in -8..=8 {
                let off = voxel_foliage_offset(wx, wz);
                assert!((-0.25..=0.25).contains(&off[0]));
                assert!((-0.06..=0.0).contains(&off[1]));
                assert!((-0.25..=0.25).contains(&off[2]));
                if off != a {
                    saw_distinct = true;
                }
            }
        }
        assert!(
            saw_distinct,
            "different coordinates must produce varied jitter"
        );
    }

    #[test]
    fn foliage_meshing_applies_jitter_grounding_ao_and_leaf_culling() {
        let stone = BlockVisual {
            render_layer: RenderLayer::Opaque,
            face_textures: [1; 6],
            face_tint_mask: 0,
            tint_kind: TintKind::None,
            emissive: 0,
            lod_color: [128, 128, 128, 255],
            flags: BLOCK_FLAG_FULL_CUBE | BLOCK_FLAG_OCCLUDES,
            quad_start: 0,
            quad_count: 0,
        };
        let grass_quad = BakedQuad {
            positions: [
                [0.2, 1.0, 0.2],
                [0.2, 0.0, 0.2],
                [0.8, 0.0, 0.8],
                [0.8, 1.0, 0.8],
            ],
            uvs: [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
            normal_id: NORMAL_UP_FOLIAGE,
            cull_face: None,
            tile_id: 2,
            tint_index: 0,
            shade: true,
        };
        let grass = BlockVisual {
            render_layer: RenderLayer::Cutout,
            face_textures: [2; 6],
            face_tint_mask: 0,
            tint_kind: TintKind::Grass,
            emissive: 0,
            lod_color: [90, 180, 70, 255],
            flags: BLOCK_FLAG_FOLIAGE,
            quad_start: 0,
            quad_count: 1,
        };
        let leaf_cube_east = BakedQuad {
            positions: [
                [1.0, 1.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            uvs: [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
            normal_id: FaceDir::East as u8,
            cull_face: Some(FaceDir::East as u8),
            tile_id: 3,
            tint_index: 0,
            shade: true,
        };
        let leaf_cube_west = BakedQuad {
            positions: [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
            ],
            uvs: [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
            normal_id: FaceDir::West as u8,
            cull_face: Some(FaceDir::West as u8),
            tile_id: 3,
            tint_index: 0,
            shade: true,
        };
        let leaf = BlockVisual {
            render_layer: RenderLayer::Cutout,
            face_textures: [3; 6],
            face_tint_mask: 0,
            tint_kind: TintKind::Foliage,
            emissive: 0,
            lod_color: [60, 140, 50, 255],
            flags: BLOCK_FLAG_FOLIAGE,
            quad_start: 1,
            quad_count: 2,
        };

        let registry = BlockRegistryVisuals::from_raw(
            vec![BlockVisual::AIR, stone, grass, leaf],
            vec![grass_quad, leaf_cube_east, leaf_cube_west],
            vec![],
        );

        let mut sec0 = ChunkSection::empty(0);
        // Ground stone at (4, 0, 4), double-stacked foliage at (4, 1, 4) and (4, 2, 4)
        sec0.set_block(4, 0, 4, 1);
        sec0.set_block(4, 1, 4, 2);
        sec0.set_block(4, 2, 4, 2);
        // Adjacent identical leaf blocks at (8, 5, 8) and (9, 5, 8) should cull interior East/West faces
        sec0.set_block(8, 5, 8, 3);
        sec0.set_block(9, 5, 8, 3);

        let mut store = WorldStore::new(true, 1024);
        store.insert_chunk(DecodedChunk {
            cx: 0,
            cz: 0,
            min_y: 0,
            sections: vec![sec0],
        });

        let hood = store.neighborhood(0, 0).expect("neighborhood");
        let mesh = mesh_chunk_full(&hood, &registry);
        let expected_off = voxel_foliage_offset(4, 4);

        // First grass block at y=1 (4 verts), second at y=2 (4 verts), plus 2 unculled outer leaf faces (8 verts)
        assert_eq!(mesh.cutout.vertices.len(), 16);

        let v0 = mesh.cutout.vertices[0]; // top vertex of grounded grass
        let v1 = mesh.cutout.vertices[1]; // bottom vertex of grounded grass
        let v5 = mesh.cutout.vertices[5]; // bottom vertex of upper grass (not on solid ground)

        assert!((v0.pos[0] - (4.2 + expected_off[0])).abs() < 1e-5);
        assert!((v0.pos[2] - (4.2 + expected_off[2])).abs() < 1e-5);
        assert!(
            v1.ao_byte() < v0.ao_byte(),
            "grounded bottom vertex AO ({}) should be darker than top ({})",
            v1.ao_byte(),
            v0.ao_byte()
        );
        assert_eq!(
            v5.ao_byte(),
            240,
            "upper stacked plant seam must not receive grounding darkening"
        );
    }

    #[test]
    fn water_culls_faces_adjacent_to_underwater_plants_and_waterlogged_blocks() {
        use stage_assets::BLOCK_FLAG_WATER;
        use stage_assets::models::BLOCK_FLAG_WATERLOGGED;

        let water = BlockVisual {
            render_layer: RenderLayer::Translucent,
            face_textures: [1; 6],
            face_tint_mask: 0b0011_1111,
            tint_kind: TintKind::Water,
            emissive: 0,
            lod_color: [63, 118, 228, 210],
            flags: BLOCK_FLAG_WATER | BLOCK_FLAG_FULL_CUBE,
            quad_start: 0,
            quad_count: 0,
        };
        let kelp = BlockVisual {
            render_layer: RenderLayer::Cutout,
            face_textures: [2; 6],
            face_tint_mask: 0,
            tint_kind: TintKind::None,
            emissive: 0,
            lod_color: [40, 120, 40, 255],
            flags: BLOCK_FLAG_FOLIAGE | BLOCK_FLAG_WATERLOGGED,
            quad_start: 0,
            quad_count: 0,
        };
        let registry =
            BlockRegistryVisuals::from_raw(vec![BlockVisual::AIR, water, kelp], vec![], vec![]);

        // Fill a 3x3x3 cube of water with a kelp column in the center (8, 5..=7, 8).
        let mut sec_water_only = ChunkSection::empty(0);
        let mut sec_with_kelp = ChunkSection::empty(0);
        for y in 5..=7 {
            for z in 7..=9 {
                for x in 7..=9 {
                    sec_water_only.set_block(x, y, z, 1);
                    sec_with_kelp.set_block(x, y, z, 1);
                }
            }
        }
        for y in 5..=7 {
            sec_with_kelp.set_block(8, y, 8, 2);
        }

        let mut store_a = WorldStore::new(true, 1024);
        store_a.insert_chunk(DecodedChunk {
            cx: 0,
            cz: 0,
            min_y: 0,
            sections: vec![sec_water_only],
        });
        let mesh_a = mesh_chunk_full(&store_a.neighborhood(0, 0).unwrap(), &registry);

        let mut store_b = WorldStore::new(true, 1024);
        store_b.insert_chunk(DecodedChunk {
            cx: 0,
            cz: 0,
            min_y: 0,
            sections: vec![sec_with_kelp],
        });
        let mesh_b = mesh_chunk_full(&store_b.neighborhood(0, 0).unwrap(), &registry);

        // Water around the kelp column MUST cull its shared faces instead of drawing opaque vertical walls!
        // Because the center kelp column is removed from the top water layer too, only the outer shell
        // exists, and crucially NO internal vertical wall vertices appear at x=8..9, z=8..9.
        let side_wall_verts = mesh_b
            .translucent
            .vertices
            .iter()
            .filter(|v| v.normal_id() >= 2 && v.normal_id() <= 5)
            .filter(|v| v.pos[0] >= 8.0 && v.pos[0] <= 9.0 && v.pos[2] >= 8.0 && v.pos[2] <= 9.0)
            .count();
        assert_eq!(
            side_wall_verts, 0,
            "adjacent water blocks must not draw vertical walls around kelp column"
        );
        // Removing the center cell splits the 3x3 top and bottom faces from 1 quad (4 verts)
        // each into a 4-quad ring (16 verts) each = +24 verts total, with ZERO side wall verts.
        assert_eq!(
            mesh_b.translucent.vertices.len(),
            mesh_a.translucent.vertices.len() + 24,
            "only the top/bottom 3x3 ring split should change water vertex count"
        );
    }
}
