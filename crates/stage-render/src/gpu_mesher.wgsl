// GPU Compute Chunk Mesher (WGSL)
// Workgroup size: 4x4x4 -> 4x4x4 = 64 workgroups per 16x16x16 section (4,096 voxels).
// Emits TerrainVertex-compatible 32-byte vertices directly into layer storage buffers.

const VIS_FLAG_FULL_CUBE: u32   = 1u << 0u;
const VIS_FLAG_OCCLUDES: u32    = 1u << 1u;
const VIS_FLAG_WATER: u32       = 1u << 2u;
const VIS_FLAG_WATERLOGGED: u32 = 1u << 3u;
const VIS_FLAG_CUTOUT: u32      = 1u << 4u;
const VIS_FLAG_TRANSLUCENT: u32 = 1u << 5u;
const VIS_FLAG_EMISSIVE: u32    = 1u << 6u;
const VIS_FLAG_FOLIAGE: u32     = 1u << 7u;
const VIS_FLAG_GLASS: u32       = 1u << 8u;

// TerrainVertex normal_id constants matching stage_render::types
const NORMAL_POS_Y: u32 = 0u;
const NORMAL_NEG_Y: u32 = 1u;
const NORMAL_POS_X: u32 = 2u;
const NORMAL_NEG_X: u32 = 3u;
const NORMAL_POS_Z: u32 = 4u;
const NORMAL_NEG_Z: u32 = 5u;

// TerrainVertex material flag bits (shifted to bits 24..32)
const MAT_FLAG_WATER: u32   = 1u << 0u;
const MAT_FLAG_FOLIAGE: u32 = 1u << 1u;
const MAT_FLAG_GLASS: u32   = 1u << 3u;

const PADDED_DIM: i32 = 18;

// Exact 32-byte match for Rust TerrainVertex (no vec3 alignment padding).
struct GpuTerrainVertex {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    normal_ao_light: u32,
    u: f32,
    v: f32,
    tile: f32,
    tint_emissive: u32,
};

// Exact 64-byte match for Rust GpuBlockVisual.
struct GpuBlockVisual {
    flags: u32,
    layer: u32, // 0 = Opaque, 1 = Cutout, 2 = Translucent
    face_tiles: array<u32, 6>, // +X, -X, +Y, -Y, +Z, -Z
    face_tints: array<u32, 6>, // packed RGBA8 tint per face
    light_emission_and_source: u32,
    _pad: u32,
};

struct SectionUniforms {
    chunk_origin_x: i32,
    chunk_origin_y: i32,
    chunk_origin_z: i32,
    section_y: i32,
    max_quads_per_layer: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> visuals: array<GpuBlockVisual>;
@group(0) @binding(1) var<storage, read> padded_input: array<u32>; // [0..5832] blocks, [5832..11664] light
@group(0) @binding(2) var<uniform> uniforms: SectionUniforms;
@group(0) @binding(3) var<storage, read_write> counters: array<atomic<u32>, 3>;
@group(0) @binding(4) var<storage, read_write> out_data: array<u32>; // 3 vertex regions (8 u32/vert) + 3 index regions

const PADDED_LEN: u32 = 5832u;

fn pad_idx(x: i32, y: i32, z: i32) -> u32 {
    return u32((y * PADDED_DIM + z) * PADDED_DIM + x);
}

fn read_block(idx: u32) -> u32 {
    return padded_input[idx];
}

fn read_light(idx: u32) -> u32 {
    return padded_input[PADDED_LEN + idx];
}

fn get_visual(state_id: u32) -> GpuBlockVisual {
    let count = arrayLength(&visuals);
    if (state_id >= count) {
        return visuals[0u];
    }
    return visuals[state_id];
}

fn is_occluder_at(px: i32, py: i32, pz: i32) -> bool {
    let s = read_block(pad_idx(px, py, pz));
    let v = get_visual(s);
    return (v.flags & VIS_FLAG_OCCLUDES) != 0u;
}

fn pack_normal_ao_light(
    normal_id: u32,
    ao: u32,
    block_light: u32,
    sky_light: u32,
    mat_flags: u32,
) -> u32 {
    return (normal_id & 7u)
        | ((ao & 255u) << 8u)
        | ((min(block_light, 15u)) << 16u)
        | ((min(sky_light, 15u)) << 20u)
        | ((mat_flags & 255u) << 24u);
}

fn ao_level_to_u8(level: u32) -> u32 {
    switch level {
        case 0u: { return 96u; }
        case 1u: { return 150u; }
        case 2u: { return 204u; }
        default: { return 255u; }
    }
}

fn vertex_ao(px: i32, py: i32, pz: i32, n: vec3<i32>, u_dir: vec3<i32>, v_dir: vec3<i32>, su: i32, sv: i32) -> u32 {
    let base = vec3<i32>(px, py, pz) + n;
    let s1 = is_occluder_at(base.x + u_dir.x * su, base.y + u_dir.y * su, base.z + u_dir.z * su);
    let s2 = is_occluder_at(base.x + v_dir.x * sv, base.y + v_dir.y * sv, base.z + v_dir.z * sv);
    if (s1 && s2) {
        return ao_level_to_u8(0u);
    }
    let c = is_occluder_at(
        base.x + u_dir.x * su + v_dir.x * sv,
        base.y + u_dir.y * su + v_dir.y * sv,
        base.z + u_dir.z * su + v_dir.z * sv,
    );
    let occ = select(0u, 1u, s1) + select(0u, 1u, s2) + select(0u, 1u, c);
    return ao_level_to_u8(3u - occ);
}

fn write_vertex(base_u32: u32, v: GpuTerrainVertex) {
    out_data[base_u32 + 0u] = bitcast<u32>(v.pos_x);
    out_data[base_u32 + 1u] = bitcast<u32>(v.pos_y);
    out_data[base_u32 + 2u] = bitcast<u32>(v.pos_z);
    out_data[base_u32 + 3u] = v.normal_ao_light;
    out_data[base_u32 + 4u] = bitcast<u32>(v.u);
    out_data[base_u32 + 5u] = bitcast<u32>(v.v);
    out_data[base_u32 + 6u] = bitcast<u32>(v.tile);
    out_data[base_u32 + 7u] = v.tint_emissive;
}

fn write_quad(
    layer: u32,
    v0: GpuTerrainVertex,
    v1: GpuTerrainVertex,
    v2: GpuTerrainVertex,
    v3: GpuTerrainVertex,
    flip_diag: bool,
) {
    let q = atomicAdd(&counters[layer], 1u);
    if (q >= uniforms.max_quads_per_layer) {
        return;
    }
    let vb = q * 4u;
    let ib = q * 6u;

    let i0 = vb;
    let i1 = vb + 1u;
    let i2 = vb + 2u;
    let i3 = vb + 3u;

    var idx0 = i0;
    var idx1 = i1;
    var idx2 = i2;
    var idx3 = i0;
    var idx4 = i2;
    var idx5 = i3;
    if (flip_diag) {
        idx0 = i1;
        idx1 = i2;
        idx2 = i3;
        idx3 = i1;
        idx4 = i3;
        idx5 = i0;
    }

    let vert_stride_per_layer = uniforms.max_quads_per_layer * 32u; // 4 verts * 8 u32/vert
    let v_base = layer * vert_stride_per_layer + vb * 8u;
    write_vertex(v_base + 0u, v0);
    write_vertex(v_base + 8u, v1);
    write_vertex(v_base + 16u, v2);
    write_vertex(v_base + 24u, v3);

    let ind_region_base = 3u * vert_stride_per_layer;
    let ind_stride_per_layer = uniforms.max_quads_per_layer * 6u;
    let i_base = ind_region_base + layer * ind_stride_per_layer + ib;
    out_data[i_base + 0u] = idx0;
    out_data[i_base + 1u] = idx1;
    out_data[i_base + 2u] = idx2;
    out_data[i_base + 3u] = idx3;
    out_data[i_base + 4u] = idx4;
    out_data[i_base + 5u] = idx5;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 16u || gid.y >= 16u || gid.z >= 16u) {
        return;
    }

    let lx = i32(gid.x);
    let ly = i32(gid.y);
    let lz = i32(gid.z);
    let px = lx + 1;
    let py = ly + 1;
    let pz = lz + 1;

    let state_id = read_block(pad_idx(px, py, pz));
    if (state_id == 0u) {
        return;
    }

    let vis = get_visual(state_id);
    if ((vis.flags & VIS_FLAG_FULL_CUBE) == 0u) {
        return;
    }

    let is_water = (vis.flags & VIS_FLAG_WATER) != 0u;
    let is_translucent = (vis.flags & VIS_FLAG_TRANSLUCENT) != 0u;
    let is_foliage = (vis.flags & VIS_FLAG_FOLIAGE) != 0u;
    let is_glass = (vis.flags & VIS_FLAG_GLASS) != 0u;
    let is_emissive = (vis.flags & VIS_FLAG_EMISSIVE) != 0u;

    var mat_flags: u32 = 0u;
    if (is_water) { mat_flags |= MAT_FLAG_WATER; }
    if (is_foliage) { mat_flags |= MAT_FLAG_FOLIAGE; }
    if (is_glass) { mat_flags |= MAT_FLAG_GLASS; }

    let emissive_byte = select(0u, vis.light_emission_and_source & 255u, is_emissive);
    let self_block_light = (vis.light_emission_and_source >> 8u) & 15u;
    let layer = min(vis.layer, 2u);

    let bx = f32(uniforms.chunk_origin_x + lx);
    let by = f32(uniforms.chunk_origin_y + ly);
    let bz = f32(uniforms.chunk_origin_z + lz);

    // Face order matches GpuBlockVisual.face_tiles: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z
    for (var dir: u32 = 0u; dir < 6u; dir++) {
        var n: vec3<i32>;
        var u_dir: vec3<i32>;
        var v_dir: vec3<i32>;
        var normal_id: u32;
        var c0: vec3<f32>;
        var c1: vec3<f32>;
        var c2: vec3<f32>;
        var c3: vec3<f32>;

        switch dir {
            case 0u: { // +X
                n = vec3<i32>(1, 0, 0);
                u_dir = vec3<i32>(0, 0, -1);
                v_dir = vec3<i32>(0, 1, 0);
                normal_id = NORMAL_POS_X;
                c0 = vec3<f32>(1.0, 0.0, 1.0);
                c1 = vec3<f32>(1.0, 0.0, 0.0);
                c2 = vec3<f32>(1.0, 1.0, 0.0);
                c3 = vec3<f32>(1.0, 1.0, 1.0);
            }
            case 1u: { // -X
                n = vec3<i32>(-1, 0, 0);
                u_dir = vec3<i32>(0, 0, 1);
                v_dir = vec3<i32>(0, 1, 0);
                normal_id = NORMAL_NEG_X;
                c0 = vec3<f32>(0.0, 0.0, 0.0);
                c1 = vec3<f32>(0.0, 0.0, 1.0);
                c2 = vec3<f32>(0.0, 1.0, 1.0);
                c3 = vec3<f32>(0.0, 1.0, 0.0);
            }
            case 2u: { // +Y
                n = vec3<i32>(0, 1, 0);
                u_dir = vec3<i32>(1, 0, 0);
                v_dir = vec3<i32>(0, 0, -1);
                normal_id = NORMAL_POS_Y;
                c0 = vec3<f32>(0.0, 1.0, 1.0);
                c1 = vec3<f32>(1.0, 1.0, 1.0);
                c2 = vec3<f32>(1.0, 1.0, 0.0);
                c3 = vec3<f32>(0.0, 1.0, 0.0);
            }
            case 3u: { // -Y
                n = vec3<i32>(0, -1, 0);
                u_dir = vec3<i32>(1, 0, 0);
                v_dir = vec3<i32>(0, 0, 1);
                normal_id = NORMAL_NEG_Y;
                c0 = vec3<f32>(0.0, 0.0, 0.0);
                c1 = vec3<f32>(1.0, 0.0, 0.0);
                c2 = vec3<f32>(1.0, 0.0, 1.0);
                c3 = vec3<f32>(0.0, 0.0, 1.0);
            }
            case 4u: { // +Z
                n = vec3<i32>(0, 0, 1);
                u_dir = vec3<i32>(1, 0, 0);
                v_dir = vec3<i32>(0, 1, 0);
                normal_id = NORMAL_POS_Z;
                c0 = vec3<f32>(0.0, 0.0, 1.0);
                c1 = vec3<f32>(1.0, 0.0, 1.0);
                c2 = vec3<f32>(1.0, 1.0, 1.0);
                c3 = vec3<f32>(0.0, 1.0, 1.0);
            }
            default: { // -Z
                n = vec3<i32>(0, 0, -1);
                u_dir = vec3<i32>(-1, 0, 0);
                v_dir = vec3<i32>(0, 1, 0);
                normal_id = NORMAL_NEG_Z;
                c0 = vec3<f32>(1.0, 0.0, 0.0);
                c1 = vec3<f32>(0.0, 0.0, 0.0);
                c2 = vec3<f32>(0.0, 1.0, 0.0);
                c3 = vec3<f32>(1.0, 1.0, 0.0);
            }
        }

        let n_idx = pad_idx(px + n.x, py + n.y, pz + n.z);
        let n_state = read_block(n_idx);
        let n_vis = get_visual(n_state);

        // Face culling
        if ((n_vis.flags & VIS_FLAG_OCCLUDES) != 0u) {
            continue;
        }
        if (is_water && (n_vis.flags & (VIS_FLAG_WATER | VIS_FLAG_WATERLOGGED)) != 0u) {
            continue;
        }
        if (is_translucent && !is_water && n_state == state_id) {
            continue;
        }

        let packed_light = read_light(n_idx);
        let block_light = max(packed_light & 15u, self_block_light);
        let sky_light = (packed_light >> 4u) & 15u;

        // Smooth 4-corner AO matching corner order (-u,-v), (+u,-v), (+u,+v), (-u,+v)
        let ao0 = vertex_ao(px, py, pz, n, u_dir, v_dir, -1, -1);
        let ao1 = vertex_ao(px, py, pz, n, u_dir, v_dir,  1, -1);
        let ao2 = vertex_ao(px, py, pz, n, u_dir, v_dir,  1,  1);
        let ao3 = vertex_ao(px, py, pz, n, u_dir, v_dir, -1,  1);

        let tile = f32(vis.face_tiles[dir]);
        let tint_rgb = vis.face_tints[dir] & 0x00FFFFFFu;
        let tint_emissive = tint_rgb | (emissive_byte << 24u);

        let v0 = GpuTerrainVertex(
            bx + c0.x, by + c0.y, bz + c0.z,
            pack_normal_ao_light(normal_id, ao0, block_light, sky_light, mat_flags),
            0.0, 1.0, tile, tint_emissive,
        );
        let v1 = GpuTerrainVertex(
            bx + c1.x, by + c1.y, bz + c1.z,
            pack_normal_ao_light(normal_id, ao1, block_light, sky_light, mat_flags),
            1.0, 1.0, tile, tint_emissive,
        );
        let v2 = GpuTerrainVertex(
            bx + c2.x, by + c2.y, bz + c2.z,
            pack_normal_ao_light(normal_id, ao2, block_light, sky_light, mat_flags),
            1.0, 0.0, tile, tint_emissive,
        );
        let v3 = GpuTerrainVertex(
            bx + c3.x, by + c3.y, bz + c3.z,
            pack_normal_ao_light(normal_id, ao3, block_light, sky_light, mat_flags),
            0.0, 0.0, tile, tint_emissive,
        );

        let flip_diag = (ao0 + ao2) < (ao1 + ao3);
        write_quad(layer, v0, v1, v2, v3, flip_diag);
    }
}
