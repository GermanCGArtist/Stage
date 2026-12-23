//! Procedural multi-chunk voxel Citadel generator for standalone tests and fallback preview.

use crate::types::{
    ChunkMeshUpload, MAT_FLAG_FOLIAGE, MAT_FLAG_GLASS, MAT_FLAG_WATER, MeshBufferData, MeshKind,
    NORMAL_NEG_X, NORMAL_NEG_Y, NORMAL_NEG_Z, NORMAL_POS_X, NORMAL_POS_Y, NORMAL_POS_Z,
    TerrainVertex,
};

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn push_box(
    buf: &mut MeshBufferData,
    min: [f32; 3],
    max: [f32; 3],
    tile_id: u32,
    tint: [u8; 3],
    emissive: u8,
    block_light: u8,
    sky_light: u8,
    flags: u8,
) {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    let w = (x1 - x0).max(0.25);
    let h = (y1 - y0).max(0.25);
    let d = (z1 - z0).max(0.25);
    let tint_em = TerrainVertex::pack_tint_emissive(tint[0], tint[1], tint[2], emissive);

    let faces: [(u32, [[f32; 3]; 4], [[f32; 2]; 4], u8); 6] = [
        (
            NORMAL_POS_Y,
            [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]],
            [[0.0, d], [w, d], [w, 0.0], [0.0, 0.0]],
            255,
        ),
        (
            NORMAL_NEG_Y,
            [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
            [[0.0, 0.0], [w, 0.0], [w, d], [0.0, d]],
            165,
        ),
        (
            NORMAL_POS_X,
            [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
            [[0.0, h], [d, h], [d, 0.0], [0.0, 0.0]],
            225,
        ),
        (
            NORMAL_NEG_X,
            [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
            [[0.0, h], [d, h], [d, 0.0], [0.0, 0.0]],
            215,
        ),
        (
            NORMAL_POS_Z,
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
            [[0.0, h], [w, h], [w, 0.0], [0.0, 0.0]],
            235,
        ),
        (
            NORMAL_NEG_Z,
            [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
            [[0.0, h], [w, h], [w, 0.0], [0.0, 0.0]],
            205,
        ),
    ];

    for (nid, corners, uvs, ao) in faces {
        let base = buf.vertices.len() as u32;
        let packed = TerrainVertex::pack_normal_ao_light(nid, ao, block_light, sky_light, flags)
            | if tile_id == 6 && emissive > 0 {
                let lantern = stage_types::SceneLight::Lantern as u32;
                (lantern << 4) | (lantern << 28)
            } else {
                0
            };
        for i in 0..4 {
            buf.vertices.push(TerrainVertex {
                pos: corners[i],
                normal_ao_light: packed,
                uv_tile: [uvs[i][0], uvs[i][1], tile_id as f32],
                tint_emissive: tint_em,
            });
        }
        buf.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// Builds a rich voxel Citadel scene (stone towers, slate roofs, gold trim, glowing lanterns,
/// cutout foliage trees, glass windows, and a translucent water moat) packaged as `ChunkMeshUpload`s.
pub fn build_demo_citadel_chunks() -> Vec<ChunkMeshUpload> {
    let mut opaque = MeshBufferData::default();
    let mut cutout = MeshBufferData::default();
    let mut translucent = MeshBufferData::default();

    // Grass island foundation
    push_box(
        &mut opaque,
        [-40.0, 56.0, -40.0],
        [40.0, 64.0, 40.0],
        2,
        [152, 224, 118],
        0,
        0,
        15,
        0,
    );
    // Outer stone terrace
    push_box(
        &mut opaque,
        [-28.0, 64.0, -28.0],
        [28.0, 68.0, 28.0],
        1,
        [240, 240, 245],
        0,
        0,
        15,
        0,
    );
    // Central Citadel Keep
    push_box(
        &mut opaque,
        [-14.0, 68.0, -14.0],
        [14.0, 92.0, 14.0],
        1,
        [245, 244, 240],
        0,
        2,
        15,
        0,
    );
    // Gold belt trim
    push_box(
        &mut opaque,
        [-14.5, 86.0, -14.5],
        [14.5, 88.0, 14.5],
        10,
        [255, 232, 140],
        30,
        6,
        15,
        0,
    );
    // Slate spire roof
    push_box(
        &mut opaque,
        [-12.0, 92.0, -12.0],
        [12.0, 98.0, 12.0],
        8,
        [170, 192, 230],
        0,
        0,
        15,
        0,
    );
    push_box(
        &mut opaque,
        [-6.0, 98.0, -6.0],
        [6.0, 108.0, 6.0],
        8,
        [165, 188, 226],
        0,
        0,
        15,
        0,
    );
    // Glowing HDR spire beacon
    push_box(
        &mut opaque,
        [-2.0, 108.0, -2.0],
        [2.0, 114.0, 2.0],
        6,
        [255, 220, 145],
        240,
        15,
        15,
        0,
    );

    // 4 Corner towers + warm lanterns + foliage trees
    for &(sx, sz) in &[
        (-24.0_f32, -24.0_f32),
        (24.0, -24.0),
        (-24.0, 24.0),
        (24.0, 24.0),
    ] {
        push_box(
            &mut opaque,
            [sx - 4.0, 68.0, sz - 4.0],
            [sx + 4.0, 84.0, sz + 4.0],
            1,
            [236, 236, 240],
            0,
            4,
            15,
            0,
        );
        push_box(
            &mut opaque,
            [sx - 5.0, 84.0, sz - 5.0],
            [sx + 5.0, 88.0, sz + 5.0],
            8,
            [175, 195, 235],
            0,
            0,
            15,
            0,
        );
        // Emissive HDR lantern
        push_box(
            &mut opaque,
            [sx - 1.2, 88.0, sz - 1.2],
            [sx + 1.2, 90.8, sz + 1.2],
            6,
            [255, 200, 120],
            220,
            15,
            15,
            0,
        );
        // Cutout foliage bush/tree next to terrace
        let tx = sx * 1.42;
        let tz = sz * 1.42;
        push_box(
            &mut opaque,
            [tx - 0.6, 64.0, tz - 0.6],
            [tx + 0.6, 70.0, tz + 0.6],
            4,
            [185, 145, 105],
            0,
            0,
            15,
            0,
        );
        push_box(
            &mut cutout,
            [tx - 3.0, 69.0, tz - 3.0],
            [tx + 3.0, 75.0, tz + 3.0],
            9,
            [132, 215, 108],
            0,
            0,
            15,
            MAT_FLAG_FOLIAGE,
        );
    }

    // Translucent glass windows on keep front
    push_box(
        &mut translucent,
        [-4.0, 74.0, 14.05],
        [4.0, 83.0, 14.35],
        7,
        [190, 235, 255],
        0,
        6,
        15,
        MAT_FLAG_GLASS,
    );

    // Translucent water moat surrounding island
    push_box(
        &mut translucent,
        [-72.0, 61.5, -72.0],
        [72.0, 62.6, 72.0],
        5,
        [80, 195, 230],
        0,
        0,
        15,
        MAT_FLAG_WATER,
    );

    vec![ChunkMeshUpload {
        cx: 0,
        cz: 0,
        kind: MeshKind::Full,
        aabb_min: [-72.0, 56.0, -72.0],
        aabb_max: [72.0, 114.0, 72.0],
        opaque,
        cutout,
        translucent,
    }]
}
