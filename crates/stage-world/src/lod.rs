//! Automatic 2x / 4x / 8x distant voxel LOD mesh generator using `LodColor`
//! and downsampled surface columns with cliff skirts for gap-free horizons up to 256+ chunks.

use stage_assets::{
    BLOCK_FLAG_LOD, BLOCK_FLAG_WATER, BlockRegistryVisuals, FaceDir, RenderLayer, TILE_WHITE,
};

use crate::mesher::{ChunkMeshUpload, MeshKind, TerrainVertex};
use crate::store::ChunkNeighborhood;

#[derive(Clone, Copy, Default)]
struct SurfaceSample {
    has_solid: bool,
    solid_y: i32,
    solid_rgb: [u8; 3],
    solid_emissive: u8,
    has_water: bool,
    water_y: i32,
    water_rgb: [u8; 3],
}

/// Normalizes any requested LOD step to supported powers of two (`2`, `4`, or `8`).
#[inline]
pub fn normalize_lod_step(step: u8) -> u8 {
    if step <= 2 {
        2
    } else if step <= 4 {
        4
    } else {
        8
    }
}

/// Generates a coarse 2x / 4x / 8x voxel LOD mesh for a chunk column.
/// Opaque/cutout terrain is emitted into `upload.opaque` (with `BLOCK_FLAG_LOD` and `TILE_WHITE`),
/// while distant water surfaces are emitted into `upload.translucent` (`BLOCK_FLAG_WATER | BLOCK_FLAG_LOD`).
pub fn mesh_chunk_lod(
    hood: &ChunkNeighborhood,
    registry: &BlockRegistryVisuals,
    raw_step: u8,
) -> ChunkMeshUpload {
    let step = normalize_lod_step(raw_step);
    let step_i = step as i32;
    let cells = (16 / step) as usize; // 8, 4, or 2
    let grid_dim = cells + 2; // 1-cell border ring for seamless cliff skirts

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

    let mut upload =
        ChunkMeshUpload::empty(cx, cz, MeshKind::Lod(step), min_y_bound, max_y_bound);

    if center.min_non_air_y >= center.max_non_air_y {
        return upload;
    }

    // Sample downsampled surface grid including 1-cell border from neighbors.
    let mut grid = vec![SurfaceSample::default(); grid_dim * grid_dim];
    for gz in 0..grid_dim {
        let local_z0 = (gz as i32 - 1) * step_i;
        for gx in 0..grid_dim {
            let local_x0 = (gx as i32 - 1) * step_i;
            grid[gz * grid_dim + gx] = sample_coarse_cell(hood, registry, local_x0, local_z0, step_i);
        }
    }

    let step_f = step as f32;
    let tile_white = TILE_WHITE as f32;

    for gz in 0..cells {
        let g_row = (gz + 1) * grid_dim;
        let wz0 = (origin_z + (gz as i32) * step_i) as f32;
        let wz1 = wz0 + step_f;

        for gx in 0..cells {
            let cell = grid[g_row + (gx + 1)];
            let wx0 = (origin_x + (gx as i32) * step_i) as f32;
            let wx1 = wx0 + step_f;

            if cell.has_solid {
                let top_y = (cell.solid_y + 1) as f32;
                let tint = TerrainVertex::pack_tint_emissive(cell.solid_rgb, cell.solid_emissive);
                let nl_top = TerrainVertex::pack_normal_ao_light(
                    FaceDir::Up as u8,
                    255,
                    cell.solid_emissive >> 4,
                    15,
                    BLOCK_FLAG_LOD,
                );

                // Top +Y face
                let top_verts = [
                    TerrainVertex {
                        pos: [wx0, top_y, wz0],
                        normal_ao_light: nl_top,
                        uv_tile: [0.0, 0.0, tile_white],
                        tint_emissive: tint,
                    },
                    TerrainVertex {
                        pos: [wx0, top_y, wz1],
                        normal_ao_light: nl_top,
                        uv_tile: [0.0, 1.0, tile_white],
                        tint_emissive: tint,
                    },
                    TerrainVertex {
                        pos: [wx1, top_y, wz1],
                        normal_ao_light: nl_top,
                        uv_tile: [1.0, 1.0, tile_white],
                        tint_emissive: tint,
                    },
                    TerrainVertex {
                        pos: [wx1, top_y, wz0],
                        normal_ao_light: nl_top,
                        uv_tile: [1.0, 0.0, tile_white],
                        tint_emissive: tint,
                    },
                ];
                upload.opaque.push_quad(top_verts, false);

                // 4 side cliff skirts wherever this cell rises above its neighbor
                let neighbors: [(FaceDir, SurfaceSample); 4] = [
                    (FaceDir::East, grid[g_row + (gx + 2)]),
                    (FaceDir::West, grid[g_row + gx]),
                    (FaceDir::South, grid[(gz + 2) * grid_dim + (gx + 1)]),
                    (FaceDir::North, grid[gz * grid_dim + (gx + 1)]),
                ];

                for (dir, nb) in neighbors {
                    let bot_y = if nb.has_solid {
                        if nb.solid_y >= cell.solid_y {
                            continue;
                        }
                        (nb.solid_y + 1) as f32
                    } else {
                        // Chunk edge without neighbor: drop a clean skirt of `step` blocks
                        (cell.solid_y + 1 - step_i.max(2)) as f32
                    };

                    let nl_side = TerrainVertex::pack_normal_ao_light(
                        dir as u8,
                        220,
                        cell.solid_emissive >> 4,
                        14,
                        BLOCK_FLAG_LOD,
                    );
                    let positions: [[f32; 3]; 4] = match dir {
                        FaceDir::East => [
                            [wx1, top_y, wz1],
                            [wx1, bot_y, wz1],
                            [wx1, bot_y, wz0],
                            [wx1, top_y, wz0],
                        ],
                        FaceDir::West => [
                            [wx0, top_y, wz0],
                            [wx0, bot_y, wz0],
                            [wx0, bot_y, wz1],
                            [wx0, top_y, wz1],
                        ],
                        FaceDir::South => [
                            [wx0, top_y, wz1],
                            [wx0, bot_y, wz1],
                            [wx1, bot_y, wz1],
                            [wx1, top_y, wz1],
                        ],
                        FaceDir::North => [
                            [wx1, top_y, wz0],
                            [wx1, bot_y, wz0],
                            [wx0, bot_y, wz0],
                            [wx0, top_y, wz0],
                        ],
                        _ => unreachable!(),
                    };
                    let uvs = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
                    let side_verts = [0usize, 1, 2, 3].map(|i| TerrainVertex {
                        pos: positions[i],
                        normal_ao_light: nl_side,
                        uv_tile: [uvs[i][0], uvs[i][1], tile_white],
                        tint_emissive: tint,
                    });
                    upload.opaque.push_quad(side_verts, false);
                }
            }

            if cell.has_water && (!cell.has_solid || cell.water_y >= cell.solid_y) {
                let wy = (cell.water_y as f32) + 0.88;
                let tint = TerrainVertex::pack_tint_emissive(cell.water_rgb, 0);
                let nl_water = TerrainVertex::pack_normal_ao_light(
                    FaceDir::Up as u8,
                    255,
                    0,
                    15,
                    BLOCK_FLAG_WATER | BLOCK_FLAG_LOD,
                );
                let w_verts = [
                    TerrainVertex {
                        pos: [wx0, wy, wz0],
                        normal_ao_light: nl_water,
                        uv_tile: [0.0, 0.0, tile_white],
                        tint_emissive: tint,
                    },
                    TerrainVertex {
                        pos: [wx0, wy, wz1],
                        normal_ao_light: nl_water,
                        uv_tile: [0.0, 1.0, tile_white],
                        tint_emissive: tint,
                    },
                    TerrainVertex {
                        pos: [wx1, wy, wz1],
                        normal_ao_light: nl_water,
                        uv_tile: [1.0, 1.0, tile_white],
                        tint_emissive: tint,
                    },
                    TerrainVertex {
                        pos: [wx1, wy, wz0],
                        normal_ao_light: nl_water,
                        uv_tile: [1.0, 0.0, tile_white],
                        tint_emissive: tint,
                    },
                ];
                upload.translucent.push_quad(w_verts, false);
            }
        }
    }

    upload
}

fn sample_coarse_cell(
    hood: &ChunkNeighborhood,
    registry: &BlockRegistryVisuals,
    local_x0: i32,
    local_z0: i32,
    step: i32,
) -> SurfaceSample {
    // Pick up to 4 representative columns inside the coarse `step x step` footprint
    // for fast, anti-aliased surface height & color averaging.
    let offsets: [(i32, i32); 4] = if step <= 2 {
        [(0, 0), (1, 0), (0, 1), (1, 1)]
    } else {
        let q1 = step / 4;
        let q3 = (step * 3) / 4;
        [(q1, q1), (q3, q1), (q1, q3), (q3, q3)]
    };

    let center = hood.center();
    let scan_max = center.max_non_air_y.min(center.max_y());
    let scan_min = center.min_non_air_y.max(center.min_y());
    if scan_min >= scan_max {
        return SurfaceSample::default();
    }

    let mut solid_count = 0u32;
    let mut best_solid_y = i32::MIN;
    let mut sr = 0u32;
    let mut sg = 0u32;
    let mut sb = 0u32;
    let mut max_emissive = 0u8;

    let mut water_count = 0u32;
    let mut best_water_y = i32::MIN;
    let mut wr = 0u32;
    let mut wg = 0u32;
    let mut wb = 0u32;

    for (ox, oz) in offsets {
        let lx = local_x0 + ox;
        let lz = local_z0 + oz;
        // Clamp neighbor probes to the 3x3 neighborhood range `[-16..31]`
        if !(-16..32).contains(&lx) || !(-16..32).contains(&lz) {
            continue;
        }

        let mut found_water_here = false;
        for wy in (scan_min..scan_max).rev() {
            let sid = hood.get_block(lx, wy, lz);
            if sid == 0 {
                continue;
            }
            let vis = registry.get(sid);
            if vis.is_air() {
                continue;
            }
            if vis.is_water() {
                if !found_water_here {
                    found_water_here = true;
                    water_count += 1;
                    best_water_y = best_water_y.max(wy);
                    wr += vis.lod_color[0] as u32;
                    wg += vis.lod_color[1] as u32;
                    wb += vis.lod_color[2] as u32;
                }
                continue;
            }
            if matches!(
                vis.render_layer,
                RenderLayer::Opaque | RenderLayer::Cutout | RenderLayer::Translucent
            ) {
                solid_count += 1;
                best_solid_y = best_solid_y.max(wy);
                sr += vis.lod_color[0] as u32;
                sg += vis.lod_color[1] as u32;
                sb += vis.lod_color[2] as u32;
                max_emissive = max_emissive.max(vis.emissive);
                break;
            }
        }
    }

    let mut out = SurfaceSample::default();
    if let (Some(r), Some(g), Some(b)) = (
        sr.checked_div(solid_count),
        sg.checked_div(solid_count),
        sb.checked_div(solid_count),
    ) {
        out.has_solid = true;
        out.solid_y = best_solid_y;
        out.solid_rgb = [r as u8, g as u8, b as u8];
        out.solid_emissive = max_emissive;
    }
    if let (Some(r), Some(g), Some(b)) = (
        wr.checked_div(water_count),
        wg.checked_div(water_count),
        wb.checked_div(water_count),
    ) {
        out.has_water = true;
        out.water_y = best_water_y;
        out.water_rgb = [r as u8, g as u8, b as u8];
    }
    out
}
