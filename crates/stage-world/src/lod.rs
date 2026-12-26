//! Automatic 2x / 4x / 8x distant voxel LOD mesh generator using `LodColor`
//! and downsampled surface columns with cliff skirts for gap-free horizons up to 256+ chunks.

use stage_assets::{
    BLOCK_FLAG_LOD, BLOCK_FLAG_WATER, BlockRegistryVisuals, FaceDir, RenderLayer, TILE_WHITE,
};

use stage_types::SceneLight;

use crate::lighting::LightSources;
use crate::mesher::{ChunkMeshUpload, MeshKind, TerrainVertex};
use crate::store::ChunkNeighborhood;

#[derive(Clone, Copy, Default)]
struct SurfaceSample {
    has_solid: bool,
    solid_y: i32,
    solid_rgb: [u8; 3],
    solid_emissive: u8,
    emitter: SceneLight,
    solid_light: SampleLight,
    has_water: bool,
    water_y: i32,
    water_rgb: [u8; 3],
    water_light: SampleLight,
    mixed_water: bool,
}

#[derive(Clone, Copy, Default)]
struct SampleLight {
    block: u8,
    sky: u8,
    source: SceneLight,
}

#[derive(Default)]
struct LightSample {
    strongest: u8,
    source_pos: [i32; 3],
    sky_sum: u16,
    count: u16,
}

impl LightSample {
    fn add(&mut self, pos: [i32; 3], (block, sky): (u8, u8)) {
        if block > self.strongest {
            self.strongest = block;
            self.source_pos = pos;
        }
        self.sky_sum += u16::from(sky);
        self.count += 1;
    }

    fn finish(&self, sources: &mut LightSources<'_>) -> SampleLight {
        SampleLight {
            block: self.strongest,
            sky: self.sky_sum.checked_div(self.count).unwrap_or(0) as u8,
            source: sources.at(self.source_pos, self.strongest),
        }
    }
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
    let mut step_i = i32::from(step);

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

    let mut upload = ChunkMeshUpload::empty(cx, cz, MeshKind::Lod(step), min_y_bound, max_y_bound);

    if center.min_non_air_y >= center.max_non_air_y {
        return upload;
    }

    let mut sources = LightSources::new(hood, registry);
    let mut grid = sample_grid(hood, registry, step_i, &mut sources);
    let has_shore = grid.iter().any(|cell| cell.has_water)
        && grid
            .iter()
            .any(|cell| cell.mixed_water || cell.has_solid && !cell.has_water);
    if has_shore {
        // Keep the true column footprints on shorelines so a coarse tile cannot paint
        // water across land or push a dry cliff through the adjacent water surface.
        step_i = 1;
        grid = sample_grid(hood, registry, step_i, &mut sources);
    }
    let cells = (16 / step_i) as usize;
    let grid_dim = cells + 2;

    let step_f = step_i as f32;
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
                let nl_top = TerrainVertex::with_light_sources(
                    TerrainVertex::pack_normal_ao_light(
                        FaceDir::Up as u8,
                        255,
                        cell.solid_light.block,
                        cell.solid_light.sky,
                        BLOCK_FLAG_LOD,
                    ),
                    cell.emitter,
                    cell.solid_light.source,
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

                    let nl_side = TerrainVertex::with_light_sources(
                        TerrainVertex::pack_normal_ao_light(
                            dir as u8,
                            220,
                            cell.solid_light.block,
                            cell.solid_light.sky,
                            BLOCK_FLAG_LOD,
                        ),
                        SceneLight::Other,
                        cell.solid_light.source,
                    );
                    let side_tint = TerrainVertex::pack_tint_emissive(cell.solid_rgb, 0);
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
                        tint_emissive: side_tint,
                    });
                    upload.opaque.push_quad(side_verts, false);
                }
            }

            if cell.has_water && (!cell.has_solid || cell.water_y > cell.solid_y) {
                let wy = (cell.water_y as f32) + 0.88;
                let tint = TerrainVertex::pack_tint_emissive(cell.water_rgb, 0);
                let nl_water = TerrainVertex::with_light_sources(
                    TerrainVertex::pack_normal_ao_light(
                        FaceDir::Up as u8,
                        255,
                        cell.water_light.block,
                        cell.water_light.sky,
                        BLOCK_FLAG_WATER | BLOCK_FLAG_LOD,
                    ),
                    SceneLight::Other,
                    cell.water_light.source,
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

fn sample_grid(
    hood: &ChunkNeighborhood,
    registry: &BlockRegistryVisuals,
    step: i32,
    sources: &mut LightSources<'_>,
) -> Vec<SurfaceSample> {
    let dim = (16 / step + 2) as usize;
    let mut grid = Vec::with_capacity(dim * dim);
    for z in 0..dim {
        for x in 0..dim {
            grid.push(sample_coarse_cell(
                hood,
                registry,
                (x as i32 - 1) * step,
                (z as i32 - 1) * step,
                step,
                sources,
            ));
        }
    }
    grid
}

fn sample_coarse_cell(
    hood: &ChunkNeighborhood,
    registry: &BlockRegistryVisuals,
    local_x0: i32,
    local_z0: i32,
    step: i32,
    sources: &mut LightSources<'_>,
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

    let mut solid_count = 0u32;
    let mut best_solid_y = i32::MIN;
    let mut sr = 0u32;
    let mut sg = 0u32;
    let mut sb = 0u32;
    let mut emissive_sum = 0u32;
    let mut max_emissive = 0u8;
    let mut emitter = SceneLight::Other;
    let mut solid_light = LightSample::default();
    let mut water_light = LightSample::default();

    let mut water_count = 0u32;
    let mut best_water_y = i32::MIN;
    let mut lowest_water_y = i32::MAX;
    let mut wr = 0u32;
    let mut wg = 0u32;
    let mut wb = 0u32;

    let sample_count = if step == 1 { 1 } else { 4 };
    for (ox, oz) in offsets.into_iter().take(sample_count) {
        let lx = local_x0 + ox;
        let lz = local_z0 + oz;
        // Clamp neighbor probes to the 3x3 neighborhood range `[-16..31]`
        if !(-16..32).contains(&lx) || !(-16..32).contains(&lz) {
            continue;
        }
        // Use the probed column's own Y bounds so neighbor heights are never
        // clipped or missed when adjacent chunks are taller or shorter than center.
        let Some((col_min, col_max)) = hood.column_y_bounds(lx, lz) else {
            continue;
        };

        let mut found_water_here = false;
        for wy in (col_min..col_max).rev() {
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
                    lowest_water_y = lowest_water_y.min(wy);
                    let pos = [lx, wy + 1, lz];
                    water_light.add(pos, hood.get_light(pos[0], pos[1], pos[2]));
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
                let pos = [lx, wy + 1, lz];
                solid_light.add(pos, hood.get_light(pos[0], pos[1], pos[2]));
                if vis.emissive > 0 {
                    emissive_sum += vis.emissive as u32;
                    if vis.emissive > max_emissive {
                        max_emissive = vis.emissive;
                        emitter = registry.light_source(sid);
                    }
                }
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
        let avg_emissive = (emissive_sum / solid_count) as u8;
        out.has_solid = true;
        out.solid_y = best_solid_y;
        out.solid_rgb = [r as u8, g as u8, b as u8];
        out.solid_emissive = avg_emissive;
        out.emitter = if avg_emissive > 0 {
            emitter
        } else {
            SceneLight::Other
        };
        out.solid_light = solid_light.finish(sources);
        if avg_emissive >> 4 > out.solid_light.block {
            out.solid_light.block = avg_emissive >> 4;
            out.solid_light.source = emitter;
        }
    }
    if let (Some(r), Some(g), Some(b)) = (
        wr.checked_div(water_count),
        wg.checked_div(water_count),
        wb.checked_div(water_count),
    ) {
        out.has_water = true;
        out.water_y = best_water_y;
        out.water_rgb = [r as u8, g as u8, b as u8];
        out.water_light = water_light.finish(sources);
        out.mixed_water = water_count < sample_count as u32 || lowest_water_y != best_water_y;
    }
    out
}
