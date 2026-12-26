//! Stage streaming chunk world store, multi-threaded greedy mesher, far voxel LOD
//! generator, and background mesh scheduler.

mod anvil;
mod budget;
pub mod dh_lod;
mod horizon;
mod lighting;
pub mod lod;
pub mod manager;
pub mod mesher;
mod saved_terrain;
pub mod store;

pub use anvil::SavedWorld;
pub use dh_lod::{
    DistantHorizonsDb, DistantHorizonsInfo, discover_distant_horizons,
    discover_distant_horizons_for_replay,
};
pub use lod::{mesh_chunk_lod, normalize_lod_step};
pub use manager::{WorldMeshManager, WorldMeshUpdates, WorldStats};
pub use mesher::{
    ChunkMeshUpload, MeshBufferData, MeshKind, TerrainVertex, VERTEX_FLAG_LOD, mesh_chunk_full,
};
pub use store::{
    ChunkColumn, ChunkNeighborhood, PreparedChunk, WorldStore, compute_chunk_content_hash,
};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use glam::Vec3;
    use stage_assets::{
        BLOCK_FLAG_FULL_CUBE, BLOCK_FLAG_OCCLUDES, BLOCK_FLAG_WATER, BakedQuad,
        BlockRegistryVisuals, BlockVisual, FaceDir, RenderLayer, TILE_WHITE, TintKind,
    };
    use stage_replay::{ChunkSection, DecodedChunk};
    use stage_types::{SceneLight, WorldRenderSettings};

    use super::*;

    pub(crate) fn synthetic_registry() -> Arc<BlockRegistryVisuals> {
        // State 0: Air
        // State 1: Stone (opaque full cube, tile 2)
        // State 2: Water (translucent full cube, tile 3)
        // State 3: Torch (cutout custom baked quad, emissive 255)
        let torch_quad = BakedQuad {
            positions: [
                [0.4375, 0.625, 0.5625],
                [0.4375, 0.0, 0.5625],
                [0.5625, 0.0, 0.5625],
                [0.5625, 0.625, 0.5625],
            ],
            uvs: [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
            normal_id: FaceDir::South as u8,
            cull_face: None,
            tile_id: 4,
            tint_index: -1,
            shade: false,
        };

        let visuals = vec![
            BlockVisual::AIR,
            BlockVisual {
                render_layer: RenderLayer::Opaque,
                face_textures: [2; 6],
                face_tint_mask: 0,
                tint_kind: TintKind::None,
                emissive: 0,
                lod_color: [128, 128, 128, 255],
                flags: BLOCK_FLAG_FULL_CUBE | BLOCK_FLAG_OCCLUDES,
                quad_start: 0,
                quad_count: 0,
            },
            BlockVisual {
                render_layer: RenderLayer::Translucent,
                face_textures: [3; 6],
                face_tint_mask: 0b0011_1111,
                tint_kind: TintKind::Water,
                emissive: 0,
                lod_color: [63, 118, 228, 200],
                flags: BLOCK_FLAG_FULL_CUBE | BLOCK_FLAG_WATER,
                quad_start: 0,
                quad_count: 0,
            },
            BlockVisual {
                render_layer: RenderLayer::Cutout,
                face_textures: [4; 6],
                face_tint_mask: 0,
                tint_kind: TintKind::None,
                emissive: 255,
                lod_color: [255, 220, 120, 255],
                flags: 0,
                quad_start: 0,
                quad_count: 1,
            },
        ];

        Arc::new(BlockRegistryVisuals::from_raw(
            visuals,
            vec![torch_quad],
            Vec::new(),
        ))
    }

    fn flat_chunk(cx: i32, cz: i32, top_y: i32, block_id: u32) -> DecodedChunk {
        let mut sec0 = ChunkSection::empty(0);
        for y in 0..=top_y.clamp(0, 15) as usize {
            for z in 0..16 {
                for x in 0..16 {
                    sec0.set_block(x, y, z, block_id);
                }
            }
        }
        DecodedChunk {
            cx,
            cz,
            min_y: 0,
            sections: vec![sec0],
        }
    }

    #[test]
    fn terrain_vertex_is_exact_32_bytes_and_packing_roundtrips() {
        assert_eq!(std::mem::size_of::<TerrainVertex>(), 32);
        let nl = TerrainVertex::pack_normal_ao_light(2, 202, 12, 15, 0b0101);
        let v = TerrainVertex {
            pos: [1.0, 2.0, 3.0],
            normal_ao_light: nl,
            uv_tile: [4.0, 2.0, 17.0],
            tint_emissive: TerrainVertex::pack_tint_emissive([120, 180, 90], 255),
        };
        assert_eq!(v.normal_id(), 2);
        assert_eq!(v.ao_byte(), 202);
        assert_eq!((v.normal_ao_light >> 16) & 0x0F, 12);
        assert_eq!((v.normal_ao_light >> 20) & 0x0F, 15);
        assert_eq!(v.flags(), 0b0101);
        assert_eq!(v.tint_emissive >> 24, 255);
    }

    #[test]
    fn greedy_mesher_merges_flat_slab_culls_cross_chunk_and_computes_ao() {
        let reg = synthetic_registry();
        let mut store = WorldStore::new(true, 1024);

        // 16x16x1 flat stone slab at y=0 in chunk (0, 0)
        store.insert_chunk(flat_chunk(0, 0, 0, 1));
        let hood_alone = store.neighborhood(0, 0).unwrap();
        let mesh_alone = mesh_chunk_full(&hood_alone, &reg);

        // Greedy meshing should merge the entire 16x16 top face into ONE quad (4 verts, 6 indices),
        // bottom into ONE quad, and 4 sides into ONE quad each => exactly 6 quads = 24 verts!
        assert_eq!(mesh_alone.opaque.vertices.len(), 24);
        assert_eq!(mesh_alone.opaque.indices.len(), 36);

        // Insert neighboring stone chunk at (1, 0): the +X border face of (0, 0) must be culled!
        store.insert_chunk(flat_chunk(1, 0, 0, 1));
        let hood_with_east = store.neighborhood(0, 0).unwrap();
        let mesh_culled = mesh_chunk_full(&hood_with_east, &reg);
        // 5 quads left instead of 6 => 20 verts!
        assert_eq!(mesh_culled.opaque.vertices.len(), 20);
        assert_eq!(mesh_culled.opaque.indices.len(), 30);

        // Place a single stone block at (5, 1, 5) above the slab -> creates darkened AO corners on (4..6, 0, 4..6)!
        assert!(store.set_block(5, 1, 5, 1));
        // Also place a cutout torch at (10, 1, 10) and water at (2, 1, 2)
        assert!(store.set_block(10, 1, 10, 3));
        assert!(store.set_block(2, 1, 2, 2));

        let hood_ao = store.neighborhood(0, 0).unwrap();
        let mesh_ao = mesh_chunk_full(&hood_ao, &reg);

        // Verify AO darkened at least one vertex (< 255) on the floor around the pillar
        let min_ao = mesh_ao
            .opaque
            .vertices
            .iter()
            .map(|v| v.ao_byte())
            .min()
            .unwrap();
        assert!(
            min_ao < 255,
            "expected darkened AO corners, got min_ao={min_ao}"
        );

        // Verify cutout torch and translucent water landed in their own buffers
        assert_eq!(mesh_ao.cutout.vertices.len(), 4);
        assert!(!mesh_ao.translucent.vertices.is_empty());
    }

    #[test]
    fn lod_generator_produces_coarse_meshes_with_lod_flag() {
        let reg = synthetic_registry();
        let mut store = WorldStore::new(true, 1024);

        let mut chunk = flat_chunk(4, 4, 3, 1);
        // Add a tall hill on half the chunk.
        for z in 0..8 {
            for x in 0..16 {
                for y in 4..10 {
                    chunk.set_block(x, y, z, 1);
                }
            }
        }
        store.insert_chunk(chunk);

        let hood = store.neighborhood(4, 4).unwrap();
        let lod2 = mesh_chunk_lod(&hood, &reg, 2);
        let lod4 = mesh_chunk_lod(&hood, &reg, 4);
        let lod8 = mesh_chunk_lod(&hood, &reg, 8);

        assert_eq!(lod2.kind, MeshKind::Lod(2));
        assert_eq!(lod4.kind, MeshKind::Lod(4));
        assert_eq!(lod8.kind, MeshKind::Lod(8));

        // Coarser LOD steps emit fewer vertices
        assert!(lod2.opaque.vertices.len() > lod4.opaque.vertices.len());
        assert!(lod4.opaque.vertices.len() > lod8.opaque.vertices.len());
        assert!(
            lod2.opaque
                .vertices
                .iter()
                .all(|v| (v.flags() & VERTEX_FLAG_LOD) != 0 && v.uv_tile[2] == TILE_WHITE as f32)
        );
    }

    #[test]
    fn lod_shoreline_keeps_water_off_land_and_preserves_surface_height() {
        let reg = synthetic_registry();
        let mut store = WorldStore::new(true, 1024);
        let mut chunk = flat_chunk(0, 0, 3, 1);
        for z in 0..16 {
            for x in 0..16 {
                chunk.set_block(x, 4, z, if x < 7 { 1 } else { 2 });
            }
        }
        store.insert_chunk(chunk);

        let hood = store.neighborhood(0, 0).unwrap();
        let lod = mesh_chunk_lod(&hood, &reg, 8);
        assert_eq!(lod.kind, MeshKind::Lod(8));
        assert!(!lod.translucent.vertices.is_empty());
        assert!(lod.translucent.vertices.iter().all(|v| {
            v.pos[0] >= 7.0 && (v.pos[1] - 4.88).abs() < 0.001 && v.flags() & VERTEX_FLAG_LOD != 0
        }));
    }

    #[test]
    fn lod_preserves_recorded_light_and_attributes_it_to_a_fixture() {
        let states = stage_assets::parse_blockstates_tsv(
            "0\tminecraft:air\t\n1\tminecraft:stone\t\n2\tminecraft:sea_lantern\t\n",
        );
        let (_, reg) = stage_assets::build_assets(
            &stage_assets::AssetPackStack::new(),
            &states,
            &stage_assets::AssetBuildConfig::default(),
        );
        let mut chunk = flat_chunk(0, 0, 0, 1);
        chunk.set_block(2, 1, 0, 2);
        let section = &mut chunk.sections[0];
        section.sky_light = Some(Box::new([0x44; 2048]));
        let mut light = Box::new([0; 2048]);
        let index = ChunkSection::voxel_index(0, 1, 0);
        light[index / 2] = 0xed;
        light[index / 2 + 1] = 0x0f;
        section.block_light = Some(light);
        let mut store = WorldStore::new(true, 1024);
        store.insert_chunk(chunk);

        let lod = mesh_chunk_lod(&store.neighborhood(0, 0).unwrap(), &reg, 2);
        assert!(lod.opaque.vertices.iter().any(|v| {
            let packed = v.normal_ao_light;
            (packed >> 16) & 15 == 14
                && (packed >> 20) & 15 == 4
                && (packed >> 28) == SceneLight::SeaLantern as u32
        }));
    }

    #[test]
    fn light_blends_between_blocks_and_skips_the_inside_of_walls() {
        let mut chunk = flat_chunk(0, 0, -1, 0);
        let section = &mut chunk.sections[0];
        let bottom = section.section_y * 16;
        // x 4 lies in a wall, x 5 is bright and x 6 half as bright.
        let mut block = Box::new([0u8; 2048]);
        for (x, level) in [(5, 14u8), (6, 7)] {
            for cell in 0..256 {
                let index = cell << 4 | x;
                block[index / 2] |= level << (index % 2 * 4);
            }
        }
        section.block_light = Some(block);
        section.sky_light = Some(Box::new([0; 2048]));
        let mut store = WorldStore::new(true, 64);
        store.insert_chunk(chunk);
        let at = |x| store.light_at(Vec3::new(x, bottom as f32 + 1.0, 8.0));
        let near = |light: Option<[f32; 2]>, expected: f32| {
            let [block, sky] = light.unwrap();
            assert!((block - expected).abs() < 1e-4 && sky == 0.0, "{block}");
        };
        near(at(5.5), 14.0 / 15.0);
        near(at(6.0), 10.5 / 15.0);
        near(at(5.1), 14.0 / 15.0);
        near(at(1.5), 0.0);
        assert_eq!(at(40.0), None);
    }

    #[test]
    fn walls_block_the_sight_line() {
        let mut store = WorldStore::new(true, 64);
        let chunk = flat_chunk(0, 0, 3, 1);
        let bottom = chunk.sections[0].section_y * 16;
        store.insert_chunk(chunk);
        let solid = |block: u32| block != 0;
        // The highest full layer of the flat ground.
        let top = (bottom..bottom + 16)
            .rev()
            .find(|y| solid(store.get_block(8, *y, 8)))
            .unwrap() as f32;
        let above = Vec3::new(2.5, top + 1.5, 2.5);
        let along = Vec3::new(13.5, top + 1.5, 9.25);
        let below = Vec3::new(13.5, top + 0.5, 9.25);
        assert!(store.is_free(above, along, solid));
        assert!(store.is_free(along, above, solid));
        assert!(!store.is_free(above, below, solid));
        // Straight down, and from the edge of a block.
        assert!(!store.is_free(above, above - Vec3::Y, solid));
        let corner = Vec3::new(4.0, top + 1.0, 4.0);
        assert!(store.is_free(corner, corner + Vec3::new(6.0, 2.0, 0.0), solid));
        assert!(store.is_free(above, above, solid));
    }

    #[test]
    fn lru_eviction_respects_ram_budget_and_protects_chunks_near_camera() {
        let mut store = WorldStore::new(true, 1);
        // Insert 10 chunks at cx = 0..10
        for cx in 0..10 {
            store.insert_chunk(flat_chunk(cx, 0, 2, 1));
        }
        assert_eq!(store.chunk_count(), 10);
        let one_chunk_bytes = store.get_chunk(0, 0).unwrap().estimated_bytes;
        assert!(one_chunk_bytes > 0);

        // Set budget to ~4 chunks, camera at (0, 0) with protected radius 2 -> chunks 0,1,2 protected!
        store.set_ram_budget_bytes(one_chunk_bytes * 4);
        let evicted = store.evict_lru_to_budget((0, 0), 2);
        assert_eq!(evicted.len(), 6);
        assert_eq!(store.chunk_count(), 4);

        // Camera neighborhood (0,0), (1,0), (2,0) MUST survive eviction!
        assert!(store.contains_chunk(0, 0));
        assert!(store.contains_chunk(1, 0));
        assert!(store.contains_chunk(2, 0));
        // Oldest unprotected chunk (3,0) should have been evicted before newest (9,0)
        assert!(!store.contains_chunk(3, 0));
        assert!(store.contains_chunk(9, 0));

        // Keep-unloaded-chunks toggle protects against normal unload_chunk calls
        assert!(!store.unload_chunk(0, 0));
        assert!(store.contains_chunk(0, 0));
        store.keep_unloaded_chunks = false;
        assert!(store.unload_chunk(0, 0));
        assert!(!store.contains_chunk(0, 0));
    }

    /// Bumpy terrain, so full detail costs far more than an LOD.
    fn rough_world(radius: i32, distant_horizons_lods: bool) -> WorldMeshManager {
        let settings = WorldRenderSettings {
            render_distance_chunks: radius as u32,
            near_detail_chunks: radius as u32,
            keep_unloaded_chunks: true,
            distant_horizons_lods,
            lod_quality: 2,
            vram_budget_mb: 4096,
            ram_budget_mb: 4096,
            worker_threads: 4,
            shadow_resolution: 2048,
            msaa_samples: 1,
        };
        let mut mgr = WorldMeshManager::new(synthetic_registry(), settings);
        for cx in -radius..=radius {
            for cz in -radius..=radius {
                let mut chunk = flat_chunk(cx, cz, 2, 1);
                for i in 0..256 {
                    if (i % 16 + i / 16) % 2 == 0 {
                        chunk.sections[0].set_block(i % 16, 3, i / 16, 1);
                    }
                }
                mgr.insert_chunk(chunk);
            }
        }
        mgr
    }

    #[test]
    fn mesh_budget_simplifies_far_chunks_and_keeps_every_chunk() {
        let mut mgr = rough_world(8, true);
        let full: usize = mgr
            .flush_sync(Vec3::ZERO)
            .uploads
            .iter()
            .map(|u| u.estimated_gpu_bytes())
            .sum();
        assert_eq!(mgr.stats().full_meshes, 17 * 17);

        let mut mgr = rough_world(8, true);
        mgr.set_mesh_budget(full / 2);
        let updates = mgr.flush_sync(Vec3::ZERO);
        let keys: hashbrown::HashSet<_> = updates.uploads.iter().map(|u| (u.cx, u.cz)).collect();
        assert_eq!(keys.len(), 17 * 17, "no holes");
        assert_eq!(
            updates.uploads.len(),
            17 * 17,
            "replaced meshes are not uploaded"
        );
        let bytes: usize = updates
            .uploads
            .iter()
            .map(|u| u.estimated_gpu_bytes())
            .sum();
        assert!(bytes <= full / 2, "{bytes} of {full}");
        assert_eq!(bytes, mgr.stats().vram_estimated_bytes);
        assert!(updates.uploads.iter().any(|u| u.kind == MeshKind::Full));
        for u in &updates.uploads {
            // The nearest chunks are the last to lose detail.
            if u.cx.abs().max(u.cz.abs()) <= 2 {
                assert_eq!(u.kind, MeshKind::Full);
            }
        }
        // Exports never bring detail back, so a level cannot flicker between frames.
        mgr.set_mesh_budget(full * 4);
        assert!(mgr.flush_sync(Vec3::ZERO).is_empty());
    }

    #[test]
    fn mesh_budget_without_lods_shortens_the_view() {
        let mut mgr = rough_world(8, false);
        mgr.flush_sync(Vec3::ZERO);
        let full = mgr.stats().vram_estimated_bytes;
        mgr.set_mesh_budget(full / 2);
        let updates = mgr.flush_sync(Vec3::ZERO);
        assert!(!updates.removals.is_empty());
        assert!(mgr.stats().vram_estimated_bytes <= full / 2);
        assert_eq!(mgr.stats().lod_meshes, 0);
    }

    #[test]
    fn live_detail_returns_with_a_larger_budget_and_lost_meshes_are_sent_again() {
        fn settle(mgr: &mut WorldMeshManager) -> Vec<ChunkMeshUpload> {
            let start = std::time::Instant::now();
            let mut uploads = Vec::new();
            loop {
                uploads.extend(mgr.schedule_and_poll(Vec3::ZERO, 256).uploads);
                if !mgr.has_pending_work() {
                    return uploads;
                }
                assert!(start.elapsed().as_secs() < 30);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        let mut mgr = rough_world(8, true);
        settle(&mut mgr);
        let full = mgr.stats().vram_estimated_bytes;
        assert!(mgr.set_mesh_budget(full / 3));
        settle(&mut mgr);
        let reduced = mgr.stats();
        assert!(reduced.vram_estimated_bytes <= full / 3);
        assert!(reduced.detail_level > 0 && reduced.lod_meshes > 0);
        assert!(
            reduced.vram_estimated_bytes >= full / 6,
            "the budget is used"
        );
        assert!(settle(&mut mgr).is_empty(), "stable under the same budget");

        mgr.restore_meshes(&[(0, 0, MeshKind::Full), (1, 0, MeshKind::Lod(8))]);
        let again = settle(&mut mgr);
        assert_eq!(again.len(), 1, "an outdated kind is not lost");
        assert_eq!((again[0].cx, again[0].cz), (0, 0));

        assert!(mgr.set_mesh_budget(full * 2));
        settle(&mut mgr);
        assert_eq!(mgr.stats().detail_level, 0);
        assert_eq!(mgr.stats().vram_estimated_bytes, full);
    }

    #[test]
    fn mesh_manager_assigns_full_near_and_lods_far_and_reports_stats() {
        let reg = synthetic_registry();
        let settings = WorldRenderSettings {
            render_distance_chunks: 24,
            near_detail_chunks: 2,
            keep_unloaded_chunks: true,
            distant_horizons_lods: true,
            lod_quality: 2,
            vram_budget_mb: 4096,
            ram_budget_mb: 4096,
            worker_threads: 4,
            shadow_resolution: 2048,
            msaa_samples: 1,
        };
        let mut mgr = WorldMeshManager::new(reg, settings);

        // Near chunk (0,0), mid chunk (4,0) -> LOD2, far chunk (10,0) -> LOD4, very far (20,0) -> LOD8
        mgr.insert_chunk(flat_chunk(0, 0, 2, 1));
        mgr.insert_chunk(flat_chunk(4, 0, 2, 1));
        mgr.insert_chunk(flat_chunk(10, 0, 2, 1));
        mgr.insert_chunk(flat_chunk(20, 0, 2, 1));

        let updates = mgr.flush_sync(Vec3::new(8.0, 20.0, 8.0));
        assert_eq!(updates.uploads.len(), 4);

        let kind_of = |cx: i32| {
            updates
                .uploads
                .iter()
                .find(|u| u.cx == cx && u.cz == 0)
                .map(|u| u.kind)
                .unwrap()
        };
        assert_eq!(kind_of(0), MeshKind::Full);
        assert_eq!(kind_of(4), MeshKind::Lod(2));
        assert_eq!(kind_of(10), MeshKind::Lod(4));
        assert_eq!(kind_of(20), MeshKind::Lod(8));

        let stats = mgr.stats();
        assert_eq!(stats.loaded_chunks, 4);
        assert_eq!(stats.full_meshes, 1);
        assert_eq!(stats.lod_meshes, 3);
        assert!(stats.vram_estimated_bytes > 0);
        assert!(stats.ram_used_bytes > 0);

        mgr.set_registry(synthetic_registry());
        mgr.flush_sync(Vec3::ZERO);
        assert_eq!(mgr.stats().total_vertices, stats.total_vertices);
        let removed = mgr.flush_sync(Vec3::new(1600.0, 0.0, 0.0));
        assert_eq!(removed.removals.len(), 4);
        assert_eq!(mgr.stats().vram_estimated_bytes, 0);
        assert_eq!(mgr.stats().total_indices, 0);
    }

    #[test]
    fn radius_64_backlog_drains_without_repeated_full_scans() {
        let settings = WorldRenderSettings {
            render_distance_chunks: 64,
            near_detail_chunks: 4,
            distant_horizons_lods: true,
            keep_unloaded_chunks: true,
            lod_quality: 3,
            vram_budget_mb: 4096,
            ram_budget_mb: 4096,
            worker_threads: 4,
            shadow_resolution: 2048,
            msaa_samples: 1,
        };
        let mut mgr = WorldMeshManager::new(synthetic_registry(), settings);
        for cx in -64..=64 {
            mgr.insert_chunk(flat_chunk(cx, 0, 1, 1));
        }
        mgr.schedule_and_poll(Vec3::ZERO, 0);
        assert_eq!(mgr.pending_mesh_jobs(), 129);
        let scans = mgr.full_scan_count();
        let mut seen = std::collections::HashSet::new();
        let start = std::time::Instant::now();
        while mgr.has_pending_work() {
            for up in mgr.schedule_and_poll(Vec3::ZERO, 16).uploads {
                assert!(seen.insert((up.cx, up.cz)));
            }
            assert!(start.elapsed().as_secs() < 15);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(seen.len(), 129);
        assert_eq!(mgr.full_scan_count(), scans);
    }

    #[test]
    fn background_rayon_schedule_and_poll_completes_chunks() {
        let reg = synthetic_registry();
        let settings = WorldRenderSettings {
            render_distance_chunks: 16,
            near_detail_chunks: 4,
            keep_unloaded_chunks: true,
            distant_horizons_lods: true,
            lod_quality: 3,
            vram_budget_mb: 4096,
            ram_budget_mb: 4096,
            worker_threads: 4,
            shadow_resolution: 2048,
            msaa_samples: 1,
        };
        let mut mgr = WorldMeshManager::new(reg, settings);
        for cx in -1..=1 {
            for cz in -1..=1 {
                mgr.insert_chunk(flat_chunk(cx, cz, 2, 1));
            }
        }

        let cam = Vec3::new(8.0, 20.0, 8.0);
        let mut total_uploads = 0usize;
        for _ in 0..200 {
            let upd = mgr.schedule_and_poll(cam, 4);
            total_uploads += upd.uploads.len();
            if total_uploads >= 9 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(total_uploads, 9);
        assert_eq!(mgr.stats().full_meshes, 9);
    }

    #[test]
    fn dirty_flags_are_retained_when_exceeding_max_dispatch() {
        let reg = synthetic_registry();
        let settings = WorldRenderSettings {
            render_distance_chunks: 16,
            near_detail_chunks: 16,
            keep_unloaded_chunks: true,
            distant_horizons_lods: true,
            lod_quality: 3,
            vram_budget_mb: 4096,
            ram_budget_mb: 4096,
            worker_threads: 4,
            shadow_resolution: 2048,
            msaa_samples: 1,
        };
        let mut mgr = WorldMeshManager::new(reg, settings);
        let cam = Vec3::new(8.0, 20.0, 8.0);

        for cx in 0..6 {
            mgr.insert_chunk(flat_chunk(cx, 0, 2, 1));
        }
        let initial = mgr.flush_sync(cam);
        assert_eq!(initial.uploads.len(), 6);
        assert_eq!(mgr.store().dirty_count(), 0);

        // Insert chunk (6, 0) which marks neighbor (5, 0) dirty WITHOUT changing (5, 0)'s revision,
        // and also mark (0, 0), (1, 0), (2, 0), (3, 0), (4, 0) dirty via neighbor/block edits.
        mgr.insert_chunk(flat_chunk(6, 0, 2, 1));
        for cx in 0..5 {
            mgr.store_mut().mark_dirty(cx, 0);
        }
        assert_eq!(mgr.store().dirty_count(), 7);

        // Dispatch only 2 chunks — the remaining 5 dirty flags MUST stay retained in WorldStore!
        let _ = mgr.schedule_and_poll(cam, 2);
        assert_eq!(
            mgr.store().dirty_count(),
            5,
            "undispatched dirty flags must be retained, not discarded!"
        );

        // Pump until all 7 dirty chunks (including neighbor-only dirty (5, 0)) are uploaded
        let mut uploaded_coords = hashbrown::HashSet::new();
        for _ in 0..200 {
            let upd = mgr.schedule_and_poll(cam, 2);
            for u in upd.uploads {
                uploaded_coords.insert((u.cx, u.cz));
            }
            if uploaded_coords.len() >= 7 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(
            uploaded_coords.contains(&(5, 0)),
            "neighbor-only dirty chunk (5, 0) must eventually be remeshed"
        );
        assert_eq!(uploaded_coords.len(), 7);
        assert_eq!(mgr.store().dirty_count(), 0);
    }

    #[test]
    fn content_hash_deduplication_prevents_unnecessary_remesh_and_flicker() {
        let reg = synthetic_registry();
        let settings = WorldRenderSettings {
            render_distance_chunks: 16,
            near_detail_chunks: 8,
            keep_unloaded_chunks: true,
            distant_horizons_lods: true,
            lod_quality: 3,
            vram_budget_mb: 4096,
            ram_budget_mb: 4096,
            worker_threads: 4,
            shadow_resolution: 2048,
            msaa_samples: 1,
        };
        let mut mgr = WorldMeshManager::new(reg, settings);
        let cam = Vec3::new(8.0, 20.0, 8.0);

        let c0 = flat_chunk(0, 0, 2, 1);
        assert!(mgr.insert_chunk(c0.clone()));
        let first = mgr.flush_sync(cam);
        assert_eq!(first.uploads.len(), 1);
        assert!(first.removals.is_empty());
        let rev_before = mgr.store().get_chunk(0, 0).unwrap().revision;

        // Re-inserting an identical chunk (e.g. from backward seek or cross-segment reload)
        // MUST deduplicate via content_hash with ZERO remesh and ZERO removals!
        assert!(!mgr.insert_chunk(c0.clone()));
        assert_eq!(mgr.store().get_chunk(0, 0).unwrap().revision, rev_before);
        assert_eq!(mgr.store().dirty_count(), 0);
        let second = mgr.flush_sync(cam);
        assert!(second.uploads.is_empty());
        assert!(second.removals.is_empty());

        // Applying a ReplayFrameDelta with full_reset=false and identical chunk does NOT blank or remesh
        let delta = stage_replay::ReplayFrameDelta {
            full_reset: false,
            loaded_chunks: vec![c0],
            ..Default::default()
        };
        mgr.apply_frame_delta(&delta);
        let third = mgr.flush_sync(cam);
        assert!(third.uploads.is_empty());
        assert!(third.removals.is_empty());

        // Changing a single block changes the content hash and triggers exactly 1 remesh
        assert!(mgr.store_mut().set_block(4, 2, 4, 2));
        let fourth = mgr.flush_sync(cam);
        assert_eq!(fourth.uploads.len(), 1);
        assert!(fourth.removals.is_empty());
    }

    #[test]
    fn pure_water_section_and_water_borders_mesh_cleanly() {
        let reg = synthetic_registry();
        let mut store = WorldStore::new(true, 1024);

        // Simulate MC 26.3 pure-water section where header non_empty_blocks == 0 but water states != 0
        let mut sec = ChunkSection::empty(0);
        for y in 0..=2 {
            for z in 0..16 {
                for x in 0..16 {
                    sec.block_states[ChunkSection::voxel_index(x, y, z)] = 2; // water
                }
            }
        }
        sec.block_count = 0; // explicitly zero like MC 26.3 fluid-only section!
        assert!(!sec.is_empty(), "pure-water section must not report empty");

        store.insert_chunk(DecodedChunk {
            cx: 0,
            cz: 0,
            min_y: 0,
            sections: vec![sec.clone()],
        });
        let mesh_solo = mesh_chunk_full(&store.neighborhood(0, 0).unwrap(), &reg);
        assert!(!mesh_solo.translucent.vertices.is_empty());

        // Top surface and side surface vertices of top water layer must not exceed 2.88 (no 0.12 lip!)
        let max_y = mesh_solo
            .translucent
            .vertices
            .iter()
            .map(|v| v.pos[1])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (max_y - 2.88).abs() < 1e-3,
            "expected water surface & side tops at 2.88, got {max_y}"
        );

        // Insert neighboring water chunk at (1, 0): shared +X water-to-water border must be culled
        store.insert_chunk(DecodedChunk {
            cx: 1,
            cz: 0,
            min_y: 0,
            sections: vec![sec],
        });
        let mesh_bordered = mesh_chunk_full(&store.neighborhood(0, 0).unwrap(), &reg);
        assert!(
            mesh_bordered.translucent.vertices.len() < mesh_solo.translucent.vertices.len(),
            "shared water-to-water chunk border faces should be culled"
        );
    }

    #[test]
    fn parallel_delta_ingestion_and_o1_steady_state_plan_jobs() {
        let reg = synthetic_registry();
        let settings = WorldRenderSettings {
            render_distance_chunks: 16,
            near_detail_chunks: 8,
            keep_unloaded_chunks: true,
            distant_horizons_lods: true,
            lod_quality: 3,
            vram_budget_mb: 4096,
            ram_budget_mb: 4096,
            worker_threads: 4,
            shadow_resolution: 2048,
            msaa_samples: 1,
        };
        let mut mgr = WorldMeshManager::new(reg, settings);
        let cam = Vec3::new(8.0, 20.0, 8.0);

        // Batch of 16 chunks exercises the parallel Rayon ingestion path (>= 4 chunks)
        let mut chunks = Vec::new();
        for cx in 0..4 {
            for cz in 0..4 {
                chunks.push(flat_chunk(cx, cz, 3, 1));
            }
        }
        let delta = stage_replay::ReplayFrameDelta {
            full_reset: false,
            loaded_chunks: chunks.clone(),
            ..Default::default()
        };
        mgr.apply_frame_delta(&delta);
        assert_eq!(mgr.store().chunk_count(), 16);

        let initial = mgr.flush_sync(cam);
        assert_eq!(initial.uploads.len(), 16);
        let full_scans_after_load = mgr.full_scan_count();

        // Re-applying identical 16-chunk delta must deduplicate cleanly with 0 remeshes
        mgr.apply_frame_delta(&delta);
        let dup_upd = mgr.schedule_and_poll(cam, 32);
        assert!(dup_upd.is_empty());

        // Steady-state polls at the same camera chunk MUST hit O(1) fast path without full scan!
        for _ in 0..20 {
            let upd = mgr.schedule_and_poll(cam, 32);
            assert!(upd.is_empty());
        }
        assert_eq!(
            mgr.full_scan_count(),
            full_scans_after_load,
            "steady-state frames must not perform full chunk scans"
        );
        assert!(mgr.fast_path_count() >= 20);

        // A single live block edit at stationary camera uses O(dirty) fast path, not full scan!
        assert!(mgr.store_mut().set_block(4, 3, 4, 2));
        let edit_upd = mgr.flush_sync(cam);
        assert_eq!(edit_upd.uploads.len(), 1);
        assert_eq!(mgr.full_scan_count(), full_scans_after_load);
    }

    #[test]
    fn distant_horizons_sqlite_discovery_handles_absent_and_valid_dbs() {
        let missing = discover_distant_horizons(
            Some(std::path::Path::new("nonexistent_replay_dir_xyz/clip.zip")),
            &[],
        );
        assert!(!missing.available);
        assert!(missing.databases.is_empty());
        assert!(missing.status_summary.contains("built-in"));

        let tmp = std::env::temp_dir().join("stage_world_dh_lod_test");
        let dh_dir = tmp
            .join("Distant_Horizons_server_data")
            .join("minecraft_overworld");
        let _ = std::fs::create_dir_all(&dh_dir);
        let db_path = dh_dir.join("DistantHorizons.sqlite");
        let mut fake_sqlite = b"SQLite format 3\0".to_vec();
        fake_sqlite.extend_from_slice(&[0u8; 4096]);
        std::fs::write(&db_path, &fake_sqlite).expect("write fake sqlite header");

        let replay_stub = tmp.join("clip.zip");
        let found = discover_distant_horizons_for_replay(&replay_stub);
        assert!(found.available);
        assert_eq!(found.databases.len(), 1);
        assert!(found.databases[0].sqlite_header_valid);
        assert_eq!(
            found.databases[0].dimension_hint.as_deref(),
            Some("overworld")
        );
        assert!(found.primary_database().is_some());

        // Explicit metadata path also resolves cleanly
        let via_meta = discover_distant_horizons(
            Some(&replay_stub),
            &["Distant_Horizons_server_data/minecraft_overworld/DistantHorizons.sqlite".into()],
        );
        assert!(via_meta.available);
        assert_eq!(via_meta.databases.len(), 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn changing_clips_keeps_shared_terrain_and_its_meshes() {
        let row =
            |xs: std::ops::Range<i32>| xs.map(|cx| flat_chunk(cx, 0, 3, 1)).collect::<Vec<_>>();
        let clip = |tick, loaded_chunks| stage_replay::ReplayFrameDelta {
            tick,
            full_reset: true,
            loaded_chunks,
            ..Default::default()
        };
        let cam = Vec3::new(80.0, 20.0, 8.0);
        for keep in [true, false] {
            let settings = WorldRenderSettings {
                render_distance_chunks: 64,
                near_detail_chunks: 64,
                keep_unloaded_chunks: keep,
                distant_horizons_lods: true,
                lod_quality: 3,
                vram_budget_mb: 4096,
                ram_budget_mb: 4096,
                worker_threads: 4,
                shadow_resolution: 2048,
                msaa_samples: 1,
            };
            let mut mgr = WorldMeshManager::new(synthetic_registry(), settings);
            mgr.apply_frame_delta(&clip(10, row(0..12)));
            assert_eq!(mgr.flush_sync(cam).uploads.len(), 12);

            // The next recording starts two chunks further and saw one changed chunk.
            let mut next = row(2..14);
            next[5] = flat_chunk(7, 0, 4, 1);
            mgr.apply_frame_delta(&clip(20, next));
            assert_eq!(mgr.store().contains_chunk(0, 0), keep);
            assert_eq!(mgr.store().get_block(7 * 16, 4, 0), 1);
            let uploads = mgr.flush_sync(cam).uploads;
            assert!(uploads.iter().any(|u| u.cx == 7));
            assert!(
                uploads.iter().all(|u| ![3, 4, 9, 10].contains(&u.cx)),
                "unchanged terrain was rebuilt"
            );

            // Going back must not show terrain that was only recorded later.
            mgr.apply_frame_delta(&clip(10, row(0..12)));
            assert!(!mgr.store().contains_chunk(13, 0));
            assert_eq!(mgr.store().get_block(7 * 16, 4, 0), 0);

            // Another world never mixes with the previous one.
            let other = (20..32).map(|cx| flat_chunk(cx, 0, 3, 1)).collect();
            mgr.apply_frame_delta(&clip(30, other));
            assert!(!mgr.store().contains_chunk(5, 0));
            assert_eq!(mgr.store().chunk_count(), 12);
        }
    }

    #[test]
    fn lod_uses_neighbor_y_bounds_and_keeps_skirts_non_emissive() {
        let states = stage_assets::parse_blockstates_tsv(
            "0\tminecraft:air\t\n1\tminecraft:stone\t\n2\tminecraft:glowstone\t\n",
        );
        let (_, reg) = stage_assets::build_assets(
            &stage_assets::AssetPackStack::new(),
            &states,
            &stage_assets::AssetBuildConfig::default(),
        );
        let mut store = WorldStore::new(true, 1024);
        // Center chunk is low (y=2) with one glowstone block on a coarse 2x2 cell.
        let mut center = flat_chunk(0, 0, 2, 1);
        center.set_block(14, 2, 0, 2);
        store.insert_chunk(center);
        // East neighbor is taller (y=12) — must be found using its own Y bounds.
        store.insert_chunk(flat_chunk(1, 0, 12, 1));
        let hood = store.neighborhood(0, 0).unwrap();
        assert_eq!(hood.column_y_bounds(16, 0), Some((0, 13)));

        let lod = mesh_chunk_lod(&hood, &reg, 2);
        // East edge of center chunk faces a taller neighbor, so it must NOT drop a bogus skirt.
        let has_east_skirt = lod
            .opaque
            .vertices
            .iter()
            .any(|v| v.normal_id() == FaceDir::East as u8 && (v.pos[0] - 16.0).abs() < 1e-3);
        assert!(
            !has_east_skirt,
            "neighbor chunk height was clipped to center chunk bounds"
        );
        // All side cliff skirts must stay non-emissive even if a top sample glows.
        assert!(
            lod.opaque
                .vertices
                .iter()
                .filter(|v| v.normal_id() != FaceDir::Up as u8)
                .all(|v| (v.tint_emissive >> 24) == 0)
        );
    }

    #[test]
    fn lod_hysteresis_prevents_ring_boundary_thrashing() {
        let reg = synthetic_registry();
        let mut settings = WorldRenderSettings::default();
        settings.render_distance_chunks = 20;
        settings.near_detail_chunks = 4;
        settings.distant_horizons_lods = true;
        settings.lod_quality = 2;
        let mut mgr = WorldMeshManager::new(reg, settings);
        for cx in 0..=8 {
            mgr.insert_chunk(flat_chunk(cx, 0, 3, 1));
        }
        let first = mgr.flush_sync(Vec3::new(0.0, 10.0, 0.0));
        let kind_of =
            |ups: &[ChunkMeshUpload], cx: i32| ups.iter().find(|u| u.cx == cx).map(|u| u.kind);
        assert_eq!(kind_of(&first.uploads, 4), Some(MeshKind::Full));
        assert_eq!(kind_of(&first.uploads, 5), Some(MeshKind::Lod(2)));

        // Stepping 1 chunk west puts chunk 4 at distance 5 (inside hysteresis deadzone 4..=6):
        // it must stay Full instead of thrashing immediately to Lod(2).
        let step = mgr.flush_sync(Vec3::new(-16.0, 10.0, 0.0));
        assert_eq!(kind_of(&step.uploads, 4), None);
    }
}
