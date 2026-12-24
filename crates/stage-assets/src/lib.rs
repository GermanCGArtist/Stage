//! Stage asset discovery, layered resource packs, Minecraft block model resolver,
//! and GPU-ready texture atlas builder.

pub mod atlas;
pub mod discovery;
mod items;
pub mod models;
pub mod packs;
pub mod skins;
mod text;

pub use atlas::{
    AtlasBuilder, AtlasTileMeta, TILE_MISSING, TILE_WHITE, TextureAtlas, TileAlphaClass,
    decode_first_frame_rgba,
};
pub use discovery::{
    DiscoveredJar, default_version_search_roots, discover_jars_in_roots, discover_vanilla_jars,
    find_best_vanilla_jar, select_best_jar,
};
pub use models::{
    AssetBuildConfig, BLOCK_FLAG_FOLIAGE, BLOCK_FLAG_FULL_CUBE, BLOCK_FLAG_GLASS, BLOCK_FLAG_LOD,
    BLOCK_FLAG_OCCLUDES, BLOCK_FLAG_WATER, BakedQuad, BlockRegistryVisuals, BlockStateEntry,
    BlockVisual, FaceDir, MC_1_21_1_BLOCKSTATES_TSV, MC_1_21_4_BLOCKSTATES_TSV,
    MC_26_1_1_BLOCKSTATES_TSV, MC_26_3_BLOCKSTATES_TSV, NORMAL_UP_FOLIAGE, RenderLayer, TintKind,
    build_assets, build_assets_for_version, builtin_blockstates_tsv, parse_blockstates_tsv,
};
pub use packs::{
    AssetPackStack, PackLayerInfo, TexturePbrBytes, blockstate_id_to_asset_path,
    model_id_to_asset_path, normalize_asset_path, split_namespace, texture_id_to_asset_path,
};
pub use skins::{
    PlayerSkinBank, PlayerSkinTexture, SKIN_RGBA_BYTES, SKIN_SIZE, decode_and_normalize_skin,
    default_skin_cache_roots, load_player_skins, load_player_skins_from_packs, normalize_skin_hash,
    normalize_skin_image, procedural_default_skin, upgrade_legacy_64x32,
};
pub use text::{TextBlock, TextPainter};

/// Discovers the best matching vanilla Minecraft JAR on disk, layers `extra_pack_paths`
/// (in order from lowest to highest priority, so the last path overrides earlier ones),
/// and builds the GPU [`TextureAtlas`] and [`BlockRegistryVisuals`] for `mc_version`.
pub fn load_default_assets(
    mc_version: Option<&str>,
    extra_pack_paths: &[std::path::PathBuf],
    config: &AssetBuildConfig,
) -> anyhow::Result<(TextureAtlas, BlockRegistryVisuals, AssetPackStack)> {
    let jar = find_best_vanilla_jar(mc_version).ok_or_else(|| {
        anyhow::anyhow!(
            "No vanilla Minecraft client JAR found in ModsUndBots, .minecraft, or ModrinthApp"
        )
    })?;
    let mut stack = AssetPackStack::new();
    stack.push_vanilla_jar(&jar.path)?;
    for p in extra_pack_paths {
        stack.push_overlay_pack(p)?;
    }
    let ver = mc_version.unwrap_or(&jar.version);
    let (atlas, visuals) = build_assets_for_version(&stack, ver, config);
    Ok((atlas, visuals, stack))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, Rgba, RgbaImage};
    use std::io::Cursor;

    fn encode_png(img: &RgbaImage) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png)
            .expect("encode png");
        buf.into_inner()
    }

    #[test]
    fn pack_overlay_labpbr_animated_strip_and_model_baking() {
        let mut base = hashbrown::HashMap::new();

        // Base stone texture (16x16 gray)
        let stone = RgbaImage::from_pixel(16, 16, Rgba([120, 120, 120, 255]));
        base.insert(
            "assets/minecraft/textures/block/stone.png".into(),
            encode_png(&stone),
        );

        // Animated water strip (16x64 = 4 frames; top frame is bright blue, lower frames red)
        let mut water_strip = RgbaImage::new(16, 64);
        for y in 0..64 {
            let px = if y < 16 {
                Rgba([200, 220, 255, 190])
            } else {
                Rgba([255, 0, 0, 255])
            };
            for x in 0..16 {
                water_strip.put_pixel(x, y, px);
            }
        }
        base.insert(
            "assets/minecraft/textures/block/water_still.png".into(),
            encode_png(&water_strip),
        );

        // Parent + child cube_all models
        base.insert(
            "assets/minecraft/models/block/cube_all.json".into(),
            br##"{
                "elements": [{
                    "from": [0, 0, 0], "to": [16, 16, 16],
                    "faces": {
                        "up": {"texture": "#all", "cullface": "up"},
                        "down": {"texture": "#all", "cullface": "down"},
                        "north": {"texture": "#all", "cullface": "north"},
                        "south": {"texture": "#all", "cullface": "south"},
                        "east": {"texture": "#all", "cullface": "east"},
                        "west": {"texture": "#all", "cullface": "west"}
                    }
                }]
            }"##
            .to_vec(),
        );
        base.insert(
            "assets/minecraft/models/block/stone.json".into(),
            br##"{"parent": "minecraft:block/cube_all", "textures": {"all": "minecraft:block/stone"}}"##
                .to_vec(),
        );
        base.insert(
            "assets/minecraft/blockstates/stone.json".into(),
            br##"{"variants": {"": {"model": "minecraft:block/stone"}}}"##.to_vec(),
        );

        // Cross plant model (45-deg rotated)
        let flower = RgbaImage::from_fn(16, 16, |x, y| {
            if (x as i32 - 8).abs() <= 3 && y >= 4 {
                Rgba([240, 40, 40, 255])
            } else {
                Rgba([0, 0, 0, 0])
            }
        });
        base.insert(
            "assets/minecraft/textures/block/poppy.png".into(),
            encode_png(&flower),
        );
        base.insert(
            "assets/minecraft/models/block/poppy.json".into(),
            br##"{
                "elements": [{
                    "from": [0.8, 0, 8], "to": [15.2, 16, 8],
                    "rotation": {"origin": [8, 8, 8], "axis": "y", "angle": 45, "rescale": true},
                    "faces": {
                        "north": {"uv": [0, 0, 16, 16], "texture": "#cross"},
                        "south": {"uv": [0, 0, 16, 16], "texture": "#cross"}
                    }
                }],
                "textures": {"cross": "minecraft:block/poppy"}
            }"##
            .to_vec(),
        );
        base.insert(
            "assets/minecraft/blockstates/poppy.json".into(),
            br##"{"variants": {"": {"model": "minecraft:block/poppy"}}}"##.to_vec(),
        );

        // Overlay resource pack with custom stone albedo + LabPBR _n / _s maps!
        let mut overlay = hashbrown::HashMap::new();
        let stone_hd = RgbaImage::from_pixel(16, 16, Rgba([150, 155, 165, 255]));
        let stone_n = RgbaImage::from_pixel(16, 16, Rgba([130, 126, 250, 255]));
        let stone_s = RgbaImage::from_pixel(16, 16, Rgba([200, 10, 0, 255]));
        overlay.insert(
            "assets/minecraft/textures/block/stone.png".into(),
            encode_png(&stone_hd),
        );
        overlay.insert(
            "assets/minecraft/textures/block/stone_n.png".into(),
            encode_png(&stone_n),
        );
        overlay.insert(
            "assets/minecraft/textures/block/stone_s.png".into(),
            encode_png(&stone_s),
        );

        let mut stack = AssetPackStack::new();
        stack.push_memory_layer("vanilla", base, false);
        stack.push_memory_layer("pbr_overlay", overlay, true);
        assert!(stack.has_lab_pbr());

        let tsv = "\
state_id\tblock_name\tproperties
0\tminecraft:air\t
1\tminecraft:stone\t
2\tminecraft:water\tlevel=0
3\tminecraft:poppy\t
4\tminecraft:glowstone\t
";
        let entries = parse_blockstates_tsv(tsv);
        assert_eq!(entries.len(), 5);

        let (atlas, registry) = build_assets(&stack, &entries, &AssetBuildConfig::default());
        assert!(atlas.normal_rgba.is_some());
        assert!(atlas.specular_rgba.is_some());
        assert_eq!(atlas.tile_stride, 20); // 16 + 2*2

        // Air
        assert!(registry.get(0).is_air());

        // Stone picked up overlay color (150, 155, 165), not base (120, 120, 120)
        let stone_vis = registry.get(1);
        assert_eq!(stone_vis.render_layer, RenderLayer::Opaque);
        assert!(stone_vis.is_full_cube());
        assert!(stone_vis.occludes_neighbor());
        assert_eq!(stone_vis.lod_color, [150, 155, 165, 255]);

        // Water cropped top frame (blue, not red lower frames!)
        let water_vis = registry.get(2);
        assert_eq!(water_vis.render_layer, RenderLayer::Translucent);
        assert!(water_vis.is_water());
        let water_tile = water_vis.face_textures[0];
        let water_meta = &registry.tile_metas[water_tile as usize];
        assert!(water_meta.avg_color[2] > 200 && water_meta.avg_color[0] == 200);

        // Poppy is non-cube cutout with baked rotated quads
        let poppy_vis = registry.get(3);
        assert_eq!(poppy_vis.render_layer, RenderLayer::Cutout);
        assert!(!poppy_vis.is_full_cube());
        assert_eq!(registry.baked_quads(poppy_vis).len(), 2);
        assert_eq!(
            registry.baked_quads(poppy_vis)[0].normal_id,
            NORMAL_UP_FOLIAGE
        );

        // Glowstone is emissive
        assert_eq!(registry.get(4).emissive, 255);
    }

    #[test]
    fn real_mc_26_3_jar_discovery_and_model_resolution_if_present() {
        let Some(jar) = find_best_vanilla_jar(Some("26.3")) else {
            // Skip cleanly on CI / machines without local MC client JARs.
            return;
        };
        let mut stack = AssetPackStack::new();
        stack.push_vanilla_jar(&jar.path).expect("open vanilla jar");

        let tsv = "\
0\tminecraft:air\t
1\tminecraft:stone\t
2\tminecraft:grass_block\tsnowy=false
3\tminecraft:oak_stairs\tfacing=east,half=bottom,shape=straight
4\tminecraft:oak_slab\ttype=bottom
5\tminecraft:oak_fence\teast=true,north=true,south=false,west=false
6\tminecraft:torch\t
7\tminecraft:short_grass\t
8\tminecraft:water\tlevel=0
9\tminecraft:oak_leaves\tdistance=1,persistent=true
10\tminecraft:red_carpet\t
11\tminecraft:rail\tshape=north_south
12\tminecraft:glass\t
13\tminecraft:sea_lantern\t
14\tminecraft:chest\tfacing=north,type=single
";
        let entries = parse_blockstates_tsv(tsv);
        let (atlas, registry) = build_assets(&stack, &entries, &AssetBuildConfig::default());

        assert!(atlas.tile_count >= 12);
        assert!(registry.get(1).is_full_cube());
        assert_eq!(registry.get(1).render_layer, RenderLayer::Opaque);

        // Grass block has custom overlay quads + full occlusion
        assert!(registry.get(2).occludes_neighbor() || registry.get(2).quad_count >= 6);
        assert_eq!(registry.get(2).tint_kind, TintKind::Grass);

        // Stairs, slab, fence, torch, short_grass, carpet, rail all bake custom quads!
        for sid in [3u32, 4, 5, 6, 7, 10, 11] {
            let vis = registry.get(sid);
            assert!(
                !vis.is_full_cube() && vis.quad_count > 0,
                "state_id {sid} ({:?}) should have baked custom quads, got count={}",
                registry.block_name(sid),
                vis.quad_count
            );
        }

        // Glass & water & leaves & sea lantern classifications
        assert!(registry.get(8).is_water());
        assert_eq!(registry.get(8).render_layer, RenderLayer::Translucent);
        assert!(registry.get(9).is_foliage());
        assert_eq!(registry.get(9).render_layer, RenderLayer::Cutout);
        assert!(registry.get(12).is_glass());
        assert_eq!(registry.get(13).emissive, 255);
        assert_eq!(registry.get(14).quad_count, 15);
    }

    #[test]
    fn block_entities_bake_crisp_geometry_with_vanilla_textures_if_jar_present() {
        let Some(jar) = find_best_vanilla_jar(Some("26.3")) else {
            return;
        };
        let mut stack = AssetPackStack::new();
        stack.push_vanilla_jar(&jar.path).expect("open 26.3.jar");

        let tsv = "\
0\tminecraft:air\t
1\tminecraft:chest\tfacing=north,type=single
2\tminecraft:chest\tfacing=east,type=left
3\tminecraft:trapped_chest\tfacing=south,type=single
4\tminecraft:ender_chest\tfacing=west
5\tminecraft:blue_shulker_box\tfacing=up
6\tminecraft:red_bed\tfacing=north,part=head
7\tminecraft:red_bed\tfacing=north,part=foot
8\tminecraft:oak_sign\trotation=4
9\tminecraft:spruce_wall_sign\tfacing=east
10\tminecraft:white_banner\trotation=0
11\tminecraft:cyan_wall_banner\tfacing=south
12\tminecraft:chest\tfacing=east,type=right
";
        let entries = parse_blockstates_tsv(tsv);
        let (atlas, registry) = build_assets(&stack, &entries, &AssetBuildConfig::default());

        for (sid, count) in [(1, 15), (2, 12), (3, 15), (4, 15), (5, 10), (12, 12)] {
            let vis = registry.get(sid);
            assert_eq!(vis.quad_count, count, "container state {sid}");
            for quad in registry.baked_quads(vis) {
                assert_ne!(quad.tile_id, TILE_MISSING, "container state {sid}");
                let [u0, v0, _, _] = atlas.tile_uv_rect(quad.tile_id);
                let x = (u0 * atlas.width as f32).round() as usize;
                let y = (v0 * atlas.height as f32).round() as usize;
                for row in y..y + atlas.tile_size as usize {
                    let start = (row * atlas.width as usize + x) * 4;
                    let end = start + atlas.tile_size as usize * 4;
                    assert!(
                        atlas.albedo_rgba[start..end]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .all(|px| px[3] == 255),
                        "transparent pixels in state {sid}, face {}, tile {}",
                        quad.normal_id,
                        quad.tile_id
                    );
                }
            }
        }
        // Ender chest is emissive
        assert!(registry.get(4).emissive > 0);
        let shulker = registry.get(5);
        assert!(shulker.occludes_neighbor());
        assert_ne!(shulker.face_textures[0], TILE_MISSING);
        // Beds: either Mojang JSON bed geometry (26.3+, 15 quads) or synthesized mattress+pillow+legs (18-24 quads)
        assert!(registry.get(6).quad_count >= 12);
        assert!(registry.get(7).quad_count >= 12);
        // Standing sign (Mojang 26.3 JSON = 11 quads, or fallback post+board = 12 quads), wall sign (>= 6 quads)
        assert!(registry.get(8).quad_count >= 11);
        assert!(registry.get(9).quad_count >= 6);
        assert_ne!(registry.get(8).face_textures[0], TILE_MISSING);
        // Standing banner (pole + crossbar + cloth = 18 quads), wall banner (crossbar + cloth = 12 quads)
        assert!(registry.get(10).quad_count >= 12);
        assert!(registry.get(11).quad_count >= 6);
        assert_ne!(registry.get(10).face_textures[0], TILE_MISSING);
    }

    #[test]
    fn full_mc_26_3_blockstate_registry_bakes_cleanly_from_jar_if_present() {
        let Some(jar) = find_best_vanilla_jar(Some("26.3")) else {
            return;
        };
        let mut stack = AssetPackStack::new();
        stack.push_vanilla_jar(&jar.path).expect("open 26.3.jar");

        let (atlas, registry) =
            build_assets_for_version(&stack, "26.3", &AssetBuildConfig::default());

        assert_eq!(registry.len(), 35_723);
        assert!(
            atlas.tile_count >= 900,
            "expected >= 900 packed block tiles, got {}",
            atlas.tile_count
        );
        assert_eq!(
            atlas.albedo_rgba.len(),
            (atlas.width as usize) * (atlas.height as usize) * 4
        );

        // Verify iconic state IDs from MC 26.3 TSV:
        // 0 = air, 1 = stone, 9 = grass_block[snowy=false], 10 = dirt
        assert!(registry.get(0).is_air());
        assert_eq!(registry.get(1).render_layer, RenderLayer::Opaque);
        assert!(registry.get(1).is_full_cube());
        assert!(registry.get(9).occludes_neighbor());
        assert_eq!(registry.get(9).tint_kind, TintKind::Grass);
        assert_eq!(registry.get(10).render_layer, RenderLayer::Opaque);
        assert!(registry.total_baked_quads() > 10_000);
        let states = parse_blockstates_tsv(include_str!("../../../data/mc_26_3_blockstates.tsv"));
        for block in [
            "minecraft:pink_stained_glass",
            "minecraft:pink_stained_glass_pane",
        ] {
            let entry = states
                .iter()
                .find(|state| state.block_name == block)
                .expect(block);
            let visual = registry.get(entry.state_id);
            assert_eq!(visual.render_layer, RenderLayer::Translucent, "{block}");
            if visual.is_full_cube() {
                assert!(
                    visual.face_textures.iter().all(|tile| *tile > TILE_MISSING),
                    "{block}"
                );
            } else {
                let quads = registry.baked_quads(visual);
                assert!(!quads.is_empty(), "{block}");
                assert!(
                    quads.iter().all(|face| face.tile_id > TILE_MISSING),
                    "{block}"
                );
            }
        }
    }

    #[test]
    fn player_skin_bank_upgrades_legacy_64x32_and_resolves_cached_hashes() {
        // Build a synthetic legacy 64x32 skin with distinct colors on right leg & right arm
        let mut legacy = RgbaImage::from_pixel(64, 32, Rgba([180, 140, 110, 255]));
        // Right leg front (4..8, 20..32) = bright blue
        for y in 20..32 {
            for x in 4..8 {
                legacy.put_pixel(x, y, Rgba([20, 60, 220, 255]));
            }
        }
        // Right arm front (44..48, 20..32) = bright red
        for y in 20..32 {
            for x in 44..48 {
                legacy.put_pixel(x, y, Rgba([220, 40, 40, 255]));
            }
        }
        let png = encode_png(&legacy);
        let upgraded = decode_and_normalize_skin(&png).expect("decode legacy 64x32 skin");
        assert_eq!(upgraded.len(), SKIN_RGBA_BYTES);

        // Verify left leg front (20, 52) inherited blue and left arm front (36, 52) inherited red
        let left_leg_px = &upgraded[((52 * 64 + 20) * 4)..((52 * 64 + 20) * 4 + 4)];
        let left_arm_px = &upgraded[((52 * 64 + 36) * 4)..((52 * 64 + 36) * 4 + 4)];
        assert_eq!(left_leg_px, &[20, 60, 220, 255]);
        assert_eq!(left_arm_px, &[220, 40, 40, 255]);

        // Test lazy hash loading from a temporary cache folder `<tmp>/ab/abcdef1234567890`
        let tmp_dir = std::env::temp_dir().join("stage_assets_skin_test_cache");
        let sub = tmp_dir.join("ab");
        let _ = std::fs::create_dir_all(&sub);
        let hash = "abcdef1234567890";
        std::fs::write(sub.join(hash), &png).expect("write cached skin");

        let mut bank = PlayerSkinBank::new_procedural();
        bank.add_cache_root(&tmp_dir);
        assert_eq!(bank.resolve_index(None, None, false), 0); // steve
        assert_eq!(bank.resolve_index(None, None, true), 1); // alex

        let url = format!("http://textures.minecraft.net/texture/{hash}");
        let (idx, newly_loaded) = bank.resolve_or_load(Some(&url), Some("BuilderBot"), false);
        assert!(newly_loaded);
        assert!(idx >= 2);
        assert_eq!(bank.resolve_index(None, Some("builderbot"), false), idx);

        let (count, packed) = bank.as_packed_rgba_array();
        assert_eq!(count as usize, bank.len());
        assert_eq!(packed.len(), (count as usize) * SKIN_RGBA_BYTES);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn real_mc_jar_skin_bank_loads_steve_and_alex_if_present() {
        let Some(jar) = find_best_vanilla_jar(Some("26.3")) else {
            return;
        };
        let bank = load_player_skins(Some(&jar.path));
        assert!(
            bank.len() >= 9,
            "expected steve + alex + 7 vanilla skins, got {}",
            bank.len()
        );
        assert_eq!(bank.skins[0].key, "steve");
        assert_eq!(bank.skins[1].key, "alex");
        assert_eq!(bank.skins[0].rgba64x64.len(), SKIN_RGBA_BYTES);
        assert_eq!(bank.skins[1].rgba64x64.len(), SKIN_RGBA_BYTES);
        // Real JAR steve should differ from procedural fallback
        assert_ne!(bank.skins[0].rgba64x64, procedural_default_skin(false));
    }

    #[test]
    fn modern_sprite_objects_bake_stained_glass_without_missing_textures() {
        let mut files = hashbrown::HashMap::new();
        files.insert(
            "assets/minecraft/blockstates/pink_stained_glass.json".into(),
            br#"{"variants":{"":{"model":"minecraft:block/pink_stained_glass"}}}"#.to_vec(),
        );
        files.insert(
            "assets/minecraft/models/block/pink_stained_glass.json".into(),
            br##"{
                "textures": {"pane":{"sprite":"minecraft:block/pink_stained_glass","force_translucent":true}},
                "elements": [{"from":[0,0,0],"to":[16,16,16],"faces":{"north":{"texture":"#pane"}}}]
            }"##.to_vec(),
        );
        files.insert(
            "assets/minecraft/textures/block/pink_stained_glass.png".into(),
            encode_png(&RgbaImage::from_pixel(16, 16, Rgba([229, 153, 181, 85]))),
        );
        let mut stack = AssetPackStack::new();
        stack.push_memory_layer("Modern glass", files, true);
        let entries =
            parse_blockstates_tsv("0\tminecraft:air\t\n1\tminecraft:pink_stained_glass\t\n");
        let (_, registry) = build_assets(&stack, &entries, &AssetBuildConfig::default());
        let glass = registry.get(1);
        assert!(glass.is_glass());
        assert_eq!(glass.render_layer, RenderLayer::Translucent);
        let quads = registry.baked_quads(glass);
        assert_eq!(quads.len(), 1);
        assert!(quads[0].tile_id > TILE_MISSING);
    }

    #[test]
    fn full_mc_26_1_1_blockstate_registry_bakes_cleanly_from_jar_if_present() {
        let Some(jar) = find_best_vanilla_jar(Some("26.1.1")) else {
            return;
        };
        // Launchers append loader versions (e.g. 26.1.1-0.20.1). An
        // unrelated fallback JAR cannot exercise this registry fixture.
        if jar.version.split('-').next() != Some("26.1.1") {
            return;
        }
        let mut stack = AssetPackStack::new();
        stack.push_vanilla_jar(&jar.path).expect("open 26.1.1.jar");

        let (atlas, registry) =
            build_assets_for_version(&stack, "26.1.1", &AssetBuildConfig::default());

        assert_eq!(registry.len(), 29_873);
        assert!(
            atlas.tile_count >= 800,
            "expected >= 800 packed block tiles for 26.1.1, got {}",
            atlas.tile_count
        );
        assert!(registry.get(0).is_air());
        assert_eq!(registry.get(1).render_layer, RenderLayer::Opaque);
        assert!(registry.get(1).is_full_cube());
        assert!(registry.get(9).occludes_neighbor());
        assert_eq!(registry.get(9).tint_kind, TintKind::Grass);

        let skin_bank = load_player_skins_from_packs(&std::sync::Arc::new(stack));
        assert!(skin_bank.len() >= 9);
        assert_eq!(skin_bank.skins[0].key, "steve");
        assert_eq!(skin_bank.skins[1].key, "alex");
        let states = parse_blockstates_tsv(include_str!("../../../data/mc_26_1_1_blockstates.tsv"));
        for block in [
            "minecraft:pink_stained_glass",
            "minecraft:pink_stained_glass_pane",
        ] {
            let entry = states
                .iter()
                .find(|state| state.block_name == block)
                .expect(block);
            let visual = registry.get(entry.state_id);
            assert_eq!(visual.render_layer, RenderLayer::Translucent, "{block}");
            if visual.is_full_cube() {
                assert!(
                    visual.face_textures.iter().all(|tile| *tile > TILE_MISSING),
                    "{block}"
                );
            } else {
                let quads = registry.baked_quads(visual);
                assert!(!quads.is_empty(), "{block}");
                assert!(
                    quads.iter().all(|face| face.tile_id > TILE_MISSING),
                    "{block}"
                );
            }
        }
    }
}
