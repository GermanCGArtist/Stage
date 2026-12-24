//! Read-only Minecraft Java Anvil terrain. Keep the saved section palettes
//! packed in memory so distant chunks don't consume replay-sized voxel arrays.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use flate2::read::{GzDecoder, ZlibDecoder};
use glam::Vec3;
use hashbrown::HashMap;
use stage_assets::{builtin_blockstates_tsv, parse_blockstates_tsv};
use stage_replay::BinReader;

pub(crate) type ChunkKey = (i32, i32);
const MAX_NBT: usize = 16 * 1024 * 1024;
const SECTOR: u64 = 4096;

#[cfg(test)]
mod tests {
    use std::io::Write;

    use flate2::{Compression, write::ZlibEncoder};
    use stage_replay::{ChunkSection, DecodedChunk, ReplayFrameDelta};

    use super::*;
    use crate::store::WorldStore;

    fn tag(out: &mut Vec<u8>, id: u8, name: &str) {
        out.push(id);
        string(out, name);
    }

    fn string(out: &mut Vec<u8>, value: &str) {
        out.extend((value.len() as u16).to_be_bytes());
        out.extend(value.as_bytes());
    }

    fn payload(cx: i32) -> Vec<u8> {
        let mut nbt = Vec::new();
        tag(&mut nbt, 10, "");
        tag(&mut nbt, 3, "xPos");
        nbt.extend(cx.to_be_bytes());
        tag(&mut nbt, 3, "zPos");
        nbt.extend(0_i32.to_be_bytes());
        tag(&mut nbt, 9, "sections");
        nbt.push(10);
        nbt.extend(1_i32.to_be_bytes());
        tag(&mut nbt, 1, "Y");
        nbt.push((-1_i8) as u8);
        tag(&mut nbt, 10, "block_states");
        tag(&mut nbt, 9, "palette");
        nbt.push(10);
        nbt.extend(2_i32.to_be_bytes());
        for block in ["minecraft:air", "minecraft:stone"] {
            tag(&mut nbt, 8, "Name");
            string(&mut nbt, block);
            nbt.push(0);
        }
        tag(&mut nbt, 12, "data");
        nbt.extend(256_i32.to_be_bytes());
        nbt.extend(16_u64.to_be_bytes());
        nbt.extend([0; 255 * 8]);
        nbt.push(0);
        for (name, light) in [("BlockLight", 0x70), ("SkyLight", 0xb0)] {
            tag(&mut nbt, 7, name);
            nbt.extend(2048_i32.to_be_bytes());
            nbt.push(light);
            nbt.extend([0; 2047]);
        }
        nbt.extend([0, 0]);
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(&nbt).unwrap();
        encoder.finish().unwrap()
    }

    #[test]
    fn saved_region_supplies_unrecorded_chunks_and_yields_to_replay() {
        let directory = tempfile::tempdir().unwrap();
        let region_dir = directory.path().join("region");
        fs::create_dir(&region_dir).unwrap();
        let sector_bytes = SECTOR as usize;
        let mut region = vec![0; 4 * sector_bytes];
        for (cx, sector) in [(-1_i32, 2), (-2, 3)] {
            let header = cx.rem_euclid(32) as usize * 4;
            region[header..header + 4].copy_from_slice(&[0, 0, sector as u8, 1]);
            let chunk = payload(cx);
            let offset = sector * sector_bytes;
            region[offset..offset + 4].copy_from_slice(&((chunk.len() + 1) as u32).to_be_bytes());
            region[offset + 4] = 2;
            region[offset + 5..offset + 5 + chunk.len()].copy_from_slice(&chunk);
        }
        fs::write(region_dir.join("r.-1.0.mca"), region).unwrap();

        let world = SavedWorld::open(directory.path()).unwrap();
        assert_eq!(world.nearby((-1, 0), 0).count(), 1);
        let locations: Vec<_> = world.nearby((-1, 0), u32::MAX).collect();
        assert_eq!(
            locations.iter().map(|loc| loc.key).collect::<Vec<_>>(),
            [(-1, 0), (-2, 0)]
        );
        let states = StateIds::new(&world.version);
        let mut files = RegionFiles::default();
        let mut store = WorldStore::new(false, 128);
        let mut insert_saved = |store: &mut WorldStore, loc| {
            assert!(store.insert_saved(world.read(loc, &states, &mut files).unwrap(), (-1, 0)));
        };
        for &location in &locations {
            insert_saved(&mut store, location);
        }
        let stone = store.get_block(-15, -16, 0);
        assert_ne!(stone, 0);
        assert_eq!(store.get_block(-16, -16, 0), 0);
        assert_eq!(
            store.get_chunk(-1, 0).unwrap().get_light(1, -16, 0),
            (7, 11)
        );

        store.apply_frame_delta(&ReplayFrameDelta {
            loaded_chunks: vec![DecodedChunk {
                cx: -1,
                cz: 0,
                min_y: -16,
                sections: vec![ChunkSection::empty(-1)],
            }],
            ..Default::default()
        });
        insert_saved(&mut store, locations[0]);
        assert_eq!(store.get_block(-15, -16, 0), 0);
        assert_eq!(store.get_block(-31, -16, 0), stone);

        store.apply_frame_delta(&ReplayFrameDelta {
            full_reset: true,
            ..Default::default()
        });
        assert!(!store.contains_chunk(-1, 0));
        assert_eq!(store.get_block(-31, -16, 0), stone);
        insert_saved(&mut store, locations[0]);
        assert_eq!(store.get_block(-15, -16, 0), stone);
    }

    fn raw_nbt(cx: i32, cz: i32) -> Vec<u8> {
        let mut nbt = Vec::new();
        tag(&mut nbt, 10, "");
        tag(&mut nbt, 3, "xPos");
        nbt.extend(cx.to_be_bytes());
        tag(&mut nbt, 3, "zPos");
        nbt.extend(cz.to_be_bytes());
        tag(&mut nbt, 9, "sections");
        nbt.push(10);
        nbt.extend(1_i32.to_be_bytes());
        tag(&mut nbt, 1, "Y");
        nbt.push((-1_i8) as u8);
        tag(&mut nbt, 10, "block_states");
        tag(&mut nbt, 9, "palette");
        nbt.push(10);
        nbt.extend(2_i32.to_be_bytes());
        for block in ["minecraft:air", "minecraft:stone"] {
            tag(&mut nbt, 8, "Name");
            string(&mut nbt, block);
            nbt.push(0);
        }
        tag(&mut nbt, 12, "data");
        nbt.extend(256_i32.to_be_bytes());
        nbt.extend(16_u64.to_be_bytes());
        nbt.extend([0; 255 * 8]);
        nbt.push(0);
        nbt.extend([0, 0]);
        nbt
    }

    fn encode_mc_lz4_block(raw: &[u8]) -> Vec<u8> {
        let compressed = lz4_flex::block::compress(raw);
        let mut out = Vec::new();
        out.extend_from_slice(b"LZ4Block");
        out.push(0x20); // LZ4 method
        out.extend((compressed.len() as u32).to_le_bytes());
        out.extend((raw.len() as u32).to_le_bytes());
        out.extend(0_u32.to_le_bytes()); // checksum
        out.extend_from_slice(&compressed);
        out
    }

    fn write_level_dat(root: &Path, version: &str, spawn: (i32, i32, i32)) {
        use flate2::write::GzEncoder;
        fs::create_dir_all(root).unwrap();
        let mut nbt = Vec::new();
        tag(&mut nbt, 10, "");
        tag(&mut nbt, 10, "Data");
        tag(&mut nbt, 10, "Version");
        tag(&mut nbt, 8, "Name");
        string(&mut nbt, version);
        nbt.push(0);
        tag(&mut nbt, 3, "SpawnX");
        nbt.extend(spawn.0.to_be_bytes());
        tag(&mut nbt, 3, "SpawnY");
        nbt.extend(spawn.1.to_be_bytes());
        tag(&mut nbt, 3, "SpawnZ");
        nbt.extend(spawn.2.to_be_bytes());
        nbt.extend([0, 0]);
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&nbt).unwrap();
        fs::write(root.join("level.dat"), enc.finish().unwrap()).unwrap();
    }

    #[test]
    fn distant_region_streams_without_decoded_columns_and_retires() {
        let d = tempfile::tempdir().unwrap();
        let mut decoder = ZlibDecoder::new(std::io::Cursor::new(payload(-320)));
        let mut body = Vec::new();
        decoder.read_to_end(&mut body).unwrap();
        // Place stone under the first 2x2 probe (local x=1,z=1).
        let start = body
            .windows(8)
            .position(|v| v == 16_u64.to_be_bytes())
            .unwrap();
        body[start + 8..start + 16].copy_from_slice(&16_u64.to_be_bytes());
        write_single_chunk_region(&d.path().join("region"), -320, 0, 3, &body);
        fs::write(d.path().join("region/r.10.0.mca"), []).unwrap();
        let world = SavedWorld::open(d.path()).unwrap();
        let version = world.version.clone();
        let mut settings = stage_types::StageProject::demo_citadel().world;
        settings.render_distance_chunks = 4000000;
        settings.near_detail_chunks = 16;
        settings.distant_horizons_lods = true;
        let mut manager = crate::manager::WorldMeshManager::new(
            crate::tests::synthetic_registry(),
            settings.clone(),
        );
        manager.attach_saved_world(world, &version);
        let batch = manager.flush_sync(Vec3::ZERO);
        assert_eq!(manager.store().chunk_count(), 0);
        assert_eq!(manager.loading_progress(), (1, 1));
        assert_eq!(batch.uploads.len(), 1);
        assert_eq!(batch.uploads[0].aabb_min[0], -5120.);
        settings.render_distance_chunks = 256;
        manager.update_settings(settings);
        assert_eq!(manager.flush_sync(Vec3::ZERO).removals.len(), 1);
        assert_eq!(manager.loading_progress(), (0, 0));
    }
    fn write_single_chunk_region(
        region_dir: &Path,
        cx: i32,
        cz: i32,
        compression: u8,
        body: &[u8],
    ) {
        fs::create_dir_all(region_dir).unwrap();
        let rx = cx.div_euclid(32);
        let rz = cz.div_euclid(32);
        let slot = (cz.rem_euclid(32) as usize) * 32 + (cx.rem_euclid(32) as usize);
        let sector_bytes = SECTOR as usize;
        let sectors = (body.len() + 5).div_ceil(sector_bytes).max(1);
        let mut region = vec![0_u8; (2 + sectors) * sector_bytes];
        let header = slot * 4;
        region[header..header + 4].copy_from_slice(&[0, 0, 2, sectors as u8]);
        let offset = 2 * sector_bytes;
        region[offset..offset + 4].copy_from_slice(&((body.len() + 1) as u32).to_be_bytes());
        region[offset + 4] = compression;
        region[offset + 5..offset + 5 + body.len()].copy_from_slice(body);
        fs::write(region_dir.join(format!("r.{rx}.{rz}.mca")), region).unwrap();
    }

    #[test]
    fn mc_26_1_dimensions_layout_and_nether_detection() {
        let dir = tempfile::tempdir().unwrap();
        write_level_dat(dir.path(), "26.1.1", (1000, 64, 1000));
        let overworld_reg = dir.path().join("dimensions/minecraft/overworld/region");
        write_single_chunk_region(&overworld_reg, 2, 3, 3, &raw_nbt(2, 3));

        assert!(SavedWorld::looks_like_world(dir.path()));
        let world = SavedWorld::open(dir.path()).unwrap();
        assert_eq!(world.version, "26.1.1");
        assert_eq!(world.default_sky, 15);
        // Spawn (1000, 64, 1000) is in a missing region, so fallback snaps to populated chunk (2, 3).
        assert_eq!(
            world.spawn,
            Vec3::new(2.0 * 16.0 + 8.0, 72.0, 3.0 * 16.0 + 8.0)
        );

        // Direct open of dimensions/minecraft/the_nether/region finds ancestor level.dat and disables sky.
        let nether_reg = dir.path().join("dimensions/minecraft/the_nether/region");
        write_single_chunk_region(&nether_reg, 0, 0, 3, &raw_nbt(0, 0));
        let nether = SavedWorld::open(&nether_reg).unwrap();
        assert_eq!(nether.version, "26.1.1");
        assert_eq!(nether.default_sky, 0);
    }

    #[test]
    fn nested_wrapper_folder_discovery() {
        let outer = tempfile::tempdir().unwrap();
        let nested = outer.path().join("download_wrapper").join("my_cool_world");
        write_level_dat(&nested, "26.3", (8, 70, 8));
        write_single_chunk_region(&nested.join("region"), 0, 0, 3, &raw_nbt(0, 0));

        assert!(SavedWorld::looks_like_world(outer.path()));
        let world = SavedWorld::open(outer.path()).unwrap();
        assert_eq!(world.version, "26.3");
        assert_eq!(world.spawn, Vec3::new(8.0, 70.0, 8.0));
    }

    #[test]
    fn lz4_compression_type_4_decodes_chunk() {
        let dir = tempfile::tempdir().unwrap();
        let raw = raw_nbt(1, 0);
        let lz4_body = encode_mc_lz4_block(&raw);
        write_single_chunk_region(&dir.path().join("region"), 1, 0, 4, &lz4_body);

        let world = SavedWorld::open(dir.path()).unwrap();
        let states = StateIds::new(&world.version);
        let mut files = RegionFiles::default();
        let locs: Vec<_> = world.nearby((1, 0), 0).collect();
        assert_eq!(locs.len(), 1);
        let chunk = world.read(locs[0], &states, &mut files).unwrap();
        assert_ne!(chunk.get_block(1, -16, 0), 0);
        assert_eq!(chunk.get_block(0, -16, 0), 0);
    }

    #[test]
    fn empty_palette_list_defaults_to_air() {
        let mut nbt = Vec::new();
        tag(&mut nbt, 10, "");
        tag(&mut nbt, 3, "xPos");
        nbt.extend(0_i32.to_be_bytes());
        tag(&mut nbt, 3, "zPos");
        nbt.extend(0_i32.to_be_bytes());
        tag(&mut nbt, 9, "sections");
        nbt.push(10);
        nbt.extend(1_i32.to_be_bytes());
        tag(&mut nbt, 1, "Y");
        nbt.push(0);
        tag(&mut nbt, 10, "block_states");
        tag(&mut nbt, 9, "palette");
        nbt.push(10);
        nbt.extend(0_i32.to_be_bytes()); // empty palette
        nbt.extend([0, 0, 0]);

        let states = StateIds::new("26.3");
        let chunk = decode_chunk(&nbt, (0, 0), &states, 15).unwrap();
        assert_eq!(chunk.get_block(0, 0, 0), 0);
        assert!(!chunk.section_has_blocks(0));
    }

    #[test]
    fn spawn_snaps_to_populated_chunk_when_level_dat_spawn_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        write_level_dat(dir.path(), "26.3", (0, 0, 0));
        // Only chunk (5, 4) is populated in r.0.0.mca; chunk (0, 0) is empty.
        write_single_chunk_region(&dir.path().join("region"), 5, 4, 3, &raw_nbt(5, 4));

        let world = SavedWorld::open(dir.path()).unwrap();
        assert_eq!(
            world.spawn,
            Vec3::new(5.0 * 16.0 + 8.0, 72.0, 4.0 * 16.0 + 8.0)
        );
    }

    #[test]
    fn mc_26_3_palette_variants_decode_correctly() {
        let mut nbt = Vec::new();
        tag(&mut nbt, 10, "");
        tag(&mut nbt, 3, "xPos");
        nbt.extend(0_i32.to_be_bytes());
        tag(&mut nbt, 3, "zPos");
        nbt.extend(0_i32.to_be_bytes());
        tag(&mut nbt, 9, "sections");
        nbt.push(10);
        nbt.extend(2_i32.to_be_bytes());

        // Section 0: list<8> bare string palette (MC 26.3+)
        tag(&mut nbt, 1, "Y");
        nbt.push(0);
        tag(&mut nbt, 10, "block_states");
        tag(&mut nbt, 9, "palette");
        nbt.push(8);
        nbt.extend(2_i32.to_be_bytes());
        string(&mut nbt, "minecraft:air");
        string(&mut nbt, "minecraft:stone");
        tag(&mut nbt, 12, "data");
        nbt.extend(256_i32.to_be_bytes());
        nbt.extend(16_u64.to_be_bytes()); // voxel 1 = palette[1] = stone
        nbt.extend([0; 255 * 8]);
        nbt.push(0); // end block_states
        nbt.push(0); // end section 0

        // Section 1: mixed list<10> with "" wrapper + lowercase id/properties (MC 26.3+)
        tag(&mut nbt, 1, "Y");
        nbt.push(1);
        tag(&mut nbt, 10, "block_states");
        tag(&mut nbt, 9, "palette");
        nbt.push(10);
        nbt.extend(3_i32.to_be_bytes());
        // palette[0]: { "": "minecraft:air" }
        tag(&mut nbt, 8, "");
        string(&mut nbt, "minecraft:air");
        nbt.push(0);
        // palette[1]: { "": "minecraft:deepslate" }
        tag(&mut nbt, 8, "");
        string(&mut nbt, "minecraft:deepslate");
        nbt.push(0);
        // palette[2]: { "id": "minecraft:deepslate", "properties": { "axis": "z" } }
        tag(&mut nbt, 8, "id");
        string(&mut nbt, "minecraft:deepslate");
        tag(&mut nbt, 10, "properties");
        tag(&mut nbt, 8, "axis");
        string(&mut nbt, "z");
        nbt.push(0); // end properties
        nbt.push(0); // end palette[2]
        tag(&mut nbt, 12, "data");
        nbt.extend(256_i32.to_be_bytes());
        // 4 bits per entry: voxel 0 = 0 (air), voxel 1 = 1 (deepslate), voxel 2 = 2 (deepslate axis=x)
        let first_word: u64 = (1 << 4) | (2 << 8);
        nbt.extend(first_word.to_be_bytes());
        nbt.extend([0; 255 * 8]);
        nbt.push(0); // end block_states
        nbt.push(0); // end section 1

        nbt.push(0); // end root

        let states = StateIds::new("26.3");
        let chunk = decode_chunk(&nbt, (0, 0), &states, 15).unwrap();
        assert_eq!(chunk.get_block(0, 0, 0), 0);
        assert_ne!(chunk.get_block(1, 0, 0), 0); // stone from list<8>
        assert_eq!(chunk.get_block(0, 16, 0), 0); // air from { "": ... }
        let ds_default = chunk.get_block(1, 16, 0);
        let ds_axis_x = chunk.get_block(2, 16, 0);
        assert_ne!(ds_default, 0);
        assert_ne!(ds_axis_x, 0);
        assert_ne!(ds_default, ds_axis_x);
    }

    #[test]
    fn mc_26_3_bare_grass_block_resolves_to_non_snowy_default_state() {
        let mut nbt = Vec::new();
        tag(&mut nbt, 10, "");
        tag(&mut nbt, 3, "xPos");
        nbt.extend(0_i32.to_be_bytes());
        tag(&mut nbt, 3, "zPos");
        nbt.extend(0_i32.to_be_bytes());
        tag(&mut nbt, 9, "sections");
        nbt.push(10);
        nbt.extend(1_i32.to_be_bytes());
        tag(&mut nbt, 1, "Y");
        nbt.push(0);
        tag(&mut nbt, 10, "block_states");
        tag(&mut nbt, 9, "palette");
        nbt.push(8); // list<8> bare strings (MC 26.3+)
        nbt.extend(3_i32.to_be_bytes());
        string(&mut nbt, "minecraft:air");
        string(&mut nbt, "minecraft:grass_block");
        string(&mut nbt, "minecraft:podzol");
        tag(&mut nbt, 12, "data");
        nbt.extend(256_i32.to_be_bytes());
        let first_word: u64 = (1 << 4) | (2 << 8);
        nbt.extend(first_word.to_be_bytes());
        nbt.extend([0; 255 * 8]);
        nbt.push(0); // end block_states
        nbt.push(0); // end section
        nbt.push(0); // end root

        let states = StateIds::new("26.3");
        let chunk = decode_chunk(&nbt, (0, 0), &states, 15).unwrap();
        // In mc_26_3_blockstates.tsv: grass_block[snowy=true]=8, grass_block[snowy=false]=9.
        // Podzol[snowy=true]=12, podzol[snowy=false]=13.
        assert_eq!(
            chunk.get_block(1, 0, 0),
            9,
            "bare minecraft:grass_block must resolve to snowy=false (state_id=9), not snowy=true (8)"
        );
        assert_eq!(
            chunk.get_block(2, 0, 0),
            13,
            "bare minecraft:podzol must resolve to snowy=false (state_id=13), not snowy=true (12)"
        );
    }
}

pub struct SavedWorld {
    pub(crate) regions: HashMap<ChunkKey, PathBuf>,
    pub version: String,
    pub spawn: Vec3,
    default_sky: u8,
}

impl SavedWorld {
    /// Accept the save root, MC 26.1+ `dimensions/<ns>/<dim>/region`, a vanilla
    /// dimension folder, a direct region directory, or a 1-2 level nested wrapper folder.
    pub fn open(path: &Path) -> Result<Self> {
        let (region_dir, regions) = resolve_region_dir(path)?;
        let metadata_root = find_level_dat_root(&region_dir);
        let overworld = is_overworld_region(&region_dir, metadata_root.as_deref());

        let mut region_keys: Vec<_> = regions.keys().copied().collect();
        region_keys.sort_by_key(|&(x, z)| (x.abs_diff(0).max(z.abs_diff(0)), x, z));
        let fallback = region_keys
            .iter()
            .find_map(|&(rx, rz)| {
                let path = &regions[&(rx, rz)];
                let (cx, cz) = find_populated_chunk_in_region(path, (rx, rz), None)?;
                Some(Vec3::new(
                    cx as f32 * 16.0 + 8.0,
                    72.0,
                    cz as f32 * 16.0 + 8.0,
                ))
            })
            .unwrap_or_else(|| {
                let &(x, z) = &region_keys[0];
                Vec3::new(x as f32 * 512.0 + 256.0, 72.0, z as f32 * 512.0 + 256.0)
            });

        let metadata = metadata_root
            .as_deref()
            .and_then(|root| read_metadata(&root.join("level.dat")).ok());
        let (version, raw_spawn) = metadata.unwrap_or_else(|| ("26.3".into(), None));
        let spawn = raw_spawn
            .and_then(|p| {
                if !overworld {
                    return None;
                }
                let spawn_cx = (p.x / 16.0).floor() as i32;
                let spawn_cz = (p.z / 16.0).floor() as i32;
                let region_key = (spawn_cx.div_euclid(32), spawn_cz.div_euclid(32));
                let region_path = regions.get(&region_key)?;
                let (nearest_cx, nearest_cz) = find_populated_chunk_in_region(
                    region_path,
                    region_key,
                    Some((spawn_cx, spawn_cz)),
                )?;
                if (nearest_cx, nearest_cz) == (spawn_cx, spawn_cz) {
                    let y = if p.y <= -64.0 || p.y >= 320.0 || p.y == 0.0 {
                        72.0
                    } else {
                        p.y
                    };
                    Some(Vec3::new(p.x, y, p.z))
                } else if distance((spawn_cx, spawn_cz), (nearest_cx, nearest_cz)) <= 16 {
                    let y = if p.y <= -64.0 || p.y >= 320.0 || p.y == 0.0 {
                        72.0
                    } else {
                        p.y
                    };
                    Some(Vec3::new(
                        nearest_cx as f32 * 16.0 + 8.0,
                        y,
                        nearest_cz as f32 * 16.0 + 8.0,
                    ))
                } else {
                    None
                }
            })
            .unwrap_or(fallback);
        Ok(Self {
            regions,
            version,
            spawn,
            default_sky: if overworld { 15 } else { 0 },
        })
    }

    /// Returns true if `path` appears to be a Minecraft Java world folder (or wrapper).
    pub fn looks_like_world(path: &Path) -> bool {
        if !path.is_dir() {
            return false;
        }
        if path.join("level.dat").is_file() {
            return true;
        }
        resolve_region_dir(path).is_ok()
    }

    /// Returns all `.mca` region coordinates present in this saved world.
    pub fn region_coords(&self) -> Vec<(i32, i32)> {
        self.regions.keys().copied().collect()
    }

    pub(crate) fn nearby(&self, center: ChunkKey, radius: u32) -> Nearby<'_> {
        let queued = self
            .regions
            .keys()
            .filter_map(|&(rx, rz)| {
                let x = center.0.clamp(rx * 32, rx * 32 + 31);
                let z = center.1.clamp(rz * 32, rz * 32 + 31);
                let distance = distance(center, (x, z));
                (distance <= radius).then_some(Reverse((distance, Candidate::Region(rx, rz))))
            })
            .collect();
        Nearby {
            world: self,
            center,
            radius,
            queued,
        }
    }

    pub(crate) fn read(
        &self,
        location: ChunkLocation,
        states: &StateIds,
        files: &mut RegionFiles,
    ) -> Result<SavedChunk> {
        let (cx, cz) = location.key;
        let region = (cx.div_euclid(32), cz.div_euclid(32));
        let path = &self.regions[&region];
        self.read_from(location, states, path, files.open(region, path)?)
    }
    pub(crate) fn read_from(
        &self,
        location: ChunkLocation,
        states: &StateIds,
        path: &Path,
        file: &mut (impl Read + Seek),
    ) -> Result<SavedChunk> {
        let ChunkLocation {
            key: (cx, cz),
            sector,
            sectors,
        } = location;
        file.seek(SeekFrom::Start(u64::from(sector) * SECTOR))?;
        let mut header = [0; 5];
        file.read_exact(&mut header)?;
        let len = u32::from_be_bytes(header[..4].try_into().unwrap()) as usize;
        ensure!(
            len >= 1 && len <= sectors as usize * SECTOR as usize - 4,
            "Invalid chunk length"
        );
        let compression = header[4];
        let mut data = Vec::new();
        if compression & 0x80 != 0 {
            ensure!(len == 1, "Invalid external chunk length");
            let path = path.with_file_name(format!("c.{cx}.{cz}.mcc"));
            File::open(path)?
                .take(MAX_NBT as u64 + 1)
                .read_to_end(&mut data)?;
        } else {
            data.resize(len - 1, 0);
            file.read_exact(&mut data)?;
        }
        let nbt = match compression & 0x7f {
            1 => decompress(GzDecoder::new(data.as_slice()))?,
            2 => decompress(ZlibDecoder::new(data.as_slice()))?,
            3 => data,
            4 => decompress_mc_lz4(&data)?,
            other => bail!("Unsupported Anvil chunk compression {other}"),
        };
        ensure!(nbt.len() <= MAX_NBT, "Saved chunk exceeds maximum NBT size");
        decode_chunk(&nbt, location.key, states, self.default_sky)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Candidate {
    Region(i32, i32),
    Chunk(ChunkLocation),
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ChunkLocation {
    pub key: ChunkKey,
    pub(crate) sector: u32,
    pub(crate) sectors: u8,
}

pub(crate) fn distance(a: ChunkKey, b: ChunkKey) -> u32 {
    a.0.abs_diff(b.0).max(a.1.abs_diff(b.1))
}

pub(crate) struct Nearby<'a> {
    world: &'a SavedWorld,
    center: ChunkKey,
    radius: u32,
    queued: BinaryHeap<Reverse<(u32, Candidate)>>,
}

impl Iterator for Nearby<'_> {
    type Item = ChunkLocation;

    fn next(&mut self) -> Option<ChunkLocation> {
        while let Some(Reverse((_, candidate))) = self.queued.pop() {
            let (rx, rz) = match candidate {
                Candidate::Chunk(location) => return Some(location),
                Candidate::Region(x, z) => (x, z),
            };
            let mut locations = [0; 4096];
            let path = &self.world.regions[&(rx, rz)];
            if let Err(error) =
                File::open(path).and_then(|mut file| file.read_exact(&mut locations))
            {
                tracing::warn!(%error, path = %path.display(), "Could not read Minecraft region index");
                continue;
            }
            for (slot, word) in locations.as_chunks::<4>().0.iter().enumerate() {
                let sector = u32::from_be_bytes([0, word[0], word[1], word[2]]);
                let sectors = word[3];
                if sector < 2 || sectors == 0 {
                    continue;
                }
                let key = (rx * 32 + slot as i32 % 32, rz * 32 + slot as i32 / 32);
                let distance = distance(self.center, key);
                if distance <= self.radius {
                    self.queued.push(Reverse((
                        distance,
                        Candidate::Chunk(ChunkLocation {
                            key,
                            sector,
                            sectors,
                        }),
                    )));
                }
            }
        }
        None
    }
}

#[derive(Default)]
pub(crate) struct RegionFiles(HashMap<ChunkKey, File>);

impl RegionFiles {
    fn open(&mut self, key: ChunkKey, path: &Path) -> Result<&mut File> {
        if !self.0.contains_key(&key) {
            if self.0.len() >= 64 {
                self.0.clear();
            }
            self.0.insert(key, File::open(path)?);
        }
        Ok(self.0.get_mut(&key).unwrap())
    }
}

type Properties = Vec<(String, String)>;

#[derive(Hash)]
struct BorrowedProps<'a>(&'a [(&'a str, &'a str)]);

impl hashbrown::Equivalent<Properties> for BorrowedProps<'_> {
    fn equivalent(&self, key: &Properties) -> bool {
        self.0.len() == key.len()
            && self
                .0
                .iter()
                .zip(key.iter())
                .all(|((ak, av), (bk, bv))| *ak == bk.as_str() && *av == bv.as_str())
    }
}

/// Scores a blockstate variant's properties for Minecraft default-state preference.
/// Used when a palette entry omits properties (common in MC 26.3 bare-string palettes),
/// so e.g. `minecraft:grass_block` picks `snowy=false` (green!) instead of `snowy=true` (white!).
fn default_state_score(block_name: &str, props: &[(String, String)]) -> i32 {
    let mut score = 0i32;
    for (k, v) in props {
        match (k.as_str(), v.as_str()) {
            ("snowy", "false") => score += 100,
            ("snowy", "true") => score -= 100,
            ("waterlogged", "false") => score += 40,
            ("waterlogged", "true") => score -= 40,
            ("lit", "false") => {
                if block_name.ends_with("redstone_torch") {
                    score -= 10;
                } else {
                    score += 10;
                }
            }
            ("open", "false")
            | ("powered", "false")
            | ("persistent", "false")
            | ("attached", "false")
            | ("in_wall", "false")
            | ("inverted", "false")
            | ("locked", "false")
            | ("triggered", "false")
            | ("conditional", "false")
            | ("extended", "false") => score += 5,
            ("half", "lower") | ("half", "bottom") => score += 5,
            ("type", "bottom") | ("type", "single") => score += 5,
            ("part", "foot") | ("axis", "y") | ("shape", "straight") => score += 5,
            _ => {}
        }
    }
    score
}

pub(crate) struct StateIds {
    named: HashMap<String, (u32, i32, HashMap<Properties, u32>)>,
    unknown: u32,
}

impl StateIds {
    pub fn new(version: &str) -> Self {
        let mut named: HashMap<String, (u32, i32, HashMap<Properties, u32>)> = HashMap::new();
        for mut entry in parse_blockstates_tsv(builtin_blockstates_tsv(version)) {
            entry.properties.sort_unstable();
            let score = default_state_score(&entry.block_name, &entry.properties);
            let slot = named
                .entry(entry.block_name)
                .or_insert_with(|| (entry.state_id, score, HashMap::new()));
            if score > slot.1 {
                slot.0 = entry.state_id;
                slot.1 = score;
            }
            slot.2.insert(entry.properties, entry.state_id);
        }
        let unknown = named.get("minecraft:stone").map_or(0, |(id, _, _)| *id);
        Self { named, unknown }
    }

    fn state_id(&self, state: &Nbt<'_>) -> Result<u32> {
        // MC 26.3 (DataVersion 5023+) encodes block state palettes in three new forms:
        // - bare string list (`list<8>`): `"minecraft:bedrock"`
        // - heterogeneous `list<10>` string wrapper: `{ "": "minecraft:deepslate" }`
        // - lowercase compound: `{ "id": "minecraft:oak_fence", "properties": { ... } }`
        // Keep supporting the classic `{ "Name": ..., "Properties": ... }` format too.
        let name = state
            .string()
            .or_else(|| state.get("Name").and_then(Nbt::string))
            .or_else(|| state.get("id").and_then(Nbt::string))
            .or_else(|| state.get("").and_then(Nbt::string))
            .context("Block palette entry has no Name")?;
        if matches!(
            name,
            "minecraft:air" | "minecraft:cave_air" | "minecraft:void_air"
        ) {
            return Ok(0);
        }
        let name = match name {
            "minecraft:grass_path" => "minecraft:dirt_path",
            "minecraft:grass" if !self.named.contains_key(name) => "minecraft:short_grass",
            _ => name,
        };
        let Some((fallback, _, variants)) = self.named.get(name) else {
            return Ok(self.unknown);
        };
        // Fast path: bare string or compound with no properties tag skips Vec allocation entirely.
        let Some(props_map) = state
            .get("Properties")
            .or_else(|| state.get("properties"))
            .and_then(Nbt::compound)
        else {
            return Ok(*fallback);
        };
        if props_map.is_empty() {
            return Ok(*fallback);
        }
        let mut properties: Vec<(&str, &str)> = props_map
            .iter()
            .filter_map(|(key, value)| Some((*key, value.string()?)))
            .collect();
        properties.sort_unstable();
        if let Some(&id) = variants.get(&BorrowedProps(&properties)) {
            return Ok(id);
        }
        // Partial match fallback when a newer/older version adds or omits default properties.
        let mut best: Option<(usize, i32, u32)> = None;
        for (vprops, &vid) in variants {
            let matched = properties
                .iter()
                .filter(|(pk, pv)| vprops.iter().any(|(vk, vv)| vk == pk && vv == pv))
                .count();
            if matched > 0 {
                let dscore = default_state_score(name, vprops);
                if best.is_none_or(|(bm, bs, _)| (matched, dscore) > (bm, bs)) {
                    best = Some((matched, dscore, vid));
                }
            }
        }
        Ok(best.map_or(*fallback, |(_, _, vid)| vid))
    }
}

#[derive(Debug)]
enum SavedLight {
    Uniform(u8),
    Nibbles(Box<[u8; 2048]>),
}

impl SavedLight {
    fn from_nbt(value: Option<&Nbt<'_>>, fallback: u8) -> Self {
        let Some(Nbt::Bytes(bytes)) = value else {
            return Self::Uniform(fallback);
        };
        let Ok(array) = <&[u8; 2048]>::try_from(*bytes) else {
            return Self::Uniform(fallback);
        };
        let first = array[0];
        if first >> 4 == first & 15 && array.iter().all(|&b| b == first) {
            Self::Uniform(first & 15)
        } else {
            Self::Nibbles(Box::new(*array))
        }
    }

    fn at(&self, idx: usize) -> u8 {
        match self {
            Self::Uniform(value) => *value,
            Self::Nibbles(values) => values[idx / 2] >> ((idx % 2) * 4) & 15,
        }
    }

    fn heap_bytes(&self) -> usize {
        if matches!(self, Self::Nibbles(_)) {
            2048
        } else {
            0
        }
    }
}

#[derive(Debug)]
struct SavedSection {
    palette: Box<[u32]>,
    words: Box<[u64]>,
    bits: u32,
    padded: bool,
    sky: SavedLight,
    block: SavedLight,
}

impl SavedSection {
    fn state(&self, index: usize) -> u32 {
        if self.words.is_empty() {
            return self.palette[0];
        }
        let bits = self.bits as usize;
        let (word, shift) = if self.padded {
            let per_word = 64 / bits;
            (index / per_word, index % per_word * bits)
        } else {
            (index * bits / 64, index * bits % 64)
        };
        let mut value = self.words[word] >> shift;
        if shift + bits > 64 {
            value |= self.words[word + 1] << (64 - shift);
        }
        self.palette
            .get((value & ((1 << bits) - 1)) as usize)
            .copied()
            .unwrap_or(0)
    }
}

#[derive(Debug)]
pub(crate) struct SavedChunk {
    pub key: ChunkKey,
    pub min_section: i32,
    sections: Box<[Option<SavedSection>]>,
    pub non_air_bounds: (i32, i32),
    pub estimated_bytes: usize,
    default_sky: u8,
}

impl SavedChunk {
    pub fn max_y(&self) -> i32 {
        (self.min_section + self.sections.len() as i32) * 16
    }

    pub fn section_has_blocks(&self, y: i32) -> bool {
        self.section(y * 16)
            .is_some_and(|s| s.palette.iter().any(|&id| id != 0))
    }

    fn section(&self, y: i32) -> Option<&SavedSection> {
        self.sections
            .get((y.div_euclid(16) - self.min_section) as usize)?
            .as_ref()
    }

    pub fn get_block(&self, x: usize, y: i32, z: usize) -> u32 {
        self.section(y).map_or(0, |sec| sec.state(voxel(x, y, z)))
    }

    pub fn get_light(&self, x: usize, y: i32, z: usize) -> (u8, u8) {
        let idx = voxel(x, y, z);
        self.section(y).map_or_else(
            || {
                (
                    0,
                    if y >= self.non_air_bounds.1 {
                        self.default_sky
                    } else {
                        0
                    },
                )
            },
            |sec| (sec.block.at(idx), sec.sky.at(idx)),
        )
    }
}

fn voxel(x: usize, y: i32, z: usize) -> usize {
    ((y as usize & 15) << 8) | (z << 4) | x
}

fn decode_chunk(
    data: &[u8],
    key: ChunkKey,
    states: &StateIds,
    default_sky: u8,
) -> Result<SavedChunk> {
    let root = read_root(data)?;
    let level = root.get("Level").unwrap_or(&root);
    for (name, coord) in [("xPos", key.0), ("zPos", key.1)] {
        ensure!(
            level
                .get(name)
                .and_then(Nbt::int)
                .is_none_or(|n| n == coord),
            "Chunk coordinates do not match region slot"
        );
    }
    let sections = level
        .get("sections")
        .or_else(|| level.get("Sections"))
        .and_then(Nbt::list)
        .context("Chunk has no sections")?;
    let mut parsed = Vec::with_capacity(sections.len());
    let mut bounds = (i32::MAX, i32::MIN);
    let mut section_palettes: Vec<(i32, &Nbt<'_>, Vec<u32>)> = Vec::with_capacity(sections.len());
    let mut highest = i32::MIN;
    for section in sections {
        let Some(y) = section.get("Y").and_then(Nbt::int) else {
            continue;
        };
        ensure!((-128..=127).contains(&y), "Invalid Anvil section height");
        ensure!(
            section.get("Blocks").is_none(),
            "This save uses pre-palette chunks. Open and convert it in a modern Minecraft version first"
        );
        let blocks = section.get("block_states").unwrap_or(section);
        let palette = match blocks
            .get("palette")
            .or_else(|| blocks.get("Palette"))
            .and_then(Nbt::list)
        {
            Some(palette) if !palette.is_empty() => palette
                .iter()
                .map(|state| states.state_id(state))
                .collect::<Result<Vec<_>>>()?,
            Some(_) | None => vec![0],
        };
        if palette.iter().any(|&id| id != 0) && y > highest {
            highest = y;
        }
        section_palettes.push((y, section, palette));
    }
    for (y, section, palette) in section_palettes {
        let blocks = section.get("block_states").unwrap_or(section);
        ensure!(
            (1..=4096).contains(&palette.len()),
            "Invalid block palette size"
        );
        let bits = 4.max(usize::BITS - (palette.len() - 1).leading_zeros());
        let (words, padded) = if palette.len() == 1 {
            (Box::default(), true)
        } else {
            let Some(Nbt::Longs(raw)) = blocks.get("data").or_else(|| blocks.get("BlockStates"))
            else {
                bail!("Multi-state palette has no packed block data");
            };
            let count = raw.len() / 8;
            let padded_count = 4096_usize.div_ceil(64 / bits as usize);
            let contiguous_count = (4096 * bits as usize).div_ceil(64);
            ensure!(
                count == padded_count || count == contiguous_count,
                "Invalid packed block array length"
            );
            (
                raw.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|w| u64::from_be_bytes(*w))
                    .collect(),
                count == padded_count,
            )
        };
        let sky = SavedLight::from_nbt(
            section.get("SkyLight"),
            if y >= highest { default_sky } else { 0 },
        );
        let block = SavedLight::from_nbt(section.get("BlockLight"), 0);
        if palette.iter().any(|&id| id != 0) {
            bounds.0 = bounds.0.min(y * 16);
            bounds.1 = bounds.1.max((y + 1) * 16);
        }
        parsed.push((
            y,
            SavedSection {
                palette: palette.into_boxed_slice(),
                words,
                bits,
                padded,
                sky,
                block,
            },
        ));
    }
    let base = parsed.iter().map(|(y, _)| *y).min().unwrap_or(0);
    let end = parsed.iter().map(|(y, _)| *y + 1).max().unwrap_or(base);
    let mut saved: Box<[Option<SavedSection>]> = (base..end).map(|_| None).collect();
    for (y, section) in parsed {
        saved[(y - base) as usize] = Some(section);
    }
    let estimated_bytes = size_of::<SavedChunk>()
        + size_of_val(saved.as_ref())
        + saved
            .iter()
            .flatten()
            .map(|s| {
                s.palette.len() * 4 + s.words.len() * 8 + s.sky.heap_bytes() + s.block.heap_bytes()
            })
            .sum::<usize>();
    Ok(SavedChunk {
        key,
        min_section: base,
        sections: saved,
        non_air_bounds: bounds,
        estimated_bytes,
        default_sky,
    })
}

fn decompress(decoder: impl Read) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    decoder.take(MAX_NBT as u64 + 1).read_to_end(&mut output)?;
    ensure!(output.len() <= MAX_NBT, "Saved NBT payload is too large");
    Ok(output)
}

/// Decompresses Minecraft Java 1.20.5+ Anvil compression type 4 (`LZ4Block` stream).
fn decompress_mc_lz4(mut data: &[u8]) -> Result<Vec<u8>> {
    const MAGIC: &[u8; 8] = b"LZ4Block";
    const HEADER_LEN: usize = 21;
    const METHOD_RAW: u8 = 0x10;
    const METHOD_LZ4: u8 = 0x20;

    let mut output = Vec::new();
    while !data.is_empty() {
        ensure!(data.len() >= HEADER_LEN, "Truncated LZ4Block header");
        ensure!(&data[..8] == MAGIC, "Invalid LZ4Block magic bytes");
        let token = data[8];
        let method = token & 0xF0;
        let compressed_len = u32::from_le_bytes(data[9..13].try_into().unwrap()) as usize;
        let decompressed_len = u32::from_le_bytes(data[13..17].try_into().unwrap()) as usize;
        // data[17..21] is xxhash32 checksum (with seed 0x9747b28c); skip for speed.
        data = &data[HEADER_LEN..];

        ensure!(
            output.len().saturating_add(decompressed_len) <= MAX_NBT,
            "Saved LZ4 chunk exceeds maximum NBT size"
        );
        if compressed_len == 0 && decompressed_len == 0 {
            break;
        }
        ensure!(data.len() >= compressed_len, "Truncated LZ4Block payload");
        let block = &data[..compressed_len];
        data = &data[compressed_len..];

        match method {
            METHOD_RAW => {
                ensure!(
                    compressed_len == decompressed_len,
                    "Mismatched raw LZ4Block lengths"
                );
                output.extend_from_slice(block);
            }
            METHOD_LZ4 => {
                let decoded = lz4_flex::block::decompress(block, decompressed_len)
                    .map_err(|e| anyhow::anyhow!("LZ4 block decompression failed: {e}"))?;
                ensure!(
                    decoded.len() == decompressed_len,
                    "Unexpected LZ4Block decompressed length"
                );
                output.extend_from_slice(&decoded);
            }
            other => bail!("Unsupported LZ4Block compression method 0x{other:02x}"),
        }
    }
    Ok(output)
}

fn collect_regions(dir: &Path) -> Result<HashMap<ChunkKey, PathBuf>> {
    let mut regions = HashMap::new();
    for entry in fs::read_dir(dir).with_context(|| format!("Cannot read {}", dir.display()))? {
        let entry = entry?;
        let filename = entry.file_name();
        let Some(name) = filename
            .to_str()
            .and_then(|s| s.strip_prefix("r."))
            .and_then(|s| s.strip_suffix(".mca"))
        else {
            continue;
        };
        let Some((x, z)) = name.split_once('.') else {
            continue;
        };
        let (Ok(x), Ok(z)) = (x.parse::<i32>(), z.parse::<i32>()) else {
            continue;
        };
        if x.abs_diff(0) <= 62_500 && z.abs_diff(0) <= 62_500 && entry.file_type()?.is_file() {
            regions.insert((x, z), entry.path());
        }
    }
    Ok(regions)
}

fn try_direct_region_dir(base: &Path) -> Option<(PathBuf, HashMap<ChunkKey, PathBuf>)> {
    let candidates = [
        base.join("region"),
        base.join("dimensions")
            .join("minecraft")
            .join("overworld")
            .join("region"),
        base.join("DIM-1").join("region"),
        base.join("DIM1").join("region"),
        base.to_owned(),
    ];
    for dir in candidates {
        if dir.is_dir()
            && let Ok(regions) = collect_regions(&dir)
            && !regions.is_empty()
        {
            return Some((dir, regions));
        }
    }
    None
}

fn resolve_region_dir(path: &Path) -> Result<(PathBuf, HashMap<ChunkKey, PathBuf>)> {
    ensure!(
        path.is_dir(),
        "Minecraft world path is not a directory: {}",
        path.display()
    );
    if let Some(found) = try_direct_region_dir(path) {
        return Ok(found);
    }
    // Probe 1-2 levels deep for zipped/wrapped map folders (e.g. `<outer>/<world>/level.dat`).
    let mut best: Option<(bool, PathBuf, HashMap<ChunkKey, PathBuf>)> = None;
    let level1: Vec<PathBuf> = fs::read_dir(path)
        .with_context(|| format!("Cannot read {}", path.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'))
        })
        .collect();
    for dir1 in &level1 {
        if let Some((reg_dir, regions)) = try_direct_region_dir(dir1) {
            let has_level_dat = dir1.join("level.dat").is_file();
            if has_level_dat {
                return Ok((reg_dir, regions));
            }
            if best.is_none() {
                best = Some((false, reg_dir, regions));
            }
        }
    }
    if let Some((_, reg_dir, regions)) = best {
        return Ok((reg_dir, regions));
    }
    for dir1 in &level1 {
        let Ok(entries2) = fs::read_dir(dir1) else {
            continue;
        };
        for entry2 in entries2.flatten() {
            let dir2 = entry2.path();
            if !dir2.is_dir()
                || dir2
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'))
            {
                continue;
            }
            if let Some((reg_dir, regions)) = try_direct_region_dir(&dir2) {
                let has_level_dat = dir2.join("level.dat").is_file();
                if has_level_dat {
                    return Ok((reg_dir, regions));
                }
                if best.is_none() {
                    best = Some((false, reg_dir, regions));
                }
            }
        }
    }
    if let Some((_, reg_dir, regions)) = best {
        return Ok((reg_dir, regions));
    }
    bail!(
        "No Java Edition Anvil region files found in {}",
        path.display()
    );
}

fn find_level_dat_root(region_dir: &Path) -> Option<PathBuf> {
    let mut current = region_dir.parent();
    for _ in 0..6 {
        let dir = current?;
        if dir.join("level.dat").is_file() {
            return Some(dir.to_owned());
        }
        current = dir.parent();
    }
    None
}

fn is_overworld_region(region_dir: &Path, metadata_root: Option<&Path>) -> bool {
    let mut current = region_dir.parent();
    for _ in 0..4 {
        let Some(dir) = current else {
            break;
        };
        if metadata_root.is_some_and(|root| dir == root) {
            break;
        }
        if let Some(name) = dir.file_name().and_then(|n| n.to_str()) {
            let lower = name.to_ascii_lowercase();
            if matches!(lower.as_str(), "dim-1" | "dim1" | "the_nether" | "the_end") {
                return false;
            }
        }
        current = dir.parent();
    }
    true
}

fn find_populated_chunk_in_region(
    path: &Path,
    region_key: ChunkKey,
    near: Option<ChunkKey>,
) -> Option<ChunkKey> {
    let mut locations = [0_u8; 4096];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut locations))
        .ok()?;
    let target = near.unwrap_or((0, 0));
    let (rx, rz) = region_key;
    let mut best: Option<(u32, ChunkKey)> = None;
    for (slot, word) in locations.as_chunks::<4>().0.iter().enumerate() {
        let sector = u32::from_be_bytes([0, word[0], word[1], word[2]]);
        let sectors = word[3];
        if sector < 2 || sectors == 0 {
            continue;
        }
        let key = (rx * 32 + slot as i32 % 32, rz * 32 + slot as i32 / 32);
        let d = distance(target, key);
        if best.is_none_or(|(best_d, best_k)| (d, key) < (best_d, best_k)) {
            best = Some((d, key));
        }
    }
    best.map(|(_, key)| key)
}

fn read_metadata(path: &Path) -> Result<(String, Option<Vec3>)> {
    let bytes = decompress(GzDecoder::new(File::open(path)?))?;
    let root = read_root(&bytes)?;
    let data = root.get("Data").unwrap_or(&root);
    let version = data
        .get("Version")
        .and_then(|version| version.get("Name"))
        .and_then(Nbt::string)
        .unwrap_or("26.3")
        .to_owned();
    let spawn = (|| {
        if let Some(position) = data.get("spawn").and_then(|spawn| spawn.get("pos"))
            && let Nbt::Ints(bytes) = position
            && bytes.len() == 12
        {
            let xyz: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| i32::from_be_bytes(*v) as f32)
                .collect();
            return Some(Vec3::new(xyz[0], xyz[1], xyz[2]));
        }
        Some(Vec3::new(
            data.get("SpawnX")?.int()? as f32,
            data.get("SpawnY")?.int()? as f32,
            data.get("SpawnZ")?.int()? as f32,
        ))
    })();
    Ok((version, spawn))
}

enum Nbt<'a> {
    Int(i32),
    Text(&'a str),
    Bytes(&'a [u8]),
    Ints(&'a [u8]),
    Longs(&'a [u8]),
    List(Vec<Nbt<'a>>),
    Compound(HashMap<&'a str, Nbt<'a>>),
    Other,
}

impl<'a> Nbt<'a> {
    fn get(&self, name: &str) -> Option<&Self> {
        self.compound()?.get(name)
    }
    fn compound(&self) -> Option<&HashMap<&'a str, Self>> {
        if let Self::Compound(tags) = self {
            Some(tags)
        } else {
            None
        }
    }
    fn list(&self) -> Option<&[Self]> {
        if let Self::List(tags) = self {
            Some(tags)
        } else {
            None
        }
    }
    fn string(&self) -> Option<&'a str> {
        if let Self::Text(value) = self {
            Some(value)
        } else {
            None
        }
    }
    fn int(&self) -> Option<i32> {
        if let Self::Int(value) = self {
            Some(*value)
        } else {
            None
        }
    }
}

fn read_root(bytes: &[u8]) -> Result<Nbt<'_>> {
    let mut reader = BinReader::new(bytes);
    ensure!(reader.read_u8()? == 10, "Invalid NBT root");
    nbt_text(&mut reader)?;
    nbt_value(&mut reader, 10, 0)
}

fn nbt_text<'a>(reader: &mut BinReader<'a>) -> Result<&'a str> {
    let len = usize::from(reader.read_u16_be()?);
    // Java uses modified UTF-8. Keys and names read by Stage are ASCII;
    // unrelated custom strings can be ignored without discarding the chunk.
    Ok(std::str::from_utf8(reader.read_bytes(len)?).unwrap_or(""))
}

fn nbt_value<'a>(reader: &mut BinReader<'a>, tag: u8, depth: u8) -> Result<Nbt<'a>> {
    ensure!(depth < 48, "NBT nesting limit exceeded");
    Ok(match tag {
        1 => Nbt::Int(reader.read_i8()?.into()),
        2 => Nbt::Int(reader.read_i16_be()?.into()),
        3 => Nbt::Int(reader.read_i32_be()?),
        4..=6 => {
            reader.skip(if tag == 5 { 4 } else { 8 })?;
            Nbt::Other
        }
        7 | 11 | 12 => {
            let len = usize::try_from(reader.read_i32_be()?)?;
            let size = match tag {
                11 => 4,
                12 => 8,
                _ => 1,
            };
            ensure!(len <= reader.remaining() / size, "Invalid NBT array length");
            let bytes = reader.read_bytes(len * size)?;
            match tag {
                11 => Nbt::Ints(bytes),
                12 => Nbt::Longs(bytes),
                _ => Nbt::Bytes(bytes),
            }
        }
        8 => Nbt::Text(nbt_text(reader)?),
        9 => {
            let element = reader.read_u8()?;
            let len = reader.read_i32_be()?.max(0) as usize;
            ensure!(
                len <= reader.remaining().min(250_000),
                "Invalid NBT list length"
            );
            let mut values = Vec::new();
            for _ in 0..len {
                values.push(nbt_value(reader, element, depth + 1)?);
            }
            Nbt::List(values)
        }
        10 => {
            let mut values = HashMap::new();
            loop {
                let child = reader.read_u8()?;
                if child == 0 {
                    break;
                }
                let name = nbt_text(reader)?;
                values.insert(name, nbt_value(reader, child, depth + 1)?);
            }
            Nbt::Compound(values)
        }
        _ => bail!("Unknown NBT tag {tag}"),
    })
}
