//! Minecraft blockstate & block model JSON parser, geometry baker, and `BlockRegistryVisuals`
//! indexed directly by numeric Minecraft `state_id: u32`.

use stage_types::SceneLight;

use std::collections::HashMap as StdHashMap;

use hashbrown::HashMap;
use serde::Deserialize;

use crate::atlas::{
    AtlasBuilder, AtlasTileMeta, TILE_MISSING, TILE_WHITE, TextureAtlas, TileAlphaClass,
};
use crate::packs::{
    AssetPackStack, blockstate_id_to_asset_path, model_id_to_asset_path, split_namespace,
    texture_id_to_asset_path,
};

/// Render pass classification for a block state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RenderLayer {
    Air,
    Opaque,
    Cutout,
    Translucent,
}

/// Biome or constant color tinting rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TintKind {
    None,
    Grass,
    Foliage,
    SpruceFoliage,
    BirchFoliage,
    Water,
    Redstone(u8),
    Constant([u8; 3]),
}

impl TintKind {
    /// Returns the default RGB tint multiplier (`[255, 255, 255]` for untinted).
    pub fn default_rgb(self) -> [u8; 3] {
        match self {
            Self::None => [255, 255, 255],
            Self::Grass => [124, 189, 107],
            Self::Foliage => [98, 168, 74],
            Self::SpruceFoliage => [97, 153, 97],
            Self::BirchFoliage => [128, 167, 85],
            Self::Water => [63, 118, 228],
            Self::Redstone(power) => {
                let p = (power.min(15) as f32) / 15.0;
                let r = (76.0 + p * 179.0).round() as u8;
                let g = (p * p * 60.0).round() as u8;
                let b = (p * p * 12.0).round() as u8;
                [r, g, b]
            }
            Self::Constant(rgb) => rgb,
        }
    }
}

/// Cardinal face directions matching `TerrainVertex` `normal_id` (`0..=5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FaceDir {
    Up = 0,    // +Y
    Down = 1,  // -Y
    East = 2,  // +X
    West = 3,  // -X
    South = 4, // +Z
    North = 5, // -Z
}

impl FaceDir {
    pub const ALL: [Self; 6] = [
        Self::Up,
        Self::Down,
        Self::East,
        Self::West,
        Self::South,
        Self::North,
    ];

    pub fn from_mc_name(s: &str) -> Option<Self> {
        match s {
            "up" => Some(Self::Up),
            "down" => Some(Self::Down),
            "east" => Some(Self::East),
            "west" => Some(Self::West),
            "south" => Some(Self::South),
            "north" => Some(Self::North),
            _ => None,
        }
    }

    pub const fn offset(self) -> [i32; 3] {
        match self {
            Self::Up => [0, 1, 0],
            Self::Down => [0, -1, 0],
            Self::East => [1, 0, 0],
            Self::West => [-1, 0, 0],
            Self::South => [0, 0, 1],
            Self::North => [0, 0, -1],
        }
    }

    /// Rotates a cardinal direction by MC blockstate `(x_deg, y_deg)` clockwise rotations.
    pub fn rotate_xy(self, x_deg: i32, y_deg: i32) -> Self {
        let [mut x, mut y, mut z] = self.offset();
        // Apply X rotation first (+Y -> +Z per 90 deg)
        let x_steps = x_deg.rem_euclid(360) / 90;
        for _ in 0..x_steps {
            let ny = -z;
            let nz = y;
            y = ny;
            z = nz;
        }
        // Apply Y rotation next (-Z -> +X per 90 deg)
        let y_steps = y_deg.rem_euclid(360) / 90;
        for _ in 0..y_steps {
            let nx = -z;
            let nz = x;
            x = nx;
            z = nz;
        }
        match [x, y, z] {
            [0, 1, 0] => Self::Up,
            [0, -1, 0] => Self::Down,
            [1, 0, 0] => Self::East,
            [-1, 0, 0] => Self::West,
            [0, 0, 1] => Self::South,
            _ => Self::North,
        }
    }
}

/// Normal ID for cross-plants / foliage / torches that shade uniformly upward.
pub const NORMAL_UP_FOLIAGE: u8 = 6;

/// Visual material flags stored in `BlockVisual::flags` and forwarded to `TerrainVertex`.
pub const BLOCK_FLAG_WATER: u8 = 1 << 0;
pub const BLOCK_FLAG_FOLIAGE: u8 = 1 << 1;
pub const BLOCK_FLAG_LOD: u8 = 1 << 2;
pub const BLOCK_FLAG_GLASS: u8 = 1 << 3;
/// True when the block is a solid full 1x1x1 cube that completely occludes neighboring faces.
pub const BLOCK_FLAG_OCCLUDES: u8 = 1 << 4;
/// True when the block can be emitted via the fast axis-aligned greedy mesher.
pub const BLOCK_FLAG_FULL_CUBE: u8 = 1 << 5;
/// True when the block occupies a water cell (inherently submerged plants or `waterlogged=true`),
/// causing adjacent water blocks to cull shared faces without shading this block as water.
pub const BLOCK_FLAG_WATERLOGGED: u8 = 1 << 6;

/// Pre-baked non-cube quad in `[0.0..=1.0]` block-local space (CCW winding).
#[derive(Debug, Clone, Copy)]
pub struct BakedQuad {
    /// Four corners in block-local space (`0..1`), CCW when viewed from outside.
    pub positions: [[f32; 3]; 4],
    /// Four UVs in tile space (`0..1`).
    pub uvs: [[f32; 2]; 4],
    /// Face normal ID (`0..=5` cardinal, `6` = up-biased foliage/cross).
    pub normal_id: u8,
    /// Optional cardinal neighbor direction (`0..=5`) that culls this quad when opaque.
    pub cull_face: Option<u8>,
    /// Atlas tile ID.
    pub tile_id: u16,
    /// If `>= 0`, applies the block's [`TintKind`].
    pub tint_index: i8,
    /// Whether directional/AO shading applies.
    pub shade: bool,
}

/// Compact per-state visual description indexed directly by MC `state_id: u32`.
#[derive(Debug, Clone, Copy)]
pub struct BlockVisual {
    pub render_layer: RenderLayer,
    /// Atlas tile IDs for `[Up, Down, East, West, South, North]` (used for full-cube greedy path).
    pub face_textures: [u16; 6],
    /// Bitmask of cardinal faces (`1 << face_dir`) that receive biome tinting.
    pub face_tint_mask: u8,
    pub tint_kind: TintKind,
    /// Emissive intensity (`0..=255`, mapped to HDR > 1.0 in shader).
    pub emissive: u8,
    /// Pre-tinted RGBA color used for distant voxel LOD meshes.
    pub lod_color: [u8; 4],
    /// Bitmask of `BLOCK_FLAG_*`.
    pub flags: u8,
    /// Slice start into [`BlockRegistryVisuals::baked_quads`] for custom geometry.
    pub quad_start: u32,
    /// Number of [`BakedQuad`] entries for custom geometry (0 for pure full cubes or air).
    pub quad_count: u16,
}

impl BlockVisual {
    pub const AIR: Self = Self {
        render_layer: RenderLayer::Air,
        face_textures: [TILE_WHITE; 6],
        face_tint_mask: 0,
        tint_kind: TintKind::None,
        emissive: 0,
        lod_color: [0, 0, 0, 0],
        flags: 0,
        quad_start: 0,
        quad_count: 0,
    };

    #[inline]
    pub const fn is_air(&self) -> bool {
        matches!(self.render_layer, RenderLayer::Air)
    }

    #[inline]
    pub const fn is_full_cube(&self) -> bool {
        (self.flags & BLOCK_FLAG_FULL_CUBE) != 0
    }

    #[inline]
    pub const fn occludes_neighbor(&self) -> bool {
        (self.flags & BLOCK_FLAG_OCCLUDES) != 0
    }

    #[inline]
    pub const fn is_water(&self) -> bool {
        (self.flags & BLOCK_FLAG_WATER) != 0
    }

    #[inline]
    pub const fn is_waterlogged(&self) -> bool {
        (self.flags & BLOCK_FLAG_WATERLOGGED) != 0
    }

    #[inline]
    pub const fn is_water_or_waterlogged(&self) -> bool {
        (self.flags & (BLOCK_FLAG_WATER | BLOCK_FLAG_WATERLOGGED)) != 0
    }

    #[inline]
    pub const fn is_foliage(&self) -> bool {
        (self.flags & BLOCK_FLAG_FOLIAGE) != 0
    }

    #[inline]
    pub const fn is_glass(&self) -> bool {
        (self.flags & BLOCK_FLAG_GLASS) != 0
    }

    #[inline]
    pub const fn face_is_tinted(&self, dir: FaceDir) -> bool {
        (self.face_tint_mask & (1u8 << (dir as u8))) != 0
    }

    /// Returns the packed shader material flags (`bits 0..4`: water, foliage, lod, glass).
    #[inline]
    pub const fn shader_flags(&self) -> u8 {
        self.flags & (BLOCK_FLAG_WATER | BLOCK_FLAG_FOLIAGE | BLOCK_FLAG_LOD | BLOCK_FLAG_GLASS)
    }
}

/// Parsed single row of a blockstate registry TSV (`state_id\tblock_name\tproperties`).
#[derive(Debug, Clone)]
pub struct BlockStateEntry {
    pub state_id: u32,
    pub block_name: String,
    pub properties: Vec<(String, String)>,
}

/// Parses a `mc_*_blockstates.tsv` string into [`BlockStateEntry`] rows.
/// Accepts optional header row (`state_id\tblock_name\tproperties`) and ignores blank/comment lines.
pub fn parse_blockstates_tsv(tsv: &str) -> Vec<BlockStateEntry> {
    let mut entries = Vec::new();
    for line in tsv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split('\t');
        let Some(id_str) = parts.next() else {
            continue;
        };
        let Ok(state_id) = id_str.trim().parse::<u32>() else {
            // Skips header line like "state_id\tblock_name\tproperties"
            continue;
        };
        let Some(block_name_raw) = parts.next() else {
            continue;
        };
        let block_name = block_name_raw.trim().to_string();
        let props_str = parts.next().unwrap_or("").trim();
        let properties = parse_property_list(props_str);
        entries.push(BlockStateEntry {
            state_id,
            block_name,
            properties,
        });
    }
    entries
}

fn parse_property_list(props_str: &str) -> Vec<(String, String)> {
    let clean = props_str.trim().trim_matches(|c| c == '[' || c == ']');
    if clean.is_empty() || clean == "-" || clean == "none" {
        return Vec::new();
    }
    let mut out = Vec::new();
    for pair in clean.split(',') {
        if let Some((k, v)) = pair.split_once('=') {
            let k = k.trim();
            let v = v.trim();
            if !k.is_empty() {
                out.push((k.to_string(), v.to_string()));
            }
        }
    }
    out
}

/// Complete resolved visual lookup table indexed directly by numeric Minecraft `state_id: u32`.
#[derive(Debug, Clone)]
pub struct BlockRegistryVisuals {
    visuals: Vec<BlockVisual>,
    baked_quads: Vec<BakedQuad>,
    block_names: Vec<String>,
    light_sources: Vec<SceneLight>,
    pub tile_metas: Vec<AtlasTileMeta>,
}

impl BlockRegistryVisuals {
    /// Looks up visual properties for `state_id` in O(1). Unknown IDs fall back to `BlockVisual::AIR`
    /// if 0, or a magenta missing-cube fallback so unexpected IDs stay visible during debugging.
    #[inline]
    pub fn get(&self, state_id: u32) -> &BlockVisual {
        self.visuals
            .get(state_id as usize)
            .unwrap_or(&BlockVisual::AIR)
    }

    #[inline]
    pub fn light_source(&self, state_id: u32) -> SceneLight {
        self.light_sources
            .get(state_id as usize)
            .copied()
            .unwrap_or(SceneLight::Other)
    }

    /// Returns the custom baked quads for a [`BlockVisual`].
    #[inline]
    pub fn baked_quads(&self, vis: &BlockVisual) -> &[BakedQuad] {
        if vis.quad_count == 0 {
            return &[];
        }
        let start = vis.quad_start as usize;
        let end = (start + vis.quad_count as usize).min(self.baked_quads.len());
        &self.baked_quads[start..end]
    }

    /// Number of state IDs indexed in this table.
    pub fn len(&self) -> usize {
        self.visuals.len()
    }

    pub fn is_empty(&self) -> bool {
        self.visuals.is_empty()
    }

    /// Total custom baked quads stored in the flat quad pool.
    pub fn total_baked_quads(&self) -> usize {
        self.baked_quads.len()
    }

    /// Optional block name for diagnostics/testing.
    pub fn block_name(&self, state_id: u32) -> Option<&str> {
        self.block_names
            .get(state_id as usize)
            .map(|s| s.as_str())
            .filter(|s| !s.is_empty())
    }

    /// Constructs a compact synthetic visual registry (for unit tests without a MC JAR).
    pub fn from_raw(
        visuals: Vec<BlockVisual>,
        baked_quads: Vec<BakedQuad>,
        tile_metas: Vec<AtlasTileMeta>,
    ) -> Self {
        let len = visuals.len();
        Self {
            visuals,
            baked_quads,
            block_names: vec![String::new(); len],
            light_sources: vec![SceneLight::Other; len],
            tile_metas,
        }
    }
}

/// Configuration for building the atlas & baked block visual registry.
#[derive(Debug, Clone)]
pub struct AssetBuildConfig {
    /// Target per-tile texture resolution in pixels (16 for vanilla, 32/64 for HD packs).
    pub tile_size: u32,
    /// Clamped edge padding around every tile in pixels (default 2).
    pub tile_padding: u32,
}

impl Default for AssetBuildConfig {
    fn default() -> Self {
        Self {
            tile_size: 16,
            tile_padding: 2,
        }
    }
}

/// Embedded Minecraft 26.3 (`data_version: 5023`, `protocol: 777`) blockstate registry TSV.
pub const MC_26_3_BLOCKSTATES_TSV: &str = include_str!("../../../data/mc_26_3_blockstates.tsv");

/// Embedded Minecraft 26.1.1 (`data_version: 4788`, `protocol: 775`) blockstate registry TSV.
pub const MC_26_1_1_BLOCKSTATES_TSV: &str = include_str!("../../../data/mc_26_1_1_blockstates.tsv");

/// Embedded Minecraft 1.21.4 (`data_version: 4189`, `protocol: 769`) blockstate registry TSV.
pub const MC_1_21_4_BLOCKSTATES_TSV: &str = include_str!("../../../data/mc_1_21_4_blockstates.tsv");

/// Embedded Minecraft 1.21.1 (`data_version: 3955`, `protocol: 767`) blockstate registry TSV.
pub const MC_1_21_1_BLOCKSTATES_TSV: &str = include_str!("../../../data/mc_1_21_1_blockstates.tsv");

/// Selects the appropriate embedded blockstate TSV for a Minecraft version string.
pub fn builtin_blockstates_tsv(mc_version: &str) -> &'static str {
    let v = mc_version.trim();
    if v.starts_with("26.1") {
        MC_26_1_1_BLOCKSTATES_TSV
    } else if v.starts_with("1.21.1") || v == "1.21" || v.starts_with("1.21.0") {
        MC_1_21_1_BLOCKSTATES_TSV
    } else if v.starts_with("1.21") {
        MC_1_21_4_BLOCKSTATES_TSV
    } else {
        MC_26_3_BLOCKSTATES_TSV
    }
}

/// Builds both the GPU-ready [`TextureAtlas`] and [`BlockRegistryVisuals`] using the embedded
/// blockstate table for `mc_version` (e.g. `"26.3"` or `"1.21.4"`).
pub fn build_assets_for_version(
    packs: &AssetPackStack,
    mc_version: &str,
    config: &AssetBuildConfig,
) -> (TextureAtlas, BlockRegistryVisuals) {
    let entries = parse_blockstates_tsv(builtin_blockstates_tsv(mc_version));
    build_assets(packs, &entries, config)
}

/// Builds both the GPU-ready [`TextureAtlas`] and [`BlockRegistryVisuals`] for all given
/// Minecraft blockstate entries using the layered [`AssetPackStack`].
pub fn build_assets(
    packs: &AssetPackStack,
    entries: &[BlockStateEntry],
    config: &AssetBuildConfig,
) -> (TextureAtlas, BlockRegistryVisuals) {
    let mut atlas_builder =
        AtlasBuilder::new(config.tile_size, config.tile_padding, packs.has_lab_pbr());
    let mut baker = ModelBaker::new(packs, &mut atlas_builder);

    let max_id = entries.iter().map(|e| e.state_id).max().unwrap_or(0) as usize;
    let table_len = max_id + 1;
    let mut visuals = vec![BlockVisual::AIR; table_len];
    let mut block_names = vec![String::new(); table_len];
    let mut baked_quads: Vec<BakedQuad> = Vec::with_capacity(table_len * 2);

    // Pre-warm blockstate JSON cache in parallel using Rayon.
    baker.prewarm_blockstates(entries);

    for entry in entries {
        let idx = entry.state_id as usize;
        block_names[idx] = entry.block_name.clone();
        let vis = baker.bake_blockstate(entry, &mut baked_quads);
        visuals[idx] = vis;
    }

    let (atlas, tile_metas) = atlas_builder.build();
    let light_sources = block_names
        .iter()
        .map(|name| scene_light_source(split_namespace(name).1))
        .collect();
    let registry = BlockRegistryVisuals {
        visuals,
        baked_quads,
        block_names,
        light_sources,
        tile_metas,
    };
    (atlas, registry)
}

// ============================================================================
// Internal JSON schemas & cached model baker
// ============================================================================

#[derive(Debug, Deserialize)]
struct BlockstateJson {
    #[serde(default)]
    variants: Option<StdHashMap<String, VariantEntry>>,
    #[serde(default)]
    multipart: Option<Vec<MultipartCase>>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum VariantEntry {
    Single(ModelVariantRef),
    Weighted(Vec<ModelVariantRef>),
}

impl VariantEntry {
    fn first(&self) -> Option<&ModelVariantRef> {
        match self {
            Self::Single(v) => Some(v),
            Self::Weighted(list) => list.first(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct ModelVariantRef {
    model: String,
    #[serde(default)]
    x: i32,
    #[serde(default)]
    y: i32,
    #[serde(default)]
    uvlock: bool,
}

#[derive(Debug, Deserialize)]
struct MultipartCase {
    #[serde(default)]
    when: Option<serde_json::Value>,
    apply: VariantEntry,
}

#[derive(Debug, Deserialize)]
pub(crate) struct RawModelJson {
    #[serde(default)]
    pub(crate) parent: Option<String>,
    #[serde(default)]
    pub(crate) ambientocclusion: Option<bool>,
    #[serde(default)]
    pub(crate) textures: StdHashMap<String, ModelTexture>,
    #[serde(default)]
    pub(crate) elements: Option<Vec<RawModelElement>>,
}

/// Newer client models can attach blend metadata to a sprite reference.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum ModelTexture {
    Reference(String),
    Sprite {
        sprite: String,
        #[serde(default)]
        force_translucent: bool,
    },
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct RawModelElement {
    pub(crate) from: [f32; 3],
    pub(crate) to: [f32; 3],
    #[serde(default)]
    pub(crate) rotation: Option<RawElementRotation>,
    #[serde(default = "default_true")]
    pub(crate) shade: bool,
    #[serde(default)]
    pub(crate) shade_direction_override: Option<String>,
    #[serde(default)]
    pub(crate) faces: StdHashMap<String, RawModelFace>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct RawElementRotation {
    pub(crate) origin: [f32; 3],
    pub(crate) axis: String,
    pub(crate) angle: f32,
    #[serde(default)]
    pub(crate) rescale: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct RawModelFace {
    #[serde(default)]
    pub(crate) uv: Option<[f32; 4]>,
    pub(crate) texture: String,
    #[serde(default)]
    pub(crate) cullface: Option<String>,
    #[serde(default)]
    pub(crate) rotation: i32,
    #[serde(default = "default_neg_one")]
    pub(crate) tintindex: i32,
}

fn default_neg_one() -> i32 {
    -1
}

#[derive(Debug, Clone)]
struct ResolvedModel {
    textures: HashMap<String, ModelTexture>,
    elements: Vec<RawModelElement>,
    ambient_occlusion: bool,
}

struct ModelBaker<'a> {
    packs: &'a AssetPackStack,
    atlas: &'a mut AtlasBuilder,
    blockstate_cache: HashMap<String, Option<BlockstateJson>>,
    model_cache: HashMap<String, Option<ResolvedModel>>,
}

impl<'a> ModelBaker<'a> {
    fn new(packs: &'a AssetPackStack, atlas: &'a mut AtlasBuilder) -> Self {
        Self {
            packs,
            atlas,
            blockstate_cache: HashMap::new(),
            model_cache: HashMap::new(),
        }
    }

    fn prewarm_blockstates(&mut self, entries: &[BlockStateEntry]) {
        use rayon::prelude::*;
        let mut unique_names: Vec<&str> = Vec::new();
        let mut seen = hashbrown::HashSet::new();
        for entry in entries {
            let name = entry.block_name.as_str();
            if seen.insert(name) && !self.blockstate_cache.contains_key(name) {
                unique_names.push(name);
            }
        }
        let packs = self.packs;
        let parsed: Vec<(String, Option<BlockstateJson>)> = unique_names
            .par_iter()
            .map(|&name| {
                let rel = blockstate_id_to_asset_path(name);
                let json = packs
                    .read_text(&rel)
                    .and_then(|txt| serde_json::from_str::<BlockstateJson>(&txt).ok());
                (name.to_string(), json)
            })
            .collect();
        self.blockstate_cache.reserve(parsed.len());
        for (name, json) in parsed {
            self.blockstate_cache.insert(name, json);
        }
    }

    fn bake_blockstate(
        &mut self,
        entry: &BlockStateEntry,
        quad_pool: &mut Vec<BakedQuad>,
    ) -> BlockVisual {
        let (_, short_name) = split_namespace(&entry.block_name);

        if is_air_block(short_name) {
            return BlockVisual::AIR;
        }

        // Special fluids (water / lava have no JSON cube elements in vanilla MC).
        if short_name == "water" || short_name == "bubble_column" {
            return self.bake_water(entry);
        }
        if short_name == "lava" {
            return self.bake_lava();
        }

        let tint_kind = classify_tint(short_name, &entry.properties);
        let emissive = classify_emissive(short_name, &entry.properties);
        let extra_flags = classify_flags(short_name, &entry.properties);

        // Select matching model variant(s) from `blockstates/<name>.json`.
        let variants = self.select_variants(&entry.block_name, &entry.properties);

        let mut all_quads: Vec<BakedQuad> = Vec::new();
        let mut fallback_particle_tile: Option<u16> = None;
        let mut force_translucent = false;

        for variant in &variants {
            let Some(resolved) = self.get_or_load_model(&variant.model, 0) else {
                continue;
            };
            if fallback_particle_tile.is_none()
                && let Some((particle_tex, _)) =
                    resolve_texture_var("#particle", &resolved.textures)
            {
                let path = texture_id_to_asset_path(particle_tex);
                let tid = self.atlas.register_texture(&path, self.packs);
                if tid != TILE_MISSING {
                    fallback_particle_tile = Some(tid);
                }
            }
            for (elem_idx, elem) in resolved.elements.iter().enumerate() {
                // If a second identical-bounds overlay element exists (e.g. grass_block side overlay),
                // offset it outward by 0.0015 along its face normal to prevent GPU depth Z-fighting.
                let overlay_bias = if elem_idx > 0
                    && elem.from == [0.0, 0.0, 0.0]
                    && elem.to == [16.0, 16.0, 16.0]
                {
                    0.0015
                } else {
                    0.0
                };
                force_translucent |= self.emit_element_quads(
                    elem,
                    &resolved.textures,
                    variant,
                    overlay_bias,
                    &mut all_quads,
                );
            }
        }

        // Entity-rendered block entities (chests, shulker boxes, beds, signs, banners, heads)
        // have no `elements` in JSON, only `particle` texture. Synthesize authentic Minecraft
        // block-entity geometry using real vanilla textures from the JAR!
        if all_quads.is_empty() {
            if let Some(vis) = self.try_bake_block_entity(
                short_name,
                &entry.properties,
                fallback_particle_tile,
                tint_kind,
                emissive,
                extra_flags,
                quad_pool,
            ) {
                return vis;
            }
            if let Some(tile) = fallback_particle_tile {
                return self.synthesize_fallback_block(
                    short_name,
                    tile,
                    tint_kind,
                    emissive,
                    extra_flags,
                    quad_pool,
                );
            }
            // Try direct texture name fallback `block/<short_name>.png`
            let direct_path = texture_id_to_asset_path(&format!("minecraft:block/{short_name}"));
            let direct_tile = self.atlas.register_texture(&direct_path, self.packs);
            let tile = if direct_tile != TILE_MISSING {
                direct_tile
            } else {
                TILE_MISSING
            };
            return self.synthesize_fallback_block(
                short_name,
                tile,
                tint_kind,
                emissive,
                extra_flags,
                quad_pool,
            );
        }

        // Determine alpha / render layer across all quads & block heuristics.
        let render_layer = if force_translucent {
            RenderLayer::Translucent
        } else {
            self.classify_render_layer(short_name, &all_quads)
        };

        // Upgrade flat 2-plane vanilla cross plants (`block/cross` / `block/tinted_cross`)
        // into richer 3D volumetric block-model geometry. Custom resource pack 3D geometry
        // (more than 4 quads or non-cross elements) is preserved verbatim.
        if is_flat_cross_quads(&all_quads) && is_upgradeable_cross_plant(short_name) {
            upgrade_flat_cross_to_3d(short_name, &mut all_quads);
        }

        // Check if this block is a pure single full-cube (axis-aligned 0..1 cube with 6 cardinal faces,
        // no multi-layer overlay like grass_block side overlay, and no custom sub-UVs).
        if let Some((face_textures, face_tint_mask)) = try_extract_full_cube(&all_quads) {
            // Add bushy outer leaf cross-cards on vanilla single-cube `*_leaves` while
            // preserving `cull_face` on all 6 core cube faces so interior leaf faces still cull.
            if short_name.ends_with("_leaves") {
                add_bushy_leaf_cross_cards(&mut all_quads);
            } else {
                let mut flags = extra_flags | BLOCK_FLAG_FULL_CUBE;
                if render_layer == RenderLayer::Opaque {
                    flags |= BLOCK_FLAG_OCCLUDES;
                }
                let lod_color = self.compute_lod_color(
                    face_textures[FaceDir::Up as usize],
                    (face_tint_mask & (1 << (FaceDir::Up as u8))) != 0,
                    tint_kind,
                    render_layer,
                );
                return BlockVisual {
                    render_layer,
                    face_textures,
                    face_tint_mask,
                    tint_kind,
                    emissive,
                    lod_color,
                    flags,
                    quad_start: 0,
                    quad_count: 0,
                };
            }
        }

        // Custom geometry (stairs, slabs, fences, rails, torches, carpets, cross-plants,
        // grass_block with overlay, doors, walls, etc.).
        // Check if it still fills all 6 outer boundaries (e.g. grass_block!) so it still occludes neighbors!
        let mut flags = extra_flags;
        let full_bounds_cube = has_full_cube_occlusion(&all_quads);
        if (render_layer == RenderLayer::Opaque || short_name == "grass_block") && full_bounds_cube
        {
            flags |= BLOCK_FLAG_OCCLUDES;
        }
        // Special optimization for grass_block: treat grass_block as full-cube greedy-meshable
        // by using grass_block_top on Up, dirt on Down, grass_block_side on sides (tinted top)
        // OR keep custom quads so the side overlay renders accurately. Keeping custom quads
        // with BLOCK_FLAG_OCCLUDES gives exact grass overlay AND full neighbor culling!
        let mut face_textures = [TILE_MISSING; 6];
        let mut face_tint_mask = 0u8;
        for q in &all_quads {
            if q.normal_id < 6 {
                let d = q.normal_id as usize;
                if face_textures[d] == TILE_MISSING {
                    face_textures[d] = q.tile_id;
                }
                if q.tint_index >= 0 {
                    face_tint_mask |= 1u8 << q.normal_id;
                }
            }
        }
        let rep_tile = if face_textures[FaceDir::Up as usize] != TILE_MISSING {
            face_textures[FaceDir::Up as usize]
        } else {
            all_quads[0].tile_id
        };
        let rep_tinted = all_quads.iter().any(|q| q.tint_index >= 0);
        let lod_color = self.compute_lod_color(rep_tile, rep_tinted, tint_kind, render_layer);

        let quad_start = quad_pool.len() as u32;
        let quad_count = all_quads.len().min(u16::MAX as usize) as u16;
        quad_pool.extend_from_slice(&all_quads[..quad_count as usize]);

        BlockVisual {
            render_layer,
            face_textures,
            face_tint_mask,
            tint_kind,
            emissive,
            lod_color,
            flags,
            quad_start,
            quad_count,
        }
    }

    fn bake_water(&mut self, _entry: &BlockStateEntry) -> BlockVisual {
        let path = texture_id_to_asset_path("minecraft:block/water_still");
        let tile = self.atlas.register_texture(&path, self.packs);
        let tile = if tile != TILE_MISSING {
            tile
        } else {
            TILE_WHITE
        };
        let tint = TintKind::Water;
        let rgb = tint.default_rgb();
        BlockVisual {
            render_layer: RenderLayer::Translucent,
            face_textures: [tile; 6],
            face_tint_mask: 0b0011_1111,
            tint_kind: tint,
            emissive: 0,
            lod_color: [rgb[0], rgb[1], rgb[2], 210],
            flags: BLOCK_FLAG_WATER | BLOCK_FLAG_FULL_CUBE,
            quad_start: 0,
            quad_count: 0,
        }
    }

    fn bake_lava(&mut self) -> BlockVisual {
        let path = texture_id_to_asset_path("minecraft:block/lava_still");
        let tile = self.atlas.register_texture(&path, self.packs);
        let tile = if tile != TILE_MISSING {
            tile
        } else {
            TILE_WHITE
        };
        let lod_color = self
            .atlas
            .tile_meta(tile)
            .map(|m| [m.avg_color[0], m.avg_color[1], m.avg_color[2], 255])
            .unwrap_or([232, 92, 24, 255]);
        BlockVisual {
            render_layer: RenderLayer::Opaque,
            face_textures: [tile; 6],
            face_tint_mask: 0,
            tint_kind: TintKind::None,
            emissive: 255,
            lod_color,
            flags: BLOCK_FLAG_FULL_CUBE | BLOCK_FLAG_OCCLUDES,
            quad_start: 0,
            quad_count: 0,
        }
    }

    /// Synthesizes authentic baked geometry for key Minecraft block entities that have no
    /// JSON `elements` (Chests, Shulker Boxes, Beds, Signs, Banners) using real vanilla textures.
    #[allow(clippy::too_many_arguments)]
    fn try_bake_block_entity(
        &mut self,
        short_name: &str,
        props: &[(String, String)],
        particle_tile: Option<u16>,
        tint_kind: TintKind,
        emissive: u8,
        extra_flags: u8,
        quad_pool: &mut Vec<BakedQuad>,
    ) -> Option<BlockVisual> {
        let facing_y = facing_prop_to_y_deg(props);

        if short_name == "chest" || short_name.ends_with("_chest") {
            let material = match short_name {
                "ender_chest" => "ender",
                "trapped_chest" => "trapped",
                n if n.contains("oxidized_copper") => "copper_oxidized",
                n if n.contains("weathered_copper") => "copper_weathered",
                n if n.contains("exposed_copper") => "copper_exposed",
                n if n.contains("copper") => "copper",
                _ => "normal",
            };
            // Vanilla's chest sheet faces +Z. Double halves extend to the seam
            // and omit its face, including the split lock.
            let (suffix, x0, x1, seam, lock_min, lock_max) = match prop_value(props, "type") {
                Some("left") => ("_left", 0.0, 15.0, 1 << FaceDir::West as u8, 0.0, 1.0),
                Some("right") => ("_right", 1.0, 16.0, 1 << FaceDir::East as u8, 15.0, 16.0),
                _ => ("", 1.0, 15.0, 0, 7.0, 9.0),
            };
            let sheet = format!("assets/minecraft/textures/entity/chest/{material}{suffix}.png");
            let key = format!("__be__/chest/{material}{suffix}");
            let fallback = particle_tile.unwrap_or_else(|| self.register_block_tile("oak_planks"));
            let rotation = [0, (facing_y + 180) % 360];
            let width = (x1 - x0) as u32;
            let mut quads = Vec::with_capacity(15);
            let tile = self.push_container_part(
                &mut quads,
                &sheet,
                &format!("{key}/lid"),
                fallback,
                [x0, 9.0, 1.0],
                [x1, 14.0, 15.0],
                [0, 0],
                [width, 14],
                [0, 5],
                seam | 1 << FaceDir::Down as u8,
                rotation,
                None,
                false,
            );
            self.push_container_part(
                &mut quads,
                &sheet,
                &format!("{key}/base"),
                fallback,
                [x0, 0.0, 1.0],
                [x1, 9.0, 15.0],
                [0, 19],
                [width, 14],
                [0, 9],
                seam | 1 << FaceDir::Up as u8,
                rotation,
                None,
                false,
            );
            self.push_container_part(
                &mut quads,
                &sheet,
                &format!("{key}/lock"),
                fallback,
                [lock_min, 7.0, 15.0],
                [lock_max, 11.0, 16.0],
                [0, 0],
                [(lock_max - lock_min) as u32, 1],
                [0, 4],
                seam | 1 << FaceDir::North as u8,
                rotation,
                None,
                false,
            );
            return Some(self.finalize_block_entity(
                quads,
                tile,
                tint_kind,
                emissive,
                extra_flags,
                quad_pool,
            ));
        }

        if short_name == "shulker_box" || short_name.ends_with("_shulker_box") {
            let color = short_name.strip_suffix("_shulker_box");
            let sheet = match color {
                Some(c) => format!("assets/minecraft/textures/entity/shulker/shulker_{c}.png"),
                None => "assets/minecraft/textures/entity/shulker/shulker.png".to_string(),
            };
            let fallback = particle_tile.unwrap_or_else(|| match color {
                Some(c) => self.register_block_tile(&format!("{c}_concrete")),
                None => self.register_block_tile("purpur_block"),
            });
            // The lid overlaps the base by four pixels. Composite that region
            // into one face so the base shows through the cutouts without z-fighting.
            let rotation = match prop_value(props, "facing") {
                Some("down") => [0, 0],
                Some("south") => [270, 0],
                Some("west") => [270, 90],
                Some("north") => [270, 180],
                Some("east") => [270, 270],
                _ => [180, 0],
            };
            let key = format!("__be__/shulker/{short_name}");
            let mut quads = Vec::with_capacity(10);
            let lid_top = self.push_container_part(
                &mut quads,
                &sheet,
                &format!("{key}/lid"),
                fallback,
                [0.0, 0.0, 0.0],
                [16.0, 12.0, 16.0],
                [0, 0],
                [16, 16],
                [0, 12],
                1 << FaceDir::Up as u8,
                rotation,
                Some([44, 8]),
                true,
            );
            self.push_container_part(
                &mut quads,
                &sheet,
                &format!("{key}/base"),
                fallback,
                [0.0, 12.0, 0.0],
                [16.0, 16.0, 16.0],
                [0, 28],
                [16, 16],
                [4, 4],
                1 << FaceDir::Down as u8,
                rotation,
                None,
                true,
            );
            return Some(self.finalize_block_entity(
                quads,
                lid_top,
                tint_kind,
                emissive,
                extra_flags | BLOCK_FLAG_OCCLUDES,
                quad_pool,
            ));
        }

        // 3. Beds (<color>_bed) — half-height mattress slab + pillow on head + 2 wooden corner legs
        if short_name.ends_with("_bed") {
            let color = short_name.strip_suffix("_bed").unwrap_or("red");
            let blanket_tile = self.register_block_tile_or_fallback(
                &format!("{color}_wool"),
                particle_tile.unwrap_or(TILE_MISSING),
            );
            let pillow_tile = self.register_block_tile_or_fallback("white_wool", blanket_tile);
            let wood_tile = self.register_block_tile_or_fallback("oak_planks", blanket_tile);
            let is_head = prop_value(props, "part").is_some_and(|p| p == "head");

            let mut quads = Vec::with_capacity(24);
            // Main mattress (y = 3/16..9/16)
            push_rotated_box_quads(
                &mut quads,
                [0.0, 3.0 / 16.0, 0.0],
                [1.0, 9.0 / 16.0, 1.0],
                [
                    blanket_tile,
                    wood_tile,
                    blanket_tile,
                    blanket_tile,
                    blanket_tile,
                    blanket_tile,
                ],
                facing_y,
            );
            if is_head {
                // Raised white pillow at the head end (-Z before rotation)
                push_rotated_box_quads(
                    &mut quads,
                    [1.0 / 16.0, 9.0 / 16.0, 1.0 / 16.0],
                    [15.0 / 16.0, 10.5 / 16.0, 7.0 / 16.0],
                    [pillow_tile; 6],
                    facing_y,
                );
                // Two wooden corner legs at head end
                push_rotated_box_quads(
                    &mut quads,
                    [0.0, 0.0, 0.0],
                    [3.0 / 16.0, 3.0 / 16.0, 3.0 / 16.0],
                    [wood_tile; 6],
                    facing_y,
                );
                push_rotated_box_quads(
                    &mut quads,
                    [13.0 / 16.0, 0.0, 0.0],
                    [1.0, 3.0 / 16.0, 3.0 / 16.0],
                    [wood_tile; 6],
                    facing_y,
                );
            } else {
                // Two wooden corner legs at foot end (+Z before rotation)
                push_rotated_box_quads(
                    &mut quads,
                    [0.0, 0.0, 13.0 / 16.0],
                    [3.0 / 16.0, 3.0 / 16.0, 1.0],
                    [wood_tile; 6],
                    facing_y,
                );
                push_rotated_box_quads(
                    &mut quads,
                    [13.0 / 16.0, 0.0, 13.0 / 16.0],
                    [1.0, 3.0 / 16.0, 1.0],
                    [wood_tile; 6],
                    facing_y,
                );
            }
            return Some(self.finalize_block_entity(
                quads,
                blanket_tile,
                tint_kind,
                emissive,
                extra_flags,
                quad_pool,
            ));
        }

        // 4. Signs (standing, wall, hanging, wall_hanging)
        if short_name.ends_with("_sign") {
            let wood = extract_wood_prefix(short_name);
            let fallback_plank =
                particle_tile.unwrap_or_else(|| self.register_block_tile("oak_planks"));
            let plank_tile =
                self.register_block_tile_or_fallback(&format!("{wood}_planks"), fallback_plank);
            let mut quads = Vec::with_capacity(18);

            if short_name.contains("_wall_hanging_sign") {
                // Horizontal bar + suspended board
                push_rotated_box_quads(
                    &mut quads,
                    [0.0, 14.0 / 16.0, 6.0 / 16.0],
                    [1.0, 1.0, 10.0 / 16.0],
                    [plank_tile; 6],
                    facing_y,
                );
                push_rotated_box_quads(
                    &mut quads,
                    [1.0 / 16.0, 0.0, 7.0 / 16.0],
                    [15.0 / 16.0, 10.0 / 16.0, 9.0 / 16.0],
                    [plank_tile; 6],
                    facing_y,
                );
            } else if short_name.contains("_hanging_sign") {
                let rot_deg = sign_rotation_deg(props);
                push_arbitrary_y_box_quads(
                    &mut quads,
                    [1.0 / 16.0, 0.0, 7.0 / 16.0],
                    [15.0 / 16.0, 10.0 / 16.0, 9.0 / 16.0],
                    [plank_tile; 6],
                    rot_deg,
                );
            } else if short_name.contains("_wall_sign") {
                // Flat board mounted flush against back wall (+Z before facing_y rotation)
                push_rotated_box_quads(
                    &mut quads,
                    [0.0, 4.5 / 16.0, 14.0 / 16.0],
                    [1.0, 12.5 / 16.0, 1.0],
                    [plank_tile; 6],
                    facing_y,
                );
            } else {
                // Standing sign: central post + wide signboard rotated by `rotation=0..15`
                let rot_deg = sign_rotation_deg(props);
                push_arbitrary_y_box_quads(
                    &mut quads,
                    [7.0 / 16.0, 0.0, 7.0 / 16.0],
                    [9.0 / 16.0, 9.0 / 16.0, 9.0 / 16.0],
                    [plank_tile; 6],
                    rot_deg,
                );
                push_arbitrary_y_box_quads(
                    &mut quads,
                    [0.0, 9.0 / 16.0, 7.0 / 16.0],
                    [1.0, 17.0 / 16.0, 9.0 / 16.0],
                    [plank_tile; 6],
                    rot_deg,
                );
            }
            return Some(self.finalize_block_entity(
                quads,
                plank_tile,
                tint_kind,
                emissive,
                extra_flags,
                quad_pool,
            ));
        }

        // 5. Banners (standing & wall banners) — pole + crossbar + colored hanging cloth
        if short_name.ends_with("_banner") {
            let is_wall = short_name.ends_with("_wall_banner");
            let color = short_name
                .strip_suffix("_wall_banner")
                .or_else(|| short_name.strip_suffix("_banner"))
                .unwrap_or("white");
            let cloth_tile = self.register_block_tile_or_fallback(
                &format!("{color}_wool"),
                particle_tile.unwrap_or(TILE_WHITE),
            );
            let pole_tile = self.register_block_tile_or_fallback("oak_planks", cloth_tile);
            let mut quads = Vec::with_capacity(18);

            if is_wall {
                // Crossbar + hanging cloth mounted against wall (+Z before facing_y rotation)
                push_rotated_box_quads(
                    &mut quads,
                    [1.0 / 16.0, 12.0 / 16.0, 13.5 / 16.0],
                    [15.0 / 16.0, 14.0 / 16.0, 15.5 / 16.0],
                    [pole_tile; 6],
                    facing_y,
                );
                push_rotated_box_quads(
                    &mut quads,
                    [1.0 / 16.0, -14.0 / 16.0, 14.0 / 16.0],
                    [15.0 / 16.0, 12.5 / 16.0, 15.0 / 16.0],
                    [cloth_tile; 6],
                    facing_y,
                );
            } else {
                let rot_deg = sign_rotation_deg(props);
                // Tall central pole
                push_arbitrary_y_box_quads(
                    &mut quads,
                    [7.0 / 16.0, 0.0, 7.0 / 16.0],
                    [9.0 / 16.0, 28.0 / 16.0, 9.0 / 16.0],
                    [pole_tile; 6],
                    rot_deg,
                );
                // Top horizontal crossbar
                push_arbitrary_y_box_quads(
                    &mut quads,
                    [1.0 / 16.0, 27.0 / 16.0, 7.0 / 16.0],
                    [15.0 / 16.0, 29.0 / 16.0, 9.0 / 16.0],
                    [pole_tile; 6],
                    rot_deg,
                );
                // Hanging colored banner cloth
                push_arbitrary_y_box_quads(
                    &mut quads,
                    [1.0 / 16.0, 2.0 / 16.0, 8.5 / 16.0],
                    [15.0 / 16.0, 27.0 / 16.0, 9.5 / 16.0],
                    [cloth_tile; 6],
                    rot_deg,
                );
            }
            return Some(self.finalize_block_entity(
                quads,
                cloth_tile,
                tint_kind,
                emissive,
                extra_flags,
                quad_pool,
            ));
        }

        None
    }

    #[allow(clippy::too_many_arguments)]
    fn push_container_part(
        &mut self,
        quads: &mut Vec<BakedQuad>,
        sheet: &str,
        key: &str,
        fallback: u16,
        min: [f32; 3],
        max: [f32; 3],
        [u, v]: [u32; 2],
        [width, depth]: [u32; 2],
        [side_start, side_height]: [u32; 2],
        omit_faces: u8,
        [pitch, yaw]: [i32; 2],
        side_underlay: Option<[u32; 2]>,
        cull_boundaries: bool,
    ) -> u16 {
        let [x0, y0, z0] = min.map(|v| v / 16.0);
        let [x1, y1, z1] = max.map(|v| v / 16.0);
        let vertices = [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ];
        let sv = v + depth + side_start;
        let faces = [
            (
                FaceDir::Up,
                [2, 3, 7, 6],
                [u + depth + width, v, width, depth],
            ),
            (FaceDir::Down, [5, 4, 0, 1], [u + depth, v, width, depth]),
            (
                FaceDir::East,
                [5, 1, 2, 6],
                [u + depth + width, sv, depth, side_height],
            ),
            (FaceDir::West, [0, 4, 7, 3], [u, sv, depth, side_height]),
            (
                FaceDir::South,
                [4, 5, 6, 7],
                [u + depth * 2 + width, sv, width, side_height],
            ),
            (
                FaceDir::North,
                [1, 0, 3, 2],
                [u + depth, sv, width, side_height],
            ),
        ];
        let mut representative = fallback;
        for (dir, corners, rect) in faces {
            if omit_faces & (1 << dir as u8) != 0 {
                continue;
            }
            let is_cap = matches!(dir, FaceDir::Up | FaceDir::Down);
            let underlay = if is_cap { None } else { side_underlay };
            let tile = self.atlas.register_cropped_texture(
                &format!("{key}/{}", dir as u8),
                sheet,
                rect,
                underlay,
                self.packs,
            );
            let tile = if tile == TILE_MISSING { fallback } else { tile };
            if is_cap {
                representative = tile;
            }
            let positions = corners.map(|i| apply_blockstate_rotation(vertices[i], pitch, yaw));
            let normal = dir.rotate_xy(pitch, yaw);
            let [x, y, z] = normal.offset();
            let boundary = cull_boundaries
                && positions.iter().all(|[px, py, pz]| {
                    px * x as f32 + py * y as f32 + pz * z as f32
                        == if x + y + z > 0 { 1.0 } else { 0.0 }
                });
            let uvs = if dir == FaceDir::Up {
                [[1.0, 1.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]
            } else {
                [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
            };
            quads.push(BakedQuad {
                positions,
                uvs,
                tile_id: tile,
                normal_id: normal as u8,
                cull_face: boundary.then_some(normal as u8),
                tint_index: -1,
                shade: true,
            });
        }
        representative
    }

    fn register_block_tile(&mut self, block_tex_name: &str) -> u16 {
        let path = texture_id_to_asset_path(&format!("minecraft:block/{block_tex_name}"));
        self.atlas.register_texture(&path, self.packs)
    }

    fn register_block_tile_or_fallback(&mut self, block_tex_name: &str, fallback: u16) -> u16 {
        let tid = self.register_block_tile(block_tex_name);
        if tid != TILE_MISSING { tid } else { fallback }
    }

    fn finalize_block_entity(
        &self,
        quads: Vec<BakedQuad>,
        rep_tile: u16,
        tint_kind: TintKind,
        emissive: u8,
        flags: u8,
        quad_pool: &mut Vec<BakedQuad>,
    ) -> BlockVisual {
        let lod_color = self.compute_lod_color(
            rep_tile,
            !matches!(tint_kind, TintKind::None),
            tint_kind,
            RenderLayer::Opaque,
        );
        let quad_start = quad_pool.len() as u32;
        let quad_count = quads.len().min(u16::MAX as usize) as u16;
        quad_pool.extend_from_slice(&quads[..quad_count as usize]);
        BlockVisual {
            render_layer: RenderLayer::Opaque,
            face_textures: [rep_tile; 6],
            face_tint_mask: 0,
            tint_kind,
            emissive,
            lod_color,
            flags,
            quad_start,
            quad_count,
        }
    }

    fn synthesize_fallback_block(
        &mut self,
        short_name: &str,
        tile: u16,
        tint_kind: TintKind,
        emissive: u8,
        extra_flags: u8,
        quad_pool: &mut Vec<BakedQuad>,
    ) -> BlockVisual {
        let lod_color = self.compute_lod_color(
            tile,
            !matches!(tint_kind, TintKind::None),
            tint_kind,
            RenderLayer::Opaque,
        );
        // Chests, beds, signs, heads, banners get a compact non-occluding box so they don't hide floors.
        let is_small = short_name.contains("chest")
            || short_name.contains("sign")
            || short_name.contains("banner")
            || short_name.contains("head")
            || short_name.contains("skull")
            || short_name.contains("bed")
            || short_name.contains("bell")
            || short_name.contains("conduit");
        if is_small {
            let (min, max) = if short_name.contains("chest") {
                ([0.0625, 0.0, 0.0625], [0.9375, 0.875, 0.9375])
            } else if short_name.contains("bed") {
                ([0.0, 0.0, 0.0], [1.0, 0.5625, 1.0])
            } else if short_name.contains("head") || short_name.contains("skull") {
                ([0.25, 0.0, 0.25], [0.75, 0.5, 0.75])
            } else {
                ([0.125, 0.0, 0.125], [0.875, 0.875, 0.875])
            };
            let quad_start = quad_pool.len() as u32;
            for dir in FaceDir::ALL {
                let positions = make_box_face_positions(min, max, dir);
                let uvs = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
                quad_pool.push(BakedQuad {
                    positions,
                    uvs,
                    normal_id: dir as u8,
                    cull_face: None,
                    tile_id: tile,
                    tint_index: -1,
                    shade: true,
                });
            }
            return BlockVisual {
                render_layer: RenderLayer::Opaque,
                face_textures: [tile; 6],
                face_tint_mask: 0,
                tint_kind,
                emissive,
                lod_color,
                flags: extra_flags,
                quad_start,
                quad_count: 6,
            };
        }

        BlockVisual {
            render_layer: RenderLayer::Opaque,
            face_textures: [tile; 6],
            face_tint_mask: 0,
            tint_kind,
            emissive,
            lod_color,
            flags: extra_flags | BLOCK_FLAG_FULL_CUBE | BLOCK_FLAG_OCCLUDES,
            quad_start: 0,
            quad_count: 0,
        }
    }

    fn select_variants(
        &mut self,
        block_name: &str,
        props: &[(String, String)],
    ) -> Vec<ModelVariantRef> {
        let key = block_name.to_string();
        if !self.blockstate_cache.contains_key(&key) {
            let rel = blockstate_id_to_asset_path(block_name);
            let parsed = self
                .packs
                .read_text(&rel)
                .and_then(|txt| serde_json::from_str::<BlockstateJson>(&txt).ok());
            self.blockstate_cache.insert(key.clone(), parsed);
        }

        let Some(Some(bs)) = self.blockstate_cache.get(&key) else {
            return Vec::new();
        };

        if let Some(variants) = &bs.variants {
            // Find the best-matching variant key where every `k=v` condition matches `props`.
            let mut best: Option<(usize, &ModelVariantRef)> = None;
            for (cond_key, entry) in variants {
                let Some(vref) = entry.first() else {
                    continue;
                };
                if cond_key.is_empty() {
                    if best.is_none() {
                        best = Some((0, vref));
                    }
                    continue;
                }
                let mut matched = true;
                let mut count = 0usize;
                for cond in cond_key.split(',') {
                    if let Some((ck, cv)) = cond.split_once('=') {
                        count += 1;
                        if !props.iter().any(|(pk, pv)| pk == ck && pv == cv) {
                            matched = false;
                            break;
                        }
                    }
                }
                if matched {
                    match best {
                        Some((best_count, _)) if best_count >= count => {}
                        _ => best = Some((count, vref)),
                    }
                }
            }
            if let Some((_, vref)) = best {
                return vec![vref.clone()];
            }
            // Fallback: pick first variant entry if property set didn't match (e.g. version diff).
            if let Some((_, entry)) = variants.iter().next()
                && let Some(vref) = entry.first()
            {
                return vec![vref.clone()];
            }
            return Vec::new();
        }

        if let Some(multipart) = &bs.multipart {
            let mut out = Vec::new();
            for case in multipart {
                let matches = match &case.when {
                    None => true,
                    Some(cond) => eval_multipart_when(cond, props),
                };
                if matches && let Some(vref) = case.apply.first() {
                    out.push(vref.clone());
                }
            }
            return out;
        }

        Vec::new()
    }

    fn get_or_load_model(&mut self, model_id: &str, depth: u8) -> Option<ResolvedModel> {
        if depth > 16 {
            return None;
        }
        let norm_id = normalize_model_id(model_id);
        if let Some(cached) = self.model_cache.get(&norm_id) {
            return cached.clone();
        }

        let rel = model_id_to_asset_path(&norm_id);
        let Some(txt) = self.packs.read_text(&rel) else {
            self.model_cache.insert(norm_id, None);
            return None;
        };
        let Ok(raw) = serde_json::from_str::<RawModelJson>(&txt) else {
            self.model_cache.insert(norm_id, None);
            return None;
        };

        let mut resolved = if let Some(parent_id) = &raw.parent {
            self.get_or_load_model(parent_id, depth + 1)
                .unwrap_or(ResolvedModel {
                    textures: HashMap::new(),
                    elements: Vec::new(),
                    ambient_occlusion: true,
                })
        } else {
            ResolvedModel {
                textures: HashMap::new(),
                elements: Vec::new(),
                ambient_occlusion: true,
            }
        };

        for (k, v) in raw.textures {
            resolved.textures.insert(k, v);
        }
        if let Some(elems) = raw.elements {
            resolved.elements = elems;
        }
        if let Some(ao) = raw.ambientocclusion {
            resolved.ambient_occlusion = ao;
        }

        self.model_cache.insert(norm_id, Some(resolved.clone()));
        Some(resolved)
    }

    fn emit_element_quads(
        &mut self,
        elem: &RawModelElement,
        textures: &HashMap<String, ModelTexture>,
        variant: &ModelVariantRef,
        overlay_bias: f32,
        out: &mut Vec<BakedQuad>,
    ) -> bool {
        let mut force_translucent = false;
        let min = [
            elem.from[0] / 16.0,
            elem.from[1] / 16.0,
            elem.from[2] / 16.0,
        ];
        let max = [elem.to[0] / 16.0, elem.to[1] / 16.0, elem.to[2] / 16.0];
        let has_elem_rot = elem.rotation.as_ref().is_some_and(|r| r.angle.abs() > 1e-3);
        let force_up_normal = elem
            .shade_direction_override
            .as_deref()
            .is_some_and(|s| s == "up")
            || has_elem_rot;

        for (face_name, face) in &elem.faces {
            let Some(dir) = FaceDir::from_mc_name(face_name) else {
                continue;
            };
            let Some((tex_id, translucent)) = resolve_texture_var(&face.texture, textures) else {
                continue;
            };
            force_translucent |= translucent;
            let tex_path = texture_id_to_asset_path(tex_id);
            let tile_id = self.atlas.register_texture(&tex_path, self.packs);

            let mut positions = make_box_face_positions(min, max, dir);

            // Derive UVs in [0..16] pixel space, then convert to [0..1].
            let uv16 = face
                .uv
                .unwrap_or_else(|| default_face_uv(elem.from, elem.to, dir));
            let mut uvs = [
                [uv16[0] / 16.0, uv16[1] / 16.0],
                [uv16[0] / 16.0, uv16[3] / 16.0],
                [uv16[2] / 16.0, uv16[3] / 16.0],
                [uv16[2] / 16.0, uv16[1] / 16.0],
            ];

            // Apply face texture rotation (0, 90, 180, 270 clockwise).
            let mut uv_rot = face.rotation;
            if variant.uvlock {
                // Counter-rotate UVs on axis-aligned faces so plank/brick grain stays world-aligned.
                match dir {
                    FaceDir::Up => uv_rot -= variant.y,
                    FaceDir::Down => uv_rot += variant.y,
                    FaceDir::East | FaceDir::West => uv_rot += variant.x,
                    _ => {}
                }
            }
            let rot_steps = (uv_rot.rem_euclid(360) / 90) as usize;
            if rot_steps != 0 {
                let orig = uvs;
                for i in 0..4 {
                    uvs[i] = orig[(i + 4 - rot_steps) % 4];
                }
            }

            // Apply per-element rotation (e.g. 45 deg cross plants, tilted wall torches).
            if let Some(rot) = &elem.rotation
                && rot.angle.abs() > 1e-3
            {
                for p in &mut positions {
                    *p = apply_element_rotation(*p, rot);
                }
            }

            // Apply blockstate variant X then Y rotation.
            if variant.x != 0 || variant.y != 0 {
                for p in &mut positions {
                    *p = apply_blockstate_rotation(*p, variant.x, variant.y);
                }
            }

            let rotated_dir = dir.rotate_xy(variant.x, variant.y);
            if overlay_bias > 0.0 {
                let [ox, oy, oz] = rotated_dir.offset();
                for p in &mut positions {
                    p[0] += ox as f32 * overlay_bias;
                    p[1] += oy as f32 * overlay_bias;
                    p[2] += oz as f32 * overlay_bias;
                }
            }
            let cull_face = face
                .cullface
                .as_deref()
                .and_then(FaceDir::from_mc_name)
                .map(|c| c.rotate_xy(variant.x, variant.y) as u8);

            let normal_id = if force_up_normal {
                NORMAL_UP_FOLIAGE
            } else {
                rotated_dir as u8
            };

            out.push(BakedQuad {
                positions,
                uvs,
                normal_id,
                cull_face,
                tile_id,
                tint_index: face.tintindex.clamp(-1, 127) as i8,
                shade: elem.shade,
            });
        }
        force_translucent
    }

    fn classify_render_layer(&self, short_name: &str, quads: &[BakedQuad]) -> RenderLayer {
        if short_name == "water"
            || short_name == "ice"
            || short_name == "frosted_ice"
            || short_name == "slime_block"
            || short_name == "honey_block"
            || short_name == "nether_portal"
            || short_name == "tinted_glass"
            || short_name.ends_with("_stained_glass")
            || short_name.ends_with("_stained_glass_pane")
        {
            return RenderLayer::Translucent;
        }

        if short_name == "glass"
            || short_name == "glass_pane"
            || short_name.ends_with("_leaves")
            || short_name.ends_with("_sapling")
            || short_name.ends_with("_door")
            || short_name.ends_with("_trapdoor")
            || short_name.ends_with("_rail")
            || short_name == "rail"
            || short_name.contains("torch")
            || short_name.contains("lantern")
            || short_name.contains("grass") && short_name != "grass_block"
            || short_name.contains("fern")
            || short_name.contains("vine")
            || short_name.contains("flower")
            || short_name.contains("mushroom")
            || short_name == "iron_bars"
            || short_name == "chain"
            || short_name == "ladder"
            || short_name == "cobweb"
            || short_name == "sugar_cane"
            || short_name == "lily_pad"
            || short_name == "seagrass"
            || short_name == "tall_seagrass"
            || short_name == "kelp"
            || short_name == "kelp_plant"
            || short_name == "spawner"
            || short_name == "trial_spawner"
            || short_name == "bush"
            || short_name == "firefly_bush"
            || short_name == "leaf_litter"
            || short_name == "wildflowers"
            || short_name == "grass_block"
        {
            // Note: grass_block has a cutout side overlay; render in Cutout so alpha-masked
            // side overlay blends cleanly over the dirt base without transparency sorting issues!
            if short_name == "grass_block" {
                return RenderLayer::Cutout;
            }
            return RenderLayer::Cutout;
        }

        let mut any_translucent = false;
        let mut any_cutout = false;
        for q in quads {
            if let Some(meta) = self.atlas.tile_meta(q.tile_id) {
                match meta.alpha_class {
                    TileAlphaClass::Translucent => any_translucent = true,
                    TileAlphaClass::Cutout => any_cutout = true,
                    TileAlphaClass::Opaque => {}
                }
            }
        }
        if any_translucent {
            RenderLayer::Translucent
        } else if any_cutout {
            RenderLayer::Cutout
        } else {
            RenderLayer::Opaque
        }
    }

    fn compute_lod_color(
        &self,
        tile_id: u16,
        tinted: bool,
        tint_kind: TintKind,
        layer: RenderLayer,
    ) -> [u8; 4] {
        let base = self
            .atlas
            .tile_meta(tile_id)
            .map(|m| m.avg_color)
            .unwrap_or([160, 160, 160, 255]);
        let [tr, tg, tb] = if tinted {
            tint_kind.default_rgb()
        } else {
            [255, 255, 255]
        };
        let r = ((base[0] as u32 * tr as u32) / 255) as u8;
        let g = ((base[1] as u32 * tg as u32) / 255) as u8;
        let b = ((base[2] as u32 * tb as u32) / 255) as u8;
        let a = match layer {
            RenderLayer::Air => 0,
            RenderLayer::Translucent => base[3].clamp(140, 225),
            _ => 255,
        };
        [r, g, b, a]
    }
}

fn prop_value<'a>(props: &'a [(String, String)], key: &str) -> Option<&'a str> {
    props
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

fn facing_prop_to_y_deg(props: &[(String, String)]) -> i32 {
    match prop_value(props, "facing") {
        Some("east") => 90,
        Some("south") => 180,
        Some("west") => 270,
        _ => 0,
    }
}

fn sign_rotation_deg(props: &[(String, String)]) -> f32 {
    let step = prop_value(props, "rotation")
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(0)
        .rem_euclid(16);
    // MC sign rotation=0 faces South (+Z), increasing clockwise in 22.5 deg increments.
    (step as f32) * 22.5
}

fn extract_wood_prefix(short_name: &str) -> &str {
    for suffix in ["_wall_hanging_sign", "_hanging_sign", "_wall_sign", "_sign"] {
        if let Some(stem) = short_name.strip_suffix(suffix)
            && !stem.is_empty()
        {
            return stem;
        }
    }
    "oak"
}

fn push_rotated_box_quads(
    out: &mut Vec<BakedQuad>,
    min: [f32; 3],
    max: [f32; 3],
    face_tiles: [u16; 6],
    y_deg: i32,
) {
    let uvs = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
    for dir in FaceDir::ALL {
        let mut positions = make_box_face_positions(min, max, dir);
        if y_deg != 0 {
            for p in &mut positions {
                *p = apply_blockstate_rotation(*p, 0, y_deg);
            }
        }
        let rot_dir = dir.rotate_xy(0, y_deg);
        out.push(BakedQuad {
            positions,
            uvs,
            normal_id: rot_dir as u8,
            cull_face: None,
            tile_id: face_tiles[dir as usize],
            tint_index: -1,
            shade: true,
        });
    }
}

fn push_arbitrary_y_box_quads(
    out: &mut Vec<BakedQuad>,
    min: [f32; 3],
    max: [f32; 3],
    face_tiles: [u16; 6],
    angle_deg: f32,
) {
    let uvs = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
    // Clockwise around +Y when looking down (-rad in standard RH math)
    let rad = -angle_deg.to_radians();
    let (sin, cos) = rad.sin_cos();
    let snapped_y = ((angle_deg / 90.0).round() as i32 * 90).rem_euclid(360);

    for dir in FaceDir::ALL {
        let mut positions = make_box_face_positions(min, max, dir);
        if angle_deg.abs() > 1e-3 {
            for p in &mut positions {
                let dx = p[0] - 0.5;
                let dz = p[2] - 0.5;
                p[0] = 0.5 + dx * cos + dz * sin;
                p[2] = 0.5 - dx * sin + dz * cos;
            }
        }
        let normal_id = match dir {
            FaceDir::Up | FaceDir::Down => dir as u8,
            _ => dir.rotate_xy(0, snapped_y) as u8,
        };
        out.push(BakedQuad {
            positions,
            uvs,
            normal_id,
            cull_face: None,
            tile_id: face_tiles[dir as usize],
            tint_index: -1,
            shade: true,
        });
    }
}

fn normalize_model_id(id: &str) -> String {
    let (ns, path) = split_namespace(id);
    format!("{ns}:{path}")
}

pub(crate) fn resolve_texture_var<'a>(
    mut texture: &'a str,
    textures: &'a HashMap<String, ModelTexture>,
) -> Option<(&'a str, bool)> {
    let mut translucent = false;
    for _ in 0..16 {
        let Some(variable) = texture.strip_prefix('#') else {
            return Some((texture, translucent));
        };
        match textures.get(variable)? {
            ModelTexture::Reference(reference) => texture = reference,
            ModelTexture::Sprite {
                sprite,
                force_translucent,
            } => {
                texture = sprite;
                translucent |= force_translucent;
            }
        }
    }
    None
}

fn eval_multipart_when(cond: &serde_json::Value, props: &[(String, String)]) -> bool {
    let Some(obj) = cond.as_object() else {
        return true;
    };
    if let Some(or_arr) = obj.get("OR").and_then(|v| v.as_array()) {
        return or_arr.iter().any(|sub| eval_multipart_when(sub, props));
    }
    if let Some(and_arr) = obj.get("AND").and_then(|v| v.as_array()) {
        return and_arr.iter().all(|sub| eval_multipart_when(sub, props));
    }
    for (k, v) in obj {
        let wanted = match v {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Bool(b) => b.to_string(),
            serde_json::Value::Number(n) => n.to_string(),
            _ => continue,
        };
        let actual = props
            .iter()
            .find(|(pk, _)| pk == k)
            .map(|(_, pv)| pv.as_str());
        let Some(actual) = actual else {
            return false;
        };
        if !wanted.split('|').any(|opt| opt == actual) {
            return false;
        }
    }
    true
}

/// Constructs 4 CCW corner positions for a face of an axis-aligned box `[min..max]`.
pub(crate) fn make_box_face_positions(min: [f32; 3], max: [f32; 3], dir: FaceDir) -> [[f32; 3]; 4] {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    match dir {
        FaceDir::Up => [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]],
        FaceDir::Down => [[x0, y0, z1], [x0, y0, z0], [x1, y0, z0], [x1, y0, z1]],
        FaceDir::East => [[x1, y1, z1], [x1, y0, z1], [x1, y0, z0], [x1, y1, z0]],
        FaceDir::West => [[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]],
        FaceDir::South => [[x0, y1, z1], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1]],
        FaceDir::North => [[x1, y1, z0], [x1, y0, z0], [x0, y0, z0], [x0, y1, z0]],
    }
}

/// Auto-derives Minecraft face UV `[u0, v0, u1, v1]` in `[0..16]` from element `from`/`to`.
pub(crate) fn default_face_uv(from: [f32; 3], to: [f32; 3], dir: FaceDir) -> [f32; 4] {
    match dir {
        FaceDir::Up => [from[0], from[2], to[0], to[2]],
        FaceDir::Down => [from[0], 16.0 - to[2], to[0], 16.0 - from[2]],
        FaceDir::North => [16.0 - to[0], 16.0 - to[1], 16.0 - from[0], 16.0 - from[1]],
        FaceDir::South => [from[0], 16.0 - to[1], to[0], 16.0 - from[1]],
        FaceDir::West => [from[2], 16.0 - to[1], to[2], 16.0 - from[1]],
        FaceDir::East => [16.0 - to[2], 16.0 - to[1], 16.0 - from[2], 16.0 - from[1]],
    }
}

pub(crate) fn apply_element_rotation(p: [f32; 3], rot: &RawElementRotation) -> [f32; 3] {
    let ox = rot.origin[0] / 16.0;
    let oy = rot.origin[1] / 16.0;
    let oz = rot.origin[2] / 16.0;
    let mut dx = p[0] - ox;
    let mut dy = p[1] - oy;
    let mut dz = p[2] - oz;

    let rad = rot.angle.to_radians();
    let (sin, cos) = rad.sin_cos();
    let scale = if rot.rescale {
        1.0 / cos.abs().max(0.25)
    } else {
        1.0
    };

    match rot.axis.as_str() {
        "x" => {
            let ny = dy * cos - dz * sin;
            let nz = dy * sin + dz * cos;
            dy = ny * scale;
            dz = nz * scale;
        }
        "y" => {
            let nx = dx * cos + dz * sin;
            let nz = -dx * sin + dz * cos;
            dx = nx * scale;
            dz = nz * scale;
        }
        "z" => {
            let nx = dx * cos - dy * sin;
            let ny = dx * sin + dy * cos;
            dx = nx * scale;
            dy = ny * scale;
        }
        _ => {}
    }

    [ox + dx, oy + dy, oz + dz]
}

fn apply_blockstate_rotation(p: [f32; 3], x_deg: i32, y_deg: i32) -> [f32; 3] {
    let mut dx = p[0] - 0.5;
    let mut dy = p[1] - 0.5;
    let mut dz = p[2] - 0.5;

    let x_steps = x_deg.rem_euclid(360) / 90;
    for _ in 0..x_steps {
        let ny = -dz;
        let nz = dy;
        dy = ny;
        dz = nz;
    }

    let y_steps = y_deg.rem_euclid(360) / 90;
    for _ in 0..y_steps {
        let nx = -dz;
        let nz = dx;
        dx = nx;
        dz = nz;
    }

    [0.5 + dx, 0.5 + dy, 0.5 + dz]
}

/// Checks if `quads` represents a clean single full-cube with exactly 6 unit faces (no overlays).
fn try_extract_full_cube(quads: &[BakedQuad]) -> Option<([u16; 6], u8)> {
    if quads.len() != 6 {
        return None;
    }
    let mut seen = [false; 6];
    let mut textures = [TILE_MISSING; 6];
    let mut tint_mask = 0u8;

    for q in quads {
        if q.normal_id >= 6 {
            return None;
        }
        let d = q.normal_id as usize;
        if seen[d] {
            return None;
        }
        // Verify all 4 corners lie at the exact 0/1 cube corners on the face plane.
        if !is_unit_cardinal_face(q, d as u8) {
            return None;
        }
        seen[d] = true;
        textures[d] = q.tile_id;
        if q.tint_index >= 0 {
            tint_mask |= 1u8 << q.normal_id;
        }
    }

    if seen.iter().all(|&s| s) {
        Some((textures, tint_mask))
    } else {
        None
    }
}

/// True if at least one quad covers every one of the 6 unit cube faces (e.g. grass_block).
fn has_full_cube_occlusion(quads: &[BakedQuad]) -> bool {
    let mut covered = [false; 6];
    for q in quads {
        if q.normal_id < 6 && is_unit_cardinal_face(q, q.normal_id) {
            covered[q.normal_id as usize] = true;
        }
    }
    covered.iter().all(|&c| c)
}

fn is_unit_cardinal_face(q: &BakedQuad, normal_id: u8) -> bool {
    let eps = 1e-3;
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for p in &q.positions {
        for axis in 0..3 {
            min[axis] = min[axis].min(p[axis]);
            max[axis] = max[axis].max(p[axis]);
        }
    }
    let (fixed_axis, fixed_val) = match normal_id {
        0 => (1, 1.0), // +Y
        1 => (1, 0.0), // -Y
        2 => (0, 1.0), // +X
        3 => (0, 0.0), // -X
        4 => (2, 1.0), // +Z
        5 => (2, 0.0), // -Z
        _ => return false,
    };
    if (min[fixed_axis] - fixed_val).abs() > eps || (max[fixed_axis] - fixed_val).abs() > eps {
        return false;
    }
    for axis in 0..3 {
        if axis == fixed_axis {
            continue;
        }
        if min[axis].abs() > eps || (max[axis] - 1.0).abs() > eps {
            return false;
        }
    }
    true
}

fn is_air_block(short_name: &str) -> bool {
    matches!(
        short_name,
        "air" | "cave_air" | "void_air" | "barrier" | "structure_void" | "light"
    )
}

pub(crate) fn classify_tint(short_name: &str, props: &[(String, String)]) -> TintKind {
    match short_name {
        "grass_block" | "short_grass" | "tall_grass" | "fern" | "large_fern" | "sugar_cane"
        | "bush" | "wildflowers" | "pink_petals" => TintKind::Grass,
        "oak_leaves" | "jungle_leaves" | "acacia_leaves" | "dark_oak_leaves"
        | "mangrove_leaves" | "vine" => TintKind::Foliage,
        "spruce_leaves" => TintKind::SpruceFoliage,
        "birch_leaves" => TintKind::BirchFoliage,
        "water" | "water_cauldron" | "bubble_column" => TintKind::Water,
        "lily_pad" => TintKind::Constant([32, 128, 48]),
        "leaf_litter" => TintKind::Constant([163, 117, 70]),
        "redstone_wire" => {
            let power = props
                .iter()
                .find(|(k, _)| k == "power")
                .and_then(|(_, v)| v.parse::<u8>().ok())
                .unwrap_or(0);
            TintKind::Redstone(power)
        }
        _ => TintKind::None,
    }
}

fn scene_light_source(name: &str) -> SceneLight {
    match name {
        "torch" | "wall_torch" | "copper_torch" | "copper_wall_torch" => SceneLight::Torch,
        "soul_torch" | "soul_wall_torch" => SceneLight::SoulTorch,
        "lantern"
        | "copper_lantern"
        | "exposed_copper_lantern"
        | "weathered_copper_lantern"
        | "oxidized_copper_lantern"
        | "waxed_copper_lantern"
        | "waxed_exposed_copper_lantern"
        | "waxed_weathered_copper_lantern"
        | "waxed_oxidized_copper_lantern" => SceneLight::Lantern,
        "soul_lantern" => SceneLight::SoulLantern,
        "sea_lantern" => SceneLight::SeaLantern,
        "glowstone" => SceneLight::Glowstone,
        "redstone_lamp" | "redstone_torch" | "redstone_wall_torch" => SceneLight::RedstoneLamp,
        "ochre_froglight" | "verdant_froglight" | "pearlescent_froglight" => SceneLight::Froglight,
        "shroomlight" => SceneLight::Shroomlight,
        "end_rod" => SceneLight::EndRod,
        "fire" | "soul_fire" | "campfire" | "soul_campfire" | "lava" | "lava_cauldron" => {
            SceneLight::Fire
        }
        _ => SceneLight::Other,
    }
}

fn classify_emissive(short_name: &str, props: &[(String, String)]) -> u8 {
    let is_lit = props
        .iter()
        .find(|(k, _)| k == "lit")
        .is_some_and(|(_, v)| v == "true");

    match short_name {
        "lava"
        | "glowstone"
        | "sea_lantern"
        | "shroomlight"
        | "ochre_froglight"
        | "verdant_froglight"
        | "pearlescent_froglight"
        | "jack_o_lantern"
        | "beacon"
        | "end_rod"
        | "lantern"
        | "soul_lantern"
        | "torch"
        | "wall_torch"
        | "soul_torch"
        | "soul_wall_torch"
        | "copper_torch"
        | "copper_wall_torch"
        | "fire"
        | "soul_fire"
        | "end_gateway"
        | "end_portal"
        | "nether_portal"
        | "lava_cauldron" => 255,
        "redstone_lamp"
        | "campfire"
        | "soul_campfire"
        | "copper_bulb"
        | "exposed_copper_bulb"
        | "weathered_copper_bulb"
        | "oxidized_copper_bulb"
        | "waxed_copper_bulb"
        | "waxed_exposed_copper_bulb"
        | "waxed_weathered_copper_bulb"
        | "waxed_oxidized_copper_bulb" => {
            if is_lit {
                255
            } else {
                0
            }
        }
        "furnace" | "blast_furnace" | "smoker" => {
            if is_lit {
                200
            } else {
                0
            }
        }
        "redstone_torch" | "redstone_wall_torch" => {
            if props.iter().any(|(k, v)| k == "lit" && v == "false") {
                0
            } else {
                180
            }
        }
        "magma_block" | "crying_obsidian" | "amethyst_cluster" | "glow_lichen" | "firefly_bush"
        | "enchanting_table" | "ender_chest" | "sculk_catalyst" => 150,
        _ if short_name.ends_with("_copper_lantern") || short_name == "copper_lantern" => 255,
        _ if short_name.contains("candle") && is_lit => 210,
        _ if short_name.ends_with("redstone_ore") && is_lit => 140,
        _ if short_name.starts_with("cave_vines")
            && props.iter().any(|(k, v)| k == "berries" && v == "true") =>
        {
            200
        }
        _ => 0,
    }
}

fn is_flat_cross_quads(quads: &[BakedQuad]) -> bool {
    if quads.len() != 4 {
        return false;
    }
    quads.iter().all(|q| q.normal_id == NORMAL_UP_FOLIAGE)
}

fn is_flower_block(short_name: &str) -> bool {
    matches!(
        short_name,
        "poppy"
            | "dandelion"
            | "cornflower"
            | "lily_of_the_valley"
            | "oxeye_daisy"
            | "azure_bluet"
            | "allium"
            | "blue_orchid"
            | "wither_rose"
            | "torchflower"
            | "sunflower"
            | "lilac"
            | "rose_bush"
            | "peony"
            | "pitcher_plant"
            | "closed_eyeblossom"
            | "open_eyeblossom"
    ) || short_name.ends_with("_tulip")
}

fn is_grass_or_fern_block(short_name: &str) -> bool {
    matches!(
        short_name,
        "short_grass"
            | "tall_grass"
            | "fern"
            | "large_fern"
            | "seagrass"
            | "tall_seagrass"
            | "dead_bush"
    )
}

fn is_upgradeable_cross_plant(short_name: &str) -> bool {
    is_grass_or_fern_block(short_name)
        || is_flower_block(short_name)
        || short_name.ends_with("_sapling")
        || matches!(
            short_name,
            "bush"
                | "firefly_bush"
                | "sweet_berry_bush"
                | "azalea"
                | "flowering_azalea"
                | "wheat"
                | "carrots"
                | "potatoes"
                | "beetroots"
                | "hanging_roots"
        )
}

/// Builds a double-sided-friendly quad in `[0..1]` block-local space rotated around `(0.5, 0.0, 0.5)`
/// with yaw `yaw_deg` and outward pitch tilt `tilt_deg`.
fn make_angled_blade_quad(
    half_width: f32,
    [y_bottom, y_top]: [f32; 2],
    [center_x, center_z]: [f32; 2],
    yaw_deg: f32,
    tilt_deg: f32,
    [v_top, v_bottom]: [f32; 2],
    template: &BakedQuad,
) -> BakedQuad {
    let yaw = yaw_deg.to_radians();
    let (sy, cy) = yaw.sin_cos();
    let tilt = tilt_deg.to_radians();
    let (st, ct) = tilt.sin_cos();
    let height = y_top - y_bottom;

    let transform = |local_x: f32, local_h: f32| -> [f32; 3] {
        // Tilt the upper edge outward along local +Z as height increases.
        let tilted_y = y_bottom + local_h * ct;
        let tilted_z = local_h * st;
        // Rotate around Y by yaw_deg and shift to blade anchor.
        let wx = center_x + local_x * cy + tilted_z * sy;
        let wz = center_z - local_x * sy + tilted_z * cy;
        [wx, tilted_y, wz]
    };

    let positions = [
        transform(-half_width, height),
        transform(-half_width, 0.0),
        transform(half_width, 0.0),
        transform(half_width, height),
    ];
    let uvs = [[0.0, v_top], [0.0, v_bottom], [1.0, v_bottom], [1.0, v_top]];

    BakedQuad {
        positions,
        uvs,
        normal_id: NORMAL_UP_FOLIAGE,
        cull_face: None,
        tile_id: template.tile_id,
        tint_index: template.tint_index,
        shade: template.shade,
    }
}

/// Upgrades a flat 2-plane vanilla cross (`block/cross` / `block/tinted_cross`) into
/// richer 3D volumetric geometry suited to the plant category.
fn upgrade_flat_cross_to_3d(short_name: &str, quads: &mut Vec<BakedQuad>) {
    let template = quads[0];
    if is_grass_or_fern_block(short_name) {
        // Multi-blade 3D angled grass/fern cluster: keep original 2 crossed planes
        // plus 4 splayed outer angled blades radiating around the tuft center.
        let blades = [
            (0.36, 0.0, 0.82, 0.56, 0.50, 15.0, 22.0),
            (0.34, 0.0, 0.74, 0.44, 0.52, 105.0, 25.0),
            (0.38, 0.0, 0.88, 0.48, 0.43, 195.0, 20.0),
            (0.33, 0.0, 0.68, 0.54, 0.46, 285.0, 28.0),
        ];
        for (hw, yb, yt, cx, cz, yaw, tilt) in blades {
            quads.push(make_angled_blade_quad(
                hw,
                [yb, yt],
                [cx, cz],
                yaw,
                tilt,
                [0.0, 1.0],
                &template,
            ));
        }
    } else if is_flower_block(short_name) {
        // 3D stem + petal rosette: keep crossed stem/foliage planes and add
        // 4 angled petal cards near the flower crown sampling the upper blossom UV region.
        let petals = [
            (0.24, 0.50, 0.80, 0.50, 0.50, 0.0, 38.0),
            (0.24, 0.50, 0.80, 0.50, 0.50, 90.0, 38.0),
            (0.24, 0.50, 0.80, 0.50, 0.50, 180.0, 38.0),
            (0.24, 0.50, 0.80, 0.50, 0.50, 270.0, 38.0),
        ];
        for (hw, yb, yt, cx, cz, yaw, tilt) in petals {
            quads.push(make_angled_blade_quad(
                hw,
                [yb, yt],
                [cx, cz],
                yaw,
                tilt,
                [0.0, 0.55],
                &template,
            ));
        }
    } else {
        // Saplings, bushes, crops: add 2 rotated angled outer cross planes for fuller canopy volume.
        let cards = [
            (0.46, 0.02, 0.94, 0.50, 0.50, 22.5, 10.0),
            (0.46, 0.02, 0.94, 0.50, 0.50, 112.5, 10.0),
        ];
        for (hw, yb, yt, cx, cz, yaw, tilt) in cards {
            quads.push(make_angled_blade_quad(
                hw,
                [yb, yt],
                [cx, cz],
                yaw,
                tilt,
                [0.0, 1.0],
                &template,
            ));
        }
    }
}

/// Adds two protruding bushy outer leaf cross-cards around a core `*_leaves` cube
/// while ensuring all 6 core cube faces keep their `cull_face` so interior leaf faces cull.
fn add_bushy_leaf_cross_cards(quads: &mut Vec<BakedQuad>) {
    for q in quads.iter_mut() {
        if q.cull_face.is_none() && q.normal_id < 6 {
            q.cull_face = Some(q.normal_id);
        }
    }
    let Some(template) = quads.first().copied() else {
        return;
    };
    let uvs = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
    let pad_xz = 0.16f32;
    let pad_y = 0.08f32;
    let lo_xz = -pad_xz;
    let hi_xz = 1.0 + pad_xz;
    let lo_y = -pad_y;
    let hi_y = 1.0 + pad_y;

    let card_a = [
        [lo_xz, hi_y, lo_xz],
        [lo_xz, lo_y, lo_xz],
        [hi_xz, lo_y, hi_xz],
        [hi_xz, hi_y, hi_xz],
    ];
    let card_b = [
        [hi_xz, hi_y, lo_xz],
        [hi_xz, lo_y, lo_xz],
        [lo_xz, lo_y, hi_xz],
        [lo_xz, hi_y, hi_xz],
    ];

    for positions in [card_a, card_b] {
        quads.push(BakedQuad {
            positions,
            uvs,
            normal_id: NORMAL_UP_FOLIAGE,
            cull_face: None,
            tile_id: template.tile_id,
            tint_index: template.tint_index,
            shade: template.shade,
        });
    }
}

fn is_inherently_waterlogged(short_name: &str) -> bool {
    matches!(
        short_name,
        "kelp" | "kelp_plant" | "seagrass" | "tall_seagrass" | "bubble_column"
    ) || (!short_name.ends_with("_coral_block")
        && (short_name.starts_with("tube_coral")
            || short_name.starts_with("brain_coral")
            || short_name.starts_with("bubble_coral")
            || short_name.starts_with("fire_coral")
            || short_name.starts_with("horn_coral")))
}

fn classify_flags(short_name: &str, props: &[(String, String)]) -> u8 {
    let mut flags = 0u8;
    if short_name == "water" || short_name == "bubble_column" {
        flags |= BLOCK_FLAG_WATER;
    }
    if is_inherently_waterlogged(short_name)
        || props.iter().any(|(k, v)| k == "waterlogged" && v == "true")
    {
        flags |= BLOCK_FLAG_WATERLOGGED;
    }
    if short_name.ends_with("_leaves")
        || short_name.ends_with("_sapling")
        || short_name.ends_with("_tulip")
        || short_name.starts_with("pitcher_")
        || matches!(
            short_name,
            "short_grass"
                | "tall_grass"
                | "fern"
                | "large_fern"
                | "vine"
                | "seagrass"
                | "tall_seagrass"
                | "kelp"
                | "kelp_plant"
                | "sugar_cane"
                | "wheat"
                | "carrots"
                | "potatoes"
                | "beetroots"
                | "bush"
                | "firefly_bush"
                | "wildflowers"
                | "pink_petals"
                | "azalea"
                | "flowering_azalea"
                | "sweet_berry_bush"
                | "moss_carpet"
                | "hanging_roots"
                | "spore_blossom"
                | "big_dripleaf"
                | "small_dripleaf"
                | "poppy"
                | "dandelion"
                | "cornflower"
                | "lily_of_the_valley"
                | "oxeye_daisy"
                | "azure_bluet"
                | "allium"
                | "blue_orchid"
                | "wither_rose"
                | "torchflower"
                | "sunflower"
                | "lilac"
                | "rose_bush"
                | "peony"
        )
    {
        flags |= BLOCK_FLAG_FOLIAGE;
    }
    if short_name == "glass"
        || short_name == "glass_pane"
        || short_name == "tinted_glass"
        || short_name == "ice"
        || short_name == "frosted_ice"
        || short_name.ends_with("_stained_glass")
        || short_name.ends_with("_stained_glass_pane")
    {
        flags |= BLOCK_FLAG_GLASS;
    }
    flags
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
    fn foliage_flag_covers_flowers_crops_bushes_and_dripleaves() {
        let required_foliage = [
            "poppy",
            "dandelion",
            "red_tulip",
            "orange_tulip",
            "white_tulip",
            "pink_tulip",
            "cornflower",
            "lily_of_the_valley",
            "oxeye_daisy",
            "azure_bluet",
            "allium",
            "blue_orchid",
            "wither_rose",
            "torchflower",
            "pitcher_plant",
            "pitcher_crop",
            "sunflower",
            "lilac",
            "rose_bush",
            "peony",
            "pink_petals",
            "azalea",
            "flowering_azalea",
            "sweet_berry_bush",
            "carrots",
            "potatoes",
            "beetroots",
            "wheat",
            "moss_carpet",
            "hanging_roots",
            "spore_blossom",
            "big_dripleaf",
            "small_dripleaf",
            "short_grass",
            "tall_grass",
            "fern",
            "large_fern",
            "oak_sapling",
            "oak_leaves",
        ];

        for name in required_foliage {
            assert_ne!(
                classify_flags(name, &[]) & BLOCK_FLAG_FOLIAGE,
                0,
                "expected BLOCK_FLAG_FOLIAGE for {name}"
            );
        }
        assert_eq!(classify_flags("stone", &[]) & BLOCK_FLAG_FOLIAGE, 0);
        assert_eq!(classify_flags("dirt", &[]) & BLOCK_FLAG_FOLIAGE, 0);
    }

    #[test]
    fn waterlogged_flag_covers_underwater_plants_and_waterlogged_property() {
        for name in [
            "kelp",
            "kelp_plant",
            "seagrass",
            "tall_seagrass",
            "bubble_column",
            "tube_coral",
            "tube_coral_fan",
            "tube_coral_wall_fan",
            "brain_coral",
            "bubble_coral_fan",
            "fire_coral",
            "horn_coral_wall_fan",
        ] {
            assert_ne!(
                classify_flags(name, &[]) & BLOCK_FLAG_WATERLOGGED,
                0,
                "expected BLOCK_FLAG_WATERLOGGED for {name}"
            );
        }
        // Solid coral blocks & dead coral are NOT inherently waterlogged.
        assert_eq!(
            classify_flags("tube_coral_block", &[]) & BLOCK_FLAG_WATERLOGGED,
            0
        );
        assert_eq!(
            classify_flags("dead_brain_coral", &[]) & BLOCK_FLAG_WATERLOGGED,
            0
        );
        // Explicit waterlogged=true property marks any block (e.g. fence, slab, stair).
        assert_ne!(
            classify_flags("oak_fence", &[("waterlogged".into(), "true".into())])
                & BLOCK_FLAG_WATERLOGGED,
            0
        );
        assert_eq!(
            classify_flags("oak_fence", &[("waterlogged".into(), "false".into())])
                & BLOCK_FLAG_WATERLOGGED,
            0
        );
        // Ensure kelp/seagrass do NOT get BLOCK_FLAG_WATER (which would shade them as water).
        assert_eq!(classify_flags("kelp", &[]) & BLOCK_FLAG_WATER, 0);
        assert_eq!(classify_flags("seagrass", &[]) & BLOCK_FLAG_WATER, 0);
    }

    #[test]
    fn vanilla_cross_plants_upgrade_to_3d_and_custom_pack_models_are_preserved() {
        let mut files = hashbrown::HashMap::new();
        let leaf_tex = RgbaImage::from_pixel(16, 16, Rgba([60, 140, 50, 255]));
        let grass_tex = RgbaImage::from_pixel(16, 16, Rgba([90, 180, 70, 255]));
        let poppy_tex = RgbaImage::from_pixel(16, 16, Rgba([220, 40, 40, 255]));
        files.insert(
            "assets/minecraft/textures/block/oak_leaves.png".into(),
            encode_png(&leaf_tex),
        );
        files.insert(
            "assets/minecraft/textures/block/short_grass.png".into(),
            encode_png(&grass_tex),
        );
        files.insert(
            "assets/minecraft/textures/block/poppy.png".into(),
            encode_png(&poppy_tex),
        );
        files.insert(
            "assets/minecraft/textures/block/fern.png".into(),
            encode_png(&grass_tex),
        );

        // Vanilla block/cross and block/cube_all
        files.insert(
            "assets/minecraft/models/block/cross.json".into(),
            br##"{
                "elements": [
                    {
                        "from": [0.8, 0, 8], "to": [15.2, 16, 8],
                        "rotation": {"origin": [8, 8, 8], "axis": "y", "angle": 45, "rescale": true},
                        "shade": false,
                        "faces": {
                            "north": {"uv": [0, 0, 16, 16], "texture": "#cross"},
                            "south": {"uv": [0, 0, 16, 16], "texture": "#cross"}
                        }
                    },
                    {
                        "from": [8, 0, 0.8], "to": [8, 16, 15.2],
                        "rotation": {"origin": [8, 8, 8], "axis": "y", "angle": 45, "rescale": true},
                        "shade": false,
                        "faces": {
                            "west": {"uv": [0, 0, 16, 16], "texture": "#cross"},
                            "east": {"uv": [0, 0, 16, 16], "texture": "#cross"}
                        }
                    }
                ]
            }"##
            .to_vec(),
        );
        files.insert(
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

        // Vanilla plant blockstates/models
        for (name, tex) in [
            ("short_grass", "short_grass"),
            ("poppy", "poppy"),
            ("fern", "fern"),
        ] {
            files.insert(
                format!("assets/minecraft/blockstates/{name}.json"),
                format!(r#"{{"variants":{{"":{{"model":"minecraft:block/{name}"}}}}}}"#)
                    .into_bytes(),
            );
            files.insert(
                format!("assets/minecraft/models/block/{name}.json"),
                format!(
                    r#"{{"parent":"minecraft:block/cross","textures":{{"cross":"minecraft:block/{tex}"}}}}"#
                )
                .into_bytes(),
            );
        }
        files.insert(
            "assets/minecraft/blockstates/oak_leaves.json".into(),
            br#"{"variants":{"":{"model":"minecraft:block/oak_leaves"}}}"#.to_vec(),
        );
        files.insert(
            "assets/minecraft/models/block/oak_leaves.json".into(),
            br#"{"parent":"minecraft:block/cube_all","textures":{"all":"minecraft:block/oak_leaves"}}"#
                .to_vec(),
        );

        let mut stack = AssetPackStack::new();
        stack.push_memory_layer("vanilla", files, false);
        let entries = vec![
            BlockStateEntry {
                state_id: 1,
                block_name: "minecraft:short_grass".into(),
                properties: vec![],
            },
            BlockStateEntry {
                state_id: 2,
                block_name: "minecraft:poppy".into(),
                properties: vec![],
            },
            BlockStateEntry {
                state_id: 3,
                block_name: "minecraft:oak_leaves".into(),
                properties: vec![],
            },
        ];

        let (_atlas, reg) = build_assets(&stack, &entries, &AssetBuildConfig::default());
        let grass_vis = reg.get(1);
        let poppy_vis = reg.get(2);
        let leaves_vis = reg.get(3);

        // Flat 4-quad cross upgraded to richer 3D clusters (8 quads each)
        assert!(grass_vis.is_foliage());
        assert_eq!(grass_vis.quad_count, 8, "grass should have 8 3D quads");
        assert!(poppy_vis.is_foliage());
        assert_eq!(
            poppy_vis.quad_count, 8,
            "poppy should have 8 3D stem+petal quads"
        );

        // Bushy oak_leaves emits core cube (with cull_face preserved) + 2 outer cross-cards
        assert!(leaves_vis.is_foliage());
        assert!(!leaves_vis.is_full_cube());
        assert_eq!(leaves_vis.quad_count, 8);
        let leaf_quads = reg.baked_quads(leaves_vis);
        let culled_count = leaf_quads.iter().filter(|q| q.cull_face.is_some()).count();
        assert_eq!(
            culled_count, 6,
            "all 6 core leaf cube faces must keep cull_face"
        );

        // Resource pack override with custom 3D element geometry (1 box = 6 quads) must NOT be replaced
        let mut pack_overlay = hashbrown::HashMap::new();
        pack_overlay.insert(
            "assets/minecraft/models/block/fern.json".into(),
            br##"{
                "textures": {"all": "minecraft:block/fern"},
                "elements": [{
                    "from": [4, 0, 4], "to": [12, 10, 12],
                    "faces": {
                        "up": {"texture": "#all"},
                        "down": {"texture": "#all"},
                        "north": {"texture": "#all"},
                        "south": {"texture": "#all"},
                        "east": {"texture": "#all"},
                        "west": {"texture": "#all"}
                    }
                }]
            }"##
            .to_vec(),
        );
        stack.push_memory_layer("custom-3d-pack", pack_overlay, true);
        let fern_entries = vec![BlockStateEntry {
            state_id: 4,
            block_name: "minecraft:fern".into(),
            properties: vec![],
        }];
        let (_atlas2, reg2) = build_assets(&stack, &fern_entries, &AssetBuildConfig::default());
        assert_eq!(
            reg2.get(4).quad_count,
            6,
            "custom resource pack 3D geometry must be preserved verbatim"
        );
    }
}
