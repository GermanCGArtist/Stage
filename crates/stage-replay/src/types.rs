//! Shared decoded world, chunk, entity, and frame-delta DTOs for `stage-replay`.

use crate::entity_data::EntityData;
use std::collections::BTreeMap;

use glam::{DVec3, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned by `stage-replay`.
#[derive(Debug, Error)]
pub enum ReplayError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("ZIP error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Invalid Flashback format: {0}")]
    Format(String),
    #[error("Protocol decode error: {0}")]
    Protocol(String),
    #[error("Missing chunk cache entry {0}")]
    MissingCachedChunk(u32),
    #[error("Unsupported protocol version {0}")]
    UnsupportedProtocol(i32),
}

pub type Result<T> = std::result::Result<T, ReplayError>;

/// One 16x16x16 Minecraft chunk section.
///
/// Block state IDs and light nibbles use standard Minecraft YZX ordering:
/// `index = (y << 8) | (z << 4) | x` where `x, y, z ∈ 0..16`.
///
/// Light nibbles store 2 voxels per byte (`byte_idx = index >> 1`):
/// even `index` in the low nibble (`byte & 0x0F`), odd `index` in the high nibble (`byte >> 4`).
#[derive(Debug, Clone)]
pub struct ChunkSection {
    /// Section Y coordinate (block Y = `section_y * 16 + local_y`).
    pub section_y: i32,
    /// Number of non-air blocks reported by the section header (or computed).
    pub block_count: u16,
    /// 4096 block state IDs indexed by `(y << 8) | (z << 4) | x`.
    pub block_states: Box<[u32; 4096]>,
    /// 64 biome palette IDs (4x4x4) indexed by `(by << 4) | (bz << 2) | bx`.
    pub biomes: [u32; 64],
    /// Optional 4-bit sky light array (2048 bytes = 4096 nibbles, YZX order).
    pub sky_light: Option<Box<[u8; 2048]>>,
    /// Optional 4-bit block light array (2048 bytes = 4096 nibbles, YZX order).
    pub block_light: Option<Box<[u8; 2048]>>,
}

impl ChunkSection {
    /// Create an empty (all-air, block state 0) chunk section at `section_y`.
    pub fn empty(section_y: i32) -> Self {
        Self {
            section_y,
            block_count: 0,
            block_states: Box::new([0u32; 4096]),
            biomes: [0u32; 64],
            sky_light: None,
            block_light: None,
        }
    }

    /// YZX voxel index within a 16x16x16 section.
    #[inline]
    pub const fn voxel_index(x: usize, y: usize, z: usize) -> usize {
        ((y & 0xF) << 8) | ((z & 0xF) << 4) | (x & 0xF)
    }

    /// Biome index within a 4x4x4 section (`bx, by, bz ∈ 0..4`).
    #[inline]
    pub const fn biome_index(bx: usize, by: usize, bz: usize) -> usize {
        ((by & 0x3) << 4) | ((bz & 0x3) << 2) | (bx & 0x3)
    }

    /// Read block state ID at local `(x, y, z)` (`0..16`).
    #[inline]
    pub fn get_block(&self, x: usize, y: usize, z: usize) -> u32 {
        self.block_states[Self::voxel_index(x, y, z)]
    }

    /// Set block state ID at local `(x, y, z)` (`0..16`).
    #[inline]
    pub fn set_block(&mut self, x: usize, y: usize, z: usize, state_id: u32) {
        let idx = Self::voxel_index(x, y, z);
        let old = self.block_states[idx];
        self.block_states[idx] = state_id;
        if old == 0 && state_id != 0 {
            self.block_count = self.block_count.saturating_add(1);
        } else if old != 0 && state_id == 0 {
            self.block_count = self.block_count.saturating_sub(1);
        }
    }

    /// Read sky light (`0..=15`) at local `(x, y, z)`. Defaults to 15 if sky light is absent.
    #[inline]
    pub fn sky_light_at(&self, x: usize, y: usize, z: usize) -> u8 {
        match &self.sky_light {
            Some(arr) => read_nibble(arr, Self::voxel_index(x, y, z)),
            None => 15,
        }
    }

    /// Read block light (`0..=15`) at local `(x, y, z)`. Defaults to 0 if block light is absent.
    #[inline]
    pub fn block_light_at(&self, x: usize, y: usize, z: usize) -> u8 {
        match &self.block_light {
            Some(arr) => read_nibble(arr, Self::voxel_index(x, y, z)),
            None => 0,
        }
    }

    /// Returns `true` if the section has no non-air blocks.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.block_count == 0 && self.block_states.iter().all(|&s| s == 0)
    }
}

#[inline]
fn read_nibble(arr: &[u8; 2048], idx: usize) -> u8 {
    let b = arr[idx >> 1];
    if (idx & 1) == 0 {
        b & 0x0F
    } else {
        (b >> 4) & 0x0F
    }
}

/// A decoded Minecraft chunk column containing all vertical 16x16x16 sections.
#[derive(Debug, Clone)]
pub struct DecodedChunk {
    /// Chunk X coordinate (`world_x >> 4`).
    pub cx: i32,
    /// Chunk Z coordinate (`world_z >> 4`).
    pub cz: i32,
    /// Minimum world Y coordinate for `sections[0]` (e.g. `-64` for Overworld, `0` for Nether/End).
    pub min_y: i32,
    /// Vertical sections ordered bottom-to-top (`sections[i].section_y == (min_y >> 4) + i as i32`).
    pub sections: Vec<ChunkSection>,
}

impl DecodedChunk {
    /// Total height in blocks (`sections.len() * 16`).
    #[inline]
    pub fn height(&self) -> i32 {
        (self.sections.len() as i32) * 16
    }

    /// Exclusive maximum world Y coordinate (`min_y + height()`).
    #[inline]
    pub fn max_y(&self) -> i32 {
        self.min_y + self.height()
    }

    /// Read block state ID at chunk-local `(lx, world_y, lz)`. Returns `0` (air) if out of range.
    #[inline]
    pub fn get_block(&self, lx: usize, world_y: i32, lz: usize) -> u32 {
        let rel_y = world_y - self.min_y;
        if rel_y < 0 {
            return 0;
        }
        let sec_idx = (rel_y >> 4) as usize;
        let local_y = (rel_y & 0xF) as usize;
        self.sections
            .get(sec_idx)
            .map(|s| s.get_block(lx, local_y, lz))
            .unwrap_or(0)
    }

    /// Mutate a block state at chunk-local `(lx, world_y, lz)`. Returns `true` if in range.
    #[inline]
    pub fn set_block(&mut self, lx: usize, world_y: i32, lz: usize, state_id: u32) -> bool {
        let rel_y = world_y - self.min_y;
        if rel_y < 0 {
            return false;
        }
        let sec_idx = (rel_y >> 4) as usize;
        let local_y = (rel_y & 0xF) as usize;
        if let Some(sec) = self.sections.get_mut(sec_idx) {
            sec.set_block(lx, local_y, lz, state_id);
            true
        } else {
            false
        }
    }

    /// Count total non-zero block states across all sections.
    pub fn count_non_zero_blocks(&self) -> usize {
        self.sections
            .iter()
            .map(|s| s.block_states.iter().filter(|&&id| id != 0).count())
            .sum()
    }
}

/// Single block mutation in world coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockUpdate {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub state_id: u32,
}

impl BlockUpdate {
    #[inline]
    pub fn chunk_pos(&self) -> (i32, i32) {
        (self.x.div_euclid(16), self.z.div_euclid(16))
    }

    #[inline]
    pub fn local_xz(&self) -> (usize, usize) {
        (
            self.x.rem_euclid(16) as usize,
            self.z.rem_euclid(16) as usize,
        )
    }
}

/// High-level entity visual category mapped from Minecraft `entity_types` registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum EntityKind {
    Player,
    Villager,
    Zombie,
    Skeleton,
    Creeper,
    Quadruped,
    Minecart,
    Boat,
    Item,
    ItemFrame,
    GenericMob,
    #[default]
    Other,
}

/// Tracked entity state at a replay tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntitySnapshot {
    pub entity_id: i32,
    pub uuid: Option<[u8; 16]>,
    pub entity_type: u32,
    /// High-level entity visual category for 3D rendering.
    #[serde(default)]
    pub kind: EntityKind,
    pub is_player: bool,
    pub is_local_player: bool,
    pub name: Option<String>,
    /// Player username when known (populated from `player_info_update` / `create_local_player`).
    #[serde(default)]
    pub username: Option<String>,
    /// Lowercase hex Mojang texture hash extracted from GameProfile `"textures"` property.
    #[serde(default)]
    pub skin_hash: Option<String>,
    /// `true` if the player skin uses the 3-pixel slim (Alex) arm model.
    #[serde(default)]
    pub slim_arms: bool,
    pub position: DVec3,
    /// Position at the previous replay tick (for smooth sub-tick interpolation).
    #[serde(default)]
    pub prev_position: DVec3,
    pub yaw_deg: f32,
    /// Yaw angle at the previous replay tick (for smooth sub-tick interpolation).
    #[serde(default)]
    pub prev_yaw_deg: f32,
    pub pitch_deg: f32,
    pub head_yaw_deg: f32,
    pub velocity: Vec3,
    #[serde(default)]
    pub sneaking: bool,
    #[serde(default)]
    pub invisible: bool,
    /// Item that a dropped item or an item frame shows, without `minecraft:`.
    #[serde(default)]
    pub item: Option<String>,
    /// Eighths of a turn of the item in a frame.
    #[serde(default)]
    pub item_rotation: u8,
    /// Side that a frame faces: down, up, north, south, west, east.
    #[serde(default)]
    pub facing: u8,
}

impl EntitySnapshot {
    #[inline]
    pub fn position_f32(&self) -> Vec3 {
        self.position.as_vec3()
    }

    /// Interpolate smoothly between `prev_position` and `position` for sub-tick `alpha ∈ [0, 1]`.
    #[inline]
    pub fn interpolated_position(&self, alpha: f32) -> Vec3 {
        self.prev_position
            .lerp(self.position, alpha.clamp(0.0, 1.0) as f64)
            .as_vec3()
    }

    /// Shortest-arc interpolated yaw in degrees between `prev_yaw_deg` and `yaw_deg`.
    #[inline]
    pub fn interpolated_yaw_deg(&self, alpha: f32) -> f32 {
        let mut diff = (self.yaw_deg - self.prev_yaw_deg) % 360.0;
        if diff > 180.0 {
            diff -= 360.0;
        } else if diff < -180.0 {
            diff += 360.0;
        }
        self.prev_yaw_deg + diff * alpha.clamp(0.0, 1.0)
    }
}

/// Decoded player identity & skin metadata from `player_info_update` or `create_local_player`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlayerProfile {
    pub uuid: [u8; 16],
    pub username: String,
    pub skin_hash: Option<String>,
    pub slim_arms: bool,
}

/// Decoded entity or local-player action from the replay stream.
#[derive(Debug, Clone, PartialEq)]
pub enum EntityEvent {
    Spawn(EntitySnapshot),
    MoveAbsolute {
        entity_id: i32,
        position: DVec3,
        yaw_deg: Option<f32>,
        pitch_deg: Option<f32>,
        head_yaw_deg: Option<f32>,
        velocity: Option<Vec3>,
    },
    MoveDelta {
        entity_id: i32,
        dx: f64,
        dy: f64,
        dz: f64,
        yaw_deg: Option<f32>,
        pitch_deg: Option<f32>,
    },
    Rotate {
        entity_id: i32,
        yaw_deg: Option<f32>,
        pitch_deg: Option<f32>,
        head_yaw_deg: Option<f32>,
    },
    Data {
        entity_id: i32,
        data: EntityData,
    },
    Remove(Vec<i32>),
    LocalPlayerPose {
        position: DVec3,
        yaw_deg: f32,
        pitch_deg: f32,
        head_yaw_deg: f32,
        entity_id: Option<i32>,
        uuid: Option<[u8; 16]>,
    },
    PlayerName {
        uuid: [u8; 16],
        name: String,
    },
    PlayerProfiles(Vec<PlayerProfile>),
}

/// Local player point-of-view captured by Flashback (`create_local_player` / `accurate_player_position_optional`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LocalPlayerPov {
    pub position: DVec3,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub head_yaw_deg: f32,
}

impl LocalPlayerPov {
    #[inline]
    pub fn position_f32(&self) -> Vec3 {
        self.position.as_vec3()
    }
}

/// World delta emitted by `VirtualTimelinePlayer` when seeking or stepping to a replay tick.
#[derive(Debug, Clone, Default)]
pub struct ReplayFrameDelta {
    /// Global stitched replay tick after applying this delta.
    pub tick: u64,
    /// Index of the active clip in `VirtualTimelinePlayer`.
    pub active_clip_index: usize,
    /// Local tick within the active clip (respecting trim_in).
    pub clip_local_tick: u64,
    /// `true` when the player performed a discontinuity seek (backward or across clip seam)
    /// and downstream stores should clear/reset previous chunks unless `keep_unloaded_chunks` is desired.
    pub full_reset: bool,
    /// Newly decoded chunks loaded during this step/seek.
    pub loaded_chunks: Vec<DecodedChunk>,
    /// Block updates applied during this step/seek.
    pub block_updates: Vec<BlockUpdate>,
    /// Chunk coordinates unloaded during this step/seek.
    pub unloaded_chunks: Vec<(i32, i32)>,
    /// Active entity snapshots at `tick`.
    pub entities: Vec<EntitySnapshot>,
    /// Latest known local player spawn/POV pose.
    pub local_player: Option<LocalPlayerPov>,
    /// Minecraft world age in ticks.
    pub world_age_ticks: i64,
    /// Minecraft time-of-day in ticks (`0..24000`, negative if daylight cycle locked).
    pub time_of_day_ticks: i64,
    /// Current rain intensity (`0.0..=1.0`).
    pub rain_level: f32,
    /// Current thunder intensity (`0.0..=1.0`).
    pub thunder_level: f32,
}

impl ReplayFrameDelta {
    /// Return all player entities (local player first, then remote players sorted by entity ID).
    pub fn player_entities(&self) -> Vec<&EntitySnapshot> {
        let mut players: Vec<&EntitySnapshot> = self
            .entities
            .iter()
            .filter(|e| e.is_player || e.is_local_player)
            .collect();
        players.sort_by(|a, b| {
            b.is_local_player
                .cmp(&a.is_local_player)
                .then_with(|| a.entity_id.cmp(&b.entity_id))
        });
        players
    }
}

/// Replay timeline marker from `metadata.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReplayMarker {
    pub tick: u64,
    pub colour: i64,
    pub description: String,
}

/// Metadata for one `cN.flashback` segment file inside an archive.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentInfo {
    /// File name inside the archive, e.g. `"c0.flashback"`.
    pub file_name: String,
    /// Segment index (`0`, `1`, ...).
    pub index: usize,
    /// Start tick relative to the start of this clip (cumulative sum of prior segments).
    pub start_tick: u64,
    /// Duration of this segment in ticks.
    pub duration_ticks: u64,
    /// Flashback `forcePlaySnapshot` flag.
    pub force_play_snapshot: bool,
}

/// Parsed `metadata.json` from a Flashback archive (supports both snake_case and camelCase).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FlashbackMetadata {
    pub uuid: String,
    pub name: String,
    pub version_string: String,
    pub data_version: i64,
    pub protocol_version: i32,
    pub total_ticks: u64,
    pub segments: Vec<SegmentInfo>,
    pub markers: Vec<ReplayMarker>,
    pub mod_versions: BTreeMap<String, String>,
}
