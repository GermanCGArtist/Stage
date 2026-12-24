//! Data-driven Minecraft protocol & blockstate registry + binary packet decoders
//! for MC 26.3 (proto 777), MC 26.1.1 (proto 775), MC 1.21.4 (proto 769), and
//! MC 1.21.1 (proto 767), plus Flashback 0.50.0 actions and Mojang player skin parsing.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use glam::{DVec3, Vec3};
use serde::Deserialize;
use tracing::warn;

use crate::entity_data::read_entity_data;
use crate::types::{
    BlockUpdate, ChunkSection, DecodedChunk, EntityEvent, EntityKind, EntitySnapshot,
    PlayerProfile, ReplayError, Result,
};

const MC_26_3_PROTOCOL_JSON: &str = include_str!("../../../data/mc_26_3_protocol.json");
const MC_26_3_ITEMS: &str = include_str!("../../../data/mc_26_3_items.txt");
const MC_26_3_BLOCKSTATES_TSV: &str = include_str!("../../../data/mc_26_3_blockstates.tsv");
const MC_26_1_1_PROTOCOL_JSON: &str = include_str!("../../../data/mc_26_1_1_protocol.json");
const MC_26_1_1_ITEMS: &str = include_str!("../../../data/mc_26_1_1_items.txt");
const MC_26_1_1_BLOCKSTATES_TSV: &str = include_str!("../../../data/mc_26_1_1_blockstates.tsv");
const MC_1_21_4_PROTOCOL_JSON: &str = include_str!("../../../data/mc_1_21_4_protocol.json");
const MC_1_21_4_ITEMS: &str = include_str!("../../../data/mc_1_21_4_items.txt");
const MC_1_21_4_BLOCKSTATES_TSV: &str = include_str!("../../../data/mc_1_21_4_blockstates.tsv");
const MC_1_21_1_PROTOCOL_JSON: &str = include_str!("../../../data/mc_1_21_1_protocol.json");
const MC_1_21_1_ITEMS: &str = include_str!("../../../data/mc_1_21_1_items.txt");
const MC_1_21_1_BLOCKSTATES_TSV: &str = include_str!("../../../data/mc_1_21_1_blockstates.tsv");

static PROTO_777_CACHE: OnceLock<Arc<ProtocolTable>> = OnceLock::new();
static PROTO_775_CACHE: OnceLock<Arc<ProtocolTable>> = OnceLock::new();
static PROTO_769_CACHE: OnceLock<Arc<ProtocolTable>> = OnceLock::new();
static PROTO_767_CACHE: OnceLock<Arc<ProtocolTable>> = OnceLock::new();

/// Embedded protocol versions supported out-of-the-box.
pub const SUPPORTED_PROTOCOLS: [i32; 4] = [767, 769, 775, 777];

/// One entry in the Minecraft `Block.BLOCK_STATE_REGISTRY`.
#[derive(Debug, Clone)]
pub struct BlockStateEntry {
    pub state_id: u32,
    pub name: String,
    pub properties: String,
    pub is_air: bool,
}

#[derive(Debug, Deserialize)]
struct RawProtocolJson {
    mc_version: String,
    data_version: i64,
    protocol_version: i32,
    play: RawPlaySection,
    #[serde(default)]
    entity_types: HashMap<String, u32>,
}

#[derive(Debug, Deserialize)]
struct RawPlaySection {
    clientbound: HashMap<String, i32>,
}

/// Known Play clientbound packet IDs resolved from `mc_*_protocol.json`.
#[derive(Debug, Clone, Copy)]
pub struct PlayPacketIds {
    pub level_chunk_with_light: i32,
    pub forget_level_chunk: i32,
    pub block_update: i32,
    pub section_blocks_update: i32,
    pub light_update: i32,
    pub set_time: i32,
    pub game_event: i32,
    pub add_entity: i32,
    pub set_entity_data: i32,
    pub remove_entities: i32,
    pub move_entity_pos: i32,
    pub move_entity_pos_rot: i32,
    pub move_entity_rot: i32,
    pub rotate_head: i32,
    pub teleport_entity: i32,
    pub entity_position_sync: i32,
    pub player_info_update: i32,
}

/// Data-driven Minecraft protocol & blockstate table.
#[derive(Debug)]
pub struct ProtocolTable {
    pub mc_version: String,
    pub data_version: i64,
    pub protocol_version: i32,
    pub play_ids: PlayPacketIds,
    pub player_entity_type_id: u32,
    pub entity_types_by_id: HashMap<u32, String>,
    pub entity_kinds_by_id: HashMap<u32, EntityKind>,
    pub block_states: Vec<BlockStateEntry>,
    /// Item names without `minecraft:`, by their number in packets.
    items: Vec<&'static str>,
}

impl ProtocolTable {
    /// Return the embedded, process-cached table for a Minecraft protocol version.
    ///
    /// Exact matches:
    /// - `777`: MC `26.3`
    /// - `775`: MC `26.1.1`
    /// - `769`: MC `1.21.4`
    /// - `767`: MC `1.21.1`
    ///
    /// Any other protocol version falls back cleanly to the nearest compatible embedded
    /// version with a `tracing::warn!` instead of failing.
    pub fn for_protocol(protocol_version: i32) -> Arc<Self> {
        let resolved = match protocol_version {
            777 | 775 | 769 | 767 => protocol_version,
            other => {
                let nearest = if other <= 0 {
                    777
                } else {
                    SUPPORTED_PROTOCOLS
                        .into_iter()
                        .min_by_key(|&p| ((p - other).abs(), -p))
                        .unwrap_or(777)
                };
                warn!(
                    "Protocol version {other} has no exact embedded table; falling back to nearest protocol {nearest}"
                );
                nearest
            }
        };

        match resolved {
            777 => Self::mc_26_3(),
            775 => Self::mc_26_1_1(),
            769 => Self::mc_1_21_4(),
            767 => Self::mc_1_21_1(),
            _ => Self::mc_26_3(),
        }
    }

    /// Embedded table for MC 26.3 (protocol 777).
    pub fn mc_26_3() -> Arc<Self> {
        Arc::clone(PROTO_777_CACHE.get_or_init(|| {
            Arc::new(
                Self::from_embedded_str(MC_26_3_PROTOCOL_JSON, MC_26_3_BLOCKSTATES_TSV)
                    .expect("embedded mc_26_3 protocol data must be valid")
                    .with_items(MC_26_3_ITEMS),
            )
        }))
    }

    /// Embedded table for MC 26.1.1 (protocol 775).
    pub fn mc_26_1_1() -> Arc<Self> {
        Arc::clone(PROTO_775_CACHE.get_or_init(|| {
            Arc::new(
                Self::from_embedded_str(MC_26_1_1_PROTOCOL_JSON, MC_26_1_1_BLOCKSTATES_TSV)
                    .expect("embedded mc_26_1_1 protocol data must be valid")
                    .with_items(MC_26_1_1_ITEMS),
            )
        }))
    }

    /// Embedded table for MC 1.21.4 (protocol 769).
    pub fn mc_1_21_4() -> Arc<Self> {
        Arc::clone(PROTO_769_CACHE.get_or_init(|| {
            Arc::new(
                Self::from_embedded_str(MC_1_21_4_PROTOCOL_JSON, MC_1_21_4_BLOCKSTATES_TSV)
                    .expect("embedded mc_1_21_4 protocol data must be valid")
                    .with_items(MC_1_21_4_ITEMS),
            )
        }))
    }

    /// Embedded table for MC 1.21.1 (protocol 767).
    pub fn mc_1_21_1() -> Arc<Self> {
        Arc::clone(PROTO_767_CACHE.get_or_init(|| {
            Arc::new(
                Self::from_embedded_str(MC_1_21_1_PROTOCOL_JSON, MC_1_21_1_BLOCKSTATES_TSV)
                    .expect("embedded mc_1_21_1 protocol data must be valid")
                    .with_items(MC_1_21_1_ITEMS),
            )
        }))
    }

    /// Load a custom protocol & blockstate table from files at runtime.
    pub fn from_files(proto_json_path: &Path, blockstates_tsv_path: &Path) -> Result<Self> {
        let proto_json = std::fs::read_to_string(proto_json_path)?;
        let blockstates_tsv = std::fs::read_to_string(blockstates_tsv_path)?;
        Self::from_embedded_str(&proto_json, &blockstates_tsv)
    }

    /// Parse protocol JSON + blockstate TSV strings.
    pub fn from_embedded_str(proto_json: &str, blockstates_tsv: &str) -> Result<Self> {
        let raw: RawProtocolJson = serde_json::from_str(proto_json)?;
        let cb = &raw.play.clientbound;

        let req = |key: &str| -> Result<i32> {
            cb.get(key)
                .copied()
                .ok_or_else(|| ReplayError::Protocol(format!("Missing play packet ID '{key}'")))
        };

        let play_ids = PlayPacketIds {
            level_chunk_with_light: req("minecraft:level_chunk_with_light")?,
            forget_level_chunk: req("minecraft:forget_level_chunk")?,
            block_update: req("minecraft:block_update")?,
            section_blocks_update: req("minecraft:section_blocks_update")?,
            light_update: req("minecraft:light_update")?,
            set_time: req("minecraft:set_time")?,
            game_event: req("minecraft:game_event")?,
            add_entity: req("minecraft:add_entity")?,
            set_entity_data: req("minecraft:set_entity_data")?,
            remove_entities: req("minecraft:remove_entities")?,
            move_entity_pos: req("minecraft:move_entity_pos")?,
            move_entity_pos_rot: req("minecraft:move_entity_pos_rot")?,
            move_entity_rot: req("minecraft:move_entity_rot")?,
            rotate_head: cb.get("minecraft:rotate_head").copied().unwrap_or(-1),
            teleport_entity: req("minecraft:teleport_entity")?,
            entity_position_sync: cb
                .get("minecraft:entity_position_sync")
                .copied()
                .unwrap_or(-1),
            player_info_update: cb
                .get("minecraft:player_info_update")
                .copied()
                .unwrap_or(-1),
        };

        let player_entity_type_id = raw
            .entity_types
            .get("minecraft:player")
            .copied()
            .unwrap_or(159);
        let mut entity_types_by_id = HashMap::with_capacity(raw.entity_types.len());
        let mut entity_kinds_by_id = HashMap::with_capacity(raw.entity_types.len());
        for (k, v) in raw.entity_types {
            entity_kinds_by_id.insert(v, classify_entity_kind(&k));
            entity_types_by_id.insert(v, k);
        }

        let mut block_states = Vec::with_capacity(36_000);
        for line in blockstates_tsv.lines() {
            if line.is_empty() {
                continue;
            }
            let mut parts = line.splitn(3, '\t');
            let id_str = parts.next().unwrap_or("0");
            let name = parts.next().unwrap_or("minecraft:air");
            let props = parts.next().unwrap_or("");
            let state_id = id_str.parse::<u32>().map_err(|e| {
                ReplayError::Protocol(format!("Invalid blockstate ID '{id_str}': {e}"))
            })?;
            let is_air = matches!(
                name,
                "minecraft:air" | "minecraft:cave_air" | "minecraft:void_air"
            );
            if (state_id as usize) == block_states.len() {
                block_states.push(BlockStateEntry {
                    state_id,
                    name: name.to_string(),
                    properties: props.to_string(),
                    is_air,
                });
            } else {
                if (state_id as usize) >= block_states.len() {
                    block_states.resize_with(state_id as usize + 1, || BlockStateEntry {
                        state_id: 0,
                        name: "minecraft:air".into(),
                        properties: String::new(),
                        is_air: true,
                    });
                }
                block_states[state_id as usize] = BlockStateEntry {
                    state_id,
                    name: name.to_string(),
                    properties: props.to_string(),
                    is_air,
                };
            }
        }

        Ok(Self {
            mc_version: raw.mc_version,
            data_version: raw.data_version,
            protocol_version: raw.protocol_version,
            play_ids,
            player_entity_type_id,
            entity_types_by_id,
            entity_kinds_by_id,
            block_states,
            items: Vec::new(),
        })
    }

    fn with_items(mut self, names: &'static str) -> Self {
        self.items = names.lines().collect();
        self
    }

    /// Item name without `minecraft:`.
    pub fn item_name(&self, number: i32) -> Option<&'static str> {
        self.items.get(usize::try_from(number).ok()?).copied()
    }

    /// Newer versions keep the side that frames face in their data.
    pub(crate) fn frames_store_direction(&self) -> bool {
        self.protocol_version >= 773
    }

    /// Classify a numeric protocol `entity_type` into a high-level [`EntityKind`].
    #[inline]
    pub fn entity_kind(&self, entity_type: u32) -> EntityKind {
        self.entity_kinds_by_id
            .get(&entity_type)
            .copied()
            .unwrap_or(EntityKind::Other)
    }

    /// Look up blockstate metadata by numeric state ID.
    #[inline]
    pub fn block_state(&self, state_id: u32) -> Option<&BlockStateEntry> {
        self.block_states.get(state_id as usize)
    }

    /// Resolve a block state ID to its Minecraft block name (e.g. `"minecraft:stone"`).
    #[inline]
    pub fn block_name(&self, state_id: u32) -> &str {
        self.block_states
            .get(state_id as usize)
            .map(|e| e.name.as_str())
            .unwrap_or("minecraft:air")
    }

    /// Returns `true` if `state_id` is air, cave_air, void_air, or out of range.
    #[inline]
    pub fn is_air(&self, state_id: u32) -> bool {
        self.block_states
            .get(state_id as usize)
            .map(|e| e.is_air)
            .unwrap_or(true)
    }

    /// True for MC 1.21.5+ / 26.1.1 / 26.3 chunk format: non-NBT heightmaps,
    /// fixed-size PalettedContainer longs (no VarInt array len), 4-byte section header
    /// (`non_empty_blocks` + `fluid_count`), `LpVec3` velocity, and multi-clock `set_time`.
    #[inline]
    pub fn uses_modern_26_x_chunk(&self) -> bool {
        self.protocol_version >= 770
    }

    /// True for MC 26.3+ (proto 777) where `ClientboundLightUpdatePacketData` encodes
    /// `BitSet` via `ByteBufCodecs.BIT_SET` (`VarInt byte_len + u8[]`) instead of `long[]`.
    #[inline]
    pub fn uses_byte_array_light_bitsets(&self) -> bool {
        self.protocol_version >= 777
    }

    /// True for MC 26.3+ (proto 777) where `move_entity_pos*` uses `packed_props + VecDelta`,
    /// `move_entity_rot` puts `on_ground` first, and `entity_position_sync` uses `PositionPath`.
    #[inline]
    pub fn uses_vec_delta_entity_move(&self) -> bool {
        self.protocol_version >= 777
    }

    /// True for MC 1.21.2+ (proto >= 768) where `teleport_entity` uses `PositionMoveRotation`.
    #[inline]
    pub fn uses_position_move_rotation_teleport(&self) -> bool {
        self.protocol_version >= 768
    }

    /// Backwards-compatible alias for [`Self::uses_modern_26_x_chunk`].
    #[inline]
    pub fn uses_modern_26_3_wire(&self) -> bool {
        self.uses_modern_26_x_chunk()
    }
}

/// High-level decoded event from a Play clientbound game packet.
#[derive(Debug, Clone)]
pub enum DecodedPlayPacket {
    ChunkWithLight(DecodedChunk),
    ForgetChunk { cx: i32, cz: i32 },
    BlockUpdate(BlockUpdate),
    SectionBlocksUpdate(Vec<BlockUpdate>),
    SetTime { world_age: i64, time_of_day: i64 },
    GameEvent { event_id: u8, param: f32 },
    Entity(EntityEvent),
    Ignored,
}

/// High-level decoded event from a Flashback `cN.flashback` action record.
#[derive(Debug, Clone)]
pub enum DecodedFlashbackAction {
    NextTick,
    LevelChunkCached(u32),
    GamePacket(DecodedPlayPacket),
    CreateLocalPlayer {
        uuid: [u8; 16],
        name: String,
        skin_hash: Option<String>,
        slim_arms: bool,
        position: DVec3,
        yaw_deg: f32,
        pitch_deg: f32,
        head_yaw_deg: f32,
        velocity: Vec3,
    },
    MoveEntities(Vec<EntityEvent>),
    AccuratePlayerPosition {
        entity_id: i32,
        position: DVec3,
        yaw_deg: f32,
        pitch_deg: f32,
    },
    Ignored,
}

// ---------------------------------------------------------------------------
// Mojang GameProfile `"textures"` Base64 Skin Parser (zero external deps)
// ---------------------------------------------------------------------------

fn decode_base64_str(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &b in input.as_bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\r' | b'\n' | b' ' | b'\t' => continue,
            _ => return None,
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

#[derive(Deserialize)]
struct MojangTexturesPayload {
    #[serde(default)]
    textures: MojangTexturesMap,
}

#[derive(Default, Deserialize)]
struct MojangTexturesMap {
    #[serde(rename = "SKIN")]
    skin: Option<MojangSkinInfo>,
}

#[derive(Deserialize)]
struct MojangSkinInfo {
    #[serde(default)]
    url: String,
    #[serde(default)]
    metadata: Option<MojangSkinMetadata>,
}

#[derive(Deserialize)]
struct MojangSkinMetadata {
    #[serde(default)]
    model: String,
}

/// Extract `(skin_hash, slim_arms)` from a Base64-encoded Mojang `"textures"` GameProfile property.
pub fn parse_skin_from_textures_b64(value_b64: &str) -> (Option<String>, bool) {
    let Some(raw) = decode_base64_str(value_b64) else {
        return (None, false);
    };
    let Ok(payload) = serde_json::from_slice::<MojangTexturesPayload>(&raw) else {
        return (None, false);
    };
    let Some(skin) = payload.textures.skin else {
        return (None, false);
    };
    let slim_arms = skin
        .metadata
        .as_ref()
        .is_some_and(|m| m.model.eq_ignore_ascii_case("slim"));
    let hash = skin
        .url
        .rsplit('/')
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_hexdigit()))
        .map(|s| s.to_ascii_lowercase());
    (hash, slim_arms)
}

fn read_game_profile_properties(r: &mut BinReader<'_>) -> Result<(Option<String>, bool)> {
    let prop_count = r.read_varint()?;
    if !(0..=1024).contains(&prop_count) {
        return Err(ReplayError::Protocol(format!(
            "Invalid GameProfile property count {prop_count}"
        )));
    }
    let mut skin_hash = None;
    let mut slim_arms = false;
    for _ in 0..prop_count {
        let prop_name = r.read_string()?;
        let prop_value = r.read_string()?;
        let has_sig = r.read_bool()?;
        if has_sig {
            let _sig = r.read_string()?;
        }
        if prop_name == "textures" {
            let (h, slim) = parse_skin_from_textures_b64(&prop_value);
            if h.is_some() {
                skin_hash = h;
                slim_arms = slim;
            }
        }
    }
    Ok((skin_hash, slim_arms))
}

// ---------------------------------------------------------------------------
// Binary Cursor & Minecraft Wire Primitives
// ---------------------------------------------------------------------------

/// Bounds-checked big-endian binary reader for Minecraft & Flashback streams.
pub struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// Everything that was not read yet.
    pub(crate) fn rest(&self) -> &'a [u8] {
        &self.data[self.pos.min(self.data.len())..]
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8> {
        if self.pos >= self.data.len() {
            return Err(ReplayError::Protocol("Unexpected EOF reading u8".into()));
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    pub fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    #[inline]
    pub fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_u8()? != 0)
    }

    #[inline]
    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .filter(|&e| e <= self.data.len())
            .ok_or_else(|| {
                ReplayError::Protocol(format!(
                    "Unexpected EOF reading {len} bytes at offset {} (total {})",
                    self.pos,
                    self.data.len()
                ))
            })?;
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    pub fn skip(&mut self, len: usize) -> Result<()> {
        let _ = self.read_bytes(len)?;
        Ok(())
    }

    #[inline]
    pub fn read_i16_be(&mut self) -> Result<i16> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_be_bytes([b[0], b[1]]))
    }

    #[inline]
    pub fn read_u16_be(&mut self) -> Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    #[inline]
    pub fn read_i32_be(&mut self) -> Result<i32> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    pub fn read_u32_be(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    pub fn read_i64_be(&mut self) -> Result<i64> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    pub fn read_u64_be(&mut self) -> Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    pub fn read_f32_be(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32_be()?))
    }

    #[inline]
    pub fn read_f64_be(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.read_u64_be()?))
    }

    #[inline]
    pub fn read_uuid(&mut self) -> Result<[u8; 16]> {
        let b = self.read_bytes(16)?;
        let mut out = [0u8; 16];
        out.copy_from_slice(b);
        Ok(out)
    }

    #[inline]
    pub fn read_varint(&mut self) -> Result<i32> {
        let mut value: u32 = 0;
        let mut shift: u32 = 0;
        loop {
            let b = self.read_u8()?;
            value |= ((b & 0x7F) as u32) << shift;
            if (b & 0x80) == 0 {
                return Ok(value as i32);
            }
            shift += 7;
            if shift >= 35 {
                return Err(ReplayError::Protocol("VarInt exceeds 5 bytes".into()));
            }
        }
    }

    #[inline]
    pub fn read_varlong(&mut self) -> Result<i64> {
        let mut value: u64 = 0;
        let mut shift: u32 = 0;
        loop {
            let b = self.read_u8()?;
            value |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(value as i64);
            }
            shift += 7;
            if shift >= 70 {
                return Err(ReplayError::Protocol("VarLong exceeds 10 bytes".into()));
            }
        }
    }

    pub fn read_string(&mut self) -> Result<String> {
        let len = self.read_varint()?;
        if !(0..=1_048_576).contains(&len) {
            return Err(ReplayError::Protocol(format!(
                "Invalid string length {len}"
            )));
        }
        let bytes = self.read_bytes(len as usize)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| ReplayError::Protocol(format!("Invalid UTF-8 string: {e}")))
    }

    /// Read a nameless root NBT tag (`0x00` = absent, `0x0A` = compound, etc.) and skip its payload.
    pub fn skip_nameless_nbt(&mut self) -> Result<()> {
        let tag_type = self.read_u8()?;
        if tag_type == 0 {
            return Ok(());
        }
        self.skip_nbt_payload(tag_type, 0)
    }

    pub(crate) fn skip_nbt_payload(&mut self, tag_type: u8, depth: u32) -> Result<()> {
        if depth > 512 {
            return Err(ReplayError::Protocol(
                "NBT nesting depth exceeded 512".into(),
            ));
        }
        match tag_type {
            0 => Ok(()),
            1 => self.skip(1),
            2 => self.skip(2),
            3 => self.skip(4),
            4 => self.skip(8),
            5 => self.skip(4),
            6 => self.skip(8),
            7 => {
                let len = self.read_i32_be()?;
                if len < 0 {
                    return Err(ReplayError::Protocol(format!(
                        "Negative NBT ByteArray len {len}"
                    )));
                }
                self.skip(len as usize)
            }
            8 => {
                let len = self.read_u16_be()? as usize;
                self.skip(len)
            }
            9 => {
                let elem_type = self.read_u8()?;
                let len = self.read_i32_be()?;
                if len <= 0 {
                    return Ok(());
                }
                for _ in 0..len {
                    self.skip_nbt_payload(elem_type, depth + 1)?;
                }
                Ok(())
            }
            10 => loop {
                let child_type = self.read_u8()?;
                if child_type == 0 {
                    return Ok(());
                }
                let name_len = self.read_u16_be()? as usize;
                self.skip(name_len)?;
                self.skip_nbt_payload(child_type, depth + 1)?;
            },
            11 => {
                let len = self.read_i32_be()?;
                if len < 0 {
                    return Err(ReplayError::Protocol(format!(
                        "Negative NBT IntArray len {len}"
                    )));
                }
                self.skip((len as usize) * 4)
            }
            12 => {
                let len = self.read_i32_be()?;
                if len < 0 {
                    return Err(ReplayError::Protocol(format!(
                        "Negative NBT LongArray len {len}"
                    )));
                }
                self.skip((len as usize) * 8)
            }
            other => Err(ReplayError::Protocol(format!(
                "Unknown NBT tag type {other}"
            ))),
        }
    }

    /// Read MC 26.x `LpVec3` (low-precision compressed velocity vector).
    pub fn read_lp_vec3(&mut self) -> Result<Vec3> {
        let b0 = self.read_u8()? as u64;
        if b0 == 0 {
            return Ok(Vec3::ZERO);
        }
        let b1 = self.read_u8()? as u64;
        let b2 = self.read_u32_be()? as u64;
        let packed = (b2 << 16) | (b1 << 8) | b0;
        let mut scale = b0 & 3;
        if (b0 & 4) != 0 {
            let ext = self.read_varint()? as u32 as u64;
            scale |= ext << 2;
        }
        let unpack = |shift: u32| -> f32 {
            let raw = ((packed >> shift) & 0x7FFF) as f64;
            let norm = (raw / 32766.0) * 2.0 - 1.0;
            (norm * (scale as f64)) as f32
        };
        Ok(Vec3::new(unpack(3), unpack(18), unpack(33)))
    }
}

/// Decode a packed 64-bit Minecraft `BlockPos` (`x: 26b | z: 26b | y: 12b`).
#[inline]
pub const fn unpack_block_pos(packed: i64) -> (i32, i32, i32) {
    let x = (packed >> 38) as i32;
    let z = ((packed << 26) >> 38) as i32;
    let y = ((packed << 52) >> 52) as i32;
    (x, y, z)
}

/// Decode a packed 64-bit Minecraft `SectionPos` (`sx: 22b | sz: 22b | sy: 20b`).
#[inline]
pub const fn unpack_section_pos(packed: i64) -> (i32, i32, i32) {
    let sx = (packed >> 42) as i32;
    let sz = ((packed << 22) >> 42) as i32;
    let sy = ((packed << 44) >> 44) as i32;
    (sx, sy, sz)
}

#[inline]
fn byte_angle_to_deg(b: i8) -> f32 {
    (b as f32) * (360.0 / 256.0)
}

// ---------------------------------------------------------------------------
// PalettedContainer & Chunk Packet Decoding
// ---------------------------------------------------------------------------

fn read_paletted_container(
    r: &mut BinReader<'_>,
    out: &mut [u32],
    max_indirect_bpe: u8,
    modern_fixed_longs: bool,
) -> Result<()> {
    let bpe = r.read_u8()?;
    let count = out.len();

    if bpe == 0 {
        let single_val = r.read_varint()? as u32;
        if !modern_fixed_longs {
            let data_len = r.read_varint()?;
            if data_len > 0 {
                r.skip((data_len as usize) * 8)?;
            }
        }
        out.fill(single_val);
        return Ok(());
    }

    let palette: Option<Vec<u32>> = if bpe <= max_indirect_bpe {
        let plen = r.read_varint()?;
        if !(0..=65_536).contains(&plen) {
            return Err(ReplayError::Protocol(format!(
                "Invalid PalettedContainer palette len {plen}"
            )));
        }
        let mut pal = Vec::with_capacity(plen as usize);
        for _ in 0..plen {
            pal.push(r.read_varint()? as u32);
        }
        Some(pal)
    } else {
        None
    };

    let entries_per_long = (64usize / (bpe as usize)).max(1);
    let expected_longs = count.div_ceil(entries_per_long);

    let long_count = if modern_fixed_longs {
        expected_longs
    } else {
        let len = r.read_varint()?;
        if !(0..=65_536).contains(&len) {
            return Err(ReplayError::Protocol(format!(
                "Invalid PalettedContainer data long count {len}"
            )));
        }
        len as usize
    };

    let mask: u64 = if bpe >= 64 {
        u64::MAX
    } else {
        (1u64 << bpe) - 1
    };

    let mut idx = 0usize;
    for _ in 0..long_count {
        let word = r.read_u64_be()?;
        for k in 0..entries_per_long {
            if idx >= count {
                break;
            }
            let raw_val = ((word >> (k * (bpe as usize))) & mask) as u32;
            out[idx] = match &palette {
                Some(pal) => pal.get(raw_val as usize).copied().unwrap_or(0),
                None => raw_val,
            };
            idx += 1;
        }
    }

    if idx < count {
        out[idx..].fill(0);
    }

    Ok(())
}

/// Bitset abstraction supporting both 26.3 (`BitSet.toByteArray()`) and <= 26.1.1 (`long[]`).
struct LightBitSet {
    bits: Vec<u8>,
}

impl LightBitSet {
    fn read(r: &mut BinReader<'_>, byte_array_format: bool) -> Result<Self> {
        if byte_array_format {
            let len = r.read_varint()?;
            if !(0..=1024).contains(&len) {
                return Err(ReplayError::Protocol(format!(
                    "Invalid light BitSet byte len {len}"
                )));
            }
            let bytes = r.read_bytes(len as usize)?;
            Ok(Self {
                bits: bytes.to_vec(),
            })
        } else {
            let long_len = r.read_varint()?;
            if !(0..=256).contains(&long_len) {
                return Err(ReplayError::Protocol(format!(
                    "Invalid light BitSet long len {long_len}"
                )));
            }
            let mut bits = Vec::with_capacity((long_len as usize) * 8);
            for _ in 0..long_len {
                let word = r.read_u64_be()?;
                bits.extend_from_slice(&word.to_le_bytes());
            }
            Ok(Self { bits })
        }
    }

    fn set_bit_indices(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for (byte_i, &b) in self.bits.iter().enumerate() {
            if b == 0 {
                continue;
            }
            for bit in 0..8 {
                if (b & (1 << bit)) != 0 {
                    out.push(byte_i * 8 + bit);
                }
            }
        }
        out
    }
}

/// Peek ONLY `(cx, cz)` from the first ~10 bytes of a cached `level_chunk_with_light` packet
/// without decoding sections, block entities, or light arrays.
pub fn peek_chunk_coords(header_bytes: &[u8], expected_packet_id: i32) -> Result<(i32, i32)> {
    let mut r = BinReader::new(header_bytes);
    let packet_id = r.read_varint()?;
    if packet_id != expected_packet_id {
        return Err(ReplayError::Protocol(format!(
            "Expected level_chunk_with_light packet ID {expected_packet_id}, got {packet_id}"
        )));
    }
    let cx = r.read_i32_be()?;
    let cz = r.read_i32_be()?;
    Ok((cx, cz))
}

/// Classify a Minecraft entity identifier string into a high-level [`EntityKind`].
pub fn classify_entity_kind(name: &str) -> EntityKind {
    match name {
        "minecraft:player" | "minecraft:mannequin" => EntityKind::Player,
        "minecraft:villager"
        | "minecraft:wandering_trader"
        | "minecraft:pillager"
        | "minecraft:vindicator"
        | "minecraft:evoker"
        | "minecraft:illusioner"
        | "minecraft:witch" => EntityKind::Villager,
        "minecraft:zombie"
        | "minecraft:husk"
        | "minecraft:drowned"
        | "minecraft:zombie_villager"
        | "minecraft:zombified_piglin"
        | "minecraft:piglin"
        | "minecraft:piglin_brute"
        | "minecraft:giant" => EntityKind::Zombie,
        "minecraft:skeleton"
        | "minecraft:stray"
        | "minecraft:wither_skeleton"
        | "minecraft:bogged"
        | "minecraft:parched" => EntityKind::Skeleton,
        "minecraft:creeper" => EntityKind::Creeper,
        "minecraft:item" | "minecraft:experience_orb" => EntityKind::Item,
        "minecraft:item_frame" | "minecraft:glow_item_frame" => EntityKind::ItemFrame,
        "minecraft:cow"
        | "minecraft:mooshroom"
        | "minecraft:pig"
        | "minecraft:sheep"
        | "minecraft:horse"
        | "minecraft:donkey"
        | "minecraft:mule"
        | "minecraft:skeleton_horse"
        | "minecraft:zombie_horse"
        | "minecraft:llama"
        | "minecraft:trader_llama"
        | "minecraft:camel"
        | "minecraft:camel_husk"
        | "minecraft:wolf"
        | "minecraft:cat"
        | "minecraft:ocelot"
        | "minecraft:fox"
        | "minecraft:panda"
        | "minecraft:polar_bear"
        | "minecraft:goat"
        | "minecraft:hoglin"
        | "minecraft:zoglin"
        | "minecraft:ravager"
        | "minecraft:sniffer"
        | "minecraft:armadillo"
        | "minecraft:turtle"
        | "minecraft:frog"
        | "minecraft:rabbit"
        | "minecraft:strider"
        | "minecraft:axolotl"
        | "minecraft:spider"
        | "minecraft:cave_spider" => EntityKind::Quadruped,
        "minecraft:allay"
        | "minecraft:bat"
        | "minecraft:bee"
        | "minecraft:blaze"
        | "minecraft:breeze"
        | "minecraft:chicken"
        | "minecraft:cod"
        | "minecraft:copper_golem"
        | "minecraft:creaking"
        | "minecraft:dolphin"
        | "minecraft:elder_guardian"
        | "minecraft:enderman"
        | "minecraft:endermite"
        | "minecraft:ender_dragon"
        | "minecraft:ghast"
        | "minecraft:glow_squid"
        | "minecraft:guardian"
        | "minecraft:happy_ghast"
        | "minecraft:iron_golem"
        | "minecraft:magma_cube"
        | "minecraft:nautilus"
        | "minecraft:parrot"
        | "minecraft:phantom"
        | "minecraft:pufferfish"
        | "minecraft:salmon"
        | "minecraft:shulker"
        | "minecraft:silverfish"
        | "minecraft:slime"
        | "minecraft:snow_golem"
        | "minecraft:squid"
        | "minecraft:sulfur_cube"
        | "minecraft:tadpole"
        | "minecraft:tropical_fish"
        | "minecraft:vex"
        | "minecraft:warden"
        | "minecraft:wither"
        | "minecraft:zombie_nautilus" => EntityKind::GenericMob,
        other if other.ends_with("minecart") => EntityKind::Minecart,
        other if other.ends_with("_boat") || other.ends_with("_raft") => EntityKind::Boat,
        _ => EntityKind::Other,
    }
}

/// Decode a complete `ClientboundLevelChunkWithLightPacket` **including** its leading `VarInt packet_id`.
///
/// This is the exact byte format stored in Flashback `level_chunk_caches/{bucket}` files.
pub fn decode_cached_chunk_packet(
    raw_packet: &[u8],
    proto: &ProtocolTable,
    dimension_min_y: Option<i32>,
) -> Result<DecodedChunk> {
    let mut r = BinReader::new(raw_packet);
    let packet_id = r.read_varint()?;
    if packet_id != proto.play_ids.level_chunk_with_light {
        return Err(ReplayError::Protocol(format!(
            "Expected level_chunk_with_light packet ID {}, got {packet_id}",
            proto.play_ids.level_chunk_with_light
        )));
    }
    decode_level_chunk_with_light_body(&mut r, proto, dimension_min_y)
}

/// Decode the body of `ClientboundLevelChunkWithLightPacket` (after `VarInt packet_id`).
pub fn decode_level_chunk_with_light_body(
    r: &mut BinReader<'_>,
    proto: &ProtocolTable,
    dimension_min_y: Option<i32>,
) -> Result<DecodedChunk> {
    let modern_chunk = proto.uses_modern_26_x_chunk();
    let byte_light_bitsets = proto.uses_byte_array_light_bitsets();
    let cx = r.read_i32_be()?;
    let cz = r.read_i32_be()?;

    // 1. Heightmaps
    if modern_chunk {
        let hm_count = r.read_varint()?;
        if !(0..=64).contains(&hm_count) {
            return Err(ReplayError::Protocol(format!(
                "Invalid heightmap count {hm_count}"
            )));
        }
        for _ in 0..hm_count {
            let _hm_type = r.read_varint()?;
            let long_len = r.read_varint()?;
            if !(0..=4096).contains(&long_len) {
                return Err(ReplayError::Protocol(format!(
                    "Invalid heightmap long len {long_len}"
                )));
            }
            r.skip((long_len as usize) * 8)?;
        }
    } else {
        r.skip_nameless_nbt()?;
    }

    // 2. Chunk sections buffer
    let sec_buf_len = r.read_varint()?;
    if !(0..=16 * 1024 * 1024).contains(&sec_buf_len) {
        return Err(ReplayError::Protocol(format!(
            "Invalid chunk sections buffer len {sec_buf_len}"
        )));
    }
    let sec_bytes = r.read_bytes(sec_buf_len as usize)?;
    let mut sr = BinReader::new(sec_bytes);

    let mut sections = Vec::with_capacity(24);
    while sr.remaining() > 0 {
        let non_empty = sr.read_i16_be()?;
        let fluid_count = if modern_chunk { sr.read_i16_be()? } else { 0 };
        let mut block_states = Box::new([0u32; 4096]);
        read_paletted_container(&mut sr, &mut *block_states, 8, modern_chunk)?;

        let mut biomes = [0u32; 64];
        read_paletted_container(&mut sr, &mut biomes, 3, modern_chunk)?;

        // Ensure pure-fluid sections never report block_count == 0
        let mut block_count = non_empty.max(0) as u16;
        if block_count == 0 && fluid_count > 0 {
            block_count = fluid_count.max(0) as u16;
        }
        if block_count == 0 && block_states.iter().any(|&s| s != 0) {
            block_count = block_states.iter().filter(|&&s| s != 0).count().min(4096) as u16;
        }

        sections.push(ChunkSection {
            section_y: 0,
            block_count,
            block_states,
            biomes,
            sky_light: None,
            block_light: None,
        });
    }

    let min_y = dimension_min_y.unwrap_or(if sections.len() > 16 { -64 } else { 0 });
    let base_sec_y = min_y >> 4;
    for (i, sec) in sections.iter_mut().enumerate() {
        sec.section_y = base_sec_y + i as i32;
    }

    // 3. Block entities (skip NBT cleanly)
    let be_count = r.read_varint()?;
    if !(0..=100_000).contains(&be_count) {
        return Err(ReplayError::Protocol(format!(
            "Invalid block entity count {be_count}"
        )));
    }
    for _ in 0..be_count {
        let _packed_xz = r.read_u8()?;
        let _y = r.read_i16_be()?;
        let _be_type = r.read_varint()?;
        r.skip_nameless_nbt()?;
    }

    // 4. Light data
    if r.remaining() > 0 {
        let sky_mask = LightBitSet::read(r, byte_light_bitsets)?;
        let block_mask = LightBitSet::read(r, byte_light_bitsets)?;
        let empty_sky_mask = LightBitSet::read(r, byte_light_bitsets)?;
        let empty_block_mask = LightBitSet::read(r, byte_light_bitsets)?;

        let sky_count = r.read_varint()?.max(0) as usize;
        let mut sky_arrays = Vec::with_capacity(sky_count);
        for _ in 0..sky_count {
            let len = r.read_varint()?.max(0) as usize;
            let raw = r.read_bytes(len)?;
            if len == 2048 {
                let mut arr = Box::new([0u8; 2048]);
                arr.copy_from_slice(raw);
                sky_arrays.push(arr);
            }
        }

        let block_count = r.read_varint()?.max(0) as usize;
        let mut block_arrays = Vec::with_capacity(block_count);
        for _ in 0..block_count {
            let len = r.read_varint()?.max(0) as usize;
            let raw = r.read_bytes(len)?;
            if len == 2048 {
                let mut arr = Box::new([0u8; 2048]);
                arr.copy_from_slice(raw);
                block_arrays.push(arr);
            }
        }

        // Bit 0 is section -1 (below min_y); bit (i + 1) maps to sections[i].
        for (arr_i, bit_idx) in sky_mask.set_bit_indices().into_iter().enumerate() {
            if bit_idx >= 1
                && (bit_idx - 1) < sections.len()
                && let Some(arr) = sky_arrays.get(arr_i)
            {
                sections[bit_idx - 1].sky_light = Some(arr.clone());
            }
        }
        for bit_idx in empty_sky_mask.set_bit_indices() {
            if bit_idx >= 1 && (bit_idx - 1) < sections.len() {
                sections[bit_idx - 1].sky_light = Some(Box::new([0u8; 2048]));
            }
        }
        for (arr_i, bit_idx) in block_mask.set_bit_indices().into_iter().enumerate() {
            if bit_idx >= 1
                && (bit_idx - 1) < sections.len()
                && let Some(arr) = block_arrays.get(arr_i)
            {
                sections[bit_idx - 1].block_light = Some(arr.clone());
            }
        }
        for bit_idx in empty_block_mask.set_bit_indices() {
            if bit_idx >= 1 && (bit_idx - 1) < sections.len() {
                sections[bit_idx - 1].block_light = Some(Box::new([0u8; 2048]));
            }
        }
    }

    Ok(DecodedChunk {
        cx,
        cz,
        min_y,
        sections,
    })
}

// ---------------------------------------------------------------------------
// Play Clientbound Packet Dispatcher
// ---------------------------------------------------------------------------

/// Decode a raw Play clientbound packet (`VarInt packet_id` + body).
pub fn decode_play_packet(
    raw: &[u8],
    proto: &ProtocolTable,
    dimension_min_y: Option<i32>,
) -> Result<DecodedPlayPacket> {
    if raw.is_empty() {
        return Ok(DecodedPlayPacket::Ignored);
    }
    let mut r = BinReader::new(raw);
    let packet_id = r.read_varint()?;
    let ids = &proto.play_ids;
    let modern_26 = proto.uses_modern_26_x_chunk();
    let vec_delta_move = proto.uses_vec_delta_entity_move();

    if packet_id == ids.level_chunk_with_light {
        let chunk = decode_level_chunk_with_light_body(&mut r, proto, dimension_min_y)?;
        return Ok(DecodedPlayPacket::ChunkWithLight(chunk));
    }

    if packet_id == ids.forget_level_chunk {
        let packed = r.read_i64_be()?;
        let cx = (packed & 0xFFFF_FFFF) as i32;
        let cz = ((packed >> 32) & 0xFFFF_FFFF) as i32;
        return Ok(DecodedPlayPacket::ForgetChunk { cx, cz });
    }

    if packet_id == ids.block_update {
        let packed = r.read_i64_be()?;
        let (x, y, z) = unpack_block_pos(packed);
        let state_id = r.read_varint()? as u32;
        return Ok(DecodedPlayPacket::BlockUpdate(BlockUpdate {
            x,
            y,
            z,
            state_id,
        }));
    }

    if packet_id == ids.section_blocks_update {
        let packed_sec = r.read_i64_be()?;
        let (sx, sy, sz) = unpack_section_pos(packed_sec);
        let count = r.read_varint()?;
        if !(0..=4096).contains(&count) {
            return Err(ReplayError::Protocol(format!(
                "Invalid section_blocks_update count {count}"
            )));
        }
        let mut updates = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let entry = r.read_varlong()? as u64;
            let rel = (entry & 0xFFF) as usize;
            let state_id = (entry >> 12) as u32;
            let lx = ((rel >> 8) & 0xF) as i32;
            let lz = ((rel >> 4) & 0xF) as i32;
            let ly = (rel & 0xF) as i32;
            updates.push(BlockUpdate {
                x: sx * 16 + lx,
                y: sy * 16 + ly,
                z: sz * 16 + lz,
                state_id,
            });
        }
        return Ok(DecodedPlayPacket::SectionBlocksUpdate(updates));
    }

    if packet_id == ids.set_time {
        let world_age = r.read_i64_be()?;
        let time_of_day = if modern_26 {
            let clock_count = r.read_varint()?.max(0) as usize;
            let mut chosen = world_age;
            for idx in 0..clock_count {
                let clock_id = r.read_varint()?;
                let total_ticks = r.read_varlong()?;
                let _partial_tick = r.read_f32_be()?;
                let _rate = r.read_f32_be()?;
                if clock_id == 0 || idx == 0 {
                    chosen = total_ticks;
                }
            }
            chosen
        } else {
            let day_time = r.read_i64_be()?;
            if r.remaining() > 0 {
                let _tick_day_time = r.read_bool()?;
            }
            day_time
        };
        return Ok(DecodedPlayPacket::SetTime {
            world_age,
            time_of_day,
        });
    }

    if packet_id == ids.game_event {
        let event_id = r.read_u8()?;
        let param = r.read_f32_be()?;
        return Ok(DecodedPlayPacket::GameEvent { event_id, param });
    }

    if packet_id == ids.player_info_update && ids.player_info_update >= 0 {
        return decode_player_info_update(&mut r, proto.protocol_version);
    }

    if packet_id == ids.add_entity {
        let entity_id = r.read_varint()?;
        let uuid = r.read_uuid()?;
        let entity_type = r.read_varint()? as u32;
        let x = r.read_f64_be()?;
        let y = r.read_f64_be()?;
        let z = r.read_f64_be()?;
        let (velocity, pitch_deg, yaw_deg, head_yaw_deg, extra) = if modern_26 {
            let vel = r.read_lp_vec3()?;
            let x_rot = byte_angle_to_deg(r.read_i8()?);
            let y_rot = byte_angle_to_deg(r.read_i8()?);
            let y_head = byte_angle_to_deg(r.read_i8()?);
            let extra = r.read_varint()?;
            (vel, x_rot, y_rot, y_head, extra)
        } else {
            let x_rot = byte_angle_to_deg(r.read_i8()?);
            let y_rot = byte_angle_to_deg(r.read_i8()?);
            let y_head = byte_angle_to_deg(r.read_i8()?);
            let extra = r.read_varint()?;
            let vx = (r.read_i16_be()? as f32) / 8000.0;
            let vy = (r.read_i16_be()? as f32) / 8000.0;
            let vz = (r.read_i16_be()? as f32) / 8000.0;
            (Vec3::new(vx, vy, vz), x_rot, y_rot, y_head, extra)
        };
        let is_player = entity_type == proto.player_entity_type_id;
        let kind = if is_player {
            EntityKind::Player
        } else {
            proto.entity_kind(entity_type)
        };
        let pos = DVec3::new(x, y, z);
        return Ok(DecodedPlayPacket::Entity(EntityEvent::Spawn(
            EntitySnapshot {
                entity_id,
                uuid: Some(uuid),
                entity_type,
                kind,
                is_player,
                is_local_player: false,
                name: None,
                username: None,
                skin_hash: None,
                slim_arms: false,
                position: pos,
                prev_position: pos,
                yaw_deg,
                prev_yaw_deg: yaw_deg,
                pitch_deg,
                head_yaw_deg,
                velocity,
                sneaking: false,
                invisible: false,
                item: None,
                item_rotation: 0,
                facing: extra.clamp(0, 5) as u8,
            },
        )));
    }

    if packet_id == ids.set_entity_data {
        let entity_id = r.read_varint()?;
        let data = read_entity_data(&mut r, proto);
        if data.is_empty() {
            return Ok(DecodedPlayPacket::Ignored);
        }
        return Ok(DecodedPlayPacket::Entity(EntityEvent::Data {
            entity_id,
            data,
        }));
    }

    if packet_id == ids.remove_entities {
        let count = r.read_varint()?;
        if !(0..=100_000).contains(&count) {
            return Err(ReplayError::Protocol(format!(
                "Invalid remove_entities count {count}"
            )));
        }
        let mut list = Vec::with_capacity(count as usize);
        for _ in 0..count {
            list.push(r.read_varint()?);
        }
        return Ok(DecodedPlayPacket::Entity(EntityEvent::Remove(list)));
    }

    if packet_id == ids.move_entity_pos || packet_id == ids.move_entity_pos_rot {
        let has_rot = packet_id == ids.move_entity_pos_rot;
        let entity_id = r.read_varint()?;
        let (dx, dy, dz) = if vec_delta_move {
            let packed_props = r.read_varint()?;
            let step_count = (packed_props as u32) >> 1;
            let mut sum_x = 0i64;
            let mut sum_y = 0i64;
            let mut sum_z = 0i64;
            if step_count == 0 {
                sum_x += r.read_i16_be()? as i64;
                sum_y += r.read_i16_be()? as i64;
                sum_z += r.read_i16_be()? as i64;
            } else {
                for _ in 0..step_count {
                    let _ticks = r.read_varint()?;
                    sum_x += r.read_i16_be()? as i64;
                    sum_y += r.read_i16_be()? as i64;
                    sum_z += r.read_i16_be()? as i64;
                }
            }
            (
                (sum_x as f64) / 4096.0,
                (sum_y as f64) / 4096.0,
                (sum_z as f64) / 4096.0,
            )
        } else {
            let xa = (r.read_i16_be()? as f64) / 4096.0;
            let ya = (r.read_i16_be()? as f64) / 4096.0;
            let za = (r.read_i16_be()? as f64) / 4096.0;
            (xa, ya, za)
        };
        let (yaw_deg, pitch_deg) = if has_rot {
            let y_rot = byte_angle_to_deg(r.read_i8()?);
            let x_rot = byte_angle_to_deg(r.read_i8()?);
            (Some(y_rot), Some(x_rot))
        } else {
            (None, None)
        };
        return Ok(DecodedPlayPacket::Entity(EntityEvent::MoveDelta {
            entity_id,
            dx,
            dy,
            dz,
            yaw_deg,
            pitch_deg,
        }));
    }

    if packet_id == ids.move_entity_rot {
        let entity_id = r.read_varint()?;
        let (yaw_deg, pitch_deg) = if vec_delta_move {
            let _on_ground = r.read_u8()?;
            let y_rot = byte_angle_to_deg(r.read_i8()?);
            let x_rot = byte_angle_to_deg(r.read_i8()?);
            (y_rot, x_rot)
        } else {
            let y_rot = byte_angle_to_deg(r.read_i8()?);
            let x_rot = byte_angle_to_deg(r.read_i8()?);
            let _on_ground = r.read_u8()?;
            (y_rot, x_rot)
        };
        return Ok(DecodedPlayPacket::Entity(EntityEvent::Rotate {
            entity_id,
            yaw_deg: Some(yaw_deg),
            pitch_deg: Some(pitch_deg),
            head_yaw_deg: None,
        }));
    }

    if packet_id == ids.rotate_head && ids.rotate_head >= 0 {
        let entity_id = r.read_varint()?;
        let head_yaw = byte_angle_to_deg(r.read_i8()?);
        return Ok(DecodedPlayPacket::Entity(EntityEvent::Rotate {
            entity_id,
            yaw_deg: None,
            pitch_deg: None,
            head_yaw_deg: Some(head_yaw),
        }));
    }

    if packet_id == ids.teleport_entity {
        let entity_id = r.read_varint()?;
        if proto.uses_position_move_rotation_teleport() {
            let x = r.read_f64_be()?;
            let y = r.read_f64_be()?;
            let z = r.read_f64_be()?;
            let vx = r.read_f64_be()? as f32;
            let vy = r.read_f64_be()? as f32;
            let vz = r.read_f64_be()? as f32;
            let y_rot = r.read_f32_be()?;
            let x_rot = r.read_f32_be()?;
            let relatives = r.read_i32_be()?;
            let _on_ground = r.read_u8()?;
            if (relatives & 0x7) == 0 {
                return Ok(DecodedPlayPacket::Entity(EntityEvent::MoveAbsolute {
                    entity_id,
                    position: DVec3::new(x, y, z),
                    yaw_deg: Some(y_rot),
                    pitch_deg: Some(x_rot),
                    head_yaw_deg: None,
                    velocity: Some(Vec3::new(vx, vy, vz)),
                }));
            }
            return Ok(DecodedPlayPacket::Ignored);
        } else {
            // MC 1.21.1 classic teleport_entity
            let x = r.read_f64_be()?;
            let y = r.read_f64_be()?;
            let z = r.read_f64_be()?;
            let y_rot = byte_angle_to_deg(r.read_i8()?);
            let x_rot = byte_angle_to_deg(r.read_i8()?);
            let _on_ground = r.read_u8()?;
            return Ok(DecodedPlayPacket::Entity(EntityEvent::MoveAbsolute {
                entity_id,
                position: DVec3::new(x, y, z),
                yaw_deg: Some(y_rot),
                pitch_deg: Some(x_rot),
                head_yaw_deg: None,
                velocity: None,
            }));
        }
    }

    if packet_id == ids.entity_position_sync && ids.entity_position_sync >= 0 && !vec_delta_move {
        let entity_id = r.read_varint()?;
        let x = r.read_f64_be()?;
        let y = r.read_f64_be()?;
        let z = r.read_f64_be()?;
        let vx = r.read_f64_be()? as f32;
        let vy = r.read_f64_be()? as f32;
        let vz = r.read_f64_be()? as f32;
        let y_rot = r.read_f32_be()?;
        let x_rot = r.read_f32_be()?;
        let _on_ground = r.read_u8()?;
        return Ok(DecodedPlayPacket::Entity(EntityEvent::MoveAbsolute {
            entity_id,
            position: DVec3::new(x, y, z),
            yaw_deg: Some(y_rot),
            pitch_deg: Some(x_rot),
            head_yaw_deg: None,
            velocity: Some(Vec3::new(vx, vy, vz)),
        }));
    }

    Ok(DecodedPlayPacket::Ignored)
}

fn decode_player_info_update(
    r: &mut BinReader<'_>,
    protocol_version: i32,
) -> Result<DecodedPlayPacket> {
    let actions_mask = r.read_u8()?;
    if (actions_mask & 0x01) == 0 {
        return Ok(DecodedPlayPacket::Ignored);
    }

    let entry_count = r.read_varint()?;
    if !(0..=10_000).contains(&entry_count) {
        return Err(ReplayError::Protocol(format!(
            "Invalid player_info_update entry count {entry_count}"
        )));
    }

    let mut profiles = Vec::with_capacity(entry_count as usize);
    for entry_idx in 0..entry_count {
        let uuid = r.read_uuid()?;
        let username = r.read_string()?;
        let (skin_hash, slim_arms) = read_game_profile_properties(r)?;
        profiles.push(PlayerProfile {
            uuid,
            username,
            skin_hash,
            slim_arms,
        });

        // If more entries follow, skip the remaining action fields for this entry
        if entry_idx + 1 < entry_count {
            if (actions_mask & 0x02) != 0 && r.read_bool()? {
                // INITIALIZE_CHAT: session UUID + expires_at + pub_key + key_sig
                r.skip(16 + 8)?;
                let pk_len = r.read_varint()?.max(0) as usize;
                r.skip(pk_len)?;
                let sig_len = r.read_varint()?.max(0) as usize;
                r.skip(sig_len)?;
            }
            if (actions_mask & 0x04) != 0 {
                let _gm = r.read_varint()?;
            }
            if (actions_mask & 0x08) != 0 {
                let _listed = r.read_bool()?;
            }
            if (actions_mask & 0x10) != 0 {
                let _latency = r.read_varint()?;
            }
            if (actions_mask & 0x20) != 0 && r.read_bool()? {
                // UPDATE_DISPLAY_NAME: nameless NBT TextComponent
                r.skip_nameless_nbt()?;
            }
            if (actions_mask & 0x40) != 0 && protocol_version >= 768 {
                let _list_order = r.read_varint()?;
            }
            if (actions_mask & 0x80) != 0 && protocol_version >= 769 {
                let _show_hat = r.read_bool()?;
            }
        }
    }

    if profiles.is_empty() {
        Ok(DecodedPlayPacket::Ignored)
    } else {
        Ok(DecodedPlayPacket::Entity(EntityEvent::PlayerProfiles(
            profiles,
        )))
    }
}

// ---------------------------------------------------------------------------
// Flashback Action Decoder
// ---------------------------------------------------------------------------

/// Decode one Flashback action record (`action_name` + raw payload bytes).
pub fn decode_flashback_action(
    action_name: &str,
    payload: &[u8],
    proto: &ProtocolTable,
    dimension_min_y: Option<i32>,
) -> Result<DecodedFlashbackAction> {
    match action_name {
        "flashback:action/next_tick" => Ok(DecodedFlashbackAction::NextTick),

        "flashback:action/level_chunk_cached" => {
            let mut r = BinReader::new(payload);
            let idx = r.read_varint()?;
            if idx < 0 {
                return Err(ReplayError::Protocol(format!(
                    "Negative level_chunk_cached index {idx}"
                )));
            }
            Ok(DecodedFlashbackAction::LevelChunkCached(idx as u32))
        }

        "flashback:action/game_packet" => {
            let pkt = decode_play_packet(payload, proto, dimension_min_y)?;
            Ok(DecodedFlashbackAction::GamePacket(pkt))
        }

        "flashback:action/create_local_player" => {
            let mut r = BinReader::new(payload);
            let uuid = r.read_uuid()?;
            let x = r.read_f64_be()?;
            let y = r.read_f64_be()?;
            let z = r.read_f64_be()?;
            let yaw = r.read_f32_be()?;
            let pitch = r.read_f32_be()?;
            let head_yaw = r.read_f32_be()?;
            let vx = r.read_f64_be()? as f32;
            let vy = r.read_f64_be()? as f32;
            let vz = r.read_f64_be()? as f32;
            // ByteBufCodecs.GAME_PROFILE
            let (name, skin_hash, slim_arms) = if r.remaining() >= 17 {
                let _profile_uuid = r.read_uuid()?;
                let pname = r.read_string().unwrap_or_default();
                let (hash, slim) = if r.remaining() > 0 {
                    read_game_profile_properties(&mut r).unwrap_or((None, false))
                } else {
                    (None, false)
                };
                (pname, hash, slim)
            } else {
                (String::new(), None, false)
            };
            Ok(DecodedFlashbackAction::CreateLocalPlayer {
                uuid,
                name,
                skin_hash,
                slim_arms,
                position: DVec3::new(x, y, z),
                yaw_deg: yaw,
                pitch_deg: pitch,
                head_yaw_deg: head_yaw,
                velocity: Vec3::new(vx, vy, vz),
            })
        }

        "flashback:action/move_entities" => {
            let mut r = BinReader::new(payload);
            let dim_count = r.read_varint()?.max(0) as usize;
            let mut events = Vec::new();
            for _ in 0..dim_count {
                let _dim_id = r.read_string()?;
                let entity_count = r.read_varint()?.max(0) as usize;
                events.reserve(entity_count);
                for _ in 0..entity_count {
                    let entity_id = r.read_varint()?;
                    let x = r.read_f64_be()?;
                    let y = r.read_f64_be()?;
                    let z = r.read_f64_be()?;
                    let yaw = r.read_f32_be()?;
                    let pitch = r.read_f32_be()?;
                    let head_yaw = r.read_f32_be()?;
                    let _on_ground = r.read_u8()?;
                    events.push(EntityEvent::MoveAbsolute {
                        entity_id,
                        position: DVec3::new(x, y, z),
                        yaw_deg: Some(yaw),
                        pitch_deg: Some(pitch),
                        head_yaw_deg: Some(head_yaw),
                        velocity: None,
                    });
                }
            }
            Ok(DecodedFlashbackAction::MoveEntities(events))
        }

        "flashback:action/accurate_player_position_optional" => {
            let mut r = BinReader::new(payload);
            let entity_id = r.read_varint()?;
            let sample_count = r.read_varint()?.max(0) as usize;
            if sample_count == 0 {
                return Ok(DecodedFlashbackAction::Ignored);
            }
            let mut last = (DVec3::ZERO, 0.0f32, 0.0f32);
            for _ in 0..sample_count {
                let x = r.read_f64_be()?;
                let y = r.read_f64_be()?;
                let z = r.read_f64_be()?;
                let yaw = r.read_f32_be()?;
                let pitch = r.read_f32_be()?;
                last = (DVec3::new(x, y, z), yaw, pitch);
            }
            Ok(DecodedFlashbackAction::AccuratePlayerPosition {
                entity_id,
                position: last.0,
                yaw_deg: last.1,
                pitch_deg: last.2,
            })
        }

        _ => Ok(DecodedFlashbackAction::Ignored),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_all_four_embedded_tables_and_nearest_fallback() {
        let p26_3 = ProtocolTable::for_protocol(777);
        assert_eq!(p26_3.protocol_version, 777);
        assert_eq!(p26_3.play_ids.level_chunk_with_light, 46);
        assert_eq!(p26_3.block_states.len(), 35_723);
        assert!(p26_3.uses_byte_array_light_bitsets());

        let p26_1 = ProtocolTable::for_protocol(775);
        assert_eq!(p26_1.protocol_version, 775);
        assert_eq!(p26_1.play_ids.level_chunk_with_light, 45);
        assert_eq!(p26_1.block_states.len(), 29_873);
        assert!(p26_1.uses_modern_26_x_chunk());
        assert!(!p26_1.uses_byte_array_light_bitsets());
        assert!(!p26_1.uses_vec_delta_entity_move());

        let p21_4 = ProtocolTable::for_protocol(769);
        assert_eq!(p21_4.protocol_version, 769);
        assert_eq!(p21_4.play_ids.level_chunk_with_light, 40);
        assert_eq!(p21_4.block_states.len(), 27_866);

        let p21_1 = ProtocolTable::for_protocol(767);
        assert_eq!(p21_1.protocol_version, 767);
        assert_eq!(p21_1.play_ids.level_chunk_with_light, 39);
        assert_eq!(p21_1.block_states.len(), 26_684);

        // Nearest fallback should never panic or error
        assert_eq!(ProtocolTable::for_protocol(776).protocol_version, 777);
        assert_eq!(ProtocolTable::for_protocol(774).protocol_version, 775);
        assert_eq!(ProtocolTable::for_protocol(768).protocol_version, 769);
        assert_eq!(ProtocolTable::for_protocol(765).protocol_version, 767);
    }

    #[test]
    fn parses_mojang_textures_b64_skin_hash_and_slim_model() {
        // {"textures":{"SKIN":{"url":"http://textures.minecraft.net/texture/abcd1234ef56","metadata":{"model":"slim"}}}}
        let b64 = "eyJ0ZXh0dXJlcyI6eyJTS0lOIjp7InVybCI6Imh0dHA6Ly90ZXh0dXJlcy5taW5lY3JhZnQubmV0L3RleHR1cmUvYWJjZDEyMzRlZjU2IiwibWV0YWRhdGEiOnsibW9kZWwiOiJzbGltIn19fX0=";
        let (hash, slim) = parse_skin_from_textures_b64(b64);
        assert_eq!(hash.as_deref(), Some("abcd1234ef56"));
        assert!(slim);
    }

    #[test]
    fn unpacks_signed_block_and_section_positions() {
        let pack_block = |x: i32, y: i32, z: i32| -> i64 {
            (((x as i64) & 0x3FF_FFFF) << 38)
                | (((z as i64) & 0x3FF_FFFF) << 12)
                | ((y as i64) & 0xFFF)
        };
        for &(x, y, z) in &[
            (0, 0, 0),
            (1974, 49, 1251),
            (-12345, -64, -98765),
            (33_554_431, 2047, -33_554_432),
        ] {
            assert_eq!(unpack_block_pos(pack_block(x, y, z)), (x, y, z));
        }

        let pack_sec = |sx: i32, sy: i32, sz: i32| -> i64 {
            (((sx as i64) & 0x3F_FFFF) << 42)
                | (((sz as i64) & 0x3F_FFFF) << 20)
                | ((sy as i64) & 0xF_FFFF)
        };
        for &(sx, sy, sz) in &[(123, 3, 78), (-50, -4, -120), (0, 0, 0)] {
            assert_eq!(unpack_section_pos(pack_sec(sx, sy, sz)), (sx, sy, sz));
        }
    }

    #[test]
    fn decodes_1_21_4_chunk_and_play_packets() {
        let p21 = ProtocolTable::mc_1_21_4();

        fn write_varint(out: &mut Vec<u8>, value: i32) {
            let mut v = value as u32;
            loop {
                if (v & !0x7Fu32) == 0 {
                    out.push(v as u8);
                    return;
                }
                out.push(((v & 0x7F) | 0x80) as u8);
                v >>= 7;
            }
        }

        let mut sec = Vec::new();
        sec.extend_from_slice(&4096i16.to_be_bytes());
        sec.push(0);
        write_varint(&mut sec, 1);
        write_varint(&mut sec, 0);
        sec.push(0);
        write_varint(&mut sec, 0);
        write_varint(&mut sec, 0);

        let mut pkt = Vec::new();
        write_varint(&mut pkt, p21.play_ids.level_chunk_with_light);
        pkt.extend_from_slice(&(-5i32).to_be_bytes());
        pkt.extend_from_slice(&12i32.to_be_bytes());
        pkt.push(0x0A);
        pkt.push(0x00);
        write_varint(&mut pkt, sec.len() as i32);
        pkt.extend_from_slice(&sec);
        write_varint(&mut pkt, 0);
        write_varint(&mut pkt, 1);
        pkt.extend_from_slice(&2u64.to_be_bytes());
        write_varint(&mut pkt, 0);
        write_varint(&mut pkt, 0);
        write_varint(&mut pkt, 0);
        write_varint(&mut pkt, 1);
        write_varint(&mut pkt, 2048);
        pkt.extend_from_slice(&[0xFFu8; 2048]);
        write_varint(&mut pkt, 0);

        let chunk = decode_cached_chunk_packet(&pkt, &p21, Some(0)).unwrap();
        assert_eq!((chunk.cx, chunk.cz, chunk.min_y), (-5, 12, 0));
        assert_eq!(chunk.sections.len(), 1);
        assert_eq!(chunk.get_block(7, 3, 9), 1);
        assert_eq!(p21.block_name(chunk.get_block(7, 3, 9)), "minecraft:stone");
        assert_eq!(chunk.sections[0].sky_light_at(7, 3, 9), 15);
    }
}
