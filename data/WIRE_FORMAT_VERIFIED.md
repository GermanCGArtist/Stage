# Verified Flashback 0.50.0 & Minecraft 26.3 (Proto 777) Wire Format

Verified directly against:
- Unobfuscated `26.3.jar` (`world_version = 5023`, `protocol_version = 777`) via Mojang `net.minecraft.data.Main --reports` and JVM classfile bytecode inspection
- `1.21.4.jar` (`world_version = 4189`, `protocol_version = 769`) via `net.minecraft.data.Main --reports`
- `Flashback-0.50.0-for-MC26.3.jar` (`com/moulberry/flashback/...`)
- Real recording `seg_0003_main_manhat_01.zip` (1,645/1,645 cached chunks decoded with 0 byte-boundary errors; 193 chunks with 4,638 block entities; all action records verified)

---

## 1. Generated Data Tables in `f:\workflow\Stage\data\`

- `mc_26_3_protocol.json`: Official MC 26.3 (proto 777, `data_version = 5023`) `configuration` & `play` (`clientbound`/`serverbound`) packet IDs, `entity_types` (161 entries, `minecraft:player = 159`), `block_entity_types` (49 entries), and `heightmap_types`.
- `mc_26_3_blockstates.tsv`: 35,723 contiguous lines (`state_id` `0..35722`) across 1,286 blocks in exact `Block.BLOCK_STATE_REGISTRY` order. Format (no header):
  ```text
  <state_id>\t<block_name>\t<sorted_comma_separated_k=v_properties>
  ```
  Example: `0\tminecraft:air\t`, `1\tminecraft:stone\t`, `9\tminecraft:grass_block\tsnowy=false`.
- `mc_1_21_4_protocol.json` & `mc_1_21_4_blockstates.tsv`: Official MC 1.21.4 (proto 769, `data_version = 4189`) tables (1,095 blocks, 27,866 states, `minecraft:player = 147`).
- `mc_26_1_1_protocol.json` & `mc_26_1_1_blockstates.tsv`: Official MC 26.1.1 (proto 775, `data_version = 4788`) tables (1,168 blocks, 29,873 states, 141 play CB, 20 config CB).
- `mc_1_21_1_protocol.json` & `mc_1_21_1_blockstates.tsv`: Official MC 1.21.1 (proto 767, `data_version = 3955`) tables (1,060 blocks, 26,684 states, 124 play CB, 17 config CB).

---

## 2. Flashback `.zip` / Directory Container Layout

1. `metadata.json`:
   - Real MC 26.3 clips use snake_case (`version_string`, `data_version`, `protocol_version`, `total_ticks`, `chunks`, `modVersions`, `customNamespacesForRegistries`, optional `replayMarkers`). Older/synthetic clips may use camelCase (`totalTicks`, `dataVersion`). Accept both.
   - `chunks`: ordered map `{ "c0.flashback": { "duration": 2036, "forcePlaySnapshot": false }, ... }` in playback order (`c0.flashback`, `c1.flashback`, ...).
2. `level_chunk_caches/{bucket_idx}` (10,000 packets per bucket; legacy single file `level_chunk_cache` in old recordings):
   - Sequential packets: `[u32_be packet_len][u8[packet_len] raw_packet_bytes]`.
   - Each `raw_packet_bytes` is a complete Play clientbound `minecraft:level_chunk_with_light` packet starting with `VarInt packet_id` (`46` / `0x2E` in MC 26.3 proto 777; `40` / `0x28` in MC 1.21.4 proto 769).
3. `cN.flashback` Binary Stream:
   - `i32_be FLASHBACK_MAGIC = -679417724` (`0xD780E884` as `u32`; note `mub-core/src/replay.rs` has a comment mentioning `0xD7814F84` which is a comment typo—the actual `i32` constant `-679417724` is `0xD780E884`).
   - `VarInt action_count`, followed by `action_count` MC strings (`VarInt utf8_len` + `utf8_bytes`).
     Observed in `seg_0003_main_manhat_01.zip`:
     - `0`: `flashback:action/next_tick`
     - `1`: `flashback:action/game_packet`
     - `2`: `flashback:action/configuration_packet`
     - `3`: `flashback:action/create_local_player`
     - `4`: `flashback:action/move_entities`
     - `5`: `flashback:action/level_chunk_cached`
     - `6`: `flashback:action/accurate_player_position_optional`
     - `7`: `flashback:action/real_time_clock_optional`
     - `8`: `flashback:action/pov_changes_optional`
   - `i32_be snapshot_size`: byte length of the initial snapshot block immediately following this 4-byte field.
   - Repeating records until EOF: `[VarInt action_id][i32_be payload_len][u8[payload_len] payload]`.
     - Records whose start offset `< snapshot_end` belong to the initial snapshot (applied atomically when seeking to `cN.flashback`).
     - Records at `>= snapshot_end` are the tick-by-tick stream.

---

## 3. Verified Flashback Action Payloads

- `flashback:action/next_tick`: 0-byte payload; advances tick counter by 1.
- `flashback:action/level_chunk_cached`: `VarInt cache_index` (global 0-based index; bucket `= cache_index / 10_000`, packet within bucket `= cache_index % 10_000`).
- `flashback:action/game_packet`: `VarInt packet_id` + Play clientbound packet body.
- `flashback:action/configuration_packet`: `VarInt packet_id` + Configuration clientbound packet body.
- `flashback:action/create_local_player` (`ReplayGamePacketHandler.handleCreateLocalPlayer`):
  - `uuid: u128_be` (16 bytes)
  - `x: f64_be, y: f64_be, z: f64_be`
  - `yaw: f32_be, pitch: f32_be, head_yaw: f32_be`
  - `vx: f64_be, vy: f64_be, vz: f64_be`
  - `game_profile`: `ByteBufCodecs.GAME_PROFILE` (`uuid: u128_be`, `name: McString`, `VarInt prop_count`, each `name: McString, value: McString, bool has_sig, [McString sig]`)
  - `game_type: VarInt` (`0=survival, 1=creative, 2=adventure, 3=spectator`)
- `flashback:action/move_entities` (`ReplayServer.handleMoveEntities`):
  - `dimension_count: VarInt`
  - Per dimension: `dimension_id: McString` (e.g. `"minecraft:overworld"`), `entity_count: VarInt`
  - Per entity: `entity_id: VarInt`, `x: f64_be, y: f64_be, z: f64_be, yaw: f32_be, pitch: f32_be, head_yaw: f32_be, on_ground: u8` (37 bytes after `entity_id`).
- `flashback:action/accurate_player_position_optional` (`FlashbackAccurateEntityPosition`):
  - `entity_id: VarInt`
  - `sample_count: VarInt`
  - Per sample (32 bytes): `x: f64_be, y: f64_be, z: f64_be, yaw: f32_be, pitch: f32_be`.
- `flashback:action/pov_changes_optional` (`ActionPovChanges`):
  - `player_uuid: u128_be`, `packet_count: VarInt`, then `packet_count` × `(VarInt len, u8[len] raw_game_packet)`.

---

## 4. Verified MC 26.3 (Protocol 777) Play Clientbound Packet Layouts

### 4.1 `minecraft:level_chunk_with_light` (`46` / `0x2E`)

Inside `level_chunk_caches/{bucket}` (and if sent inline via `game_packet`):
1. `packet_id: VarInt` (`46`)
2. `chunk_x: i32_be`, `chunk_z: i32_be`
3. **Heightmaps (`ClientboundLevelChunkPacketData.HEIGHTMAPS_STREAM_CODEC`)** — **NOT NBT in 26.3**:
   - `count: VarInt`
   - `count` × `(heightmap_type: VarInt, long_count: VarInt, data: i64_be[long_count])`
   - `Heightmap$Types`: `0=WORLD_SURFACE_WG`, `1=WORLD_SURFACE`, `2=OCEAN_FLOOR_WG`, `3=OCEAN_FLOOR`, `4=MOTION_BLOCKING`, `5=MOTION_BLOCKING_NO_LEAVES`.
4. **Chunk Sections Buffer**:
   - `buffer_len: VarInt`, followed by `buffer_len` bytes containing `N` sequential `LevelChunkSection`s (Overworld `-64..319` = 24 sections):
     - `non_empty_block_count: i16_be`
     - `fluid_count: i16_be` *(4 header bytes total per section in 26.3)*
     - `states: PalettedContainer<BlockState>` (4,096 entries; index `= (y << 8) | (z << 4) | x` with `x,y,z in 0..15`):
       - `bpe: u8` (`bits_per_entry`)
       - If `bpe == 0`: `single_state_id: VarInt`, **0 longs**!
       - Else if `1 <= bpe <= 8` (`LinearPalette` for `1..4`, `HashMapPalette` for `5..8`):
         - `palette_len: VarInt`, `palette: VarInt[palette_len]` (global `state_id`s)
         - `data: u64_be[ceil(4096 / floor(64 / bpe))]` (**`writeFixedSizeLongArray` — NO `VarInt` length prefix!**)
       - Else (`bpe > 8`, `GlobalPalette`, 15 bits):
         - **No palette list**; directly `data: u64_be[ceil(4096 / floor(64 / bpe))]` containing global `state_id`s.
       - Bit unpacking within each `u64_be`: entries do not span across `u64` boundaries; `slot_k = (long_val >> (k * bpe)) & ((1 << bpe) - 1)` for `k in 0..floor(64 / bpe)`.
     - `biomes: PalettedContainer<Biome>` (64 entries, 4x4x4):
       - Same `PalettedContainer` wire layout with `entry_count = 64` and palette threshold `bpe <= 3` (indirect) vs `bpe > 3` (global).
5. **Block Entities (`ClientboundLevelChunkPacketData$BlockEntityInfo`)**:
   - `count: VarInt`
   - Per block entity:
     - `packed_xz: u8` (`local_x = (packed_xz >> 4) & 0xF`, `local_z = packed_xz & 0xF`)
     - `y: i16_be`
     - `block_entity_type: VarInt`
     - `tag: Optional<CompoundTag>`: encoded directly as NBT root tag byte (`0x00` = absent, `0x0A` = nameless `TAG_Compound` payload until matching `TAG_End`) — **NO separate boolean byte before `0x00`/`0x0A`!**
6. **Light Data (`ClientboundLightUpdatePacketData`)**:
   - Four `BitSet`s (`sky_y_mask`, `block_y_mask`, `empty_sky_y_mask`, `empty_block_y_mask`) encoded via `ByteBufCodecs.BIT_SET`:
     - **`VarInt byte_len` + `u8[byte_len]`** (`BitSet.toByteArray()`, little-endian bit order — **NOT `long[]`!**).
   - `sky_updates_count: VarInt`, then `sky_updates_count` × `(VarInt len /* 2048 */, u8[2048])`.
   - `block_updates_count: VarInt`, then `block_updates_count` × `(VarInt len /* 2048 */, u8[2048])`.

### 4.2 Other Key Play Clientbound Packets (Proto 777)

| Packet | ID | Verified Wire Layout |
|---|---|---|
| `minecraft:block_update` | `8` (`0x08`) | `packed_pos: i64_be` (`x = signed_26(v >> 38)`, `z = signed_26((v >> 12) & 0x3FFFFFF)`, `y = signed_12(v & 0xFFF)`), `state_id: VarInt` |
| `minecraft:section_blocks_update` | `86` (`0x56`) | `packed_sec: i64_be` (`sx = signed_22(v >> 42)`, `sz = signed_22((v >> 20) & 0x3FFFFF)`, `sy = signed_20(v & 0xFFFFF)`), `count: VarInt`, `count` × `entry: VarLong` (`rel = entry & 0xFFF`, `state_id = entry >> 12`, `lx=(rel>>8)&0xF`, `lz=(rel>>4)&0xF`, `ly=rel&0xF`) |
| `minecraft:forget_level_chunk` | `38` (`0x26`) | `packed_chunk: i64_be` (`chunk_x = (v & 0xFFFFFFFF) as i32`, `chunk_z = ((v >> 32) & 0xFFFFFFFF) as i32`) |
| `minecraft:set_time` | `115` (`0x73`) | `game_time: i64_be`, `clock_count: VarInt`, `clock_count` × `(clock_id: VarInt, total_ticks: VarLong, partial_tick: f32_be, rate: f32_be)` *(Note: clock `0` = overworld day clock)* |
| `minecraft:game_event` | `39` (`0x27`) | `event_id: u8` (`1=START_RAINING, 2=STOP_RAINING, 7=RAIN_LEVEL_CHANGE, 8=THUNDER_LEVEL_CHANGE`), `param: f32_be` |
| `minecraft:add_entity` | `1` (`0x01`) | `entity_id: VarInt`, `uuid: u128_be`, `entity_type: VarInt`, `x/y/z: f64_be`, `movement: LpVec3` (`b0: u8`; if `b0==0` zero; else `b1: u8, b2: u32_be` + `VarInt` if `(b0&4)!=0`), `x_rot: i8`, `y_rot: i8`, `y_head_rot: i8`, `data: VarInt` |
| `minecraft:remove_entities` | `78` (`0x4E`) | `count: VarInt`, `entity_ids: VarInt[count]` |
| `minecraft:move_entity_pos` | `54` (`0x36`) | `entity_id: VarInt`, `packed_props: VarInt` (`on_ground = (p & 1) != 0`, `step_count = (p as u32) >> 1`), `VecDelta` (if `step_count == 0`: `xa, ya, za: i16_be`; else `step_count` × `(ticks: VarInt, xa, ya, za: i16_be)`) |
| `minecraft:move_entity_pos_rot` | `55` (`0x37`) | Same as `move_entity_pos` + `y_rot: i8, x_rot: i8` |
| `minecraft:move_entity_rot` | `57` (`0x39`) | `entity_id: VarInt`, `on_ground: u8`, `y_rot: i8`, `x_rot: i8` |
| `minecraft:teleport_entity` | `128` (`0x80`) | `entity_id: VarInt`, `pos: 3×f64_be`, `vel: 3×f64_be`, `y_rot: f32_be`, `x_rot: f32_be`, `relatives: i32_be`, `on_ground: u8` |
| `minecraft:entity_position_sync` | `35` (`0x23`) | `entity_id: VarInt`, `PositionPath`, `y_rot: f32_be`, `x_rot: f32_be`, `on_ground: u8` |

---

## 5. Real Replay Verification Proof (`seg_0003_main_manhat_01.zip`)

Executed via `python f:\workflow\Stage\scripts\extract_mc_data.py`:
- **Cached chunks decoded**: `1,645 / 1,645` (every packet consumed to exact `len(pkt)` byte boundary)
- **Block entities parsed**: `4,638` across `193` chunks
- **Sample decoded chunks**:
  - `Chunk (123, 78)`: 24 sections, 31,118 non-air blocks — top: `minecraft:deepslate` (13,817), `minecraft:stone` (11,013), `minecraft:dirt` (1,019), `minecraft:andesite` (1,013), `minecraft:tuff` (943), `minecraft:granite` (879)
  - `Chunk (123, 77)`: 24 sections, 29,708 non-air blocks — top: `minecraft:stone` (12,288), `minecraft:deepslate` (10,259), `minecraft:tuff` (1,249), `minecraft:andesite` (1,164), `minecraft:diorite` (1,086)
  - `Chunk (122, 78)`: 24 sections, 27,300 non-air blocks — top: `minecraft:deepslate` (12,786), `minecraft:stone` (8,250), `minecraft:andesite` (1,531), `minecraft:granite` (1,053), `minecraft:bedrock` (755)
  - `Chunk (124, 78)`: 24 sections, 25,831 non-air blocks — top: `minecraft:deepslate` (10,570), `minecraft:stone` (9,470), `minecraft:tuff` (1,310), `minecraft:granite` (818), `minecraft:bedrock` (752)
  - `Chunk (123, 79)`: 24 sections, 21,675 non-air blocks — top: `minecraft:deepslate` (10,023), `minecraft:stone` (6,838), `minecraft:granite` (927), `minecraft:dirt` (816), `minecraft:tuff` (789), `minecraft:bedrock` (759)
- **Play actions & packets in `c0.flashback`**:
  - `create_local_player`: `manhat_01` at `(1974.46, 49.00, 1251.50)` (inside chunk `(123, 78)`)
  - `set_time` (id `115`): `37/37` bytes consumed, `game_time=633401081`, clock `0` `totalTicks=957921521`
  - `block_update` (id `8`): `10/10` bytes consumed, `state=9 (minecraft:grass_block)`
  - `section_blocks_update` (id `86`): `16/16` bytes consumed, `minecraft:grass_block`
  - `move_entities`: `9578/9578` bytes consumed (`245` entities in `minecraft:overworld`)
  - `accurate_player_position_optional`: `131/131` bytes consumed (`4` sub-tick samples)

---

## 6. MC `26.1.1` (Proto 775) Wire Differences vs `26.3` (Proto 777)

Verified directly against `26.1.1.jar` bytecode and `F:\bestes_projekt_1.19\flashback\data\2026-08-05T21_33.zip`:

1. **`ClientboundLightUpdatePacketData` `BitSet` Encoding (CRITICAL)**:
   - **MC `26.1.1` (proto 775) and earlier (`1.21.4`, `1.21.1`)**: Uses `FriendlyByteBuf.writeBitSet()` = **`VarInt long_len` + `i64_be[long_len]`** (`BitSet.toLongArray()`).
   - **MC `26.3` (proto 777)**: Uses `ByteBufCodecs.BIT_SET` = **`VarInt byte_len` + `u8[byte_len]`** (`BitSet.toByteArray()`).
2. **`ClientboundMoveEntityPacket$Pos` / `PosRot`**:
   - **MC `26.1.1` (proto 775)**: `entity_id: VarInt`, `xa: i16_be, ya: i16_be, za: i16_be` (1/4096 block fixed-point deltas), `[y_rot: i8, x_rot: i8]`, `on_ground: u8` (NO `packed_props`, NO `VecDelta`).
   - **MC `26.3` (proto 777)**: `entity_id: VarInt`, `packed_props: VarInt`, `VecDelta`, `[y_rot: i8, x_rot: i8]`.
3. **`ClientboundEntityPositionSyncPacket`**:
   - **MC `26.1.1` (proto 775)**: `entity_id: VarInt`, `PositionMoveRotation` (`3×f64_be pos`, `3×f64_be vel`, `y_rot: f32_be`, `x_rot: f32_be`), `on_ground: u8`.
   - **MC `26.3` (proto 777)**: `entity_id: VarInt`, `PositionPath`, `y_rot: f32_be`, `x_rot: f32_be`, `on_ground: u8`.
4. **Shared with `26.3` (identical in `26.1.1` and `26.3`)**:
   - `LevelChunkSection`: `i16_be non_empty_block_count` + `i16_be fluid_count` (4B header) + `PalettedContainer<BlockState>` (`writeFixedSizeLongArray`, no `VarInt` array length) + `PalettedContainer<Biome>`.
   - `ClientboundLevelChunkPacketData`: non-NBT heightmaps (`VarInt count + (VarInt type, VarInt long_len, i64_be[])`), `BlockEntityInfo` (`0x00` / `0x0A` `Optional<CompoundTag>`).
   - `ClientboundAddEntityPacket`: `LpVec3` velocity.
   - `ClientboundSetTimePacket`: `i64_be game_time` + `Map<WorldClock, ClockNetworkState>`.
5. **Key Play Clientbound Packet IDs Across Versions**:

| Packet | `26.3` (777) | `26.1.1` (775) | `1.21.4` (769) | `1.21.1` (767) |
|---|---|---|---|---|
| `minecraft:add_entity` | `1` | `1` | `1` | `1` |
| `minecraft:block_update` | `8` | `8` | `9` | `9` |
| `minecraft:entity_position_sync` | `35` | `35` | `32` | `—` |
| `minecraft:forget_level_chunk` | `38` | `37` | `34` | `33` |
| `minecraft:game_event` | `39` | `38` | `35` | `34` |
| `minecraft:level_chunk_with_light` | `46` | `45` | `40` | `39` |
| `minecraft:light_update` | `49` | `48` | `43` | `42` |
| `minecraft:login` | `50` | `49` | `44` | `43` |
| `minecraft:move_entity_pos` | `54` | `53` | `47` | `46` |
| `minecraft:move_entity_pos_rot` | `55` | `54` | `48` | `47` |
| `minecraft:move_entity_rot` | `57` | `56` | `50` | `48` |
| `minecraft:player_info_update` | `71` | `70` | `64` | `62` |
| `minecraft:remove_entities` | `78` | `77` | `71` | `66` |
| `minecraft:respawn` | `84` | `82` | `76` | `71` |
| `minecraft:section_blocks_update` | `86` | `84` | `78` | `73` |
| `minecraft:set_entity_data` | `101` | `99` | `93` | `88` |
| `minecraft:set_time` | `115` | `113` | `107` | `100` |
| `minecraft:teleport_entity` | `128` | `125` | `119` | `112` |

---

## 7. Streaming Verification of 2.15 GB `2026-08-05T21_33.zip` (`26.1.1`, Proto 775)

Streamed via `zipfile.ZipFile.open(...)` without loading the 2.15 GB archive (`73` zip entries, `37` `c0..c36.flashback` segments, `34` `level_chunk_caches/0..33` buckets, `total_ticks = 221,022`):
- **`c0.flashback` magic**: `-679417724` (`0xD780E884`), `snapshot_size = 209,148`
- **Local player (`create_local_player`)**: `rablco` at `(1583.93, 66.00, 4931.59)`, `yaw = 16.13`, `pitch = -0.89` (inside chunk `(98, 308)`)
- **Cached chunks (`25 / 25` sampled from `level_chunk_caches/0`, `pkt_id = 45`)**: every packet decoded to exact `len(pkt)` byte boundary:
  - `Chunk (98, 308)`: 24 sections, 4 block entities, 33,424 non-air — top: `deepslate` (13,719), `stone` (8,646), `tuff` (1,933), `sandstone` (1,596), `andesite` (1,558)
  - `Chunk (98, 307)`: 24 sections, 11 block entities, 33,587 non-air — top: `deepslate` (14,527), `stone` (9,171), `sandstone` (2,372), `tuff` (1,278), `granite` (926)
  - `Chunk (97, 308)`: 24 sections, 0 block entities, 33,085 non-air — top: `deepslate` (15,412), `stone` (7,927), `orange_terracotta` (1,288), `red_terracotta` (1,280), `diorite` (1,206)
  - `Chunk (99, 308)`: 24 sections, 19 block entities, 32,615 non-air — top: `deepslate` (14,137), `stone` (7,161), `sandstone` (3,722), `tuff` (1,742), `diorite` (1,295)
  - `Chunk (98, 309)`: 24 sections, 37 block entities, 32,153 non-air — top: `deepslate` (12,953), `stone` (7,622), `sandstone` (1,994), `tuff` (1,175), `diorite` (992)

---

## 8. `seg_0003_main_manhat_01.zip` Ticks `0..=400` Chunk Completeness Audit

- **`level_chunk_cached` actions in ticks `0..=400`**: `1,457` total (`211` in snapshot header + `1,001` at tick `0` before first `next_tick` = `1,212` chunks arriving by tick `0`, plus `245` across ticks `1..=400`).
  - *Root cause note for `stage-world`*: `1,212` chunks arrive at tick 0, far exceeding a small per-frame `max_dispatch` cap, confirming why `WorldMeshManager::plan_jobs` must **retain** undispatched dirty chunks instead of clearing `dirty_chunks` upfront.
- **Inline `game_packet` `minecraft:level_chunk_with_light`**: `0`
- **`minecraft:forget_level_chunk`**: `0`
- **All `39,480` sections across `1,645` cached chunks**:
  - `pure_water_secs = 6` (sections containing only `minecraft:water` + air)
  - `zero_nonempty_with_fluid = 0`, `zero_nonempty_with_nonair = 0` (`non_empty_block_count` is always `> 0` whenever water or blocks exist).

---

## 9. Item Lists

`mc_*_items.txt` holds the item names of a version in registry order, so the line number (from 0) is the item id in `minecraft:set_entity_data` item stacks. `scripts/extract_mc_data.py` writes them next to the block state tables.
