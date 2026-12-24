//! Stage Replay — Flashback archive reader, Minecraft protocol decoder,
//! virtual clip stitcher, async background streamer, and ModsUndBots session importer.

pub mod archive;
pub mod async_player;
pub mod entity_data;
pub mod mub_import;
pub mod protocol;
pub mod stitcher;
pub mod survey;
pub mod types;

pub use archive::{
    ArchiveCacheStats, CACHE_BUCKET_SIZE, DEFAULT_BUCKET_CACHE_BYTES, FLASHBACK_MAGIC,
    FlashbackArchive, ParsedSegment, RawAction, infer_protocol_version, parse_flashback_segment,
};
pub use async_player::{AsyncReplayEvent, AsyncReplayStream};
pub use entity_data::EntityData;
pub use mub_import::{
    MubClipSummary, MubReplaySession, default_mub_replays_dir, scan_default_mub_replays,
    scan_default_mub_summaries, scan_mub_replays_dir,
};
pub use protocol::{
    BinReader, BlockStateEntry, DecodedFlashbackAction, DecodedPlayPacket, PlayPacketIds,
    ProtocolTable, SUPPORTED_PROTOCOLS, classify_entity_kind, decode_cached_chunk_packet,
    decode_flashback_action, decode_level_chunk_with_light_body, decode_play_packet,
    parse_skin_from_textures_b64, peek_chunk_coords, unpack_block_pos, unpack_section_pos,
};
pub use stitcher::{VirtualClip, VirtualTimelinePlayer};
pub use survey::{PlayerTrail, Survey, SurveyProgress};
pub use types::{
    BlockUpdate, ChunkSection, DecodedChunk, EntityEvent, EntityKind, EntitySnapshot,
    FlashbackMetadata, LocalPlayerPov, PlayerProfile, ReplayError, ReplayFrameDelta, ReplayMarker,
    Result, SegmentInfo,
};
