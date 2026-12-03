#!/usr/bin/env python3
"""
Generate synthetic Flashback (.zip) replay clips, .manhattan-clip.json sidecars,
and a stage-demo-session.json manifest compatible with ModsUndBots (mub-core/src/replay.rs)
and Stage.

Standard-library Python 3 only (no third-party dependencies).
"""

import argparse
import hashlib
import json
import os
import struct
import sys
import uuid
import zipfile
from typing import Any, Dict, List, Optional, Tuple

FLASHBACK_MAGIC_I32 = -679417724  # Exact i32 value in mub-core/src/replay.rs (0xD780E884)
FLASHBACK_MAGIC_U32 = FLASHBACK_MAGIC_I32 & 0xFFFFFFFF
CACHE_BUCKET_SIZE = 10_000
ACTION_NEXT_TICK = "flashback:action/next_tick"
ACTION_LEVEL_CHUNK_CACHED = "flashback:action/level_chunk_cached"
ACTION_GAME_PACKET = "flashback:action/game_packet"
ACTION_POV_CHANGES = "flashback:action/pov_changes"

MC_VERSION = "1.21.4"
DATA_VERSION_1_21_4 = 4189
FLASHBACK_VERSION = "0.50.0"

MARKER_COLOR_HANDOFF = 0xC084FC
MARKER_COLOR_ROTATION = 0x38BDF8


def write_varint(value: int) -> bytes:
    """Encode a 32-bit signed integer as an unsigned 32-bit LEB128 VarInt."""
    v = value & 0xFFFFFFFF
    out = bytearray()
    while True:
        if (v & ~0x7F) == 0:
            out.append(v)
            return bytes(out)
        out.append((v & 0x7F) | 0x80)
        v >>= 7


def read_varint(data: bytes, pos: int) -> Tuple[int, int]:
    """Decode a VarInt from `data` starting at `pos`, returning (signed_i32, next_pos)."""
    value = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise ValueError("Unexpected EOF reading VarInt")
        b = data[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            if value & 0x80000000:
                value -= 0x100000000
            return value, pos
        shift += 7
        if shift >= 35:
            raise ValueError("VarInt exceeds 5 bytes")


def write_mc_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return write_varint(len(raw)) + raw


def build_flashback_stream(
    snapshot_actions: List[Tuple[int, bytes]],
    tick_actions: List[Tuple[int, bytes]],
) -> bytes:
    """Build a binary c0.flashback stream matching mub-core/src/replay.rs."""
    out = bytearray()
    out.extend(struct.pack(">i", FLASHBACK_MAGIC_I32))

    actions = [
        ACTION_NEXT_TICK,
        ACTION_LEVEL_CHUNK_CACHED,
        ACTION_GAME_PACKET,
        ACTION_POV_CHANGES,
    ]
    out.extend(write_varint(len(actions)))
    for act in actions:
        out.extend(write_mc_string(act))

    snap_buf = bytearray()
    for action_id, payload in snapshot_actions:
        snap_buf.extend(write_varint(action_id))
        snap_buf.extend(struct.pack(">i", len(payload)))
        snap_buf.extend(payload)

    out.extend(struct.pack(">i", len(snap_buf)))
    out.extend(snap_buf)

    for action_id, payload in tick_actions:
        out.extend(write_varint(action_id))
        out.extend(struct.pack(">i", len(payload)))
        out.extend(payload)

    return bytes(out)


def deterministic_uuid(seed: str) -> str:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()[:16]
    return str(uuid.UUID(bytes=digest))


def make_chunk_packet(cx: int, cz: int, revision: int, label: str) -> bytes:
    """Create a deterministic synthetic chunk cache payload."""
    header = struct.pack(">iii", cx, cz, revision)
    body = f"MUB_SYNTH_CHUNK:{label}:({cx},{cz})@rev{revision}".encode("utf-8")
    return header + body


def build_clip_specs() -> List[Dict[str, Any]]:
    base_utc_ms = 1_795_990_000_000  # 2026-11-30 epoch ms baseline
    specs = [
        {
            "clip_id": "clip_01_foundation",
            "segment_seq": 1,
            "bot_name": "BuilderAlpha",
            "slot_id": "main",
            "duration_ticks": 18_000,
            "start_utc_ms": base_utc_ms,
            "start_reason": "job_start",
            "end_reason": "bot_rotation",
            "chunks_worked": [[0, 0], [1, 0], [0, 1], [1, 1]],
            "origin": (0, 64, 0),
            "markers": {
                "0": {"colour": MARKER_COLOR_ROTATION, "description": "Clip start: Citadel foundation"},
                "9000": {"colour": MARKER_COLOR_HANDOFF, "description": "Perimeter plinth complete"},
            },
        },
        {
            "clip_id": "clip_02_walls",
            "segment_seq": 2,
            "bot_name": "MasonBeta",
            "slot_id": "main",
            "duration_ticks": 24_000,
            "start_utc_ms": base_utc_ms + 900_000,
            "start_reason": "bot_rotation",
            "end_reason": "bot_rotation",
            "chunks_worked": [[1, 0], [2, 0], [1, 1], [2, 1]],
            "origin": (24, 78, 12),
            "markers": {
                "0": {"colour": MARKER_COLOR_HANDOFF, "description": "Handoff: BuilderAlpha -> MasonBeta"},
                "12000": {"colour": MARKER_COLOR_ROTATION, "description": "Curtain walls & arches raised"},
            },
        },
        {
            "clip_id": "clip_03_spires",
            "segment_seq": 3,
            "bot_name": "SpireGamma",
            "slot_id": "main",
            "duration_ticks": 36_000,
            "start_utc_ms": base_utc_ms + 2_100_000,
            "start_reason": "bot_rotation",
            "end_reason": "bot_rotation",
            "chunks_worked": [[0, 1], [1, 1], [2, 1], [1, 2]],
            "origin": (16, 118, 28),
            "markers": {
                "0": {"colour": MARKER_COLOR_HANDOFF, "description": "Handoff: MasonBeta -> SpireGamma"},
                "20000": {"colour": MARKER_COLOR_ROTATION, "description": "Central citadel spire topped"},
            },
        },
        {
            "clip_id": "clip_04_finishing",
            "segment_seq": 4,
            "bot_name": "DetailDelta",
            "slot_id": "main",
            "duration_ticks": 30_000,
            "start_utc_ms": base_utc_ms + 3_900_000,
            "start_reason": "bot_rotation",
            "end_reason": "job_complete",
            "chunks_worked": [[0, 0], [1, 1], [2, 1], [2, 2]],
            "origin": (12, 96, 18),
            "markers": {
                "0": {"colour": MARKER_COLOR_HANDOFF, "description": "Handoff: SpireGamma -> DetailDelta"},
                "28500": {"colour": MARKER_COLOR_ROTATION, "description": "Lanterns, banners & courtyard finish"},
            },
        },
    ]
    for s in specs:
        s["end_utc_ms"] = s["start_utc_ms"] + (s["duration_ticks"] * 50)
    return specs


def generate_session(out_dir: str) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    specs = build_clip_specs()

    session_id = "sess_citadel_2026_demo"
    job_id = "job_citadel_megabuild"
    project_name = "Citadel Mega-Build Timelapse"
    dimension = "minecraft:overworld"
    world_name = "Citadel_Overworld"

    manifest_clips: List[Dict[str, Any]] = []
    total_session_ticks = 0

    for spec in specs:
        clip_id = spec["clip_id"]
        zip_name = f"{clip_id}.zip"
        sidecar_name = f"{clip_id}.manhattan-clip.json"
        zip_path = os.path.join(out_dir, zip_name)
        sidecar_path = os.path.join(out_dir, sidecar_name)

        # Build cache packets: 2 shared baseline terrain packets + per-chunk worked packets
        cache_packets: List[bytes] = [
            make_chunk_packet(0, 0, 0, "shared_base_terrain"),
            make_chunk_packet(1, 1, 0, "shared_plaza_terrain"),
        ]
        for idx, (cx, cz) in enumerate(spec["chunks_worked"]):
            cache_packets.append(make_chunk_packet(cx, cz, spec["segment_seq"], f"{clip_id}_c{idx}"))

        # Snapshot actions: load baseline chunks + initial POV
        ox, oy, oz = spec["origin"]
        pov_snap_payload = struct.pack(">dddff", float(ox), float(oy), float(oz), 135.0, -18.0)
        snapshot_actions: List[Tuple[int, bytes]] = [
            (1, write_varint(0)),
            (1, write_varint(1)),
            (3, pov_snap_payload),
            (2, b"\x01\x00time_set_day"),
        ]

        # Post-snapshot tick actions: chunk updates + periodic ticks + POV pan
        tick_actions: List[Tuple[int, bytes]] = []
        for cache_idx in range(2, len(cache_packets)):
            tick_actions.append((0, b""))  # next_tick
            tick_actions.append((1, write_varint(cache_idx)))  # level_chunk_cached
            tick_actions.append((2, f"block_update:{clip_id}:{cache_idx}".encode("utf-8")))
        tick_actions.append((3, struct.pack(">dddff", float(ox + 8), float(oy + 6), float(oz + 8), 160.0, -22.0)))

        c0_bytes = build_flashback_stream(snapshot_actions, tick_actions)

        meta = {
            "uuid": deterministic_uuid(f"meta:{session_id}:{clip_id}"),
            "name": clip_id,
            "totalTicks": spec["duration_ticks"],
            "dataVersion": DATA_VERSION_1_21_4,
            "chunks": {
                "c0.flashback": {
                    "duration": spec["duration_ticks"],
                    "forcePlaySnapshot": False,
                }
            },
            "replayMarkers": spec["markers"],
            "modVersions": {
                "flashback": FLASHBACK_VERSION,
                "minecraft": MC_VERSION,
                "fabricloader": "0.16.10",
                "distant-horizons": "2.3.0-a",
            },
            "customNamespacesForRegistries": {
                "worldgen": ["minecraft:overworld"],
            },
            "distantHorizonPaths": [f"dh/{clip_id}"],
        }

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.writestr("metadata.json", json.dumps(meta, indent=2))
            zf.writestr("c0.flashback", c0_bytes)

            # Write level_chunk_caches/0 (and further buckets if ever >= 10,000)
            for bucket_idx in range(0, len(cache_packets), CACHE_BUCKET_SIZE):
                bucket_slice = cache_packets[bucket_idx : bucket_idx + CACHE_BUCKET_SIZE]
                bucket_buf = bytearray()
                for pkt in bucket_slice:
                    bucket_buf.extend(struct.pack(">I", len(pkt)))
                    bucket_buf.extend(pkt)
                zf.writestr(f"level_chunk_caches/{bucket_idx // CACHE_BUCKET_SIZE}", bytes(bucket_buf))

        zip_size = os.path.getsize(zip_path)
        total_session_ticks += spec["duration_ticks"]

        path_samples = []
        sample_count = 5
        span_ms = spec["end_utc_ms"] - spec["start_utc_ms"]
        for i in range(sample_count):
            t_ms = spec["start_utc_ms"] + (span_ms * i) // (sample_count - 1)
            path_samples.append(
                {
                    "tMs": t_ms,
                    "x": ox + i * 4,
                    "y": oy + i * 2,
                    "z": oz + i * 3,
                }
            )

        sidecar = {
            "schemaVersion": 1,
            "jobId": job_id,
            "projectName": project_name,
            "sessionId": session_id,
            "slotId": spec["slot_id"],
            "segmentSeq": spec["segment_seq"],
            "botName": spec["bot_name"],
            "botUuid": deterministic_uuid(f"bot:{spec['bot_name']}"),
            "profileId": f"prof_{spec['bot_name'].lower()}",
            "world": world_name,
            "dimension": dimension,
            "mcVersion": MC_VERSION,
            "flashbackVersion": FLASHBACK_VERSION,
            "clipFile": zip_name,
            "startUtcMs": spec["start_utc_ms"],
            "endUtcMs": spec["end_utc_ms"],
            "durationTicks": spec["duration_ticks"],
            "startReason": spec["start_reason"],
            "endReason": spec["end_reason"],
            "fileSizeBytes": zip_size,
            "chunksWorked": spec["chunks_worked"],
            "pathSamples": path_samples,
            "error": None,
        }

        with open(sidecar_path, "w", encoding="utf-8") as f:
            json.dump(sidecar, f, indent=2)

        manifest_clips.append(
            {
                "clipId": clip_id,
                "segmentSeq": spec["segment_seq"],
                "zipFile": zip_name,
                "sidecarFile": sidecar_name,
                "botName": spec["bot_name"],
                "durationTicks": spec["duration_ticks"],
                "startUtcMs": spec["start_utc_ms"],
                "endUtcMs": spec["end_utc_ms"],
                "fileSizeBytes": zip_size,
                "chunksCount": len(meta["chunks"]),
                "cachePacketsCount": len(cache_packets),
            }
        )

    manifest = {
        "schemaVersion": 1,
        "sessionId": session_id,
        "jobId": job_id,
        "projectName": project_name,
        "mcVersion": MC_VERSION,
        "dataVersion": DATA_VERSION_1_21_4,
        "flashbackVersion": FLASHBACK_VERSION,
        "dimension": dimension,
        "totalTicks": total_session_ticks,
        "clipCount": len(manifest_clips),
        "clips": manifest_clips,
    }

    manifest_path = os.path.join(out_dir, "stage-demo-session.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def parse_and_verify_cache_buckets(zf: zipfile.ZipFile) -> List[bytes]:
    bucket_names = []
    for name in zf.namelist():
        if name.startswith("level_chunk_caches/"):
            suffix = name[len("level_chunk_caches/") :]
            if suffix.isdigit():
                bucket_names.append((int(suffix), name))
    if not bucket_names:
        raise ValueError("Missing level_chunk_caches/0 bucket in zip")
    bucket_names.sort(key=lambda item: item[0])

    packets: List[bytes] = []
    for _, name in bucket_names:
        raw = zf.read(name)
        pos = 0
        while pos < len(raw):
            if pos + 4 > len(raw):
                raise ValueError(f"Truncated packet length prefix in {name}")
            (pkt_len,) = struct.unpack(">I", raw[pos : pos + 4])
            pos += 4
            if pos + pkt_len > len(raw):
                raise ValueError(f"Truncated packet payload in {name}")
            packets.append(raw[pos : pos + pkt_len])
            pos += pkt_len
    return packets


def verify_flashback_stream(data: bytes, cache_count: int) -> Dict[str, Any]:
    if len(data) < 4:
        raise ValueError("c0.flashback shorter than 4 bytes")
    (magic_u32,) = struct.unpack(">I", data[:4])
    (magic_i32,) = struct.unpack(">i", data[:4])
    if magic_u32 != FLASHBACK_MAGIC_U32 or magic_i32 != FLASHBACK_MAGIC_I32:
        raise ValueError(f"Bad FLASHBACK_MAGIC: got 0x{magic_u32:08X} ({magic_i32})")

    pos = 4
    action_count, pos = read_varint(data, pos)
    if action_count <= 0:
        raise ValueError(f"Invalid action_count: {action_count}")

    actions: List[str] = []
    for _ in range(action_count):
        str_len, pos = read_varint(data, pos)
        if str_len < 0 or pos + str_len > len(data):
            raise ValueError("Invalid action string length")
        actions.append(data[pos : pos + str_len].decode("utf-8"))
        pos += str_len

    if ACTION_LEVEL_CHUNK_CACHED not in actions:
        raise ValueError(f"Action table missing {ACTION_LEVEL_CHUNK_CACHED}")
    cached_action_id = actions.index(ACTION_LEVEL_CHUNK_CACHED)

    if pos + 4 > len(data):
        raise ValueError("Missing snapshot_size")
    (snapshot_size,) = struct.unpack(">i", data[pos : pos + 4])
    pos += 4
    if snapshot_size < 0 or pos + snapshot_size > len(data):
        raise ValueError(f"Invalid snapshot_size: {snapshot_size}")

    snapshot_end = pos + snapshot_size
    snapshot_entries = 0
    tick_entries = 0
    cached_refs: List[int] = []

    while pos < len(data):
        in_snapshot = pos < snapshot_end
        action_id, pos = read_varint(data, pos)
        if action_id < 0 or action_id >= action_count:
            raise ValueError(f"Out-of-range action_id {action_id}")
        if pos + 4 > len(data):
            raise ValueError("Truncated action payload length")
        (payload_len,) = struct.unpack(">i", data[pos : pos + 4])
        pos += 4
        if payload_len < 0 or pos + payload_len > len(data):
            raise ValueError(f"Invalid action payload length {payload_len}")
        payload = data[pos : pos + payload_len]
        pos += payload_len

        if in_snapshot:
            snapshot_entries += 1
        else:
            tick_entries += 1

        if action_id == cached_action_id:
            cache_idx, sub_pos = read_varint(payload, 0)
            if sub_pos != len(payload):
                raise ValueError("Trailing bytes in level_chunk_cached VarInt payload")
            if cache_idx < 0 or cache_idx >= cache_count:
                raise ValueError(f"Cache index {cache_idx} out of bounds (0..{cache_count - 1})")
            cached_refs.append(cache_idx)

    if pos != len(data):
        raise ValueError("Stream parsing did not consume exact length")
    if not cached_refs:
        raise ValueError("No level_chunk_cached references found in c0.flashback")

    return {
        "magic_hex": f"0x{magic_u32:08X}",
        "magic_i32": magic_i32,
        "actions": actions,
        "snapshot_size": snapshot_size,
        "snapshot_entries": snapshot_entries,
        "tick_entries": tick_entries,
        "cached_chunk_refs": len(cached_refs),
    }


def verify_session(out_dir: str) -> Dict[str, Any]:
    manifest_path = os.path.join(out_dir, "stage-demo-session.json")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    verified_clips = []
    for clip in manifest["clips"]:
        zip_path = os.path.join(out_dir, clip["zipFile"])
        sidecar_path = os.path.join(out_dir, clip["sidecarFile"])

        if not os.path.isfile(zip_path):
            raise FileNotFoundError(f"Missing zip: {zip_path}")
        if not os.path.isfile(sidecar_path):
            raise FileNotFoundError(f"Missing sidecar: {sidecar_path}")

        with open(sidecar_path, "r", encoding="utf-8") as f:
            sidecar = json.load(f)

        actual_size = os.path.getsize(zip_path)
        if sidecar.get("fileSizeBytes") != actual_size:
            raise ValueError(
                f"{clip['sidecarFile']}: fileSizeBytes={sidecar.get('fileSizeBytes')} != actual {actual_size}"
            )
        if sidecar.get("clipFile") != clip["zipFile"]:
            raise ValueError(f"{clip['sidecarFile']}: clipFile mismatch")

        with zipfile.ZipFile(zip_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise ValueError(f"{clip['zipFile']}: CRC failure on entry {bad}")

            meta = json.loads(zf.read("metadata.json").decode("utf-8"))
            for required_key in ("uuid", "name", "totalTicks", "dataVersion", "chunks", "replayMarkers", "modVersions"):
                if required_key not in meta:
                    raise ValueError(f"{clip['zipFile']} metadata.json missing {required_key}")

            if meta["dataVersion"] != manifest["dataVersion"]:
                raise ValueError(f"{clip['zipFile']} dataVersion mismatch")
            if meta["totalTicks"] != sidecar["durationTicks"]:
                raise ValueError(f"{clip['zipFile']} totalTicks != sidecar durationTicks")

            cache_packets = parse_and_verify_cache_buckets(zf)
            stream_info = verify_flashback_stream(zf.read("c0.flashback"), len(cache_packets))

            verified_clips.append(
                {
                    "clipId": clip["clipId"],
                    "zipBytes": actual_size,
                    "dataVersion": meta["dataVersion"],
                    "totalTicks": meta["totalTicks"],
                    "cachePackets": len(cache_packets),
                    "stream": stream_info,
                }
            )

    return {
        "verified": True,
        "sessionId": manifest["sessionId"],
        "clipCount": len(verified_clips),
        "totalTicks": manifest["totalTicks"],
        "clips": verified_clips,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate synthetic Flashback replay clips + .manhattan-clip.json sidecars for Stage."
    )
    parser.add_argument(
        "--out",
        default=os.path.join("target", "mock_fixtures"),
        help="Output directory for generated .zip clips, sidecars, and manifest (default: target/mock_fixtures).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify generated zips, metadata.json, c0.flashback magic/VarInts, cache buckets, and sidecars.",
    )
    args = parser.parse_args(argv)

    manifest = generate_session(args.out)
    result: Dict[str, Any] = {"generated": manifest}

    if args.verify:
        result["verification"] = verify_session(args.out)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
