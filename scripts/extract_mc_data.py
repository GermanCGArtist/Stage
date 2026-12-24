#!/usr/bin/env python3
"""
Extract Minecraft protocol tables (packets.json) and Block.BLOCK_STATE_REGISTRY
state_id TSV tables for MC 26.3 (proto 777, data_version 5023) and MC 1.21.4
(proto 769, data_version 4189) using Mojang's official `net.minecraft.data.Main --reports`,
and cross-verify block state decoding against a real Flashback .zip replay.

Standard-library Python 3 only (no third-party dependencies).
"""

import argparse
from collections import Counter
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_SHARED_DIR = os.path.join(
    os.environ.get("LOCALAPPDATA", ""),
    "ModsUndBots",
    "ModsUndBots",
    "data",
    "shared",
)
DEFAULT_MC_DIR = os.path.join(os.environ.get("APPDATA", ""), ".minecraft")
DEFAULT_REPLAY_ZIP = os.path.join(
    os.environ.get("LOCALAPPDATA", ""),
    "ModsUndBots",
    "ModsUndBots",
    "data",
    "replays",
    "raw",
    "20261129_192152_job_129",
    "seg_0003_main_manhat_01.zip",
)
DEFAULT_REPLAY_26_1_1 = r"F:\bestes_projekt_1.19\flashback\data\2026-08-05T21_33.zip"

FLASHBACK_MAGIC_I32 = -679417724
FLASHBACK_MAGIC_U32 = 0xD780E884


def probe_java_major(java_exe: str) -> Optional[int]:
    try:
        proc = subprocess.run(
            [java_exe, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        out = (proc.stderr or "") + "\n" + (proc.stdout or "")
        m = re.search(r'version\s+"(\d+)(?:\.(\d+))?', out)
        if not m:
            return None
        major = int(m.group(1))
        if major == 1 and m.group(2):
            return int(m.group(2))
        return major
    except Exception:
        return None


def discover_java_runtimes() -> Dict[int, str]:
    """Return mapping of Java major version -> java executable path."""
    candidates: List[str] = []

    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        candidates.append(os.path.join(java_home, "bin", "java.exe"))
        candidates.append(os.path.join(java_home, "bin", "java"))

    which_java = shutil.which("java")
    if which_java:
        candidates.append(which_java)

    search_roots = [
        os.path.join(os.environ.get("APPDATA", ""), "ModrinthApp", "meta", "java_versions"),
        r"C:\Program Files\Java",
        r"C:\Program Files\Eclipse Adoptium",
        r"C:\Program Files\Microsoft",
        os.path.join(os.environ.get("USERPROFILE", ""), ".jdks"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "ModsUndBots", "ModsUndBots", "data", "shared"),
    ]
    for root in search_roots:
        if not root or not os.path.isdir(root):
            continue
        for pat in ("**/bin/java.exe", "**/bin/java"):
            candidates.extend(glob.glob(os.path.join(root, pat), recursive=True))

    found: Dict[int, str] = {}
    seen = set()
    for exe in candidates:
        norm = os.path.normcase(os.path.abspath(exe))
        if norm in seen or not os.path.isfile(exe):
            continue
        seen.add(norm)
        major = probe_java_major(exe)
        if major is not None and major not in found:
            found[major] = exe
    return found


def pick_java_for_version(runtimes: Dict[int, str], required_major: int) -> Optional[str]:
    if required_major in runtimes:
        return runtimes[required_major]
    higher = sorted(m for m in runtimes if m >= required_major)
    if higher:
        return runtimes[higher[0]]
    return None


def find_version_dir(roots: List[str], mc_version: str) -> Optional[Tuple[str, str]]:
    """Return (root_dir, ver_dir) containing <mc_version>.jar and <mc_version>.json."""
    for root in roots:
        if not root:
            continue
        ver_dir = os.path.join(root, "versions", mc_version)
        jar_path = os.path.join(ver_dir, f"{mc_version}.jar")
        json_path = os.path.join(ver_dir, f"{mc_version}.json")
        if os.path.isfile(jar_path) and os.path.isfile(json_path):
            return root, ver_dir
    return None


def build_classpath(roots: List[str], mc_version: str) -> Tuple[List[str], Dict[str, Any]]:
    located = find_version_dir(roots, mc_version)
    if not located:
        raise FileNotFoundError(f"Missing Minecraft JAR/JSON for {mc_version} in {roots}")
    _, ver_dir = located
    jar_path = os.path.join(ver_dir, f"{mc_version}.jar")
    json_path = os.path.join(ver_dir, f"{mc_version}.json")

    with open(json_path, "r", encoding="utf-8") as f:
        vj = json.load(f)

    lib_roots = [os.path.join(r, "libraries") for r in roots if r]
    cp = [jar_path]
    for lib in vj.get("libraries", []):
        art = lib.get("downloads", {}).get("artifact")
        if not art or "path" not in art:
            continue
        for lib_root in lib_roots:
            lib_path = os.path.join(lib_root, art["path"])
            if os.path.isfile(lib_path):
                cp.append(lib_path)
                break

    with zipfile.ZipFile(jar_path, "r") as zf:
        ver_meta = json.loads(zf.read("version.json").decode("utf-8"))

    return cp, ver_meta


def run_data_reports(java_exe: str, classpath: List[str], out_dir: str) -> str:
    sep = ";" if os.name == "nt" else ":"
    cmd = [
        java_exe,
        "-cp",
        sep.join(classpath),
        "net.minecraft.data.Main",
        "--reports",
        "--output",
        out_dir,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(
            f"net.minecraft.data.Main failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    return os.path.join(out_dir, "reports")


def write_protocol_and_blockstates(
    reports_dir: str,
    ver_meta: Dict[str, Any],
    protocol_out: str,
    blockstates_out: str,
    items_out: str,
) -> Dict[str, Any]:
    with open(os.path.join(reports_dir, "packets.json"), "r", encoding="utf-8") as f:
        packets_raw = json.load(f)
    with open(os.path.join(reports_dir, "blocks.json"), "r", encoding="utf-8") as f:
        blocks_raw = json.load(f)
    with open(os.path.join(reports_dir, "registries.json"), "r", encoding="utf-8") as f:
        registries_raw = json.load(f)

    def simplify_bound(bound_map: Dict[str, Dict[str, int]]) -> Dict[str, int]:
        return {
            name: info["protocol_id"]
            for name, info in sorted(bound_map.items(), key=lambda kv: kv[1]["protocol_id"])
        }

    def simplify_registry(reg_key: str) -> Dict[str, int]:
        entries = registries_raw.get(reg_key, {}).get("entries", {})
        return {
            name: info["protocol_id"]
            for name, info in sorted(entries.items(), key=lambda kv: kv[1]["protocol_id"])
        }

    protocol_doc = {
        "mc_version": ver_meta.get("id"),
        "data_version": ver_meta.get("world_version"),
        "protocol_version": ver_meta.get("protocol_version"),
        "flashback_magic_i32": FLASHBACK_MAGIC_I32,
        "flashback_magic_hex": f"0x{FLASHBACK_MAGIC_U32:08X}",
        "configuration": {
            "clientbound": simplify_bound(packets_raw.get("configuration", {}).get("clientbound", {})),
            "serverbound": simplify_bound(packets_raw.get("configuration", {}).get("serverbound", {})),
        },
        "play": {
            "clientbound": simplify_bound(packets_raw.get("play", {}).get("clientbound", {})),
            "serverbound": simplify_bound(packets_raw.get("play", {}).get("serverbound", {})),
        },
        "entity_types": simplify_registry("minecraft:entity_type"),
        "block_entity_types": simplify_registry("minecraft:block_entity_type"),
        "heightmap_types": {
            "WORLD_SURFACE_WG": 0,
            "WORLD_SURFACE": 1,
            "OCEAN_FLOOR_WG": 2,
            "OCEAN_FLOOR": 3,
            "MOTION_BLOCKING": 4,
            "MOTION_BLOCKING_NO_LEAVES": 5,
        },
    }

    os.makedirs(os.path.dirname(protocol_out), exist_ok=True)
    with open(protocol_out, "w", encoding="utf-8") as f:
        json.dump(protocol_doc, f, indent=2)

    state_rows: List[Tuple[int, str, str]] = []
    for block_name, block_info in blocks_raw.items():
        for st in block_info.get("states", []):
            sid = int(st["id"])
            props = st.get("properties") or {}
            prop_str = ",".join(f"{k}={props[k]}" for k in sorted(props.keys()))
            state_rows.append((sid, block_name, prop_str))

    state_rows.sort(key=lambda r: r[0])
    for idx, row in enumerate(state_rows):
        if row[0] != idx:
            raise ValueError(f"Non-contiguous state_id at {idx}: got {row[0]}")

    with open(blockstates_out, "w", encoding="utf-8", newline="\n") as f:
        for sid, bname, prop_str in state_rows:
            f.write(f"{sid}\t{bname}\t{prop_str}\n")

    # One item per line; the line number is the item's number in packets.
    items = simplify_registry("minecraft:item")
    if list(items.values()) != list(range(len(items))):
        raise ValueError("Item numbers have gaps")
    with open(items_out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(name.removeprefix("minecraft:") + "\n" for name in items)

    return {
        "mc_version": protocol_doc["mc_version"],
        "data_version": protocol_doc["data_version"],
        "protocol_version": protocol_doc["protocol_version"],
        "blocks_count": len(blocks_raw),
        "states_count": len(state_rows),
        "play_clientbound_count": len(protocol_doc["play"]["clientbound"]),
        "configuration_clientbound_count": len(protocol_doc["configuration"]["clientbound"]),
    }


def read_varint(data: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = data[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            if val & 0x80000000:
                val -= 0x100000000
            return val, pos
        shift += 7


def decode_paletted_container(
    data: bytes, pos: int, entry_count: int, is_biomes: bool = False
) -> Tuple[List[int], int]:
    bpe = data[pos]
    pos += 1
    if bpe == 0:
        single_id, pos = read_varint(data, pos)
        return [single_id] * entry_count, pos

    if (not is_biomes and bpe <= 8) or (is_biomes and bpe <= 3):
        pal_len, pos = read_varint(data, pos)
        palette = []
        for _ in range(pal_len):
            gid, pos = read_varint(data, pos)
            palette.append(gid)
    else:
        palette = None

    values_per_long = 64 // bpe
    num_longs = (entry_count + values_per_long - 1) // values_per_long
    mask = (1 << bpe) - 1
    out: List[int] = []
    for _ in range(num_longs):
        (long_val,) = struct.unpack(">Q", data[pos : pos + 8])
        pos += 8
        for k in range(values_per_long):
            if len(out) >= entry_count:
                break
            idx = (long_val >> (k * bpe)) & mask
            out.append(palette[idx] if palette is not None else idx)
    return out, pos


def skip_nbt_tag_payload(data: bytes, pos: int, tag_type: int) -> int:
    if tag_type == 0:
        return pos
    if tag_type == 1:
        return pos + 1
    if tag_type == 2:
        return pos + 2
    if tag_type in (3, 5):
        return pos + 4
    if tag_type in (4, 6):
        return pos + 8
    if tag_type == 7:
        (length,) = struct.unpack(">i", data[pos : pos + 4])
        return pos + 4 + length
    if tag_type == 8:
        (length,) = struct.unpack(">H", data[pos : pos + 2])
        return pos + 2 + length
    if tag_type == 9:
        sub_type = data[pos]
        pos += 1
        (length,) = struct.unpack(">i", data[pos : pos + 4])
        pos += 4
        for _ in range(length):
            pos = skip_nbt_tag_payload(data, pos, sub_type)
        return pos
    if tag_type == 10:
        while True:
            t = data[pos]
            pos += 1
            if t == 0:
                return pos
            (nlen,) = struct.unpack(">H", data[pos : pos + 2])
            pos += 2 + nlen
            pos = skip_nbt_tag_payload(data, pos, t)
    if tag_type == 11:
        (length,) = struct.unpack(">i", data[pos : pos + 4])
        return pos + 4 + length * 4
    if tag_type == 12:
        (length,) = struct.unpack(">i", data[pos : pos + 4])
        return pos + 4 + length * 8
    raise ValueError(f"Unknown NBT tag type {tag_type}")


def verify_against_replay(
    replay_zip: str,
    protocol_path: str,
    blockstates_path: str,
    max_chunks: int = 8,
    chunk_limit: Optional[int] = None,
) -> Dict[str, Any]:
    with open(protocol_path, "r", encoding="utf-8") as f:
        proto = json.load(f)
    proto_ver = int(proto.get("protocol_version", 777))
    chunk_pkt_id = proto["play"]["clientbound"]["minecraft:level_chunk_with_light"]

    id_to_block: Dict[int, str] = {}
    with open(blockstates_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            id_to_block[int(parts[0])] = parts[1]

    if id_to_block.get(0) != "minecraft:air":
        raise ValueError(f"Expected state_id 0 == minecraft:air, got {id_to_block.get(0)}")

    decoded_samples = []
    total_chunks = 0
    local_player = None

    with zipfile.ZipFile(replay_zip, "r") as zf:
        # Stream c0.flashback for create_local_player check without buffering huge streams
        if "c0.flashback" in zf.namelist():
            with zf.open("c0.flashback", "r") as cf:
                magic = cf.read(4)
                if len(magic) == 4 and struct.unpack(">i", magic)[0] == FLASHBACK_MAGIC_I32:
                    def _rv_stream() -> int:
                        v, sh = 0, 0
                        while True:
                            b = cf.read(1)
                            if not b:
                                raise EOFError()
                            byte = b[0]
                            v |= (byte & 0x7F) << sh
                            if (byte & 0x80) == 0:
                                return v - 0x100000000 if (v & 0x80000000) else v
                            sh += 7

                    acount = _rv_stream()
                    actions = [cf.read(_rv_stream()).decode("utf-8") for _ in range(acount)]
                    _snap_sz = struct.unpack(">i", cf.read(4))[0]
                    for _ in range(1500):
                        try:
                            aid = _rv_stream()
                        except EOFError:
                            break
                        plen = struct.unpack(">i", cf.read(4))[0]
                        if actions[aid] == "flashback:action/create_local_player":
                            payload = cf.read(plen)
                            x, y, z, yaw, pitch = struct.unpack(">dddff", payload[16:48])
                            p2 = 76 + 16
                            nlen, p2 = read_varint(payload, p2)
                            pname = payload[p2 : p2 + nlen].decode("utf-8", "replace")
                            local_player = {
                                "name": pname,
                                "x": round(x, 2),
                                "y": round(y, 2),
                                "z": round(z, 2),
                                "yaw": round(yaw, 2),
                                "pitch": round(pitch, 2),
                            }
                            break
                        else:
                            cf.read(plen)

        with zf.open("level_chunk_caches/0", "r") as f:
            while chunk_limit is None or total_chunks < chunk_limit:
                hdr = f.read(4)
                if not hdr:
                    break
                if len(hdr) < 4:
                    raise ValueError("Truncated packet length prefix in level_chunk_caches/0")
                (plen,) = struct.unpack(">I", hdr)
                pkt = f.read(plen)
                if len(pkt) != plen:
                    raise ValueError(f"Truncated chunk packet: expected {plen}, got {len(pkt)}")

                p = 0
                pid, p = read_varint(pkt, p)
                if pid != chunk_pkt_id:
                    raise ValueError(f"Unexpected packet id {pid} in chunk cache (expected {chunk_pkt_id})")
                cx, cz = struct.unpack(">ii", pkt[p : p + 8])
                p += 8

                hm_count, p = read_varint(pkt, p)
                for _ in range(hm_count):
                    _, p = read_varint(pkt, p)
                    arr_len, p = read_varint(pkt, p)
                    p += arr_len * 8

                buf_len, p = read_varint(pkt, p)
                buf_end = p + buf_len
                counts = Counter()
                sections = 0
                while p < buf_end:
                    _, _ = struct.unpack(">hh", pkt[p : p + 4])
                    p += 4
                    states, p = decode_paletted_container(pkt, p, 4096, is_biomes=False)
                    _, p = decode_paletted_container(pkt, p, 64, is_biomes=True)
                    if total_chunks < max_chunks:
                        for sid in states:
                            bname = id_to_block[sid]
                            if bname not in ("minecraft:air", "minecraft:cave_air", "minecraft:void_air"):
                                counts[bname] += 1
                    sections += 1
                if p != buf_end:
                    raise ValueError(f"Chunk ({cx},{cz}) section buffer mismatch {p} != {buf_end}")

                be_count, p = read_varint(pkt, p)
                for _ in range(be_count):
                    p += 3  # packedXZ (i8) + y (i16)
                    _, p = read_varint(pkt, p)  # blockEntityType
                    root_tag = pkt[p]
                    p += 1
                    if root_tag == 10:
                        p = skip_nbt_tag_payload(pkt, p, 10)
                    elif root_tag != 0:
                        raise ValueError(f"Unexpected NBT root tag {root_tag}")

                for _ in range(4):
                    if proto_ver >= 777:
                        nbytes, p = read_varint(pkt, p)
                        p += nbytes
                    else:
                        nlongs, p = read_varint(pkt, p)
                        p += nlongs * 8
                for _ in range(2):
                    narrays, p = read_varint(pkt, p)
                    for _ in range(narrays):
                        alen, p = read_varint(pkt, p)
                        if alen != 2048:
                            raise ValueError(f"Unexpected light array len {alen}")
                        p += alen
                if p != len(pkt):
                    raise ValueError(f"Chunk ({cx},{cz}) packet trailing/underflow {p} != {len(pkt)}")

                if total_chunks < max_chunks:
                    decoded_samples.append(
                        {
                            "cx": cx,
                            "cz": cz,
                            "sections": sections,
                            "block_entities": be_count,
                            "non_air_blocks": sum(counts.values()),
                            "top_blocks": counts.most_common(6),
                        }
                    )
                total_chunks += 1

    return {
        "replay_zip": replay_zip,
        "local_player": local_player,
        "total_cached_chunks_verified": total_chunks,
        "sample_chunks": decoded_samples,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Extract MC 26.3, 26.1.1, 1.21.4 & 1.21.1 protocol + blockstates data.")
    parser.add_argument("--shared-dir", default=DEFAULT_SHARED_DIR, help="Path to ModsUndBots shared versions/libraries dir.")
    parser.add_argument("--mc-dir", default=DEFAULT_MC_DIR, help="Path to .minecraft versions/libraries dir.")
    parser.add_argument("--out-dir", default=os.path.join("f:\\workflow\\Stage", "data"), help="Output directory (default: data/).")
    parser.add_argument("--replay-zip", default=DEFAULT_REPLAY_ZIP, help="Real MC 26.3 Flashback zip for cross-verification.")
    parser.add_argument("--replay-26-1-1", default=DEFAULT_REPLAY_26_1_1, help="Real MC 26.1.1 Flashback zip for streaming cross-verification.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip real replay chunk verification.")
    parser.add_argument("--only", help="Extract a single Minecraft version.")
    args = parser.parse_args(argv)

    roots = [
        args.shared_dir,
        args.mc_dir,
        os.path.join(os.environ.get("APPDATA", ""), "ModrinthApp", "meta"),
    ]
    runtimes = discover_java_runtimes()
    summary: Dict[str, Any] = {"java_runtimes": {str(k): v for k, v in sorted(runtimes.items())}, "versions": {}}

    targets = [
        ("26.3", 25, "mc_26_3_protocol.json", "mc_26_3_blockstates.tsv", True),
        ("26.1.1", 25, "mc_26_1_1_protocol.json", "mc_26_1_1_blockstates.tsv", False),
        ("1.21.4", 21, "mc_1_21_4_protocol.json", "mc_1_21_4_blockstates.tsv", False),
        ("1.21.1", 21, "mc_1_21_1_protocol.json", "mc_1_21_1_blockstates.tsv", False),
    ]

    with tempfile.TemporaryDirectory(prefix="stage_mc_reports_") as tmp:
        for mc_ver, req_java, proto_name, tsv_name, required in targets:
            if args.only and args.only != mc_ver:
                continue
            if not find_version_dir(roots, mc_ver):
                if required:
                    raise FileNotFoundError(f"Required version JAR missing for {mc_ver} in {roots}")
                continue

            java_exe = pick_java_for_version(runtimes, req_java)
            if not java_exe:
                if required:
                    raise RuntimeError(f"No Java >= {req_java} found for Minecraft {mc_ver}")
                continue

            cp, ver_meta = build_classpath(roots, mc_ver)
            rep_out = os.path.join(tmp, mc_ver.replace(".", "_"))
            reports_dir = run_data_reports(java_exe, cp, rep_out)
            info = write_protocol_and_blockstates(
                reports_dir,
                ver_meta,
                os.path.join(args.out_dir, proto_name),
                os.path.join(args.out_dir, tsv_name),
                os.path.join(args.out_dir, tsv_name.replace("_blockstates.tsv", "_items.txt")),
            )
            info["java_used"] = java_exe
            summary["versions"][mc_ver] = info

    if not args.skip_verify:
        if args.replay_zip and os.path.isfile(args.replay_zip):
            summary["replay_verification_26_3"] = verify_against_replay(
                args.replay_zip,
                os.path.join(args.out_dir, "mc_26_3_protocol.json"),
                os.path.join(args.out_dir, "mc_26_3_blockstates.tsv"),
            )
        if args.replay_26_1_1 and os.path.isfile(args.replay_26_1_1):
            p2611 = os.path.join(args.out_dir, "mc_26_1_1_protocol.json")
            b2611 = os.path.join(args.out_dir, "mc_26_1_1_blockstates.tsv")
            if os.path.isfile(p2611) and os.path.isfile(b2611):
                summary["replay_verification_26_1_1"] = verify_against_replay(
                    args.replay_26_1_1,
                    p2611,
                    b2611,
                    max_chunks=6,
                    chunk_limit=25,
                )

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
