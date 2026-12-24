"""Generate a deterministic synthetic Stage benchmark input, never a playable save.

Run from the repo root. Writes ~1.1 GiB into a new target directory. The extra
border exercises coarser terrain when switching to Whole Saved World.
"""

import gzip
import math
from pathlib import Path
import struct
import zlib


def string(value):
    return struct.pack(">H", len(value)) + value.encode("ascii")


def integer(name, value):
    return b"\x03" + string(name) + struct.pack(">i", value)


def section(y, block):
    return (
        b"\x01" + string("Y") + struct.pack("b", y)
        + b"\x0a" + string("block_states")
        + b"\x09" + string("palette") + struct.pack(">Bi", 10, 1)
        + b"\x08" + string("Name") + string("minecraft:" + block) + bytes(3)
    )


def main():
    directory = Path("target/viewport-stress/region")
    directory.mkdir(parents=True)
    root = b"\x0a\x00\x00"
    with gzip.open(directory.parent / "level.dat", "wb") as file:
        file.write(root + integer("SpawnX", 8) + integer("SpawnY", 140)
                   + integer("SpawnZ", 8) + b"\x00")
    # Minimal NBT with region slots supplying coordinates. Vary height to
    # exercise cliffs and submerged terrain without shipping any world data.
    sectors = []
    for height in range(1, 8):
        layers = [section(y, "stone") for y in range(height - 1)]
        layers.append(section(height - 1, "grass_block"))
        layers.extend(section(y, "water") for y in range(height, 3))
        data = (root + b"\x09" + string("sections")
                + struct.pack(">Bi", 10, len(layers)) + b"".join(layers) + b"\x00")
        body = b"\x02" + zlib.compress(data)
        sectors.append((struct.pack(">I", len(body)) + body).ljust(4096, b"\x00"))
    for rx in range(-9, 9):
        for rz in range(-9, 9):
            region = bytearray(8192)
            for i in range(1024):
                x = rx * 32 + i % 32
                z = rz * 32 + i // 32
                index = round(3 + 1.5 * math.sin(x / 9) + 1.5 * math.cos(z / 13))
                struct.pack_into(">I", region, i * 4, ((i + 2) << 8) | 1)
                region.extend(sectors[index])
            (directory / f"r.{rx}.{rz}.mca").write_bytes(region)


if __name__ == "__main__":
    main()
