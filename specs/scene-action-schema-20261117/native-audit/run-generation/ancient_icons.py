"""Audit the eight fixed-build Ancient map icon masks without exporting art."""

import argparse
import hashlib
import io
import itertools
import json
import os
import re
import struct
from pathlib import Path
from typing import BinaryIO, NamedTuple

from PIL import Image

DIRECTORY_SHA256 = "5f3b15c4d01f6574ee4c450053ab29b3f4632f3868b214f321b7fe77dd7bfafe"
ANCIENTS = ("neow", "darv", "nonupeipe", "orobas", "pael", "tanx", "tezcatara", "vakuu")
SOURCE_SIZE = 278
DISPLAY_SIZES = (198, 208, 218)


class Entry(NamedTuple):
    location: int
    size: int
    md5: str
    flags: int


def read_exact(pack: BinaryIO, offset: int, size: int) -> bytes:
    pack.seek(offset)
    data = pack.read(size)
    if len(data) != size:
        raise ValueError("Short PCK read")
    return data


def directory(pack: BinaryIO) -> dict[str, Entry]:
    header = read_exact(pack, 0, 40)
    if header[:8] != b"GDPC\x03\x00\x00\x00" or struct.unpack_from("<I", header, 20)[0] & 1:
        raise ValueError("Expected an unencrypted version 3 PCK")
    base, offset = struct.unpack_from("<QQ", header, 24)
    size = os.fstat(pack.fileno()).st_size - offset
    if not 0 < size <= 4 * 1024 * 1024:
        raise ValueError("Unexpected PCK directory size")
    data = read_exact(pack, offset, size)
    count = struct.unpack_from("<I", data)[0]
    if count != 12450:
        raise ValueError("Unexpected audited PCK entry count")
    cursor = 4
    rows: dict[str, Entry] = {}
    for _ in range(count):
        length = struct.unpack_from("<I", data, cursor)[0]
        end = cursor + 4 + length
        name = data[cursor + 4:end].rstrip(b"\0").decode().removeprefix("res://")
        start, length = struct.unpack_from("<QQ", data, end)
        checksum = data[end + 16:end + 32].hex()
        flags = struct.unpack_from("<I", data, end + 32)[0]
        rows[name] = Entry(base + start, length, checksum, flags)
        cursor = end + 36
    if hashlib.sha256(data[:cursor]).hexdigest() != DIRECTORY_SHA256:
        raise ValueError("Expected the pinned original PCK directory")
    return rows


def read_entry(pack: BinaryIO, entry: Entry, maximum_size: int) -> bytes:
    if entry.flags or not 0 < entry.size <= maximum_size:
        raise ValueError("Unexpected audited resource size or flags")
    data = read_exact(pack, entry.location, entry.size)
    if hashlib.md5(data, usedforsecurity=False).hexdigest() != entry.md5:
        raise ValueError("PCK resource checksum differs")
    return data


def icon_image(pack: BinaryIO, entries: dict[str, Entry], ancient: str) -> tuple[Image.Image, int]:
    source = f"images/packed/map/ancients/ancient_node_{ancient}.png.import"
    descriptor = read_entry(pack, entries[source], 2048).decode()
    target = re.findall(r'^path="res://([^"]+\.ctex)"$', descriptor, flags=re.MULTILINE)
    if len(target) != 1:
        raise ValueError("Expected one imported icon texture")
    data = read_entry(pack, entries[target[0]], 32 * 1024)
    webp = data[56:]
    if (data[:4] != b"GST2" or struct.unpack_from("<II", data, 8) != (SOURCE_SIZE, SOURCE_SIZE)
            or webp[:4] != b"RIFF" or webp[8:12] != b"WEBP"
            or struct.unpack_from("<I", webp, 4)[0] + 8 != len(webp)):
        raise ValueError("Unexpected single WebP image in the icon CTEX")
    with Image.open(io.BytesIO(webp)) as image:
        if image.format != "WEBP" or image.size != (SOURCE_SIZE, SOURCE_SIZE):
            raise ValueError("Unexpected decoded icon")
        return image.convert("RGBA"), len(data)


def sampling_mask(alpha: bytes, size: int) -> bytes:
    # Sample centers on the logical TextureRect. An output pixel is a
    # witness only when all four contributing texels agree on 0 or 255.
    # This avoids dependence on any particular bilinear weights or rounding.
    axis = [
        ((2 * pixel + 1) * SOURCE_SIZE - size) // (2 * size)
        for pixel in range(size)
    ]
    if min(axis) < 0 or max(axis) + 1 >= SOURCE_SIZE:
        raise ValueError("Audit expects interior minified texture samples")
    result = bytearray()
    for row in axis:
        top = row * SOURCE_SIZE
        bottom = top + SOURCE_SIZE
        for col in axis:
            a, b = alpha[top + col:top + col + 2]
            c, d = alpha[bottom + col:bottom + col + 2]
            result.append(a if a == b == c == d and a in (0, 255) else 1)
    return bytes(result)


def audit(pack_path: Path) -> dict[str, object]:
    with pack_path.open("rb") as pack:
        entries = directory(pack)
        scene = read_entry(pack, entries["scenes/ui/ancient_map_point.tscn"], 4096).decode()
        if not all(line in scene for line in (
            "pivot_offset = Vector2(104, 104)", "stretch_mode = 5", "show_behind_parent = true",
        )):
            raise ValueError("Ancient map geometry or draw ordering differs")
        fixtures = {ancient: icon_image(pack, entries, ancient) for ancient in ANCIENTS}

    masks: dict[int, dict[str, bytes]] = {size: {} for size in DISPLAY_SIZES}
    icons: dict[str, dict[str, int]] = {}
    for ancient, (image, encoded_size) in fixtures.items():
        solid_rgb = {pixel[:3] for pixel in struct.iter_unpack("4B", image.tobytes()) if pixel[3] == 255}
        if solid_rgb != {(255, 255, 255)}:
            raise ValueError("Expected white opaque image ink for the scene tint")
        alpha = image.getchannel("A").tobytes()
        icons[ancient] = {"ctex_bytes": encoded_size, "native_opaque_texels": alpha.count(255)}
        for size in DISPLAY_SIZES:
            masks[size][ancient] = sampling_mask(alpha, size)

    witnesses = {
        size: [
            (left, right, sum(abs(a - b) == 255 for a, b in zip(fields[left], fields[right], strict=True)))
            for left, right in itertools.combinations(ANCIENTS, 2)
        ]
        for size, fields in masks.items()
    }
    if any(count == 0 for rows in witnesses.values() for _, _, count in rows):
        raise ValueError("Two Ancient textures are indistinguishable under this audit")
    return {
        "pck_directory_sha256": DIRECTORY_SHA256,
        "texture_size": SOURCE_SIZE,
        "primary_texture_bytes": sum(item["ctex_bytes"] for item in icons.values()),
        "opaque_ink_rgb": [255, 255, 255],
        "icons": icons,
        "at_nominal_size_opaque_vs_clear": witnesses[208],
        "minimum_pairwise_witnesses_by_size": {
            size: min(count for _, _, count in rows) for size, rows in witnesses.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pck", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.pck), indent=2))
