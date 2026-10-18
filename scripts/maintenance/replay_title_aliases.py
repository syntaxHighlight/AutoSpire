"""Extract static relic-title identities from an official PCK matching the pinned engine.

Only titles are retained, never descriptions or dynamic formatted strings.
Run with: uv run --project . python scripts/maintenance/replay_title_aliases.py
          GAME.pck --engine PINNED_ENGINE --output OUTPUT.json
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path


def extract(pck: Path, engine: Path) -> dict:
    tables = {}
    hashes = {}
    with pck.open('rb') as stream:
        def read(fmt):
            return struct.unpack(fmt, stream.read(struct.calcsize(fmt)))

        magic, version, _, _, _, flags = read('<6I')
        if magic != 0x43504447 or version not in (2, 3) or flags & 1:
            raise ValueError('Expected an unencrypted Godot PCK v2 or v3')
        base, = read('<Q')
        if version == 3:
            directory, = read('<Q')
            stream.seek(directory)
        else:
            stream.seek(64, 1)
        count, = read('<I')
        entries = []
        for _ in range(count):
            length, = read('<I')
            name = stream.read(length).rstrip(b'\0').decode('utf-8')
            offset, size = read('<QQ')
            checksum = stream.read(16)
            entry_flags, = read('<I')
            parts = name.removeprefix('res://').split('/')
            if len(parts) == 3 and parts[0] == 'localization' and parts[2] == 'relics.json':
                if entry_flags:
                    raise ValueError('Unsupported PCK entry: ' + name)
                entries.append((parts[1], base + offset, size, checksum))
        for language, offset, size, checksum in entries:
            stream.seek(offset)
            data = stream.read(size)
            if hashlib.md5(data).digest() != checksum:
                raise ValueError('PCK checksum mismatch: ' + language)
            tables[language] = json.loads(data)
            hashes[language] = hashlib.sha256(data).hexdigest()
    english = hashlib.sha256((engine / 'localization_eng/relics.json').read_bytes()).hexdigest()
    if hashes.get('eng') != english:
        raise ValueError('Official tables do not match the pinned English relic table')
    titles = {key: sorted({table[key] for table in tables.values()
                          if isinstance(table.get(key), str) and table[key]
                          and not any(c in table[key] for c in '{}[]')})
              for key in tables['eng'] if key.endswith('.title')}
    return dict(format='autospire-relic-title-aliases-v1', table_sha256=hashes, titles=titles)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pck', type=Path)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = extract(args.pck, args.engine)
    args.output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    print(f"Extracted {len(result['titles'])} titles from {len(result['table_sha256'])} languages")
