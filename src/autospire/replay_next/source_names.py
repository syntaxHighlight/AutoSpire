"""Normalize official localized event titles without changing source evidence."""

import hashlib
import json
from pathlib import Path
from typing import Any

from autospire.replay_next.candidates import CompilationError


def normalize_names(logs: list[dict[str, Any]], engine: Path) -> list[dict[str, Any]]:
    resource = json.loads(Path(__file__).with_name('title_aliases.json').read_text())
    aliases: dict[str, set[str]] = {}
    for key, names in resource['titles'].items():
        for name in names:
            aliases.setdefault(name, set()).add(key)
    verified = False

    def normalize(option: dict[str, Any]) -> dict[str, Any]:
        nonlocal verified
        value = option.get('option_id')
        if not isinstance(value, str):
            # Leave malformed late input to fail at its own execution position,
            # preserving any earlier verified prefix.
            return dict(option, canonical_option_ids=[])
        # Never trust source-supplied derived fields. Stable keys take precedence.
        keys = [value]
        if value in aliases and value not in resource['titles']:
            if not verified:
                table = engine / 'localization_eng/relics.json'
                if (not table.is_file() or hashlib.sha256(table.read_bytes()).hexdigest()
                        != resource['table_sha256']['eng']):
                    raise CompilationError('localized source title catalog does not match engine')
                verified = True
            keys = sorted(aliases[value])
        return dict(option, canonical_option_ids=keys)

    return [dict(row, options=[normalize(o) for o in row['options']])
            if row.get('decision_type') == 'event' and row['t'] == 'decision'
            else normalize(row) if row.get('decision_type') == 'event' and row['t'] == 'outcome'
            else row for row in logs]
