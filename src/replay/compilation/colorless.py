"""Read-only generation hints for an immediately owned colorless potion choice."""

import time
from typing import TYPE_CHECKING, Any

from game.wire import ProtocolError
from replay.compilation.initialization import content_candidates

if TYPE_CHECKING:
    from replay.compilation.session import SourceCompiler


_NODES = {f'COLORLESS{i}_EPOCH' for i in range(1, 6)}


def owned_colorless_pick(logs: list[dict[str, Any]], index: int) -> bool:
    if not 0 < index < len(logs):
        return False
    parent, pick = logs[index - 1:index + 1]
    cards = pick.get('cards', [])
    return bool(parent.get('t') == 'potion_start' and parent.get('id') == 'COLORLESS_POTION'
                and pick.get('t') == 'pick' and pick.get('selector') == 'human'
                and pick.get('n_picked') == 1 and len(cards) == 1
                and isinstance(cards[0].get('id'), str) and cards[0].get('up', 0) == 0
                and all(parent.get(k) == pick.get(k) for k in ('act', 'floor')))


def preview_colorless(session: 'SourceCompiler', potion_index: int) -> None:
    index = session.at['index']
    locked = session.executor.start.get('replay_locked_epochs')
    if locked is None or not owned_colorless_pick(session.logs, index + 1):
        return
    session.budget.check()
    started = time.monotonic()
    response = session.executor.client.request(dict(cmd='replay_colorless_options', potion_index=potion_index))
    seconds = time.monotonic() - started
    session.budget.check()
    if (response.get('type') != 'replay_colorless_options' or response.get('version') != 1
            or type(response.get('supported')) is not bool):
        raise ProtocolError('unsupported colorless preview response')
    evidence: dict[str, Any] = dict(index=index, pick_index=index + 1, locked_epochs=list(locked),
                                    supported=response['supported'], seconds=seconds)
    session.initialization_probes.append(evidence)
    session.initialization_hints.pop('colorless', None)
    if not response['supported']:
        evidence['reason'] = response.get('reason')
        return
    rows = response.get('rows')
    candidates = content_candidates(tuple(locked), 'colorless', '', []) + [tuple(locked)]
    expected = {tuple(node for node in candidate if node in _NODES) for candidate in candidates}
    if (response.get('source') != 'POTION.COLORLESS_POTION' or response.get('potion_index') != potion_index
            or type(response.get('rng_counter')) is not int or response['rng_counter'] < 0
            or not isinstance(rows, list) or len(rows) != 32):
        raise ProtocolError('colorless preview identity mismatch')
    projections: set[tuple[str, ...]] = set()
    hints: list[tuple[str, ...]] = []
    target = session.logs[index + 1]['cards'][0]['id']
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get('locked_epochs'), list)
                or not all(isinstance(node, str) for node in row['locked_epochs'])
                or not isinstance(row.get('generated_ids'), list) or len(row['generated_ids']) != 3
                or not all(isinstance(card, str) for card in row['generated_ids'])):
            raise ProtocolError('invalid colorless generation row')
        projection = tuple(row['locked_epochs'])
        if projection not in expected or projection in projections:
            raise ProtocolError('colorless candidate projection mismatch')
        projections.add(projection)
        if target in row['generated_ids']:
            hints.append(tuple(sorted((set(locked) - _NODES) | set(projection))))
    session.initialization_hints['colorless'] = hints
    evidence.update(target_id=target, rng_counter=response['rng_counter'], matching_candidates=[list(c) for c in hints],
                    candidate_count=len(rows), ranking_only=True)
