"""Consumed source offers constrain private native crystal reward previews."""

from collections import Counter
from typing import Any

from autospire.replay_next.candidates import CompilationError
from autospire.replay_next.preparation import SourcePreparation


def consumed_offers(logs: list[dict[str, Any]], index: int, end: int,
                    preparation: SourcePreparation) -> list[list[dict[str, Any]]]:
    anchors: dict[int, list[dict[str, Any]]] = {}
    for pos in range(index + 1, end):
        event = logs[pos]
        acquisition = preparation.acquisitions.get(pos)
        if pos in preparation.card_rewards and acquisition is not None:
            anchor = acquisition.anchor
        elif (event['t'] == 'outcome' and event.get('decision_type') == 'card_reward'
              and event.get('outcome') == 'skip'):
            decision = preparation.decision(pos)
            if decision is None:
                continue
            anchor = decision.offer
        else:
            continue
        offer = logs[anchor]
        options = offer.get('options', [])
        # Only complete presented offers are exact evidence. Missing offers keep
        # the existing later acquisition checks, rather than inventing a set.
        if (offer.get('t') != 'decision' or offer.get('n_presented') != len(options)
                or not options or any(not c.get('presented', True) for c in options)
                or any('option_id' not in c or 'up' not in c for c in options)):
            continue
        anchors[anchor] = [dict(kind='CARD.' + c['option_id'], upgrade=c['up']) for c in options]
    return [anchors[anchor] for anchor in sorted(anchors)]


def offers_match(expected: list[list[dict[str, Any]]], actual: list[list[dict[str, Any]]]) -> bool:
    """Consumed generation offers form a subsequence; unconsumed extras are allowed."""
    cursor = 0
    for offer in actual:
        if cursor < len(expected) and offer == expected[cursor]:
            cursor += 1
    return cursor == len(expected)


def preview_matches(response: dict[str, Any], expected: list[list[dict[str, Any]]],
                    relics: tuple[str, ...] = (), *, row_index: int = 0,
                    row_count: int = 1) -> bool | None:
    if response.get('type') != 'crystal_reward_preview' or response.get('version') != 1:
        raise CompilationError('invalid native crystal reward preview')
    if response.get('supported') is False:
        return None
    rows = response.get('rows')
    if not isinstance(rows, list) or len(rows) != row_count or not 0 <= row_index < row_count:
        raise CompilationError('invalid native crystal reward preview rows')
    row = rows[row_index]
    if not isinstance(row, dict):
        raise CompilationError('invalid native crystal card preview')
    if row.get('supported') is False:
        return None
    if row.get('supported') is not True or not isinstance(row.get('cards'), list):
        raise CompilationError('invalid native crystal card preview')
    return (offers_match(expected, row['cards'])
            and not Counter(relics) - Counter(row.get('relics', [])))


def preview_conflicts(response: dict[str, Any], expected: list[list[dict[str, Any]]],
                      relics: tuple[str, ...] = (), *, row_index: int = 0,
                      row_count: int = 1) -> set[str]:
    """Keep positive content evidence available to initialization alternatives."""
    rows = response.get('rows', [])
    if (response.get('supported') is not True or len(rows) != row_count
            or rows[row_index].get('supported') is not True):
        return set()
    row = rows[row_index]
    available = {c['kind'] for offer in row['cards'] for c in offer}
    domains = {'card'} if any(c['kind'] not in available for offer in expected for c in offer) else set()
    if Counter(relics) - Counter(row.get('relics', [])):
        domains.add('relic')
    return domains
