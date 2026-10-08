"""Synthetic resource-journal capability on captures predating the native hooks.

The original fixture hashes still verify the unmodified native artifacts. These
empty streams are caller seams for reward/checkpoint tests, not evidence that an
old native capture observed every heal or max-HP write.
"""

from copy import deepcopy
from typing import Any


def with_synthetic_resource_evidence(value: Any) -> Any:
    result = deepcopy(value)

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            evidence = node.get("replay_evidence")
            if isinstance(evidence, dict):
                evidence.setdefault("player_heal_history_version", 1)
                evidence.setdefault("player_heals", [])
                evidence.setdefault("player_max_hp_history_version", 1)
                evidence.setdefault("player_max_hp_changes", [])
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(result)
    return result


def with_synthetic_blocked_auto_evidence(value: Any) -> Any:
    """Mock current card capabilities only for empty old streams; preserve original capture bytes/hash.

    This test seam claims no native completion. Real v2 receipts, helpers and
    failure/pending dispositions are covered by test_blocked_auto_evidence.
    """
    result = deepcopy(value)

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            evidence = node.get("replay_evidence")
            if (isinstance(evidence, dict)
                    and type(evidence.get("blocked_auto_history_version")) is int
                    and evidence["blocked_auto_history_version"] == 1):
                assert evidence["blocked_auto_events"] == []
                assert evidence["pending_blocked_auto"] == []
                evidence["blocked_auto_history_version"] = 2
            if (isinstance(evidence, dict)
                    and type(evidence.get("turn_end_card_history_version")) is int
                    and evidence["turn_end_card_history_version"] in (1, 2, 3)):
                assert evidence["turn_end_card_events"] == []
                assert evidence["pending_turn_end_cards"] == []
                evidence["turn_end_card_history_version"] = 4
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(result)
    return result
