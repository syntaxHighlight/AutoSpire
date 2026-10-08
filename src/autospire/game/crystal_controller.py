"""Deterministic crystal sphere control using only the currently visible grid."""

from dataclasses import dataclass
from typing import Any

from autospire.game.actions import ActionSpace
from autospire.game.wire import ProtocolError, decision_response

CONTROLLER_VERSION = "visible-v1"
_CONTEXT = "EVENT.CRYSTAL_SPHERE:minigame"
_TOOLS = {"crystal_sphere_small": "small", "crystal_sphere_big": "big"}
_POSITIVE = ("visible_gold", "visible_card", "visible_potion", "visible_relic")


@dataclass(frozen=True)
class _Cell:
    hidden: bool
    positive: bool
    curse: bool


def is_crystal_decision(state: dict[str, Any]) -> bool:
    """Recognize the authoritative grid context, rather than CLI presentation flags."""
    current = decision_response(state)
    extension = current.get("autospire")
    if current.get("decision") != "event_choice" or not isinstance(extension, dict):
        return False
    choices = extension.get("choices", [])
    if not isinstance(choices, list):
        raise ProtocolError("invalid crystal sphere choice list")
    return any(isinstance(choice, dict) and choice.get("context") == _CONTEXT for choice in choices)


def _integer(stats: dict[str, Any], key: str, *, default: int | None = None) -> int:
    value = stats.get(key, default)
    if type(value) is int:
        return value
    if isinstance(value, str) and 0 < len(value) <= 10 and all("0" <= c <= "9" for c in value):
        return int(value)
    raise ProtocolError(f"crystal sphere {key} must be an exact nonnegative integer")


def _flag(stats: dict[str, Any], key: str, *, default: int | None = None) -> bool:
    value = _integer(stats, key, default=default)
    if value not in (0, 1):
        raise ProtocolError(f"crystal sphere {key} must be 0 or 1")
    return bool(value)


def _grid(
    state: dict[str, Any],
) -> tuple[dict[tuple[int, int], _Cell], dict[str, tuple[int, int, str]]]:
    if not is_crystal_decision(state):
        raise ProtocolError("not a crystal sphere grid decision")
    current = decision_response(state)
    choices = current["autospire"].get("choices")
    if not isinstance(choices, list) or len(choices) != 242:
        raise ProtocolError("crystal sphere requires both tools for all 121 cells")
    grid: dict[tuple[int, int], _Cell] = {}
    references: dict[str, tuple[int, int, str]] = {}
    tool_stats: dict[tuple[int, int], dict[str, Any]] = {}
    coordinates: set[tuple[int, int, str]] = set()
    budget: int | None = None
    for choice in choices:
        if not isinstance(choice, dict) or choice.get("context") != _CONTEXT:
            raise ProtocolError("mixed crystal sphere choice contexts")
        stats = choice.get("stats")
        if not isinstance(stats, dict):
            raise ProtocolError("missing crystal sphere cell stats")
        if _integer(stats, "grid_width") != 11 or _integer(stats, "grid_height") != 11:
            raise ProtocolError("unsupported crystal sphere grid dimensions; expected 11 by 11")
        x, y = _integer(stats, "grid_x"), _integer(stats, "grid_y")
        if not 0 <= x < 11 or not 0 <= y < 11:
            raise ProtocolError("crystal sphere coordinates outside grid")
        remaining = _integer(stats, "divinations_remaining")
        if not 1 <= remaining <= 6 or budget is not None and budget != remaining:
            raise ProtocolError("invalid or inconsistent crystal sphere remaining budget")
        budget = remaining
        hidden = _flag(stats, "hidden")
        kind = choice.get("kind")
        tool = _TOOLS.get(kind) if isinstance(kind, str) else None
        ref = choice.get("ref")
        if tool is None or not isinstance(ref, str) or not ref or ref in references:
            raise ProtocolError("invalid crystal sphere tool or reference")
        coordinate = (x, y, tool)
        if coordinate in coordinates:
            raise ProtocolError("duplicate crystal sphere cell tool")
        coordinates.add(coordinate)
        if (x, y) in tool_stats and tool_stats[x, y] != stats:
            raise ProtocolError("crystal sphere tools disagree about their cell stats")
        tool_stats[x, y] = stats
        if type(choice.get("enabled")) is not bool or choice["enabled"] and not hidden:
            raise ProtocolError("invalid crystal sphere enabled cell")
        expected_index = 2 * (11 * y + x) + (tool == "big")
        if (
            choice.get("action") != "choose_option"
            or choice.get("argument") != "option_index"
            or type(choice.get("index")) is not int
            or choice["index"] != expected_index
        ):
            raise ProtocolError("invalid crystal sphere choice command")
        # Never inspect even purported visible-item flags on a hidden cell. Extra
        # layout/reward fields in the raw input cannot enter the scoring function.
        positive = False if hidden else any([_flag(stats, key, default=0) for key in _POSITIVE])
        curse = False if hidden else _flag(stats, "visible_curse", default=0)
        grid[x, y] = _Cell(hidden, positive, curse)
        references[ref] = coordinate
    if len(grid) != 121:
        raise ProtocolError("crystal sphere grid has missing cells")
    return grid, references


def _neighbors(x: int, y: int) -> set[tuple[int, int]]:
    return {
        (x + dx, y + dy)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        if 0 <= x + dx < 11 and 0 <= y + dy < 11
    }


def choose_crystal_action(state: dict[str, Any]) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Avoid known curses, follow revealed reward edges, then uncover more fog.

    Tool and cell form one native action. Small wins an otherwise equal tie;
    coordinates break ties by row then column, independently of opaque references.
    """
    grid, references = _grid(state)
    space = ActionSpace.from_response(state)
    candidates = []
    for action in space.commands:
        if len(action) != 2 or action[0] != "choose_option" or action[1] not in references:
            continue
        x, y, tool = references[action[1]]
        footprint = {(x, y)} if tool == "small" else _neighbors(x, y)
        new_cells = {position for position in footprint if grid[position].hidden}
        curse_contacts = sum(grid[position].curse for position in footprint)
        # Clues count only edges from newly uncovered cells to already visible
        # positive items. Rewards elsewhere in an already clear footprint score
        # nothing; repeatedly sweeping cleared reward regions is not rewarded.
        clues = sum(
            grid[neighbor].positive for px, py in new_cells for neighbor in _neighbors(px, py)
        )
        score = (-curse_contacts, clues, len(new_cells), -y, -x, tool == "small")
        candidates.append((score, action, x, y, tool, len(new_cells), curse_contacts))
    if not candidates:
        raise ProtocolError("crystal sphere has no legal cell action")
    score, action, x, y, tool, expected, contacts = max(
        candidates, key=lambda candidate: candidate[0]
    )
    avoided_curse = any(candidate[-1] > contacts for candidate in candidates)
    reason = (
        "avoid_known_curse"
        if avoided_curse
        else "follow_visible_reward"
        if score[1] > 0
        else "explore_hidden_cells"
    )
    return action, {
        "version": CONTROLLER_VERSION,
        "x": x,
        "y": y,
        "tool": tool,
        "reason": reason,
        "expected_new_cells": expected,
        "known_curse_contacts": contacts,
    }


def count_revealed(before: dict[str, Any], after: dict[str, Any]) -> int | None:
    """Count observed fog changes; return None once native completion hides the grid.

    The caller can report expected_new_cells at completion, labelled as an estimate.
    """
    old, _ = _grid(before)
    if not is_crystal_decision(after):
        return None
    new, _ = _grid(after)
    if any(not cell.hidden and new[position].hidden for position, cell in old.items()):
        raise ProtocolError("crystal sphere fog unexpectedly returned")
    return sum(cell.hidden and not new[position].hidden for position, cell in old.items())
