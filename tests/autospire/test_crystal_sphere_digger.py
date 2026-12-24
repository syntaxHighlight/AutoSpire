"""Tests for native Crystal Sphere digger helper and vocabulary cleanup."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autospire.engine.native import (
    crystal_sphere_pick,
    default_extension_path,
    load_native_extension,
)
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.representation.scene_schema import OPERATIONS

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"
EXT_PATH = default_extension_path(FORK)
pytestmark = pytest.mark.skipif(not EXT_PATH.is_file(), reason="requires Rust campaign build")


def test_crystal_sphere_pick_fresh_and_partial_board() -> None:
    all_cells = [(x, y) for x in range(11) for y in range(11)]
    pick = crystal_sphere_pick(all_cells, [], remaining=6, total=6, fork=FORK)
    assert pick is not None
    x, y = pick
    assert 0 <= x < 11 and 0 <= y < 11

    # Partial board with both short and full class names accepted
    cleared = {(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    hidden = [cell for cell in all_cells if cell not in cleared]
    shown = [(x, y, "CrystalSphereRelic"), (x + 1, y, "Relic")]
    next_pick = crystal_sphere_pick(hidden, shown, remaining=5, total=6, fork=FORK)
    assert next_pick is not None
    nx, ny = next_pick
    assert 0 <= nx < 11 and 0 <= ny < 11


def test_crystal_sphere_pick_edge_and_error_validation() -> None:
    # No remaining divinations or no hidden cells -> None
    assert crystal_sphere_pick([(0, 0)], [], remaining=0, total=3, fork=FORK) is None
    assert crystal_sphere_pick([], [], remaining=3, total=3, fork=FORK) is None

    # Out-of-bounds coordinates
    with pytest.raises(ValueError, match="out of 0..11"):
        crystal_sphere_pick([(-1, 0)], [], remaining=1, total=3, fork=FORK)
    with pytest.raises(ValueError, match="out of 0..11"):
        crystal_sphere_pick([(11, 0)], [], remaining=1, total=3, fork=FORK)
    with pytest.raises(ValueError, match="out of 0..11"):
        crystal_sphere_pick([(0, 0)], [(0, 11, "Relic")], remaining=1, total=3, fork=FORK)

    # remaining > total
    with pytest.raises(ValueError, match="exceeds total"):
        crystal_sphere_pick([(0, 0)], [], remaining=4, total=3, fork=FORK)

    # Unknown item class
    with pytest.raises(ValueError, match="Unknown crystal sphere item class"):
        crystal_sphere_pick([(0, 0)], [(1, 1, "NotAnItem")], remaining=1, total=3, fork=FORK)


def test_crystal_sphere_symbols_removed_from_vocabulary() -> None:
    assert "divine_cell" not in OPERATIONS
    installed = InstalledVocabulary.load(load_native_extension(FORK), ROOT, FORK)
    ids = json.loads(installed.plan.payload)["ids"]
    assert "kind:tool" not in ids
    assert "kind:board_cell" not in ids
    assert not any(k.startswith("cat:tool:") for k in ids)
    assert not any(k.startswith("cat:board_cell:") for k in ids)
    assert "cat:event_state:CRYSTAL_SPHERE" not in ids
