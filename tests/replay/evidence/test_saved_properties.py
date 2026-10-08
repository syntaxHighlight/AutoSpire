from copy import deepcopy

import pytest

from autospire.replay.evidence.saved_properties import (
    recorded_relic_properties,
    validate_source_relics,
)


def snapshots():
    return ([{"id": "SILVER_CRUCIBLE", "state": {
        "times_used": 0, "treasure_rooms_entered": 0}}],
        [{"id": "RELIC.SILVER_CRUCIBLE", "props": {"ints": [
            {"name": "TimesUsed", "value": 0},
            {"name": "TreasureRoomsEntered", "value": 0}]}}])


def test_zero_saved_counters_are_validated_without_mutating_native_save():
    source, native = snapshots()
    original = deepcopy(native)
    validate_source_relics(source, native)
    assert native == original
    source[0]["state"]["times_used"] = 1
    with pytest.raises(ValueError, match="state mismatch"):
        validate_source_relics(source, native)


@pytest.mark.parametrize("change", ["missing", "unknown", "boolean", "duplicate", "bad_group"])
def test_invalid_or_unproved_state_is_rejected(change):
    source, native = snapshots()
    if change == "missing":
        native[0].pop("props")
    elif change == "unknown":
        source[0]["state"]["invented_counter"] = 0
    elif change == "boolean":
        source[0]["state"]["times_used"] = False
    elif change == "duplicate":
        native[0]["props"]["ints"].append({"name": "TimesUsed", "value": 0})
    else:
        native[0]["props"]["floats"] = []
    with pytest.raises(ValueError):
        validate_source_relics(source, native)


def test_recorder_projection_uses_exact_name_and_lossy_array_contract():
    assert recorded_relic_properties({
        "ints": [{"name": "HPSeen", "value": 2}],
        "bools": [{"name": "Triggered", "value": False}],
        "strings": [{"name": "Label", "value": "x"}],
        "int_arrays": [{"name": "Rolls", "value": [1, 2]}],
        "model_ids": [{"name": "CardKind", "value": "CARD.STRIKE"}],
    }) == {"h_p_seen": 2, "triggered": False, "label": "x", "rolls": [], "card_kind": "STRIKE"}


def test_older_snapshot_without_state_preserves_unrepresented_native_properties():
    source, native = snapshots()
    source[0].pop("state")
    validate_source_relics(source, native)
