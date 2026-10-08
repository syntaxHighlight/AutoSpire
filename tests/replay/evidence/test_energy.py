"""An unanchored energy balance may only cross reversible native changes."""

import copy

import pytest

from autospire.replay.evidence.energy import validate_energy_translation


def states(*, operation="gain_energy", before=4, amount="3", after=7):
    evidence = {
        "energy_history_version": 1,
        "energy_player_ref": "player",
        "energy_pcs_ref": "pcs",
        "energy_combat_ref": "combat",
        "energy_changes": [],
        "pending_energy_sets": [],
    }
    a = {"energy": before, "round": 2, "replay_evidence": copy.deepcopy(evidence)}
    b = {"energy": after, "round": 2, "replay_evidence": copy.deepcopy(evidence)}
    b["replay_evidence"]["energy_changes"].append(
        {
            "cursor": 0,
            "operation": operation,
            "before": before,
            "after": after,
            "delta": after - before,
            "requested": amount,
            "player_ref": "player",
            "pcs_ref": "pcs",
            "combat_ref": "combat",
            "player_kind": "CHARACTER.DEFECT",
            "act": 2,
            "floor": 33,
            "round": 2,
        }
    )
    return a, b


def validate(a, b):
    return validate_energy_translation(a, b, character="DEFECT", act=2, floor=33)


@pytest.mark.parametrize(
    "operation,before,amount,after",
    [
        ("gain_energy", 4, "3", 7),
        ("gain_energy", 8, "1", 9),
        ("lose_energy", 4, "1", 3),
        ("gain_energy", 4, "0.5", 4),
        ("lose_energy", 4, "0.5", 3),
    ],
)
def test_interior_translations_have_unique_inverse(operation, before, amount, after):
    a, b = states(operation=operation, before=before, amount=amount, after=after)
    assert validate(a, b)["delta"] == after - before


@pytest.mark.parametrize("operation", ["assignment", "set_energy", "reset_energy"])
def test_absolute_operations_are_barriers_even_if_balance_unchanged(operation):
    a, b = states(operation=operation, before=4, amount="0", after=4)
    with pytest.raises(ValueError):
        validate(a, b)


@pytest.mark.parametrize("side", ["before", "after"])
def test_pending_set_cannot_cross_action_boundary(side):
    a, b = states()
    (a if side == "before" else b)["replay_evidence"]["pending_energy_sets"] = [42]
    with pytest.raises(ValueError):
        validate(a, b)


@pytest.mark.parametrize(
    "operation,before,amount,after",
    [
        ("lose_energy", 3, "3", 0),
        ("lose_energy", 3, "4", 0),
        ("gain_energy", 999999998, "1", 999999999),
        ("gain_energy", 999999998, "2", 999999999),
    ],
)
def test_clamp_boundaries_cannot_prove_prior_balance(operation, before, amount, after):
    a, b = states(operation=operation, before=before, amount=amount, after=after)
    with pytest.raises(ValueError):
        validate(a, b)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_version",
        "missing_pending",
        "missing_player",
        "wrong_player",
        "wrong_kind",
        "wrong_floor",
        "wrong_act",
        "wrong_round",
        "round_advance",
        "wrong_before",
        "wrong_after",
        "wrong_delta",
        "wrong_cursor",
        "missing_write",
        "nan",
        "infinity",
        "negative",
        "boolean",
        "pcs_changed",
        "combat_changed",
        "wrong_pcs",
        "wrong_combat",
    ],
)
def test_malformed_or_unbound_history_is_rejected(fault):
    a, b = states()
    ev = b["replay_evidence"]
    row = ev["energy_changes"][0]
    if fault == "missing_version":
        ev.pop("energy_history_version")
    elif fault == "missing_pending":
        ev.pop("pending_energy_sets")
    elif fault == "missing_player":
        a["replay_evidence"].pop("energy_player_ref")
    elif fault == "wrong_player":
        row["player_ref"] = "other"
    elif fault == "wrong_kind":
        row["player_kind"] = "CHARACTER.SILENT"
    elif fault == "wrong_floor":
        row["floor"] = 34
    elif fault == "wrong_act":
        row["act"] = 3
    elif fault == "wrong_round":
        row["round"] = 3
    elif fault == "round_advance":
        b["round"] = 3
    elif fault == "wrong_before":
        row["before"] = 3
    elif fault == "wrong_after":
        row["after"] = 8
    elif fault == "wrong_delta":
        row["delta"] = 4
    elif fault == "wrong_cursor":
        row["cursor"] = 1
    elif fault == "missing_write":
        ev["energy_changes"] = []
    elif fault == "nan":
        row["requested"] = "NaN"
    elif fault == "infinity":
        row["requested"] = "Infinity"
    elif fault == "negative":
        row["requested"] = "-1"
    elif fault == "boolean":
        row["requested"] = True
    elif fault == "pcs_changed":
        ev["energy_pcs_ref"] = "new"
    elif fault == "combat_changed":
        ev["energy_combat_ref"] = "new"
    elif fault == "wrong_pcs":
        row["pcs_ref"] = "new"
    elif fault == "wrong_combat":
        row["combat_ref"] = "new"
    with pytest.raises(ValueError):
        validate(a, b)


def test_prior_history_cannot_be_rewritten():
    a, b = states()
    a["replay_evidence"]["energy_changes"] = [
        copy.deepcopy(b["replay_evidence"]["energy_changes"][0])
    ]
    b["replay_evidence"]["energy_changes"][0]["requested"] = "4"
    with pytest.raises(ValueError):
        validate(a, b)


def test_positive_anchor_must_match_native_gain_delta():
    from autospire.replay.evidence.energy import validate_source_energy_change

    a, b = states()
    validate(a, b)
    event = {'d': 3, 'energy': 7, 'act': 2, 'floor': 33}
    assert validate_source_energy_change(b, event, start_cursor=0) == 1
    with pytest.raises(ValueError, match='absent or ambiguous'):
        validate_source_energy_change(b, {**event, 'd': 1}, start_cursor=0)


def test_net_zero_window_does_not_justify_a_positive_anchor():
    from autospire.replay.evidence.energy import validate_source_energy_change

    a, b = states()
    row = b['replay_evidence']['energy_changes'][0]
    b['replay_evidence']['energy_changes'].append({
        **row, 'cursor': 1, 'operation': 'lose_energy', 'before': 7, 'after': 4, 'delta': -3,
    })
    b['energy'] = 4
    assert validate(a, b)['delta'] == 0
    with pytest.raises(ValueError, match='absent or ambiguous'):
        validate_source_energy_change(b, {'d': 1, 'energy': 4, 'act': 2, 'floor': 33}, start_cursor=0)


@pytest.mark.parametrize('amount', [3, 3.0, True])
def test_requested_must_be_exact_native_decimal_string(amount):
    a, b = states(amount=amount)
    with pytest.raises(ValueError):
        validate(a, b)


def test_source_changes_consume_intermediate_writes_in_order():
    from autospire.replay.evidence.energy import validate_source_energy_change

    a, b = states()
    row = b["replay_evidence"]["energy_changes"][0]
    b["replay_evidence"]["energy_changes"].append({
        **row, "cursor": 1, "operation": "lose_energy", "requested": "2",
        "before": 7, "after": 5, "delta": -2,
    })
    b["energy"] = 5
    validate(a, b)
    gain = {"d": 3, "energy": 7, "act": 2, "floor": 33}
    loss = {"d": -2, "energy": 5, "act": 2, "floor": 33}
    cursor = validate_source_energy_change(b, gain, start_cursor=0)
    assert cursor == 1
    with pytest.raises(ValueError, match="absent or ambiguous"):
        validate_source_energy_change(b, gain, start_cursor=cursor)
    cursor = validate_source_energy_change(b, loss, start_cursor=cursor)
    assert cursor == 2
    with pytest.raises(ValueError, match="missing native energy anchor write"):
        validate_source_energy_change(b, loss, start_cursor=cursor)
