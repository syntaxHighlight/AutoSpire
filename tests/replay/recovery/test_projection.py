"""Recovery projections preserve model information across fresh native identities."""

import json
from copy import deepcopy
from pathlib import Path


def opening():
    path = Path(__file__).parents[2] / "fixtures/replay/checkpoint-execution-opening.json"
    return json.loads(path.read_text())["original"]


def test_recovery_preserves_model_input_despite_segment_local_coordinates():
    from autospire.replay.recovery.recovery_session import select_execution

    before = opening()
    sample = dict(
        sequence=27,
        submission_sequence=27,
        source_index=10,
        submission_index=10,
        execution_ordinal=5,
        observation={k: v for k, v in before.items() if k != "replay_evidence"},
        action=["end_turn"],
    )
    restored = {**sample, "source_index": 15, "submission_index": 15, "execution_ordinal": 0}
    ordinary = ({"success": False, "completed_combats": 1}, [sample])
    candidate = ({"success": True, "completed_combats": 1}, [restored])
    result, samples = select_execution(ordinary, candidate, ascension=10)
    assert samples is candidate[1]
    assert result["recovery_strategy"]["reason"] == "validated_prefix_preserved"


def test_shared_prefix_matching_keeps_source_order_and_repeated_occurrences():
    from autospire.replay.recovery.projection import preserves_sample_prefix

    sample = dict(sequence=27, observation=opening(), action=['end_turn'])
    later = {**sample, 'sequence': 28}
    assert preserves_sample_prefix([sample, later], [sample, later], ascension=10)
    assert not preserves_sample_prefix([sample, later], [later, sample], ascension=10)
    alternate = deepcopy(sample)
    alternate['action'] = next(action['tokens'] for action in
        alternate['observation']['autospire']['legal_actions']
        if action['tokens'][0] == 'play_card')
    assert preserves_sample_prefix([sample, alternate], [sample, alternate], ascension=10)
    assert not preserves_sample_prefix([sample, alternate], [alternate, sample], ascension=10)


def test_model_projection_uses_physical_identity_not_guid_sorting():
    import re

    from autospire.replay.recovery.projection import sample_projection

    before = opening()
    sample = dict(
        sequence=27,
        observation={k: v for k, v in before.items() if k != "replay_evidence"},
        action=["end_turn"],
    )
    refs = sorted(set(re.findall(r'"([0-9a-f]{32})"', json.dumps(sample))))
    mapping = {ref: f"{len(refs) - i:032x}" for i, ref in enumerate(refs)}

    def renamed(value):
        if type(value) is str:
            return mapping.get(value, value)
        if type(value) is list:
            return [renamed(v) for v in value]
        if type(value) is dict:
            return {mapping.get(k, k): renamed(v) for k, v in value.items()}
        return value

    other = renamed(sample)
    cards = other["observation"]["autospire"]["cards"]
    draw = iter(sorted((c for c in cards if c["zone"] == "draw"), key=lambda c: c["ref"]))
    other["observation"]["autospire"]["cards"] = [
        next(draw) if c["zone"] == "draw" else c for c in cards
    ]
    expected = sample_projection([sample], ascension=10)
    assert sample_projection([other], ascension=10) == expected
    changed = deepcopy(other)
    changed["observation"]["autospire"]["state"]["player"]["gold"] += 1
    assert sample_projection([changed], ascension=10) != expected
    changed = deepcopy(other)
    changed["action"] = next(
        a["tokens"]
        for a in changed["observation"]["autospire"]["legal_actions"]
        if a["tokens"][0] == "play_card"
    )
    assert sample_projection([changed], ascension=10) != expected
    changed = deepcopy(other)
    card = next(c for c in changed["observation"]["autospire"]["cards"] if c["zone"] == "draw")
    card["upgrade"] += 1
    assert sample_projection([changed], ascension=10) != expected


def test_complete_action_mask_and_pet_identity_are_audited():
    from autospire.replay.recovery.projection import sample_projection

    before = opening()
    observation = {k: v for k, v in before.items() if k != "replay_evidence"}
    observation["autospire"]["pets"] = [
        dict(ref="pet-original", kind="MONSTER.OSTY", hp=1, max_hp=1, block=0)
    ]
    sample = dict(sequence=27, observation=observation, action=["end_turn"])
    expected = sample_projection([sample], ascension=10)
    changed = deepcopy(sample)
    changed["observation"]["autospire"]["pets"][0]["ref"] = "pet-fresh"
    assert sample_projection([changed], ascension=10) == expected
    changed["observation"]["autospire"]["pets"][0]["hp"] = 2
    assert sample_projection([changed], ascension=10) != expected
    changed = deepcopy(sample)
    actions = changed["observation"]["autospire"]["legal_actions"]
    actions.remove(next(action for action in actions if action["tokens"][0] == "play_card"))
    assert sample_projection([changed], ascension=10) != expected


def test_draw_duplicate_projection_preserves_selector_identity_without_guid_order():
    from autospire.replay.recovery.projection import sample_projection

    before = opening()
    raw = deepcopy({k: v for k, v in before.items() if k != "replay_evidence"})
    cards = raw["autospire"]["cards"]
    template = deepcopy(next(c for c in cards if c["zone"] == "draw"))
    duplicates = [{**template, "ref": "draw-copy-a"}, {**template, "ref": "draw-copy-b"}]
    raw["autospire"]["cards"] = [c for c in cards if c["zone"] != "draw"] + duplicates
    raw["decision"] = raw["autospire"]["state"]["decision"] = "card_select"
    raw["autospire"]["legal_actions"] = []
    raw["autospire"]["prompt"] = dict(
        kind="card_select",
        source="CARD.SEEK",
        min_select=1,
        max_select=1,
        candidates=[dict(ref=c["ref"], index=i) for i, c in enumerate(duplicates)],
    )
    sample = dict(sequence=27, observation=raw, action=["select_cards", "draw-copy-b", "finish"])
    expected = sample_projection([sample], ascension=10)
    permuted = deepcopy(sample)
    permuted["observation"]["autospire"]["cards"][-2:] = list(reversed(duplicates))
    assert sample_projection([permuted], ascension=10) == expected
    changed = deepcopy(permuted)
    changed["action"][1] = "draw-copy-a"
    assert sample_projection([changed], ascension=10) != expected
    changed = deepcopy(permuted)
    changed["observation"]["autospire"]["prompt"]["candidates"][1]["index"] = 2
    assert sample_projection([changed], ascension=10) != expected
