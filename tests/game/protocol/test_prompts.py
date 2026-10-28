import json
from pathlib import Path

import mlx.core as mx

from encoding.mlx_fields import EntityFieldEncoder
from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter


def test_real_multiselect_retains_combat_context_and_card_instance_identity() -> None:
    fixture = json.loads((Path(__file__).parents[2] / "fixtures/protocol/card-selection.json").read_text())
    before, after = fixture["before"], fixture["after"]
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    observations = [adapter.encode(state) for state in (before, after)]
    space = ActionSpace.from_response(before)
    selected = fixture["action"][1:-1]
    assert len(selected) == 2 and selected[0] != selected[1]
    cards = {c["ref"]: c for c in before["autospire"]["cards"]}
    assert cards[selected[0]]["kind"] == cards[selected[1]]["kind"]
    assert space.command(tuple(fixture["action"]), revision=space.revision)["args"]["indices"]
    entities = {entity.ref: entity for entity in observations[0].entities}
    assert entities["player"].numbers["energy"].value == before["energy"]
    assert entities["prompt"].categories["source"] == "POTION.GAMBLERS_BREW"
    candidates = {r.source for r in observations[0].relations if r.kind == "candidate_for"}
    assert candidates == {c["ref"] for c in before["autospire"]["prompt"]["candidates"]}
    assert "prompt" not in {e.ref for e in observations[1].entities}
    discarded = {c["ref"] for c in after["autospire"]["cards"] if c["zone"] == "discard"}
    assert set(selected) <= discarded
    vocabulary = Vocabulary.from_observations(observations)
    encoder = EntityFieldEncoder(vocabulary)
    assert all(bool(mx.all(mx.isfinite(encoder(observation.entities)))) for observation in observations)


def test_native_reward_reroll_then_take_then_skip_second_reward() -> None:
    fixture = json.loads((Path(__file__).parents[2] / "fixtures/protocol/card-rewards.json").read_text())
    reroll, take, skip = [s for s in fixture["steps"] if s["before"]["decision"] == "card_reward"]
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    for step in fixture["steps"]:
        before, after = step["before"], step["after"]
        space = ActionSpace.from_response(before)
        space.validate_command(space.command(tuple(step["action"]), revision=space.revision))
        adapter.encode(before)
        adapter.encode(after)
        assert before["autospire"]["revision"] != after["autospire"]["revision"]
    old = {c["ref"] for c in reroll["before"]["autospire"]["prompt"]["candidates"]}
    new = {c["ref"] for c in reroll["after"]["autospire"]["prompt"]["candidates"]}
    assert old.isdisjoint(new)
    assert all(
        a["kind"] != "REROLL" for a in reroll["after"]["autospire"]["prompt"]["alternatives"]
    )
    assert take["after"]["decision"] == "reward_screen"
    assert take["action"][1] in {
        c["ref"] for c in take["after"]["autospire"]["cards"] if c["zone"] == "deck"
    }
    assert skip["after"]["decision"] == "reward_screen"
    assert fixture["steps"][-1]["after"]["decision"] == "map_select"
    assert len([c for c in skip["before"]["autospire"]["cards"] if c["zone"] == "deck"]) == len(
        [c for c in skip["after"]["autospire"]["cards"] if c["zone"] == "deck"]
    )


def test_scroll_boxes_selects_a_bundle_and_preserves_membership() -> None:
    fixture = json.loads((Path(__file__).parents[2] / "fixtures/protocol/card-bundles.json").read_text())
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    before, after = fixture["before"], fixture["after"]
    observation = adapter.encode(before)
    space = ActionSpace.from_response(before)
    chosen = fixture["action"][1]
    assert (
        space.command(tuple(fixture["action"]), revision=space.revision)["action"]
        == "select_bundle"
    )
    members = {
        r.source for r in observation.relations if r.kind == "member_of" and r.target == chosen
    }
    assert len(members) > 1
    assert members <= {c["ref"] for c in after["autospire"]["cards"] if c["zone"] == "deck"}
    observations = [observation, adapter.encode(after)]
    vocabulary = Vocabulary.from_observations(observations)
    encoder = EntityFieldEncoder(vocabulary)
    assert all(bool(mx.all(mx.isfinite(encoder(observation.entities)))) for observation in observations)
