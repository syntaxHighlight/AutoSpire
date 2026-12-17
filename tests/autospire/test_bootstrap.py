"""A truncated GAE segment must bootstrap on the next unplayed decision."""

from dataclasses import replace

import pytest
import torch
from test_recipe_critic import _decode, _moves, _rooms, _rows

from autospire import public_decision_pb as wire
from autospire.config import CharacterExpertsConfig, CriticConfig
from autospire.critic_inputs import CriticInputs
from autospire.recipes import RecipeError
from autospire.torch_model.critic import hl_gauss_expected_value
from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep, RecipeTargets


def test_bootstrap_uses_training_critic_with_settled_history_and_private_anchors() -> None:
    torch.manual_seed(618)
    model = RecipePolicy(
        8, 16, operations=("end",), roles=(), history_slots=2, critic=CriticConfig(layers=1), critic_move_count=3,
        character_experts=CharacterExpertsConfig("A", 8, 16, ("Ironclad", "Silent")),
    )
    with torch.no_grad():
        # Expert outputs start at zero. Make character routing observable.
        model.scene.blocks[0].character_experts["Ironclad"].feed_forward_out.bias.normal_()
        model.critic.readout.weight.mul_(50)
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")])
    start = _decode(_rows(1, 2), routes)
    frame = _decode(
        _rows(0, 1, 2, 3, 4, 5), routes,
        sections=(("context", 1), ("combat", 1), ("enemies", 2), ("map_nodes", 2)),
    )
    previous = RecipeStep(start, 0, None, RecipeTargets((), frame.entities, ()), after=frame)
    repeated = RecipeStep(frame, 0, None, RecipeTargets((), frame.entities, ()), after=frame)
    private = CriticInputs(
        frame.revision, None, None, None, _moves((0, 1), (1, 2)), _rooms((1, 0), (3, 1)),
    )
    without_moves = replace(private, enemy_moves=None)
    boundaries = [
        (frame, private, "Silent", (previous,)),
        (frame, private, "Ironclad", (previous,)),
        (frame, private, "Silent", ()),
        (frame, without_moves, "Silent", (previous,)),
        (frame, private, "Silent", (previous,) + (repeated,) * 31),
    ]
    expected = []
    with torch.no_grad():
        for decision, inputs, character, prefix in boundaries:
            step = RecipeStep(
                decision, 0, None, RecipeTargets((), decision.entities, ()), after=decision, character=character,
            )
            history = model.training_history_readouts([(prefix, len(prefix))])[0]
            logits = model.training_critic_values(
                (((step,), (0,), (False,), False),), readout_rows=(history[-1],), critic_inputs=(inputs,),
            )
            expected.append(hl_gauss_expected_value(logits).item())

    assert all(abs(value - expected[0]) > 1e-6 for value in expected[1:])
    forwards = []
    with model.critic.readout.register_forward_hook(
        lambda _layer, _args, output: forwards.append((len(output), output.requires_grad)),
    ):
        assert model.bootstrap_values(boundaries) == pytest.approx(expected, abs=1e-6)
        assert model.bootstrap_values([]) == []
    assert forwards == [(len(boundaries), False)]
    with pytest.raises(RecipeError, match="revision"):
        model.bootstrap_values([(frame, replace(private, revision="stale"), "Silent", ())])
