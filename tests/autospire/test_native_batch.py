"""Native Critic packing and privileged-input isolation invariants."""

import numpy as np
import pytest
import torch

from autospire.config import CriticConfig
from autospire.engine.native import default_extension_path
from autospire.recipes import RecipeAction, RecipeOperand
from autospire.representation.critic_inputs import CriticDrawOrder, CriticInputs
from autospire.representation.packing import pack_critic_batch
from autospire.torch_model.recipe_policy import RecipePolicy


@pytest.fixture(autouse=True)
def require_native_ext() -> None:
    if not default_extension_path().is_file():
        pytest.skip("requires built Rust engine")


def test_critic_unknown_draw_retains_original_positions() -> None:
    draw = CriticDrawOrder(np.array([4098, 0, 4099], np.uint32), np.array([0, 0, 2], np.uint32))
    inputs = CriticInputs("r", draw, None, None, None, None)
    packed = pack_critic_batch((0, 2, 5), (inputs, inputs))
    assert packed.draw_cards is not None and packed.draw_cards.tolist() == [4098, 0, 4099] * 2
    assert packed.draw_positions is not None and packed.draw_positions.tolist() == [0, 1, 2] * 2
    assert packed.draw_levels is not None and packed.draw_levels.tolist() == [0, 0, 2] * 2


@torch.no_grad()
def test_changing_only_private_draw_order_preserves_policy() -> None:
    from autospire.representation.scene_schema import OPERATIONS, ROLES
    from tests.autospire.conftest import native_decision, native_step

    torch.manual_seed(53)
    model = RecipePolicy(4100, 8, operations=OPERATIONS, roles=ROLES, critic=CriticConfig(layers=1))
    actions = (RecipeAction("play_card", 0, (RecipeOperand("source", "row", 1),)), RecipeAction("end_turn", 1, ()))
    frame = native_decision("r", [[1], [2]], sections=(("player", 1), ("hand", 1)), actions=actions)
    after = native_decision(
        "r2", [[1], [2]], sections=(("player", 1), ("hand", 1)), actions=actions,
    )
    prepared = model.prepare_decision(frame)
    step = native_step(frame, after, 0, prepared=prepared)

    def evaluate(cards: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        draw = CriticDrawOrder(np.array(cards, np.uint32), np.zeros(3, np.uint32))
        private = CriticInputs("r", draw, None, None, None, None)
        critic, _ = model.training_critic_values((((step,), (0,), (False,)),),
                                                 critic_inputs=(private,))
        policy, = model.decisions((prepared,))
        return critic, policy.root_log_probs

    first, policy = evaluate([4098, 0, 4099])
    second, same = evaluate([4099, 0, 4098])
    assert not torch.equal(first, second)
    torch.testing.assert_close(policy, same, rtol=0, atol=0)
