"""Native host batches must preserve local decision references across reordering."""

from copy import replace

import numpy as np
import pytest
import torch

from autospire.config import CriticConfig
from autospire.critic_inputs import CriticDrawOrder, CriticInputs
from autospire.engine import packing as native_batch
from autospire.engine.native import default_extension_path
from autospire.recipes import (
    RecipeAction,
    RecipeError,
    RecipeOperand,
    RecipeRelation,
    RecipeRows,
)
from autospire.representation.packing import (
    concat_prepared_recipe_batches,
    pack_critic_batch,
    pack_decision_actions,
    plan_scene_gather,
    prepare_decision,
    prepare_recipe_batch,
)
from autospire.representation.scene_layout import SceneEncoding
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.scene_encoder import SceneEncoder


@pytest.fixture(autouse=True)
def require_native_ext() -> None:
    if not default_extension_path().is_file():
        pytest.skip("requires built Rust engine")


def _rows(*indices: int) -> RecipeRows:
    return RecipeRows(len(indices), np.arange(len(indices) + 1, dtype=np.uint32),
                      np.array(indices, dtype=np.uint32), None)


def test_csr_sliced_dense_weights_and_retained_batch() -> None:
    source = RecipeRows(
        4, np.array([0, 1, 1, 3, 4], np.uint16), np.array([3, 5, 6, 9], np.uint16),
        np.array([1.5, 1.0, 0.0, -1.0], np.float32),
    )
    deck = _rows(70000, 2)
    old = prepare_recipe_batch((source._slice(1, 3), _rows(), deck))
    assert old.row_counts == (2, 0, 2)
    assert old.coefficients is not None
    for arr in (old.indices, old.offsets, old.coefficients):
        assert not arr.flags.writeable
    deck.indices[0] = 4
    new = concat_prepared_recipe_batches((prepare_recipe_batch((deck,)), old, old))
    assert new.offsets.tolist() == [0, 1, 2, 2, 4, 5, 6, 6, 8, 9, 10]
    assert new.indices.tolist() == [4, 2] + [5, 6, 70000, 2] * 2
    assert new.coefficients is not None
    assert new.coefficients.tolist() == [1, 1] + [1, 0, 1, 1] * 2
    assert old.indices.tolist() == [5, 6, 70000, 2]
    assert old.offsets.tolist() == [0, 0, 2, 3, 4]
    assert old.coefficients.tolist() == [1, 0, 1, 1]


def test_large_dense_csr_rebases_views_including_empty_rows() -> None:
    base = RecipeRows(
        4, np.array([0, 1, 1, 3, 4], np.uint32), np.array([3, 5, 6, 9], np.uint32),
        np.array([1.5, 0, -1, 2], np.float32),
    )
    parts = (base._slice(1, 3), base._slice(3, 4), base._slice(0, 1)) * 24
    batch = prepare_recipe_batch(parts)
    assert batch.coefficients is not None
    np.testing.assert_array_equal(np.diff(batch.offsets), [0, 2, 1, 1] * 24)
    np.testing.assert_array_equal(batch.indices, [5, 6, 9, 3] * 24)
    np.testing.assert_array_equal(batch.coefficients, [0, -1, 2, 1.5] * 24)
    assert not any(t.flags.writeable for t in (batch.offsets, batch.indices, batch.coefficients))
    invalid = replace(base, offsets=np.array([0, 1, 3, 2, 4], np.uint32))
    with pytest.raises(RecipeError):
        prepare_recipe_batch((*parts, invalid))


def test_many_relocations_keep_literals_and_check_each_span() -> None:
    parts = [((1, 0), 10, 12), ((-2,), 0, -1), ((), 1, 1)] * 32
    np.testing.assert_array_equal(native_batch.relocate(parts), [11, 10, -2] * 32)
    for invalid in [((-1,), 4, 6), ((2,), 4, 6), ((2**63 - 1,), 2, 6)]:
        with pytest.raises(RecipeError, match="outside local span 96"):
            native_batch.relocate([*parts, invalid])


def test_action_rows_and_previews_use_distinct_reordered_spans() -> None:
    from autospire.representation.scene_schema import OPERATIONS, ROLES, validate_symbols
    from tests.autospire.conftest import native_decision

    play = RecipeAction("play_card", 0, (RecipeOperand("source", "row", 1), RecipeOperand("target_preview", "row", 2),
                                         RecipeOperand("col", "scalar", -5)))
    end = RecipeAction("end_turn", 1, ())
    frame = native_decision(
        "r", [[2], [3], [4]],
        sections=(("combat", 1), ("hand", 1), ("previews", 1)),
        actions=(play, end),
    )
    roles = validate_symbols(ROLES)
    ops = validate_symbols(OPERATIONS)
    long = prepare_decision(frame, operation_ids=ops, role_ids=roles)
    single = native_decision("r", [[7]], sections=(("player", 1),), actions=(replace(end, command_ordinal=0),))
    short = prepare_decision(single, operation_ids=ops, role_ids=roles)
    keys, outputs = ((3, 4), (4, 7), (0, 3)), ((8, 11), (0, 4), (4, 8))
    batch = pack_decision_actions((short, long, long), keys, outputs, entity_offset=2)
    assert batch.root_starts == (0, 1, 3, 5)
    assert batch.root_owners.tolist() == [0, 1, 1, 2, 2]
    assert list(batch.routes.operations) == [ops["end_turn"], ops["play_card"], ops["end_turn"], ops["play_card"], ops["end_turn"]]
    assert list(batch.routes.row.values) == [3, 7]
    assert list(batch.routes.preview.values) == [6, 2]
    assert list(batch.routes.preview.owners) == [1, 3]
    assert list(batch.routes.scalar.values) == [-5, -5]
    assert list(batch.routes.scalar.roles) == [roles["col"], roles["col"]]
    with pytest.raises(RecipeError, match="outside local span"):
        pack_decision_actions((long, short), ((0, 2), (2, 3)), outputs[1:], entity_offset=2)


def test_relation_fold_and_map_relocation_matches_separate_scenes() -> None:
    model = SceneEncoder(8)
    child = SceneEncoding(
        4, None, None, (RecipeRelation(0, 1, "intent", 0),),
        ((1, 0, 12, -1), (2, 0, 13, 0)),
    )
    lone = SceneEncoding(1, None, None, ())
    inputs = torch.arange(72, dtype=torch.float32).reshape(9, 8) / 17
    layouts = (child, lone, child)
    actual, starts = model.encode_prepared(model.prepare(layouts), inputs)
    assert starts == (0, 4, 5, 9)
    for i, layout in enumerate(layouts):
        sl = slice(starts[i], starts[i + 1])
        expected, _ = model.encode_prepared(model.prepare((layout,)), inputs[sl])
        torch.testing.assert_close(actual[sl], expected)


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
        previous=frame, pairs=((1, 1),),
    )
    prepared = model.prepare_decision(frame)
    step = native_step(frame, after, 0, prepared=prepared)

    def evaluate(cards: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        draw = CriticDrawOrder(np.array(cards, np.uint32), np.zeros(3, np.uint32))
        private = CriticInputs("r", draw, None, None, None, None)
        critic = model.training_critic_values((((step,), (0,), (False,), False),),
                                              critic_inputs=(private,))
        policy, = model.decisions((prepared,))
        return critic, policy.root_log_probs

    first, policy = evaluate([4098, 0, 4099])
    second, same = evaluate([4099, 0, 4098])
    assert not torch.equal(first, second)
    torch.testing.assert_close(policy, same, rtol=0, atol=0)


def test_ready_queue_caps_width_and_wakes_on_tail() -> None:
    queue = native_batch.ready_queue()
    assert queue is not None
    queue.push(12, 4, 10)
    queue.push(5, 1, 11)
    assert queue.take(3, 8, 9) == []
    assert queue.take(2, 8, 9) == [12, 5]
    queue.push(4, 9, 12)
    queue.push(1, 1, 13)
    assert queue.take(2, 8, 9) == [4]
    assert queue.take(2, 8, 13) == [1]
    assert queue.take(2, 8, 14) == []


def test_scene_gather_reorders_experts_and_preserves_empty_views() -> None:
    full = SceneEncoding(2, None, None, (), ())
    subset = SceneEncoding(3, None, (2, 0), (), ())
    empty = SceneEncoding(1, None, (), (), ())
    plan = plan_scene_gather((full, subset, empty), (0, 2, 5, 6), 2, characters=("a", "b", "a"))
    assert plan.character_slices == (("a", 0, 8), ("b", 8, 13))
    assert plan.output_spans == ((0, 5), (8, 13), (5, 8))
    assert plan.gather.tolist() == [0, 1, 2, 7, 8, 0, 5, 6, 0, 3, 4, 11, 9]
    with pytest.raises(RecipeError, match="outside local span"):
        plan_scene_gather((replace(subset, output_rows=(3,)), full), (0, 3, 5), 0)
