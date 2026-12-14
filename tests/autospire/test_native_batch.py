"""Native host batches must preserve local decision references across reordering."""

import ctypes
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from autospire.config import CriticConfig
from autospire.critic_inputs import CriticDrawOrder, CriticInputs
from autospire.engine import native_batch
from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeChoice,
    RecipeError,
    RecipeOperand,
    RecipeRelation,
    RecipeRoutes,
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
from autospire.representation.recipe_steps import RecipeChoiceToken, RecipeStep, RecipeTargets
from autospire.representation.scene_layout import SceneEncoding
from autospire.torch_model.recipe_policy import RecipePolicy, _ChoiceContext
from autospire.torch_model.scene_encoder import SceneEncoder


@pytest.fixture(autouse=True)
def install_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    release = Path(__file__).resolve().parents[2] / "vendor/spire-sim/target/campaign/release"
    library = next((release / name for name in ("libspire_native.so", "libspire_native.dylib")
                    if (release / name).exists()), None)
    if library is None:
        pytest.skip("requires built Rust engine")
    monkeypatch.setattr(native_batch, "_library", None)
    native_batch.install(ctypes.CDLL(str(library)))


def _rows(*indices: int) -> RecipeRows:
    return RecipeRows(len(indices), np.arange(len(indices) + 1, dtype=np.uint32),
                      np.array(indices, dtype=np.uint32), None)


def test_csr_sliced_sparse_weights_and_retained_batch() -> None:
    source = RecipeRows(
        4, np.array([0, 1, 1, 3, 4], np.uint16), np.array([3, 5, 6, 9], np.uint16),
        np.array([1.5, 0, -1], np.float32), np.array([0, 2, 3], np.uint32),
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
    play = RecipeAction("play", 0, (RecipeOperand("source", "row", 1), RecipeOperand("target_preview", "row", 2),
                                    RecipeOperand("amount", "scalar", -5)), None)
    end = RecipeAction("end", 1, (), None)
    frame = DecisionRecipes("r", _rows(2, 3, 4), (("combat", 1), ("hand", 1), ("previews", 1)),
                            (), RecipeRoutes((play, end), None))
    roles = {"source": 0, "target_preview": 1, "amount": 2}
    ops = {"play": 0, "end": 1}
    long = prepare_decision(frame, operation_ids=ops, role_ids=roles, category_ids={})
    single = replace(frame, entities=_rows(7), sections=(("context", 1),),
                     routes=RecipeRoutes((replace(end, command_ordinal=0),), None))
    short = prepare_decision(single, operation_ids=ops, role_ids=roles, category_ids={})
    keys, outputs = ((3, 4), (4, 7), (0, 3)), ((8, 11), (0, 4), (4, 8))
    batch = pack_decision_actions((short, long, long), keys, outputs, entity_offset=2)
    assert batch.root_starts == (0, 1, 3, 5)
    assert batch.root_owners.tolist() == [0, 1, 1, 2, 2]
    assert list(batch.routes.operations) == [1, 0, 1, 0, 1]
    assert list(batch.routes.row.values) == [3, 7]
    assert list(batch.routes.preview.values) == [6, 2]
    assert list(batch.routes.preview.owners) == [1, 3]
    assert list(batch.routes.scalar.values) == [-5, -5]
    assert list(batch.routes.scalar.roles) == [2, 2]
    with pytest.raises(RecipeError, match="outside local span"):
        pack_decision_actions((long, short), ((0, 2), (2, 3)), outputs[1:], entity_offset=2)


def test_relation_fold_and_map_relocation_matches_separate_scenes() -> None:
    model = SceneEncoder(8, {"power": 0})
    child = SceneEncoding(4, None, None, ((RecipeRelation(0, 1, "intent", 0),),),
                          (RecipeRelation(1, 2, "power", 1),), ((1, 0), (2, 0)), ((2, 3),), 2)
    lone = SceneEncoding(1, None, None, (), ())
    inputs = torch.arange(72, dtype=torch.float32).reshape(9, 8) / 17
    layouts = (child, lone, child)
    actual, starts = model.encode_raw(layouts, inputs)
    assert starts == (0, 4, 5, 9)
    for i, layout in enumerate(layouts):
        sl = slice(starts[i], starts[i + 1])
        expected, _ = model.encode_raw((layout,), inputs[sl])
        torch.testing.assert_close(actual[sl], expected)
    with pytest.raises(RecipeError, match="outside local span"):
        model.encode_raw((replace(child, map_edges=((0, 4),), _compiled_edges=None), lone), inputs[:5])


def test_critic_unknown_draw_retains_original_positions() -> None:
    draw = CriticDrawOrder(np.array([4098, 0, 4099], np.uint32), np.array([0, 0, 2], np.uint32))
    inputs = CriticInputs("r", draw, None, None, None, None)
    packed = pack_critic_batch((0, 2, 5), 1, (inputs, inputs))
    assert packed.draw_cards is not None and packed.draw_cards.tolist() == [4098, 0, 4099] * 2
    assert packed.draw_positions is not None and packed.draw_positions.tolist() == [0, 1, 2] * 2
    assert packed.draw_levels is not None and packed.draw_levels.tolist() == [0, 0, 2] * 2


@torch.no_grad()
def test_changing_only_private_draw_order_preserves_policy() -> None:
    torch.manual_seed(53)
    model = RecipePolicy(4100, 8, operations=("use", "wait"), roles=("source",), critic=CriticConfig(layers=1))
    actions = (RecipeAction("use", 0, (RecipeOperand("source", "row", 1),), None), RecipeAction("wait", 1, (), None))
    frame = DecisionRecipes("r", _rows(1, 2), (("context", 1), ("hand", 1)), (), RecipeRoutes(actions, None))
    prepared = model.prepare_decision(frame)
    step = RecipeStep(frame, 0, None, RecipeTargets((1,), frame.entities, (1,)), prepared, after=frame)
    readout = model.history.empty_history(torch.float32)

    def evaluate(cards: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        draw = CriticDrawOrder(np.array(cards, np.uint32), np.zeros(3, np.uint32))
        private = CriticInputs("r", draw, None, None, None, None)
        critic = model.training_critic_values((((step,), (0,), (False,), False),),
                                              readout_rows=(readout,), critic_inputs=(private,))
        policy, = model.decisions((prepared,), (None,))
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


@torch.no_grad()
def test_reordered_history_and_prefixes_match_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(37)
    model = RecipePolicy(16, 8, operations=("use",), roles=("source",))
    action = RecipeAction("use", 0, (RecipeOperand("source", "row", 1),), None)
    choice = RecipeChoice((2, 0), 0, 3, True, True, True, 1, ())
    frame = DecisionRecipes("r", _rows(1, 2, 3), (("hand", 3),), (), RecipeRoutes((action,), choice))
    after = replace(frame, entities=_rows(4, 2), sections=(("hand", 2),), routes=None)
    prepared = model.prepare_decision(frame)
    empty = RecipeTargets((), frame.entities, ())
    quiet = RecipeStep(frame, 0, None, empty, prepared, after=frame)
    cancel = RecipeStep(frame, 1, None, empty, prepared, after=frame)
    submit = RecipeStep(frame, 1, (), empty, prepared, after=frame)
    picked = RecipeStep(frame, 1, (1, 1, 0), RecipeTargets((0,), after.entities, (0,), (2,)), prepared,
                        after=after, selection_override=(0, 1, 1))
    steps = (quiet, picked, cancel, submit, picked)
    history = model.prepare_settled_steps(steps)
    assert history.boundaries == (0, 0, 4, 4, 4, 8)
    assert history.batch.indices.tolist()[:4] == [2, 3, 1, 1]
    vectors = model._encode_settled_vectors(history)
    state, = model.decisions((prepared,), (None,))
    context = model._choice_context(state, 1)
    jobs: tuple[tuple[_ChoiceContext, tuple[int, ...], tuple[RecipeChoiceToken, ...]], ...] = ((context, (1, 1), ("submit", 0, 1)), (context, (), ("cancel", "submit")),
            (context, (0,), (1, "submit")))
    packed, starts = model._prefix_log_probs_batch(jobs)
    assert starts == (0, 3, 5, 7)
    with pytest.raises(RecipeError, match="outside local span"):
        model._prefix_log_probs_batch(((context, (2,), (0, "submit")),))

    monkeypatch.setattr(native_batch, "_library", None)
    reference = model.prepare_settled_steps(steps)
    np.testing.assert_array_equal(history.indices, reference.indices)
    torch.testing.assert_close(vectors, model._encode_settled_vectors(reference))
    for i, job in enumerate(jobs):
        torch.testing.assert_close(packed[starts[i]:starts[i + 1]], model._prefix_log_probs(*job))
