"""The Critic plans every private token, but encodes each static map row once per batch."""

from contextlib import closing

import numpy as np
import torch

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH, CriticConfig
from autospire.engine.rollout import NativeRollout
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.recipes import RecipeAction, RecipeOperand
from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.planning import WORK_COLUMN
from autospire.representation.recipe_steps import RecipeStep
from autospire.representation.scene_layout import unpack_native_eager_batch
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.training.rloo_math import CriticEpisodeData, PreparedEpisode
from autospire.training.rloo_plan import round_work
from tests.autospire.conftest import native_decision, native_step


def _opening(vocab: InstalledVocabulary, seed: str, count: int) -> tuple[RecipeStep, ...]:
    engine = NativeRollout.new_batched(
        vocab, [("Ironclad", seed, 0, f"r-{seed}", 0, 101, True, False)],
        workers=1, capacity=1, privileged=True,
        max_steps=count + 1, timeout_ms=5000, retries=0,
    )
    steps = []
    with closing(engine):
        batch, ended, done = engine.take_batch(1, 1, 65536, 5000)
        assert batch is not None and not ended and not done
        (item,) = unpack_native_eager_batch(batch, scene_depth=DEFAULT_NONCOMBAT_MAP_DEPTH)
        for _ in range(count):
            before = item.decision
            engine.submit_batch(batch, [0], [0.0], None)
            batch, ended, done = engine.take_batch(1, 1, 65536, 5000)
            assert batch is not None and not ended and not done
            (item,) = unpack_native_eager_batch(batch, scene_depth=DEFAULT_NONCOMBAT_MAP_DEPTH)
            steps.append(native_step(before, item.decision))
    return tuple(steps)


def _check_plan(model: RecipePolicy, steps: tuple[RecipeStep, ...]) -> tuple[CriticInputs, ...]:
    inputs = []
    for step in steps:
        frame = step.decision.native_frame
        assert frame is not None
        inputs.append(frame.critic(step.decision.revision))
    private = tuple(inputs)
    n = len(steps)
    episode = PreparedEpisode(
        0, steps, tuple(step.has_choice for step in steps),
        (0.0,) * n, True,
        CriticEpisodeData(
            private, (), 1.0,
            np.zeros(n, dtype=np.float64),
            np.zeros(n, dtype=np.float32),
            np.zeros(n, dtype=np.float32),
        ),
    )
    shapes = round_work(model, [episode], model.training_memory(0, 0)).shapes
    packed = model._prepare_critic_inputs(steps, private).batch.packed
    np.testing.assert_array_equal(shapes[WORK_COLUMN.critic_tokens], packed.lengths)
    np.testing.assert_array_equal(shapes[WORK_COLUMN.critic_pool_records], packed.availability[:, 6:].sum(axis=1))
    return private


def test_native_critic_reuses_static_map_across_decisions_in_frozen_and_joint_batches(
    installed_vocab: InstalledVocabulary,
) -> None:
    torch.manual_seed(481)
    model = RecipePolicy(
        installed_vocab.table_size, 16, operations=OPERATIONS, roles=ROLES, heads=2,
        critic=CriticConfig(layers=1), critic_move_count=len(installed_vocab.moves),
    )
    steps = _opening(installed_vocab, "batch009-1212-fixed", 5)
    private = _check_plan(model, steps)
    requests = ((steps, tuple(range(5)), (True,) * 5),)
    prepared = model.prepare_training_batch(requests, critic_inputs=private)
    assert prepared.critic is not None
    assert prepared.critic.layout.packed.lengths.tolist() == [93, 89, 76, 76, 77]
    anchors = prepared.critic.anchors
    assert anchors.hidden_map_counts.tolist() == [44, 0, 38, 38, 38]
    assert anchors.hidden_map_batch is not None
    assert anchors.hidden_map_batch.row_count == 44 + 38

    # A second run and a repeated step interrupt the first combat, so neither
    # adjacent-run grouping nor a single per-episode cache would suffice.
    other, = _opening(installed_vocab, "test2", 1)
    interleaved = (steps[4], other, steps[2], steps[0], steps[4])
    mixed = _check_plan(model, interleaved)
    expected = [model._prepare_critic_inputs((step,), (entry,)) for step, entry in zip(interleaved, mixed, strict=True)]
    actual = model._prepare_critic_inputs(interleaved, mixed)
    assert actual.hidden_map_nodes is not None and not actual.hidden_map_nodes.requires_grad
    assert expected[1].hidden_map_nodes is not None
    torch.testing.assert_close(
        actual.hidden_map_nodes, torch.cat([p.hidden_map_nodes for p in expected if p.hidden_map_nodes is not None]),
    )
    with torch.no_grad():
        reference = torch.cat([model.critic.expected_value(model._critic_from_prepared(p)) for p in expected])
    mixed_requests = ((interleaved, tuple(range(5)), (True,) * 5),)
    with model.frozen_weights():
        frozen, _ = model.training_critic_values(mixed_requests, critic_inputs=mixed)
    joint = model.training_batch_losses(mixed_requests, critic_inputs=mixed)
    assert joint.critic_output is not None
    torch.testing.assert_close(frozen, reference)
    torch.testing.assert_close(model.critic.expected_value(joint.critic_output), reference)
    torch.testing.assert_close(joint.log_probs, model.training_batch_losses(mixed_requests).log_probs)


def test_hidden_room_previews_do_not_double_count_nodes_or_reveal_hidden_changes() -> None:
    torch.manual_seed(482)
    model = RecipePolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2, critic=CriticConfig(layers=1))

    def combat(last: int) -> RecipeStep:
        # Local node 1 is a visible operand. Node 0 is a hidden room preview.
        # Only node 2 should add an ordinary hidden map token.
        before = native_decision(
            entities=((1,), (2,), (3,), (4,), (last,)),
            sections=(("combat", 1), ("enemies", 1), ("map_nodes", 3)),
            actions=(
                RecipeAction("play_card", 0, (RecipeOperand("target", "row", 3),)),
                RecipeAction("end_turn", 1, ()),
            ),
            critic=((4, 1, 2), (4, 0, 1)),
        )
        return native_step(before, native_decision("end", outcome=1))

    empty = native_decision(entities=((1,),), sections=(("player", 1),), actions=(RecipeAction("end_turn", 0, ()),))
    steps = (combat(5), native_step(empty, native_decision("end", outcome=1)), combat(6))
    private = _check_plan(model, steps)
    packed = model._prepare_critic_inputs(steps, private)
    assert packed.batch.packed.availability[:, -1].tolist() == [1, 0, 1]
    assert packed.batch.packed.hidden_map_local_rows is not None
    assert packed.batch.packed.hidden_map_local_rows.tolist() == [2, 2]
    assert packed.room_hidden is not None and packed.hidden_map_nodes is not None
    torch.testing.assert_close(packed.room_hidden[0], packed.room_hidden[1])
    assert not torch.equal(packed.hidden_map_nodes[0], packed.hidden_map_nodes[1])
    requests = ((steps, (0, 1, 2), (True, False, True)),)
    losses = model.training_batch_losses(requests, critic_inputs=private, critic_trunk_grad=False)
    torch.testing.assert_close(losses.log_probs[0], losses.log_probs[1])
    assert losses.critic_output is not None
    assert not torch.allclose(losses.critic_output.value_logits[0], losses.critic_output.value_logits[2])
    losses.critic_output.value_logits.sum().backward()
    assert model.entities.embedding.weight.grad is None
    assert model.critic.entity_projection.weight.grad is not None
    assert model.critic.entity_projection.weight.grad.count_nonzero()


def test_hidden_map_prunes_unreachable_and_visited_nodes(installed_vocab: InstalledVocabulary) -> None:
    from pathlib import Path

    from autospire.engine.native import load_native_extension
    from autospire.engine.native_frame import BorrowedFrame
    from autospire.representation.scene_schema import SECTIONS

    ext = load_native_extension(Path("vendor/spire-sim"))
    sec_combat = SECTIONS.index("combat")
    sec_map = SECTIONS.index("map_nodes")
    ops = OPERATIONS.index("end_turn")
    raw = ext.make_test_frame(
        installed_vocab._raw,
        sections=[(sec_combat, 1), (sec_map, 4)],
        offsets=[0, 1, 2, 3, 4, 5],
        indices=[1, 2, 3, 4, 5],
        operations=[ops],
        in_combat=1,
        map_reachable=[False, False, True, True],
    )
    frame = BorrowedFrame(raw)
    decision = frame.decision("pruned")
    after = native_decision("end", outcome=1)
    step = native_step(decision, after)
    model = RecipePolicy(
        installed_vocab.table_size, 16, operations=OPERATIONS, roles=ROLES, heads=2,
        critic=CriticConfig(layers=1), critic_move_count=len(installed_vocab.moves),
    )
    private = _check_plan(model, (step,))
    prepared = model.prepare_training_batch((((step,), (0,), (True,)),), critic_inputs=private)
    assert prepared.critic is not None
    assert prepared.critic.anchors.hidden_map_counts.tolist() == [2]
    assert prepared.critic.anchors.hidden_map_local_rows is not None
    assert prepared.critic.anchors.hidden_map_local_rows.tolist() == [2, 3]
