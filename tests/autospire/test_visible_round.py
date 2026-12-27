"""Actor-H ownership, exact row mapping, Critic reuse and synchronous auditing."""

from unittest.mock import patch

import pytest
import torch
from test_recipe_critic import _decode, _moves, _rooms, _rows, _self_step

from autospire.config import CriticConfig, OptimizerConfig
from autospire.critic_inputs import CriticInputs
from autospire.recipes import RecipeAction, RecipeRoutes
from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep
from autospire.torch_model.visible_round import VisibleRound
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.optimizing import make_optimizer
from autospire.training.rloo import RLOOOptions, Rollout, train_rloo


def _step(model: RecipePolicy, *, combat: bool) -> RecipeStep:
    frame = _decode(
        _rows(0, 1, 2, 3),
        RecipeRoutes((RecipeAction("end_turn", 0, ()),)),
        sections=(("other", 1), ("combat" if combat else "player", 1), ("enemies", 1), ("map_nodes", 1)),
        critic=[(3, 0, 1), (4, 0, 2)],
    )
    return _self_step(frame, 0, prepared=model.prepare_decision(frame))


def _model() -> RecipePolicy:
    from autospire.representation.scene_schema import OPERATIONS, ROLES

    torch.manual_seed(905)
    return RecipePolicy(
        8, 8, operations=OPERATIONS, roles=ROLES,
        critic=CriticConfig(layers=1, act_boss_heads=4), critic_move_count=2,
    )


def test_frozen_visible_rows_and_anchors_follow_learner_order() -> None:
    model = _model()
    first, second = _step(model, combat=True), _step(model, combat=False)
    assert first.prepared is not None and second.prepared is not None
    assert first.scene.row_position(3) < 0 <= second.scene.row_position(3)
    private = CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,)))
    steps = (second, first)
    values = (private, private)
    expected = model._prepare_critic_inputs(steps, values)
    visible = VisibleRound(model.device, 8, 4)
    visible.begin()
    # Same revision in both runs. Submit in the opposite order to Critic consumption.
    with torch.inference_mode():
        for step in (first, second):
            item = step.prepared
            assert item is not None
            decision, = model.decisions((item,))
            visible.append_context((item,), decision._packed_context, [(decision._out_start, decision._out_stop)])
    visible.seal()
    visible.wait()
    with patch.object(model, "_scene_pack_encoded", side_effect=AssertionError("Actor trunk recomputed")):
        actual = model._prepare_critic_inputs(steps, values, visible_round=visible)
        torch.testing.assert_close(actual.packed_visible, expected.packed_visible.bfloat16(), rtol=0, atol=0)
        assert expected.enemy_indices is not None and actual.enemy_indices is not None
        assert expected.room_visible_src is not None and actual.room_visible_src is not None
        torch.testing.assert_close(
            actual.packed_visible.index_select(0, actual.enemy_indices),
            expected.packed_visible.index_select(0, expected.enemy_indices).bfloat16(), rtol=0, atol=0,
        )
        # One room anchor is read from the BF16 Actor buffer, the other is a
        # hidden entity looked up directly in the FP32 embedding table.
        assert actual.room_hidden is not None and expected.room_hidden is not None
        assert actual.room_order is not None and expected.room_order is not None
        actual_rooms = torch.cat((
            actual.packed_visible.index_select(0, actual.room_visible_src), actual.room_hidden,
        )).index_select(0, actual.room_order)
        expected_rooms = torch.cat((
            expected.packed_visible.index_select(0, expected.room_visible_src).bfloat16(), expected.room_hidden,
        )).index_select(0, expected.room_order)
        torch.testing.assert_close(actual_rooms, expected_rooms, rtol=0, atol=0)
        assert not actual.packed_visible.requires_grad and visible.reused_rows == 9

    # Debug validation measures the exact discrepancy without replacing the
    # Actor rows used for frozen valuation.
    visible.rows[0, 0] += 1
    audited = model._prepare_critic_inputs(steps, values, visible_round=visible, compare_visible=True)
    assert audited.packed_visible[5, 0] == visible.rows[0, 0]
    error = (audited.packed_visible.float() - expected.packed_visible).abs().amax().item()
    assert error > 0.99 and visible.metrics()["max_abs_error"] == pytest.approx(error)
    assert visible.compared_rows == 9
    visible.release()
    visible.begin()
    with pytest.raises(KeyError):
        visible.spans(steps)


def test_retry_and_expert_permutation_do_not_alias_identical_frames() -> None:
    model = _model()
    discarded, original, retry = (_step(model, combat=True) for _ in range(3))
    assert discarded.prepared and original.prepared and retry.prepared
    visible = VisibleRound(model.device, 8, 16)
    visible.append((discarded.prepared,), torch.full((4, 8), torch.nan))
    # Simulate an expert permutation with identical run revisions and a second permutation by the Critic.
    stride = 4
    context = torch.arange(2 * stride * 8, dtype=torch.float32).view(-1, 8)
    visible.append_context(
        (original.prepared, retry.prepared), context, ((stride, 2 * stride), (0, stride)),
    )
    visible.seal()
    visible.wait()
    private = CriticInputs("decision", None, None, None, None, None)
    rows = model._prepare_critic_inputs(
        (retry, original), (private, private), visible_round=visible,
    ).packed_visible
    expected = torch.cat((context[:1], context[stride - 3:stride + 1], context[-3:]))
    torch.testing.assert_close(rows, expected.bfloat16(), atol=0, rtol=0)


@pytest.mark.parametrize("debug", [False, True])
def test_rloo_releases_behavior_rows_before_joint_training(debug: bool) -> None:
    model = _model()
    model.requires_grad_(False)
    model.critic.requires_grad_(True)
    visible = VisibleRound(model.device, 8, 16)
    group = []
    for reward in (0.7, 0.3):
        step = _step(model, combat=True)
        assert step.prepared is not None
        decision, = model.decisions((step.prepared,))
        # Static graph padding must never be copied to the round.
        visible.append((step.prepared,), torch.cat((
            decision.context_tokens[:1], decision.context_tokens[model._entity_offset:], torch.full((3, 8), torch.nan),
        )))
        group.append(Rollout(
            (step,), reward, (0.0,), critic_inputs=(CriticInputs("decision", None, None, None, None, None),),
            critic_credit=(CriticCreditStep(0.0, True, 1),),
        ))
    assert visible.used == 8 and visible.rows[:8].isfinite().all()
    visible.seal()
    optimizer = make_optimizer(model, OptimizerConfig(learning_rate=0.01))
    passes = []
    with model.critic.readout.register_forward_hook(
        lambda _layer, _args, logits: passes.append((logits.requires_grad, visible.rows.numel())),
    ):
        metrics = train_rloo(
            model, optimizer, (group,), options=RLOOOptions(difference_grad_cap=0.0),
            training_memory_budget_bytes=128 << 20, debug_validation=debug, visible_round=visible,
        )
    assert metrics.did_update and metrics.critic_decisions == 2
    assert passes == [(False, 16 * 8), (True, 0)]
    assert visible.reused_rows == 8
    assert visible.compared_rows == (8 if debug else 0)
    if debug:
        relative = visible.metrics()["relative_l2"]
        assert isinstance(relative, float) and relative <= torch.finfo(torch.bfloat16).eps / 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
def test_cuda_visible_round_waits_for_learner_before_reuse() -> None:
    actor, learner = torch.cuda.Stream(), torch.cuda.Stream()
    step = _step(_model(), combat=True)
    assert step.prepared is not None
    with torch.cuda.stream(actor):
        batch = VisibleRound(torch.device("cuda"), 8, 4)
    saved = []
    for i in range(6):
        with torch.cuda.stream(actor):
            batch.begin()
            batch.append((step.prepared,), torch.full((4, 8), float(i), device="cuda"))
            batch.seal()
        with torch.cuda.stream(learner):
            batch.wait()
            saved.append(batch.rows.clone())
            batch.release()
    learner.synchronize()
    for i, rows in enumerate(saved):
        assert rows.eq(i).all()


def test_bf16_visible_round_growth_gather_and_fp32_compare() -> None:
    model = _model()
    first, second = _step(model, combat=True), _step(model, combat=False)
    assert first.prepared and second.prepared
    batch = VisibleRound(model.device, 8, 4)
    batch.begin()
    batch.append((first.prepared,), torch.full((4, 8), 1.5, dtype=torch.float32))
    batch.append((second.prepared,), torch.full((5, 8), 2.25, dtype=torch.float32))
    batch.seal()
    batch.wait()
    assert batch.spans((second, first)) == [(4, 9), (0, 4)]
    gathered = batch.gather(torch.tensor([4, 5, 6, 7, 8, 0, 1, 2, 3]))
    assert gathered.dtype is torch.bfloat16
    torch.testing.assert_close(gathered[:, 0].float(), torch.tensor([2.25] * 5 + [1.5] * 4))
    batch.compare(gathered, gathered.float() + 0.5)
    assert batch.compared_rows == 9
    assert batch.metrics()["max_abs_error"] == pytest.approx(0.5, abs=1e-4)
    metrics = batch.metrics()
    batch.release()
    assert batch.rows.untyped_storage().nbytes() == 0
    assert batch.metrics() == metrics
    batch.begin()
    assert len(batch.rows) == metrics["capacity"] and batch.rows.dtype == torch.bfloat16
    assert batch.used == batch.compared_rows == batch.reused_rows == 0
    assert not batch.has_step(first) and batch.audit_summary() is None


def test_visible_round_requires_all_actor_decisions() -> None:
    model = _model()
    first, missing = _step(model, combat=True), _step(model, combat=False)
    assert first.prepared is not None
    private = CriticInputs("decision", None, None, None, None, None)
    visible = VisibleRound(model.device, 8, 4)
    visible.append((first.prepared,), torch.zeros((4, 8)))
    visible.seal()
    visible.wait()
    with pytest.raises(KeyError):
        model._prepare_critic_inputs(
            (first, missing), (private, private),
            visible_round=visible,
        )


def test_visible_round_release_and_clear_drop_state() -> None:
    model = _model()
    first, second = _step(model, combat=True), _step(model, combat=False)
    assert first.prepared is not None and second.prepared is not None
    visible = VisibleRound(model.device, 8, 16)
    visible.begin()
    visible.append((first.prepared,), torch.full((4, 8), 1.5))
    visible.append((second.prepared,), torch.full((5, 8), 2.25))
    visible.release()
    assert len(visible.rows) == 0

    visible.clear()
    assert len(visible.rows) == 0
    assert not visible._spans
    assert not visible._audit
    assert visible.used == visible.compared_rows == visible.reused_rows == 0
