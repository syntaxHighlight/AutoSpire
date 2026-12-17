"""Actor-H ownership, exact row mapping, Critic reuse and synchronous auditing."""

from unittest.mock import patch

import pytest
import torch
from test_recipe_critic import _decode, _moves, _rooms, _rows

from autospire import public_decision_pb as wire
from autospire.config import CriticConfig
from autospire.critic_inputs import CriticInputs
from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep, RecipeTargets
from autospire.torch_model.visible_round import VisibleRound
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.rloo import RLOOOptions, Rollout, train_rloo


def _step(model: RecipePolicy, *, combat: bool) -> RecipeStep:
    frame = _decode(
        _rows(0, 1, 2, 3),
        wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")]),
        sections=(("context", 1), ("combat" if combat else "player", 1), ("enemies", 1), ("map_nodes", 1)),
    )
    return RecipeStep(frame, 0, None, RecipeTargets((), frame.entities, ()), model.prepare_decision(frame), after=frame)


def _model() -> RecipePolicy:
    torch.manual_seed(905)
    return RecipePolicy(8, 8, operations=("end",), roles=(), critic=CriticConfig(layers=1), critic_move_count=2)


def test_visible_rows_anchors_and_latest_history_gradients() -> None:
    model = _model()
    first, second = _step(model, combat=True), _step(model, combat=False)
    assert first.prepared is not None and second.prepared is not None
    assert first.scene.row_position(3) < 0 <= second.scene.row_position(3)
    private = CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,)))
    steps = (second, first)
    values = (private, private)
    readout = model.history.empty_history(torch.float32).repeat((2, 1))
    expected = model._prepare_critic_inputs(steps, values, readout)
    visible = VisibleRound(model.device, 8, model.history.slots, 4)
    visible.begin()
    # Same revision in both runs. Submit in the opposite order to Critic consumption.
    with torch.inference_mode():
        for step in (first, second):
            item = step.prepared
            assert item is not None
            decision, = model.decisions((item,), (None,))
            visible.append_context((item,), decision._packed_context, [(decision._out_start, decision._out_stop)])
    visible.seal()
    visible.wait()
    with patch.object(model, "_scene_pack_encoded", side_effect=AssertionError("Actor trunk recomputed")):
        actual = model._prepare_critic_inputs(steps, values, readout, visible_round=visible)
        for tensor in ("packed_visible", "packed_enemy_anchors", "packed_room_anchors"):
            torch.testing.assert_close(getattr(actual, tensor), getattr(expected, tensor), rtol=1e-6, atol=1e-6)
        assert not actual.packed_visible.requires_grad and visible.reused_rows == 9
        history = readout.detach().requires_grad_(True)
        model._critic_from_prepared(actual, history).square().sum().backward()
        assert history.grad is not None and torch.count_nonzero(history.grad)
        assert model.critic.query.grad is not None and model.scene_summary.grad is None

    # A damaged buffer is observable in the audit but never feeds the debug Critic.
    visible.rows[0, 0] += 1
    fallback = model._prepare_critic_inputs(steps, values, readout, visible_round=visible, compare_visible=True)
    torch.testing.assert_close(fallback.packed_visible, expected.packed_visible, rtol=0, atol=0)
    assert visible.metrics()["max_abs_error"] == pytest.approx(1.0, abs=1e-6)
    assert visible.compared_rows == 9
    visible.release()
    visible.begin()
    with pytest.raises(KeyError):
        visible.spans(steps)


def test_retry_and_expert_permutation_do_not_alias_identical_frames() -> None:
    model = _model()
    discarded, original, retry = (_step(model, combat=True) for _ in range(3))
    assert discarded.prepared and original.prepared and retry.prepared
    visible = VisibleRound(model.device, 8, model.history.slots, 16)
    visible.append((discarded.prepared,), torch.full((4, 8), torch.nan))
    # Simulate an expert permutation with different Actor history values,
    # identical run revisions and a second permutation by the Critic.
    stride = 4 + model.history.slots
    context = torch.arange(2 * stride * 8, dtype=torch.float32).view(-1, 8)
    visible.append_context(
        (original.prepared, retry.prepared), context, ((stride, 2 * stride), (0, stride)),
    )
    visible.seal()
    visible.wait()
    private = CriticInputs("decision", None, None, None, None, None)
    rows = model._prepare_critic_inputs(
        (retry, original), (private, private), torch.empty(0), visible_round=visible,
    ).packed_visible
    expected = torch.cat((context[:1], context[stride - 3:stride + 1], context[-3:]))
    torch.testing.assert_close(rows, expected, atol=0, rtol=0)


@pytest.mark.parametrize("debug", [False, True])
def test_rloo_reuses_or_audits_behavior_rows(debug: bool) -> None:
    model = _model()
    model.requires_grad_(False)
    model.critic.requires_grad_(True)
    visible = VisibleRound(model.device, 8, model.history.slots, 16)
    group = []
    for reward in (0.7, 0.3):
        step = _step(model, combat=True)
        assert step.prepared is not None
        decision, = model.decisions((step.prepared,), (None,))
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
    optimizer = torch.optim.AdamW(model.critic.parameters(), lr=0.01)
    metrics = train_rloo(
        model, optimizer, (group,), options=RLOOOptions(difference_weight=0, critic_value_weight=0.5),
        training_memory_budget_bytes=128 << 20, debug_validation=debug, visible_round=visible,
    )
    assert metrics.did_update and metrics.critic_decisions == 2
    assert visible.reused_rows == (0 if debug else 8)
    assert visible.compared_rows == (8 if debug else 0)
    if visible.compared_rows:
        assert visible.metrics()["max_abs_error"] == pytest.approx(0, abs=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
def test_cuda_visible_round_waits_for_learner_before_reuse() -> None:
    actor, learner = torch.cuda.Stream(), torch.cuda.Stream()
    step = _step(_model(), combat=True)
    assert step.prepared is not None
    with torch.cuda.stream(actor):
        batch = VisibleRound(torch.device("cuda"), 8, 1, 4)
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
    batch = VisibleRound(model.device, 8, model.history.slots, 4, dtype=torch.bfloat16)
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
    batch.release()
    batch.begin()
    assert batch.used == 0 and not batch.has_step(first)


def test_visible_round_partial_hit_stitches_cached_and_recomputed_steps() -> None:
    model = _model()
    step_hit = _step(model, combat=True)
    step_miss = _step(model, combat=False)
    readouts = model.history.empty_history(torch.float32).repeat((2, 1))
    private = CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,)))
    critic_inputs = (private, private)

    # Populate VisibleRound with ONLY step_hit.
    assert step_hit.prepared is not None
    pack, _, _ = model._scene_pack_encoded([step_hit.prepared], None, readouts[:model.history.slots])
    out = model._scene_forward_packed(pack, count=1, online=False, frozen_critic=True)
    start, stop = pack.output_spans[0]
    hit_rows = torch.cat((out[start:start + 1], out[start + model._entity_offset:stop]), dim=0)
    from autospire.torch_model.recipe_policy import policy_norm
    visible = VisibleRound(model.device, model.entities.width, model.history.slots, len(hit_rows) + 4)
    visible.begin()
    visible.append((step_hit.prepared,), policy_norm(model.scene.final_norm, hit_rows))
    visible.seal()

    full = model._prepare_critic_inputs((step_hit, step_miss), critic_inputs, readouts, visible_round=None)
    hybrid = model._prepare_critic_inputs((step_hit, step_miss), critic_inputs, readouts, visible_round=visible)
    assert visible.reused_rows == len(hit_rows)
    assert torch.allclose(hybrid.packed_visible.float(), full.packed_visible.float(), atol=1e-5, rtol=1e-5)
