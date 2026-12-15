"""Actor-H ownership, exact row mapping, Critic reuse and Lag 0 auditing."""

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


def test_lag_zero_visible_rows_anchors_and_latest_history_gradients() -> None:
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


@pytest.mark.parametrize("debug,lag,epochs", [(False, 0, 1), (False, 1, 2), (True, 0, 1), (True, 1, 1)])
def test_rloo_uses_behavior_rows_and_compares_only_at_matching_weights(debug: bool, lag: int, epochs: int) -> None:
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
        model, optimizer, (group,), options=RLOOOptions(difference_weight=0, critic_value_weight=0.5, ppo_clip_epsilon=0.2, update_epochs=epochs),
        training_memory_budget_bytes=128 << 20, debug_validation=debug, group_lags=(lag,), visible_round=visible,
    )
    assert metrics.did_update and metrics.critic_decisions == 2
    assert visible.reused_rows == (0 if debug else 8 * epochs)
    assert visible.compared_rows == (8 if debug and lag == 0 else 0)
    if visible.compared_rows:
        assert visible.metrics()["max_abs_error"] == pytest.approx(0, abs=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
def test_cuda_visible_round_ping_pong_never_overwrites_the_learner() -> None:
    actor, learner = torch.cuda.Stream(), torch.cuda.Stream()
    step = _step(_model(), combat=True)
    assert step.prepared is not None
    with torch.cuda.stream(actor):
        ring = [VisibleRound(torch.device("cuda"), 8, 1, 4) for _ in range(2)]
    snapshots = []
    for i in range(6):
        with torch.cuda.stream(actor):
            current = ring[i % 2]
            current.begin()
            current.append((step.prepared,), torch.full((4, 8), float(i), device="cuda"))
            current.seal()
        if i:
            with torch.cuda.stream(learner):
                previous = ring[(i - 1) % 2]
                previous.wait()
                snapshots.append(previous.rows.clone())
                previous.release()
    learner.synchronize()
    for i, snapshot in enumerate(snapshots):
        assert snapshot.eq(i).all()


def test_streaming_critic_reads_correct_version_across_growth_and_updates() -> None:
    model = _model()
    old, new = (VisibleRound(model.device, 8, model.history.slots, 4) for _ in range(2))
    first, second, third = (_step(model, combat=True) for _ in range(3))
    assert first.prepared and second.prepared and third.prepared
    old.append((first.prepared,), torch.full((4, 8), 1.0))
    new.append((second.prepared,), torch.full((4, 8), 2.0))
    old_prefix = old.snapshot()
    batch = VisibleRound.batch((old_prefix, new.snapshot(), old_prefix))
    old.append((third.prepared,), torch.full((4, 8), 3.0))
    assert old.rows.data_ptr() != old_prefix.rows.data_ptr()
    with pytest.raises(KeyError):
        batch.spans((third,))
    later = VisibleRound.batch((old.snapshot(),))
    with pytest.raises(RuntimeError, match="still in use"):
        new.begin()
    batch.wait()
    private = CriticInputs("decision", None, None, None, None, None)
    actual = model._prepare_critic_inputs(
        (first, second, first), (private,) * 3, torch.empty(0), visible_round=batch,
    ).packed_visible
    torch.testing.assert_close(actual[:, 0], torch.tensor([1.0] * 4 + [2.0] * 4 + [1.0] * 4))
    batch.release()
    new.release()
    new.begin()
    with pytest.raises(RuntimeError, match="still in use"):
        old.release()
    later.wait()
    rows = model._prepare_critic_inputs(
        (third, first), (private, private), torch.empty(0), visible_round=later,
    ).packed_visible
    torch.testing.assert_close(rows[:, 0], torch.tensor([3.0] * 4 + [1.0] * 4))
    later.release()
    old.release()
    old.begin()
    with pytest.raises(KeyError):
        old.spans((first,))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
def test_streaming_visible_snapshots_join_two_actor_streams_before_reuse() -> None:
    model = _model()
    steps = (_step(model, combat=True), _step(model, combat=True))
    actors = (torch.cuda.Stream(), torch.cuda.Stream())
    learner = torch.cuda.Stream()
    snapshots = []
    for index, (actor, step) in enumerate(zip(actors, steps, strict=True)):
        assert step.prepared is not None
        with torch.cuda.stream(actor):
            source = VisibleRound(torch.device("cuda"), 8, 1, 4)
            source.append((step.prepared,), torch.full((4, 8), float(index), device="cuda"))
            snapshots.append(source.snapshot())
    with torch.cuda.stream(learner):
        batch = VisibleRound.batch(snapshots)
        batch.wait()
        indices = torch.arange(4, device="cuda").repeat(2)
        rows = batch.gather(steps, (0, 4, 8), indices)
        batch.release()
    for actor, snapshot in zip(actors, snapshots, strict=True):
        with torch.cuda.stream(actor):
            snapshot.source.release()
            snapshot.source.begin()
            snapshot.source.rows.fill_(42)
    learner.synchronize()
    torch.testing.assert_close(rows[:, 0].cpu(), torch.tensor([0.0] * 4 + [1.0] * 4))


def test_bf16_visible_round_append_batch_gather_and_fp32_compare() -> None:
    model = _model()
    first, second = _step(model, combat=True), _step(model, combat=False)
    assert first.prepared and second.prepared
    ring = [VisibleRound(model.device, 8, model.history.slots, 4, dtype=torch.bfloat16) for _ in range(2)]
    ring[0].begin()
    ring[1].begin()
    # Append FP32 rows into BF16 storage (including growth beyond initial capacity 4).
    ring[0].append((first.prepared,), torch.full((4, 8), 1.5, dtype=torch.float32))
    ring[1].append((second.prepared,), torch.full((5, 8), 2.25, dtype=torch.float32))
    assert ring[0].rows.dtype is torch.bfloat16 and ring[1].rows.dtype is torch.bfloat16
    batch = VisibleRound.batch((ring[0].snapshot(), ring[1].snapshot()))
    assert batch.rows.dtype is torch.bfloat16
    batch.wait()
    indices = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4], dtype=torch.long)
    gathered = batch.gather((first, second), (0, 4, 9), indices)
    assert gathered.dtype is torch.bfloat16
    torch.testing.assert_close(gathered[:, 0].float(), torch.tensor([1.5] * 4 + [2.25] * 5))
    # compare() casts BF16 actual and FP32 expected to FP32.
    batch.compare(gathered, gathered.float() + 0.5)
    assert batch.compared_rows == 9
    assert batch.metrics()["max_abs_error"] == pytest.approx(0.5, abs=1e-4)
    batch.release()
    for buf in ring:
        buf.release()
        buf.begin()


def test_visible_round_partial_hit_stitches_cached_and_recomputed_steps() -> None:
    model = _model()
    step_hit = _step(model, combat=True)
    step_miss = _step(model, combat=False)
    readouts = model.history.empty_history(torch.float32).repeat((2, 1))
    private = CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,)))
    critic_inputs = (private, private)

    # Populate VisibleRound with ONLY step_hit (simulating step_miss evicted from sliding window).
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


def test_streaming_accumulator_aggregates_visible_metrics_before_release() -> None:
    from autospire.training.rloo import StreamingRLOOAccumulator
    from autospire.training.rloo_math import RunningNormalization

    model = _model()
    model.requires_grad_(False)
    model.critic.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.critic.parameters(), lr=0.01)
    acc = StreamingRLOOAccumulator(model, optimizer, training_memory_budget_bytes=256 << 20)
    options = RLOOOptions(
        ppo_clip_epsilon=0.2, critic_value_weight=1.0, combat_credit_weight=0.5, between_combat_credit_weight=0.5,
        difference_weight=0.0,
    )
    acc.begin_round(options, target_groups=2, running_norm=RunningNormalization(), debug_validation=False)
    expected_reused = 0
    for _ in range(2):
        visible = VisibleRound(model.device, 8, model.history.slots, 16)
        visible.begin()
        group = []
        for reward in (0.7, 0.3):
            step = _step(model, combat=True)
            assert step.prepared is not None
            decision, = model.decisions((step.prepared,), (None,))
            rows = torch.cat((decision.context_tokens[:1], decision.context_tokens[model._entity_offset:]))
            visible.append((step.prepared,), rows)
            expected_reused += len(rows)
            group.append(Rollout(
                (step,), reward, (0.0,), critic_inputs=(CriticInputs("decision", None, None, None, None, None),),
                critic_credit=(CriticCreditStep(0.0, True, 1),),
            ))
        visible.seal()
        acc.accumulate_microbatch([group], group_lags=(1,), visible_round=visible)
        assert not visible._spans

    vis = acc.visible_metrics()
    assert vis is not None
    assert vis["reused_rows"] == expected_reused
    assert vis["stored_rows"] == expected_reused // 2
    assert vis["capacity"] == 16
    assert vis["compared_rows"] == 0
    acc.finalize_round()
