"""Bounded frozen-value prefetch and production publication guards."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, get_ident
from unittest.mock import patch

import pytest
import torch
from test_recipe_critic import _moves, _rooms
from test_visible_round import _model, _step

from autospire.critic_inputs import CriticInputs
from autospire.torch_model.critic import CriticLayout
from autospire.torch_model.visible_round import VisibleRound
from autospire.training import rloo
from autospire.training.critic_credit import CriticCreditStep


@pytest.mark.parametrize("debug", [False, True])
def test_frozen_prefetch_covers_first_split_and_later_cohorts_in_order(debug: bool) -> None:
    model = _model()
    steps = (_step(model, combat=True), _step(model, combat=False))
    visible = VisibleRound(model.device, model.entities.width, 16)
    for step in reversed(steps):
        assert step.prepared is not None
        decision, = model.decisions((step.prepared,))
        visible.append_context((step.prepared,), decision._packed_context, [(decision._out_start, decision._out_stop)])
    private = (
        CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),
        CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),
    )
    credit = (CriticCreditStep(0., True, 1), CriticCreditStep(0.1, False, 1))
    group = tuple(rloo.Rollout(steps, score, (0., 0.), private, credit) for score in (0.3, 0.7))
    options = rloo.RLOOOptions(critic_value_weight=0.5)
    episodes, *_ = rloo._prepare((group,), (), options, debug_validation=debug)
    plan = rloo._plan_recipe_update(
        model, episodes, memory=model.training_memory(0, 0), budget_bytes=128 << 20, optimizer_peak_bytes=0,
    )
    expected = rloo._frozen_credit(
        model, plan, options, debug_validation=False, device=model.device, visible_round=visible, calibrator=None, executor=None,
    )
    first, second = plan.critic_batches[0]
    split = replace(
        plan,
        critic_batches=(
            (replace(first, positions=(0,)),),
            (replace(first, positions=(1,)),),
            (second,),
        ),
        critic_features=plan.critic_features * 3,
    )
    owner = get_ident()
    staged: list[CriticLayout] = []
    ahead = Event()
    stage, gather, cpu = CriticLayout.stage, visible.gather, torch.Tensor.cpu
    transfers = []

    def stage_on_worker(layout, *args):
        assert get_ident() != owner
        result = stage(layout, *args)
        staged.append(layout)
        if len(staged) >= 2:
            ahead.set()
        return result

    def gather_on_learner(indices):
        assert get_ident() == owner
        assert ahead.wait(5), "Next frozen batch must be able to pack during the current forward"
        return gather(indices)

    def record_transfer(tensor, *args, **kwargs):
        transfers.append(tensor.shape)
        return cpu(tensor, *args, **kwargs)

    with (
        ThreadPoolExecutor(max_workers=2) as worker,
        patch.object(CriticLayout, "stage", stage_on_worker),
        patch.object(visible, "gather", gather_on_learner),
        patch.object(torch.Tensor, "cpu", record_transfer),
    ):
        result = rloo._frozen_credit(
            model, split, options, debug_validation=debug, device=model.device, visible_round=visible,
            calibrator=None, executor=worker,
        )
    assert len(staged) == 3
    assert transfers == [(4, 3)]
    assert visible.compared_rows == (2 * visible.used if debug else 0)
    for index, reference in expected.advantages.items():
        assert result.advantages[index] == pytest.approx(reference, abs=1e-6)


def test_production_publish_skips_snapshots_and_rejects_overflow_before_refresh() -> None:
    from autospire.training.optimizing import MoonlightOptimizer

    class _Linear(torch.nn.Linear):
        def clear_compute_weights(self, scope: str = "all", *, release: bool = False) -> None:
            pass

        def refresh_training_weights(self) -> None:
            pass

    model = _Linear(1, 1, bias=False)
    optimizer = MoonlightOptimizer(
        model, muon_names=frozenset(), base_lr=2.0, ratio=None,
        momentum=0.95, weight_decay=0.0, nesterov=True, ns_steps=5, betas=(0.9, 0.999), eps=1e-8,
    )
    with (
        patch.object(rloo, "_snapshot", side_effect=AssertionError("Production snapshot")),
        patch.object(model, "refresh_training_weights") as refresh,
    ):
        model.weight.grad = torch.ones_like(model.weight)
        rloo._publish_update(model, optimizer, debug_validation=False)
        model.weight.grad = torch.full_like(model.weight, torch.finfo(torch.float32).max)
        with pytest.raises(rloo.RLOOError, match="Nonfinite RLOO optimizer update"):
            rloo._publish_update(model, optimizer, debug_validation=False)
        refresh.assert_called_once_with()


def test_phase_a_prefetch_submits_before_phase_b_and_overlaps_during_phase_a() -> None:
    model = _model()
    steps = (_step(model, combat=True), _step(model, combat=False))
    visible = VisibleRound(model.device, model.entities.width, 16)
    for step in reversed(steps):
        assert step.prepared is not None
        decision, = model.decisions((step.prepared,))
        visible.append_context((step.prepared,), decision._packed_context, [(decision._out_start, decision._out_stop)])
    private = (
        CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),
        CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),
    )
    credit = (CriticCreditStep(0.0, True, 1), CriticCreditStep(0.1, False, 1))
    group = tuple(rloo.Rollout(steps, score, (0.0, 0.0), private, credit) for score in (0.3, 0.7))
    options = rloo.RLOOOptions(critic_value_weight=0.5)
    episodes, tied_groups, policy_decisions = rloo._prepare((group,), (), options, debug_validation=False)
    plan = rloo._plan_recipe_update(
        model, episodes, memory=model.training_memory(0, 0), budget_bytes=128 << 20, optimizer_peak_bytes=0,
    )
    first, second = plan.critic_batches[0]
    split_plan = replace(
        plan,
        critic_batches=(
            (replace(first, positions=(0,)),),
            (replace(first, positions=(1,)),),
            (second,),
        ),
        critic_features=plan.critic_features * 3,
    )

    events: list[str] = []
    real_critic_values = model.training_critic_values
    real_release = visible.release

    def tracking_critic_values(*args, **kwargs):
        result = real_critic_values(*args, **kwargs)
        events.append("phase_a_forward")
        return result

    def tracking_release() -> None:
        events.append("visible_release")
        real_release()

    with ThreadPoolExecutor(max_workers=2) as pool:
        real_submit = pool.submit

        def tracking_submit(fn, /, *args, **kwargs):
            if fn is rloo._prefetch_critic:
                events.append("submit_phase_a")
            elif fn == model.prepare_training_batch:
                events.append("submit_phase_b")
            return real_submit(fn, *args, **kwargs)

        with (
            patch.object(pool, "submit", side_effect=tracking_submit),
            patch.object(model, "training_critic_values", side_effect=tracking_critic_values),
            patch.object(visible, "release", side_effect=tracking_release),
        ):
            rloo._compute_update(
                model, episodes, groups=(group,), tied_groups=tied_groups,
                policy_decisions=policy_decisions, options=options, debug_validation=False,
                memory_plan=split_plan, device=model.device, visible_round=visible,
                host_executor=pool,
            )

    phase_a_submits = [i for i, e in enumerate(events) if e == "submit_phase_a"]
    phase_b_submits = [i for i, e in enumerate(events) if e == "submit_phase_b"]
    phase_a_forwards = [i for i, e in enumerate(events) if e == "phase_a_forward"]
    release_idx = events.index("visible_release")

    assert len(phase_a_submits) == 3
    assert len(phase_b_submits) >= 1
    assert len(phase_a_forwards) == 3
    # Every Phase A _prefetch_critic task is submitted strictly before any Phase B prepare_training_batch.
    assert max(phase_a_submits) < min(phase_b_submits)
    # Phase B prefetch is submitted after Phase A batch 0 forward and before Phase A finishes/releases visible_round.
    assert phase_a_forwards[0] < phase_b_submits[0] < release_idx
    # visible_round.release() only runs after all Phase A critic forwards complete.
    assert max(phase_a_forwards) < release_idx


def test_phase_a_failure_cancels_pending_phase_b_futures() -> None:
    model = _model()
    steps = (_step(model, combat=True), _step(model, combat=False))
    visible = VisibleRound(model.device, model.entities.width, 16)
    for step in reversed(steps):
        assert step.prepared is not None
        decision, = model.decisions((step.prepared,))
        visible.append_context((step.prepared,), decision._packed_context, [(decision._out_start, decision._out_stop)])
    private = (
        CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),
        CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),
    )
    credit = (CriticCreditStep(0.0, True, 1), CriticCreditStep(0.1, False, 1))
    group = tuple(rloo.Rollout(steps, score, (0.0, 0.0), private, credit) for score in (0.3, 0.7))
    options = rloo.RLOOOptions(critic_value_weight=0.5)
    episodes, tied_groups, policy_decisions = rloo._prepare((group,), (), options, debug_validation=False)
    plan = rloo._plan_recipe_update(
        model, episodes, memory=model.training_memory(0, 0), budget_bytes=128 << 20, optimizer_peak_bytes=0,
    )
    first, second = plan.critic_batches[0]
    split_plan = replace(
        plan,
        critic_batches=((first,), (second,)),
        critic_features=plan.critic_features * 2,
    )

    real_critic_values = model.training_critic_values
    calls = 0

    def fail_on_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("boom in phase A batch 1")
        return real_critic_values(*args, **kwargs)

    phase_b_futures: list[object] = []
    cancel_calls = 0

    class _TrackedFuture:
        def __init__(self, inner) -> None:
            self._inner = inner

        def result(self, timeout: float | None = None):
            return self._inner.result(timeout)

        def cancel(self) -> bool:
            nonlocal cancel_calls
            cancel_calls += 1
            return bool(self._inner.cancel())

    with ThreadPoolExecutor(max_workers=1) as pool:
        real_submit = pool.submit

        def tracking_submit(fn, /, *args, **kwargs):
            fut = real_submit(fn, *args, **kwargs)
            if fn == model.prepare_training_batch:
                tracked = _TrackedFuture(fut)
                phase_b_futures.append(tracked)
                return tracked
            return fut

        with (
            patch.object(pool, "submit", side_effect=tracking_submit),
            patch.object(model, "training_critic_values", side_effect=fail_on_second),
            pytest.raises(RuntimeError, match="boom in phase A batch 1"),
        ):
            rloo._compute_update(
                model, episodes, groups=(group,), tied_groups=tied_groups,
                policy_decisions=policy_decisions, options=options, debug_validation=False,
                memory_plan=split_plan, device=model.device, visible_round=visible,
                host_executor=pool,
            )

    assert len(phase_b_futures) >= 1
    assert cancel_calls == len(phase_b_futures)


def test_round_credit_rejects_nonfinite_q_probs_via_numpy_path() -> None:
    credit = rloo._RoundCredit()
    bad = torch.tensor([[0.5, float("nan"), 0.2], [float("inf"), 0.1, 0.3]], dtype=torch.float32)
    with pytest.raises(rloo.RLOOError, match="2 non-finite probability values out of 6"):
        credit.add((), bad, rloo.RLOOOptions())
