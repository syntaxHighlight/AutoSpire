"""Pure-CPU sampled credit synthesis, joint microbatch prefetch, and production publication guards."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from test_recipe_critic import _decode, _moves, _rooms, _rows, _self_step

from autospire.config import CriticConfig
from autospire.recipes import RecipeAction, RecipeRoutes
from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep
from autospire.training import rloo, rloo_update
from autospire.training.critic_credit import CriticCreditStep


def _step(model: RecipePolicy, *, combat: bool, visible_key: int) -> RecipeStep:
    frame = _decode(
        _rows(0, 1, 2, 3),
        RecipeRoutes((RecipeAction("end_turn", 0, ()),)),
        sections=(("other", 1), ("combat" if combat else "player", 1), ("enemies", 1), ("map_nodes", 1)),
        critic=[(3, 0, 1), (4, 0, 2)],
    )
    step = _self_step(frame, 0, prepared=model.prepare_decision(frame))
    return replace(step, visible_key=visible_key)


def _model() -> RecipePolicy:
    torch.manual_seed(905)
    return RecipePolicy(
        8, 8, operations=OPERATIONS, roles=ROLES,
        critic=CriticConfig(layers=1), critic_move_count=2,
    )


def test_compute_round_credit_consumes_sampled_critic_values_with_zero_gpu_forward() -> None:
    model = _model()
    steps = (_step(model, combat=True, visible_key=101), _step(model, combat=False, visible_key=102))
    private = (
        CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),
        CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),
    )
    credit = (CriticCreditStep(True, 1), CriticCreditStep(False, 1))
    group = tuple(rloo.Rollout(steps, score, (0.0, 0.0), private, credit) for score in (0.0, 1.0))
    options = rloo.RLOOOptions()
    episodes, *_ = rloo._prepare((group,), options, debug_validation=False)
    plan = rloo._plan_recipe_update(
        model, episodes, memory=model.training_memory(0, 0), budget_bytes=128 << 20, optimizer_peak_bytes=0,
    )

    # Reference via offline fallback.
    expected = rloo._compute_round_credit(model, plan, options)
    with torch.no_grad():
        v_micro, v_macro = model.training_critic_values(
            ((steps, (0, 1), (True, True)),), critic_inputs=private,
        )
        vm_np = v_micro.float().cpu().numpy()
        vM_np = v_macro.float().cpu().numpy()
    sampled = {101: (float(vm_np[0]), float(vM_np[0])), 102: (float(vm_np[1]), float(vM_np[1]))}

    with patch.object(
        model, "training_critic_values", side_effect=AssertionError("Offline critic GPU forward must not run"),
    ):
        actual = rloo._compute_round_credit(model, plan, options, sampled_critic_values=sampled)

    for index, reference in expected.advantages.items():
        np.testing.assert_allclose(actual.advantages[index], reference, atol=1e-6)


def test_compute_round_credit_rejects_missing_sampled_critic_key() -> None:
    model = _model()
    steps = (_step(model, combat=True, visible_key=201), _step(model, combat=False, visible_key=202))
    private = (
        CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),
        CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),
    )
    credit = (CriticCreditStep(True, 1), CriticCreditStep(False, 1))
    group = tuple(rloo.Rollout(steps, score, (0.0, 0.0), private, credit) for score in (0.0, 1.0))
    options = rloo.RLOOOptions()
    episodes, *_ = rloo._prepare((group,), options, debug_validation=False)
    plan = rloo._plan_recipe_update(
        model, episodes, memory=model.training_memory(0, 0), budget_bytes=128 << 20, optimizer_peak_bytes=0,
    )
    incomplete = {201: 0.5}
    with pytest.raises(rloo.RLOOError, match="Missing sampled critic value for visible_key=202"):
        rloo._compute_round_credit(model, plan, options, sampled_critic_values=incomplete)


def test_production_publish_skips_full_state_finite_sync_and_debug_rolls_back() -> None:
    from autospire.config import OptimizerConfig
    from autospire.training.optimizing import make_optimizer

    model = _model()
    optimizer = make_optimizer(model, OptimizerConfig(learning_rate=0.001))
    weight = model.entities.scene_summary_embed.weight
    with (
        patch.object(rloo_update, "_snapshot", side_effect=AssertionError("Production snapshot")),
        patch.object(rloo_update, "_all_finite", side_effect=AssertionError("Production _all_finite sync")),
        patch.object(model, "refresh_training_weights") as refresh,
    ):
        weight.grad = torch.ones_like(weight)
        rloo_update._publish_update(model, optimizer, debug_validation=False)
        refresh.assert_called_once_with()

    # debug_validation=True still validates all state tensors and rolls back on overflow.
    saved_weight = weight.detach().clone()
    weight.grad = torch.full_like(weight, torch.finfo(torch.float32).max)
    with pytest.raises(rloo.RLOOError, match="Nonfinite RLOO optimizer update"):
        rloo_update._publish_update(model, optimizer, debug_validation=True)
    torch.testing.assert_close(weight, saved_weight)


def test_joint_batch_prefetch_cancels_pending_futures_on_error() -> None:
    model = _model()
    steps = (_step(model, combat=True, visible_key=301), _step(model, combat=False, visible_key=302))
    private = (
        CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),
        CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),
    )
    credit = (CriticCreditStep(True, 1), CriticCreditStep(False, 1))
    group = tuple(rloo.Rollout(steps, score, (0.0, 0.0), private, credit) for score in (0.0, 1.0))
    options = rloo.RLOOOptions()
    episodes, *_ = rloo._prepare((group,), options, debug_validation=False)
    plan = rloo._plan_recipe_update(
        model, episodes, memory=model.training_memory(0, 0), budget_bytes=128 << 20, optimizer_peak_bytes=0,
    )
    b0 = plan.shared_batches[0]
    split_plan = replace(plan, shared_batches=(b0, b0))
    sampled = {301: 0.4, 302: 0.7}
    credit = rloo._compute_round_credit(model, plan, options, sampled_critic_values=sampled)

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
            return _TrackedFuture(real_submit(fn, *args, **kwargs))

        with (
            patch.object(pool, "submit", side_effect=tracking_submit),
            patch.object(rloo, "_differentiate_device_batch", side_effect=RuntimeError("boom in joint batch")),
        ):
            prefetcher = rloo._CrossMinibatchPrefetcher(
                pool,
                model,
                [(episodes, split_plan)],
                advantages_by_episode=credit.advantages,
                lambda_returns_by_episode=credit.lambda_returns,
                macro_returns_by_episode=credit.macro_returns,
                mb_scales=[rloo.compute_policy_scales(episodes, options)],
                off_policy=False,
                debug_validation=False,
                cache_batch_metadata=False,
                device=model.device,
            )
            try:
                with pytest.raises(RuntimeError, match="boom in joint batch"):
                    rloo._accumulate_batches(
                        model, split_plan.shared_batches, options=options, debug_validation=False,
                        audit_behavior=False, off_policy=False, advantages_by_episode=credit.advantages,
                        lambda_returns_by_episode=credit.lambda_returns,
                        macro_returns_by_episode=credit.macro_returns,
                        policy_scales=rloo.compute_policy_scales(episodes, options), minibatch_critic_step_count=4.0,
                        device=model.device, calibrator=None, cached_prepared=None,
                        epoch_prefetcher=prefetcher, minibatch_index=0,
                    )
            finally:
                prefetcher.cancel_all()

    assert cancel_calls >= 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_invalid_sampled_value_rejected_before_training(bad: float) -> None:
    from autospire.config import OptimizerConfig
    from autospire.training.optimizing import make_optimizer

    model = _model()
    optimizer = make_optimizer(model, OptimizerConfig(learning_rate=0.001))
    step = _step(model, combat=True, visible_key=901)
    private = CriticInputs("decision", None, None, None, None, None)
    group = tuple(
        rloo.Rollout((step,), outcome, (0.0,), (private,), (CriticCreditStep(True, 1),))
        for outcome in (0.0, 1.0)
    )
    with (
        patch.object(model, "training_batch_losses", side_effect=AssertionError("Unexpected forward")),
        pytest.raises(rloo.RLOOError, match="must be finite"),
    ):
        rloo.train_rloo(
            model, optimizer, (group,), options=rloo.RLOOOptions(),
            sampled_critic_values={901: bad}, training_memory_budget_bytes=128 << 20,
        )
    assert optimizer.step_count == 0
