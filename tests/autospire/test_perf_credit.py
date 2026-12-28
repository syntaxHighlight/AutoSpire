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
    credit = (CriticCreditStep(0.0, True, 1), CriticCreditStep(0.1, False, 1))
    group = tuple(rloo.Rollout(steps, score, (0.0, 0.0), private, credit) for score in (0.3, 0.7))
    options = rloo.RLOOOptions()
    episodes, *_ = rloo._prepare((group,), options, debug_validation=False)
    plan = rloo._plan_recipe_update(
        model, episodes, memory=model.training_memory(0, 0), budget_bytes=128 << 20, optimizer_peak_bytes=0,
    )

    # Reference via offline fallback.
    expected = rloo._compute_round_credit(model, plan, options)
    with torch.no_grad():
        logits = model.training_critic_values(
            ((steps, (0, 1), (True, True)),), critic_inputs=private,
        )
        probs = torch.sigmoid(logits.float()).cpu().numpy()
    sampled = {101: probs[0], 102: probs[1]}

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
    credit = (CriticCreditStep(0.0, True, 1), CriticCreditStep(0.1, False, 1))
    group = tuple(rloo.Rollout(steps, score, (0.0, 0.0), private, credit) for score in (0.3, 0.7))
    options = rloo.RLOOOptions()
    episodes, *_ = rloo._prepare((group,), options, debug_validation=False)
    plan = rloo._plan_recipe_update(
        model, episodes, memory=model.training_memory(0, 0), budget_bytes=128 << 20, optimizer_peak_bytes=0,
    )
    incomplete = {201: np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)}
    with pytest.raises(rloo.RLOOError, match="Missing sampled critic value for visible_key=202"):
        rloo._compute_round_credit(model, plan, options, sampled_critic_values=incomplete)


def test_production_publish_skips_full_state_finite_sync_and_debug_rolls_back() -> None:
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
        patch.object(rloo_update, "_snapshot", side_effect=AssertionError("Production snapshot")),
        patch.object(rloo_update, "_all_finite", side_effect=AssertionError("Production _all_finite sync")),
        patch.object(model, "refresh_training_weights") as refresh,
    ):
        model.weight.grad = torch.ones_like(model.weight)
        rloo_update._publish_update(model, optimizer, debug_validation=False)
        refresh.assert_called_once_with()

    # debug_validation=True still validates all state tensors and rolls back on overflow.
    saved_weight = model.weight.detach().clone()
    model.weight.grad = torch.full_like(model.weight, torch.finfo(torch.float32).max)
    with pytest.raises(rloo.RLOOError, match="Nonfinite RLOO optimizer update"):
        rloo_update._publish_update(model, optimizer, debug_validation=True)
    torch.testing.assert_close(model.weight, saved_weight)


def test_joint_batch_prefetch_cancels_pending_futures_on_error() -> None:
    model = _model()
    steps = (_step(model, combat=True, visible_key=301), _step(model, combat=False, visible_key=302))
    private = (
        CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),
        CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),
    )
    credit = (CriticCreditStep(0.0, True, 1), CriticCreditStep(0.1, False, 1))
    group = tuple(rloo.Rollout(steps, score, (0.0, 0.0), private, credit) for score in (0.3, 0.7))
    options = rloo.RLOOOptions()
    episodes, tied_groups, policy_decisions = rloo._prepare((group,), options, debug_validation=False)
    plan = rloo._plan_recipe_update(
        model, episodes, memory=model.training_memory(0, 0), budget_bytes=128 << 20, optimizer_peak_bytes=0,
    )
    b0 = plan.shared_batches[0]
    split_plan = replace(plan, shared_batches=(b0, b0))
    sampled = {
        301: np.array([0.4, 0.5, 0.6, 0.7], dtype=np.float32),
        302: np.array([0.4, 0.5, 0.6, 0.7], dtype=np.float32),
    }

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
            pytest.raises(RuntimeError, match="boom in joint batch"),
        ):
            rloo._compute_update(
                model, episodes, groups=(group,), tied_groups=tied_groups,
                policy_decisions=policy_decisions, options=options, debug_validation=False,
                memory_plan=split_plan, device=model.device,
                sampled_critic_values=sampled,
                host_executor=pool,
            )

    assert cancel_calls >= 1


def test_round_credit_rejects_nonfinite_q_probs_via_numpy_path() -> None:
    credit = rloo._RoundCredit()
    bad = torch.tensor([[0.5, float("nan"), 0.2, 0.1], [float("inf"), 0.1, 0.3, 0.2]], dtype=torch.float32)
    with pytest.raises(rloo.RLOOError, match="2 non-finite probability values out of 8"):
        credit.add((), bad, rloo.RLOOOptions())
