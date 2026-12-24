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
