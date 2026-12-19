
from dataclasses import replace

import pytest
import torch

from autospire.torch_model.recipe_policy import _PCGradSplit, _split_pcgrad
from autospire.training.batching import RecipeDecisionWork, RecipeTrainingMemory

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))]
)
def test_pcgrad_physical_pack_preserves_logical_projections(device: str) -> None:
    # Inactive metadata at indices 0 and 3. The middle group is policy-only.
    policy = torch.tensor([[3.0, 4.0], [0.0, 0.0], [2.0, -1.0], [1.0, 0.0]], device=device)
    diff = torch.tensor([[-30.0, 15.0], [3.0, 4.0], [0.0, 0.0], [50.0, 8.0]], device=device)
    expected = []
    reference_stats = []
    for a, b in [(0, 2), (2, 3), (3, 4)]:
        x = torch.zeros_like(policy[a:b], requires_grad=True)
        if a == 2:
            x.backward(policy[a:b])
        else:
            split = _PCGradSplit.apply(x, 0.2, reference_stats)
            assert isinstance(split, tuple)
            torch.autograd.backward(split[:2], (policy[a:b], diff[a:b]))
        assert x.grad is not None
        expected.append(x.grad)
    packed = torch.zeros_like(policy, requires_grad=True)
    stats = []
    parts = _split_pcgrad(packed, 0.2, stats, (2, 4), [1, 2, 4], [1, 4], (0, 2, 3, 4))
    torch.autograd.backward(parts[:2], (policy, diff))
    torch.testing.assert_close(packed.grad, torch.cat(expected))
    assert len(stats) == 2
    torch.testing.assert_close(torch.stack(stats).sum(0), torch.stack(reference_stats).sum(0))


def test_memory_calibrator_adapts_weights_and_brakes_on_alloc_retries() -> None:
    m = RecipeTrainingMemory(1 << 20, 1 << 20, 256, 8, 8, 672, 2, 4, 2, False, triton_attention=True)
    cal = m.make_calibrator()
    s = RecipeDecisionWork(10, 10, 500, 0, successor_rows=600, root_score_bytes=10 * 32 * m.width)
    before = m.plan_scenes([s] * 100, resident_bytes=0, budget_bytes=1 << 60)
    assert before is not None and len(before) == 1
    prior_ws = before[0].peak_bytes - (m.active_bytes + 2 * m.gradient_bytes)

    # Simulate true CUDA allocations running at 65% of the analytical prior.
    features = (50_000.0, 60_000.0, 0.0, 100 * s.root_score_bytes, 0.0, 0.0, 0.0)
    for _ in range(8):
        cal.observe("actor", features, base_bytes=0, peak_bytes=int(prior_ws * 0.65))
    calibrated = replace(m, calibrator=cal)
    after = calibrated.plan_scenes([s] * 100, resident_bytes=0, budget_bytes=1 << 60)
    assert after is not None and after[0].peak_bytes < before[0].peak_bytes
    assert after[0].peak_bytes >= int(prior_ws * 0.65)

    # Allocator retry pressure immediately brakes safety margins across all stages.
    margin_before = cal.actor.margin
    cal.observe("actor", features, base_bytes=0, peak_bytes=int(prior_ws * 0.65), retries_delta=1)
    assert cal.alloc_retries == 1 and cal.pressure_events == 1
    assert cal.actor.margin > margin_before


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))]
)
def test_uneven_pcgrad_groups_keep_independent_caps_and_ignore_padding(device: str) -> None:
    torch.manual_seed(71)
    sizes = [17, 3, 83, 2, 41]
    policy = torch.randn(sum(sizes), 19, device=device)
    auxiliary = torch.randn_like(policy) - policy
    policy[:17].zero_()
    auxiliary[-41:].zero_()
    reference = []
    reports = []
    for pol, diff in zip(policy.split(sizes), auxiliary.split(sizes), strict=True):
        base = torch.zeros_like(pol, requires_grad=True)
        torch.autograd.backward(_PCGradSplit.apply(base, 0.2, reports)[:2], (pol, diff))
        reference.append(base.grad)
    output = torch.zeros(sum(sizes) + 7, 19, device=device, requires_grad=True)
    stats = []
    parts = _split_pcgrad(output, 0.2, stats, (1, 2, 3, 4), range(5), range(5), (0, 17, 20, 103, 105, 146))
    torch.autograd.backward(parts[:2], (policy, auxiliary))
    assert output.grad is not None
    torch.testing.assert_close(output.grad[:-7], torch.cat(reference))
    assert not output.grad[-7:].count_nonzero()
    torch.testing.assert_close(torch.stack(stats), torch.stack(reports))
