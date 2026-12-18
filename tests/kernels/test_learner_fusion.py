"""CUDA VJPs for the learner residual stream and asymmetric PCGrad."""

import pytest
import torch

from autospire.torch_model.recipe_policy import _split_pcgrad

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("n,width", [(0, 64), (17, 67), (1027, 256)])
def test_triton_residual_rmsnorm_preserves_skip_and_both_gradients(n: int, width: int) -> None:
    from kernels._triton_learner import residual_norm

    torch.manual_seed(714)
    norm = torch.nn.RMSNorm(width, eps=1e-5, device="cuda")
    with torch.no_grad():
        norm.weight.normal_()
    residual = torch.randn(width, n, device="cuda").T.requires_grad_()
    branch = torch.randn(width, n, device="cuda", dtype=torch.bfloat16).T.requires_grad_()
    inputs = [residual, branch, norm.weight]
    expected = residual + branch
    reference = expected, norm(expected).bfloat16()
    actual = residual_norm(residual, branch, norm)
    torch.testing.assert_close(actual[0], expected, rtol=0., atol=0.)
    torch.testing.assert_close(actual[1], reference[1])
    cotangents = torch.randn_like(residual), torch.randn_like(branch)
    gradients = torch.autograd.grad(actual, inputs, cotangents)
    expected_gradients = torch.autograd.grad(reference, inputs, cotangents)
    for got, want in zip(gradients, expected_gradients, strict=True):
        if got.dtype == torch.bfloat16:
            torch.testing.assert_close(got, want)
        else:
            torch.testing.assert_close(got, want, rtol=3e-5, atol=3e-5)


def test_long_residual_norm_weight_gradient_against_fp64_sum() -> None:
    """All programs must revisit multiple tiles, including a final partial row block."""
    from kernels._triton_learner import residual_norm

    torch.manual_seed(714)
    n, width = 8197, 256
    norm = torch.nn.RMSNorm(width, eps=1e-5, device="cuda")
    with torch.no_grad():
        norm.weight.normal_()
    residual = torch.randn(width, n, device="cuda").T
    branch = torch.randn(width, n, device="cuda", dtype=torch.bfloat16).T
    skip, output = residual_norm(residual, branch, norm)
    dr, dn = torch.randn_like(residual), torch.randn_like(branch)
    dw, = torch.autograd.grad((skip, output), norm.weight, (dr, dn))
    # Weight gradients can nearly cancel across thousands of terms. Use
    # an independent, high-precision reference for the column reduction.
    x = (residual + branch).double()
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(dw.double(), (dn * y).sum(0), rtol=3e-5, atol=3e-5)


@pytest.mark.parametrize("cap", [0., 0.2, 4.])
def test_cuda_pcgrad_projection_and_stats_match_unfused(monkeypatch: pytest.MonkeyPatch, cap: float) -> None:
    torch.manual_seed(197)
    # The first group is empty, decision 3 has no successor. No policy signal on 2,
    # no auxiliary on 4. The last group spans multiple tiles and conflicts.
    starts = (0, 47, 50, 131, 136, 2897)
    actor = [1, 2, 3, 4, 5]
    successor = [1, 2, 4, 5]
    policy = torch.randn(67, starts[-1], device="cuda").T
    policy[47:50].zero_()
    auxiliary = torch.randn_like(policy)
    auxiliary[:47] += policy[:47]
    auxiliary[50:136].zero_()
    auxiliary[136:] -= policy[136:]

    def backward(fused: bool) -> tuple[torch.Tensor, torch.Tensor]:
        monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1" if fused else "0")
        stats: list[torch.Tensor] = []
        output = torch.zeros(starts[-1] + 31, 67, device="cuda", requires_grad=True)
        branches = _split_pcgrad(output, cap, stats, (1, 2, 3, 4, 5), actor, successor, starts)
        torch.autograd.backward(branches[:2], (policy, auxiliary))
        assert output.grad is not None
        assert len(stats) == len(successor)
        return output.grad, torch.stack(stats)

    reference = backward(False)
    actual = backward(True)
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=2e-6)
