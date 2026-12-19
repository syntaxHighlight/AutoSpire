"""CUDA VJPs for the learner residual stream and asymmetric PCGrad."""

import pytest
import torch

from autospire.torch_model.recipe_policy import _PCGradSplit

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n,width", [(0, 64), (17, 67), (1027, 256)])
def test_triton_residual_rmsnorm_preserves_skip_and_both_gradients(n: int, width: int, dtype: torch.dtype) -> None:
    from kernels._triton_learner import residual_norm

    torch.manual_seed(714)
    norm = torch.nn.RMSNorm(width, eps=1e-5, device="cuda")
    with torch.no_grad():
        norm.weight.normal_()
    residual = torch.randn(width, n, device="cuda", dtype=dtype).T.requires_grad_()
    branch = torch.randn(width, n, device="cuda", dtype=torch.bfloat16).T.requires_grad_()
    inputs = [residual, branch, norm.weight]
    # The skip is rounded once on storage. Both VJP contributions must still
    # accumulate in FP32 before the gradient is rounded for either input.
    expected = (residual + branch).detach().float().requires_grad_()
    reference = expected.to(dtype), norm(expected).bfloat16()
    actual = residual_norm(residual, branch, norm)
    torch.testing.assert_close(actual[0], reference[0], rtol=0., atol=0.)
    torch.testing.assert_close(actual[1], reference[1])
    cotangents = torch.randn_like(residual), torch.randn_like(branch)
    gradients = torch.autograd.grad(actual, inputs, cotangents)
    dx, dw = torch.autograd.grad(reference, (expected, norm.weight), cotangents)
    expected_gradients = dx.to(dtype), dx.bfloat16(), dw
    if n and dtype == branch.dtype:
        assert gradients[0].data_ptr() == gradients[1].data_ptr()
    for got, want in zip(gradients, expected_gradients, strict=True):
        if got.dtype == torch.bfloat16:
            torch.testing.assert_close(got, want)
        else:
            torch.testing.assert_close(got, want, rtol=3e-5, atol=3e-5)


def test_shared_residual_vjp_keeps_additional_skip_gradients_out_of_branch() -> None:
    from kernels._triton_learner import residual_norm

    x = torch.randn(11, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    branch = torch.randn_like(x, requires_grad=True)
    norm = torch.nn.RMSNorm(64, eps=1e-5, device="cuda")
    skip, _ = residual_norm(x, branch, norm)
    (skip.sum() + x.sum()).backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2))
    torch.testing.assert_close(branch.grad, torch.ones_like(branch))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_long_residual_norm_weight_gradient_against_fp64_sum(dtype: torch.dtype) -> None:
    """All programs must revisit multiple tiles, including a final partial row block."""
    from kernels._triton_learner import residual_norm

    torch.manual_seed(714)
    n, width = 8197, 256
    norm = torch.nn.RMSNorm(width, eps=1e-5, device="cuda")
    with torch.no_grad():
        norm.weight.normal_()
    residual = torch.randn(width, n, device="cuda", dtype=dtype).T
    branch = torch.randn(width, n, device="cuda", dtype=torch.bfloat16).T
    skip, output = residual_norm(residual, branch, norm)
    dr, dn = torch.randn_like(residual), torch.randn_like(branch)
    dw, = torch.autograd.grad((skip, output), norm.weight, (dr, dn))
    assert dw.dtype == torch.float32
    # Weight gradients can nearly cancel across thousands of terms. Use
    # an independent, high-precision reference for the column reduction.
    x = (residual + branch).double()
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(dw.double(), (dn * y).sum(0), rtol=3e-5, atol=3e-5)


@pytest.mark.parametrize("cap", [0., 0.2, 4.])
def test_cuda_pcgrad_projection_and_stats_match_unfused(monkeypatch: pytest.MonkeyPatch, cap: float) -> None:
    torch.manual_seed(197)
    policy = torch.randn(67, 2897, device="cuda").T
    auxiliary = torch.randn_like(policy) - policy

    def backward(fused: bool) -> tuple[torch.Tensor, torch.Tensor]:
        monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1" if fused else "0")
        stats: list[torch.Tensor] = []
        output = torch.zeros_like(policy, requires_grad=True)
        branches = _PCGradSplit.apply(output, cap, stats)
        torch.autograd.backward(branches[:2], (policy, auxiliary))
        assert output.grad is not None
        assert len(stats) == 1
        return output.grad, stats[0]

    reference = backward(False)
    actual = backward(True)
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=2e-6)


def test_cuda_pcgrad_projects_antiparallel_gradients_across_scales(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    scales = torch.tensor([1.e-8, 1.e-7, 1., 1.e3], device="cuda")[:, None]
    policy = scales * torch.tensor([[3., 4.]], device="cuda")
    grads: list[torch.Tensor] = []
    stats: list[torch.Tensor] = []
    for pol in policy:
        output = torch.zeros_like(pol, requires_grad=True)
        branches = _PCGradSplit.apply(output, 0.2, stats)
        torch.autograd.backward(branches[:2], (pol, -pol))
        assert output.grad is not None
        grads.append(output.grad)

    torch.testing.assert_close(torch.stack(grads) / scales, policy / scales, rtol=1e-6, atol=1e-6)
    expected = torch.tensor([-1., 1., 1., 0., 1.], device="cuda")
    torch.testing.assert_close(torch.stack(stats), expected.expand(4, -1), rtol=1e-6, atol=1e-6)


def test_cuda_pcgrad_unequal_scales_preserve_resolvable_orthogonal_directions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    # Use multiple tiles, including a small orthogonal component on a separate tile.
    policy = torch.zeros(6, 4096, device="cuda")
    policy[:, 0] = torch.tensor([3e-7, 1e-7, 3e-7, 3e-7, 1.5e-8, 1.5e-8], device="cuda")
    successor = torch.zeros_like(policy)
    successor[:, 0] = torch.tensor([-1.5, -0.3, -1.5, -1.5, -1e-8, 1e-8], device="cuda")
    successor[2:4, -1] = torch.tensor([3e-8, 1.5e-6], device="cuda")
    grads: list[torch.Tensor] = []
    stats: list[torch.Tensor] = []
    for pol, succ in zip(policy, successor, strict=True):
        output = torch.zeros_like(pol, requires_grad=True)
        branches = _PCGradSplit.apply(output, 0.2, stats)
        torch.autograd.backward(branches[:2], (pol, succ))
        assert output.grad is not None
        grads.append(output.grad)

    expected = policy.clone()
    expected[2:4, -1] = torch.tensor([3e-8, 6e-8], device="cuda")
    expected[5, 0] *= 1.2
    torch.testing.assert_close(torch.stack(grads), expected, rtol=1e-6, atol=0.)
    torch.testing.assert_close(torch.stack(stats)[:, 3], torch.tensor([0., 0., 0.1, 0.2, 0., 0.], device="cuda"),
                               rtol=1e-6, atol=0.)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("has_policy,has_successor,cap", [
    (True, True, 0.2),
    (True, True, None),
    (True, False, 0.2),
    (False, False, None),
])
def test_cuda_pcgrad_critic_reductions_and_trunk_sum(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype,
    has_policy: bool, has_successor: bool, cap: float | None,
) -> None:
    torch.manual_seed(720)
    policy = torch.randn(67, 1029, device="cuda").T.to(dtype)
    auxiliary = torch.randn_like(policy) - policy
    critic = torch.randn_like(policy) + policy * 0.5
    active = (has_policy, has_successor, True)

    def backward(fused: bool) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1" if fused else "0")
        output = torch.zeros_like(policy, dtype=dtype if fused else torch.float32, requires_grad=True)
        stats, critic_stats = [], []
        branches = _PCGradSplit.apply(output, cap, stats, critic_stats)
        if fused:
            monkeypatch.setattr("kernels.torch_device.copy_from_host_", lambda *_: pytest.fail("PCGrad uploaded in backward"))
            monkeypatch.setattr(torch.Tensor, "dot", lambda *_: pytest.fail("unfused Critic dot"))
        grads = (policy, auxiliary, critic)
        torch.autograd.backward(
            [branch for branch, used in zip(branches, active, strict=True) if used],
            [grad.to(output.dtype) for grad, used in zip(grads, active, strict=True) if used],
        )
        assert output.grad is not None and len(critic_stats) == 1
        return output.grad, stats, critic_stats[0]

    # The reference receives the same rounded input gradients, but rounds the
    # result only after projection and addition of the scaled Critic gradient.
    expected, reports, critic_report = backward(False)
    actual, stats, critic_stats = backward(True)
    torch.testing.assert_close(actual, expected.to(dtype))
    torch.testing.assert_close(stats, reports, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(critic_stats, critic_report, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("rows", [257, 28672])
def test_l4_ffn_epilogue_matches_separate_addmm_and_swiglu(rows: int) -> None:
    from unittest.mock import patch

    from autospire.torch_model.layers import _training_ffn
    from kernels._triton_cuda import swiglu, training_ffn

    torch.manual_seed(20261205)
    x, weight, bias, output, offset = (
        (torch.randn(shape, dtype=torch.bfloat16, device="cuda") * .1).requires_grad_()
        for shape in ((rows, 256), (1344, 256), (1344,), (256, 672), (256,))
    )
    hidden = swiglu(torch.nn.functional.linear(x, weight, bias))
    expected = torch.nn.functional.linear(hidden, output, offset)
    inputs = x, weight, bias, output, offset
    if torch.cuda.get_device_capability(x.device) == (8, 9):
        with patch("kernels._triton_cuda.training_ffn", wraps=training_ffn) as fused:
            actual = _training_ffn(x, (weight, bias, output, offset))
            fused.assert_called_once()
    else:
        actual = training_ffn(*inputs)
    torch.testing.assert_close(actual, expected)
    cotangent = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, cotangent), torch.autograd.grad(expected, inputs, cotangent),
    )
