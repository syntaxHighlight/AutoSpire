"""Hard-label action probabilities retain gradients beyond the FP32 cliff."""

import pytest
import torch

from policy.action_numerics import action_cross_entropy, action_log_softmax


def test_confident_action_retains_loss_and_balanced_target_gradient() -> None:
    logits = torch.tensor([[9., -9., -9.]], requires_grad=True)
    loss = action_cross_entropy(logits, torch.tensor([0]))
    gradient, = torch.autograd.grad(loss.sum(), logits)
    torch.testing.assert_close(loss, torch.tensor([3.0459959e-8]), rtol=2e-6, atol=0)
    torch.testing.assert_close(gradient, torch.tensor([[-3.0459959e-8, 1.5229979e-8,
                                                      1.5229979e-8]]), rtol=2e-6, atol=0)
    assert gradient.sum().abs() < 1e-13
    torch.testing.assert_close(action_log_softmax(logits)[:, 0], -loss, atol=0, rtol=0)


def test_action_probabilities_match_fp64_reference_for_ties_and_nonmaximum_targets() -> None:
    values = torch.tensor([[2., 2., -3., 1.], [-18., 0., -1., 4.],
                           [-4., -8., -2., 3.]])
    legal = torch.tensor([[True, True, False, True], [True, True, True, False],
                          [True, False, True, True]])
    targets = torch.tensor([1, 0, 2])
    logits = values.clone().requires_grad_()
    reference = values.double().requires_grad_()
    loss = action_cross_entropy(logits, targets, legal)
    expected = torch.nn.functional.cross_entropy(reference.masked_fill(~legal, -float('inf')),
                                                  targets, reduction='none')
    gradient, = torch.autograd.grad(loss.sum(), logits)
    expected_gradient, = torch.autograd.grad(expected.sum(), reference)
    torch.testing.assert_close(loss.double(), expected, rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(gradient.double(), expected_gradient, rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(gradient.sum(-1), torch.zeros(3), rtol=0, atol=1e-7)
    torch.testing.assert_close(action_log_softmax(logits + 64., legal),
                               action_log_softmax(logits, legal), rtol=0, atol=0)
    assert gradient.masked_select(~legal).count_nonzero() == 0


def test_single_candidate_has_exact_zero_gradient_with_nonfinite_padding() -> None:
    logits = torch.tensor([[float('nan'), 9., -float('inf')],
                           [3., float('inf'), float('nan')]], requires_grad=True)
    legal = torch.tensor([[False, True, False], [True, False, False]])
    loss = action_cross_entropy(logits, torch.tensor([1, 0]), legal)
    gradient, = torch.autograd.grad(loss.sum(), logits)
    assert loss.count_nonzero() == 0
    assert gradient.count_nonzero() == 0
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_inductor_normalization_matches_fp64_across_stability_boundary(device: str) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    torch._dynamo.reset()
    mass = torch.tensor([1e-5, .001, .1, .99, 1., 1.01, 1.5, 2.], dtype=torch.float64)
    values = torch.stack((torch.zeros_like(mass), (mass / 2).log(), (mass / 2).log()), -1).float()
    logits = values.to(device).requires_grad_()
    reference = values.double().requires_grad_()
    targets = torch.zeros(len(mass), dtype=torch.long)
    options = {'comprehensive_padding': False} if device == 'mps' else None
    function = torch.compile(action_cross_entropy, backend='inductor', fullgraph=True,
                             options=options)
    loss = function(logits, targets.to(device))
    expected = torch.nn.functional.cross_entropy(reference, targets, reduction='none')
    gradient, = torch.autograd.grad(loss.sum(), logits)
    expected_gradient, = torch.autograd.grad(expected.sum(), reference)
    torch.testing.assert_close(loss.cpu().double(), expected, rtol=2e-6, atol=0)
    torch.testing.assert_close(gradient.cpu().double(), expected_gradient, rtol=2e-6, atol=1e-8)
    torch.testing.assert_close(gradient.sum(-1).cpu(), torch.zeros(len(mass)), rtol=0, atol=1e-7)


def test_nonfinite_legal_logits_and_empty_choices_remain_visible() -> None:
    logits = torch.tensor([[float('nan'), 1.], [float('inf'), 1.],
                           [-float('inf'), 1.], [1., 0.]])
    legal = torch.tensor([[True, False], [True, True], [True, True], [False, False]])
    assert torch.isnan(action_log_softmax(logits, legal)).all()


@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('amp', [False, True])
@pytest.mark.parametrize('backend', ['eager', 'aot_eager', 'inductor'])
def test_action_backward_survives_autocast_and_compilation(
    device: str, amp: bool, backend: str,
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    # This matrix deliberately changes backend/device/precision for one function.
    # Each case owns its cache instead of exhausting Dynamo's per-frame limit.
    torch._dynamo.reset()
    options = {'comprehensive_padding': False} if backend == 'inductor' and device == 'mps' else None
    function = (torch.compile(action_cross_entropy, backend=backend, fullgraph=True, options=options)
                if backend != 'eager' else action_cross_entropy)
    # BF16 tensors exercise the actual output precision of autocast action heads.
    dtype = torch.bfloat16 if amp else torch.float32
    logits = torch.tensor([[9., -9., -9.], [40., 0., -float('inf')],
                           [4., float('nan'), float('inf')]], dtype=dtype,
                          device=device, requires_grad=True)
    legal = torch.tensor([[True, True, True], [True, True, False],
                          [True, False, False]], device=device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
        loss = function(logits, torch.zeros(3, dtype=torch.long, device=device), legal)
    gradient, = torch.autograd.grad(loss.sum(), logits)
    assert loss.dtype == torch.float32
    expected_loss = torch.tensor([3.0459959e-8, 4.2483543e-18, 0.], device=device)
    torch.testing.assert_close(loss, expected_loss, rtol=2e-6, atol=0)
    expected_gradient = torch.tensor([[-3.0459959e-8, 1.5229979e-8, 1.5229979e-8],
                                       [-4.2483543e-18, 4.2483543e-18, 0.],
                                       [0., 0., 0.]], device=device)
    torch.testing.assert_close(gradient.float(), expected_gradient, rtol=0.004 if amp else 2e-6,
                               atol=0)
    assert torch.isfinite(gradient).all()
