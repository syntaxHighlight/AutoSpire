"""Complete-action compilation stays bounded across Flow/IQL stage changes."""

from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from itertools import product

import pytest
import torch
from torch import Tensor
from torch._dynamo import config as dynamo_config

from policy.complete_action import ROLES, CompleteActionEncoder


def _compare_actions(reference: CompleteActionEncoder, compiled: CompleteActionEncoder,
                     lengths: tuple[int, ...], *, input_grad: bool, amp: bool = False) -> None:
    reference.zero_grad(set_to_none=True)
    compiled.zero_grad(set_to_none=True)
    values = [torch.randn(length, reference.input.in_features, requires_grad=input_grad)
              for length in lengths]
    copied = [value.detach().clone().requires_grad_(input_grad) for value in values]
    roles = [tuple(ROLES[index % len(ROLES)] for index in range(length)) for length in lengths]
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        expected = reference(values, roles)
        actual = compiled(copied, roles)
    assert torch.isfinite(actual).all()
    rtol, atol = (0.03, 0.003) if amp else (2e-5, 2e-6)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    coefficients = torch.randn_like(expected)
    expected_loss = (expected.float() * coefficients).square().mean()
    actual_loss = (actual.float() * coefficients).square().mean()
    torch.testing.assert_close(actual_loss, expected_loss, rtol=rtol, atol=atol)
    if expected_loss.requires_grad:
        expected_loss.backward()
        actual_loss.backward()
    for name, expected_gradient, actual_gradient in [
        *((name, parameter.grad, other.grad) for (name, parameter), other in zip(
            reference.named_parameters(), compiled.parameters(), strict=True)),
        *((f'input[{index}]', value.grad, other.grad) for index, (value, other) in enumerate(
            zip(values, copied, strict=True))),
    ]:
        if expected_gradient is None:
            assert actual_gradient is None, name
        else:
            assert actual_gradient is not None, name
            assert torch.isfinite(actual_gradient).all(), name
            torch.testing.assert_close(actual_gradient, expected_gradient,
                                       rtol=0.03 if amp else 2e-4,
                                       atol=0.003 if amp else 2e-6,
                                       msg=lambda message: f'{name}: {message}')


@pytest.mark.parametrize('amp', [False, True], ids=['fp32', 'bf16'])
def test_stage_changes_use_bounded_complete_action_graphs(
    monkeypatch: pytest.MonkeyPatch, amp: bool,
) -> None:
    """Use real forward packing and the shared history/Q code-object budget."""
    torch._dynamo.reset()
    torch.manual_seed(20261028)
    compile_tensor = torch.compile
    captures: dict[str, int] = {}
    stage = ''

    def backend(graph: torch.fx.GraphModule, inputs: list[Tensor]) -> Callable[..., object]:
        captures[stage] = captures.get(stage, 0) + 1

        def run(*args: object) -> object:
            result: object = graph.forward(*args)
            # Inspect the full result before forward discards dummy batch rows.
            for value in result if isinstance(result, tuple) else (result,):
                if isinstance(value, Tensor):
                    assert torch.isfinite(value).all()
            return result

        return run

    def ci_compile[**P](function: Callable[P, Tensor], **options: object) -> Callable[P, Tensor]:
        assert options['fullgraph'] is True and options['dynamic'] is True
        compiled: Callable[P, Tensor] = compile_tensor(
            function, backend=backend, fullgraph=True, dynamic=True,
        )
        return compiled

    monkeypatch.setattr(torch, 'compile', ci_compile)
    reference = {
        'history': CompleteActionEncoder(32, input_dimension=16),
        'q': CompleteActionEncoder(32, input_dimension=32),
    }
    reference.update({f'target_{name}': deepcopy(encoder)
                      for name, encoder in tuple(reference.items())})
    compiled = {name: deepcopy(encoder) for name, encoder in reference.items()}
    for encoder in compiled.values():
        encoder.set_compilation(True)
    # BC leaves Q frozen; MC freezes the shared scene/history; joint unfreezes
    # both. Development and the EMA target run eval/no-grad with their own
    # parameter guards. No Dynamo reset is allowed at these stage boundaries.
    stages = (
        ('bc', 'history', True, True, True),
        ('development_history', 'history', False, True, False),
        ('development_q', 'q', False, False, False),
        ('mc_history', 'history', True, False, False),
        ('mc_q', 'q', True, True, False),
        ('joint_history', 'history', True, True, True),
        ('joint_q', 'q', True, True, True),
        ('target_history', 'target_history', False, False, False),
        ('target_q', 'target_q', False, False, False),
    )
    try:
        with dynamo_config.patch(recompile_limit=8):
            for cycle in range(2):
                for stage, name, training, parameter_grad, input_grad in stages:
                    for encoder in (reference[name], compiled[name]):
                        encoder.train(training)
                        encoder.requires_grad_(parameter_grad)
                    with nullcontext() if training else torch.no_grad():
                        for batch, length in product((1, 2, 3), (1, 2, 3, 5)):
                            _compare_actions(reference[name], compiled[name],
                                             (length,) * batch, input_grad=input_grad, amp=amp)
                        # Unequal true lengths share a bucket; count/position
                        # encoding and masking must still use each real length.
                        _compare_actions(reference[name], compiled[name], (1, 3, 4, 5, 7),
                                         input_grad=input_grad, amp=amp)
                if cycle == 0:
                    first_cycle_captures = sum(captures.values())
                else:
                    assert sum(captures.values()) == first_cycle_captures, captures
            # Semantic graph families share one code-object budget of 8;
            # extra shapes and the repeated stage cycle need no new captures.
            assert 0 < first_cycle_captures <= 8, captures
    finally:
        torch._dynamo.reset()


def test_complete_action_aot_backward_matches_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real AOT backwards cover singleton dummy slots and mixed padded actions."""
    torch._dynamo.reset()
    compile_tensor = torch.compile

    def ci_compile[**P](function: Callable[P, Tensor], **options: object) -> Callable[P, Tensor]:
        assert options['fullgraph'] is True and options['dynamic'] is True
        compiled: Callable[P, Tensor] = compile_tensor(
            function, backend='aot_eager', fullgraph=True, dynamic=True,
        )
        return compiled

    monkeypatch.setattr(torch, 'compile', ci_compile)
    reference = CompleteActionEncoder(32, input_dimension=16)
    compiled = deepcopy(reference)
    compiled.set_compilation(True)
    try:
        with dynamo_config.patch(recompile_limit=8):
            for lengths in ((1,), (3,), (1, 1), (3, 4), (1, 3, 4, 5, 7)):
                _compare_actions(reference, compiled, lengths, input_grad=True)
    finally:
        torch._dynamo.reset()
