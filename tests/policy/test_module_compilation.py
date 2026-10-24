"""Optional tensor compilation preserves model state and training semantics."""

from collections.abc import Callable
from itertools import product
from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch._dynamo import config as dynamo_config
from torch._functorch import config as aot_config

from encoding.compilation import compile_training_function
from encoding.tensors import EntityBatch
from policy.contracts import SYMBOLS
from policy.scene_trace import SceneTracePolicy, TraceMemory, _Query
from tests.training.test_value_training import _case
from training.trainer import update


def test_query_capacity_changes_use_bounded_dynamic_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the production packer, including empty/singleton capacities."""
    torch._dynamo.reset()
    compile_tensor = torch.compile
    captures = 0
    captured_entries: dict[str, int] = {}

    def backend(graph: torch.fx.GraphModule, inputs: list[Tensor]) -> Callable[..., object]:
        nonlocal captures
        captures += 1

        def run(*args: object) -> object:
            result: object = graph.forward(*args)
            return result

        return run

    def ci_compile[**P](function: Callable[P, Tensor], **options: object) -> Callable[P, Tensor]:
        def capture(graph: torch.fx.GraphModule, inputs: list[Tensor]) -> Callable[..., object]:
            name = str(getattr(function, '__name__'))
            captured_entries[name] = captured_entries.get(name, 0) + 1
            return backend(graph, inputs)

        compiled: Callable[P, Tensor] = compile_tensor(
            function, backend=capture, fullgraph=True, dynamic=True,
        )
        return compiled

    monkeypatch.setattr(torch, 'compile', ci_compile)
    # Include budget-limited singleton dispatches after physical padding.
    monkeypatch.setattr('policy.scene_trace._SCENE_BATCH_ENTITY_SLOTS', 8)
    reference, _ = _case()
    compiled = SceneTracePolicy(reference.policy_config)
    compiled.load_state_dict(reference.state_dict())
    compiled.set_compilation_targets(['query_head'])
    reference_optimizer = torch.optim.AdamW(reference.action_head.parameters(), lr=0.001,
                                            weight_decay=0.1)
    compiled_optimizer = torch.optim.AdamW(compiled.action_head.parameters(), lr=0.001,
                                           weight_decay=0.1)
    try:
        with dynamo_config.patch(recompile_limit=8):
            for batch, objects, requests, candidates, stage in product(
                (1, 2), (0, 1, 4), (1, 4), (1, 4), (0, 1, 2),
            ):
                reference.zero_grad(set_to_none=True)
                compiled.zero_grad(set_to_none=True)
                hidden = torch.randn(1, batch, reference.policy_config.trace_dimension,
                                     requires_grad=True)
                other_hidden = hidden.detach().clone().requires_grad_()
                raw = tuple(torch.randn(objects, reference.scene.dimension, requires_grad=True)
                            for _ in range(batch))
                copied = tuple(row.detach().clone().requires_grad_() for row in raw)
                memory = TraceMemory((), (), hidden.new_empty((0, hidden.shape[-1])), (), raw,
                                     tuple(tuple(f'object-{i}' for i in range(objects))
                                           for _ in range(batch)))
                other = TraceMemory(memory.trajectories, memory.maps, memory.summaries,
                                    memory.scene_indices, copied, memory.references)
                queries = [
                    _Query(0, row, row, SYMBOLS[:candidates], (0, 0, 0),
                           () if stage == 0 else
                           (SYMBOLS[slot],) if stage == 1 else
                           (SYMBOLS[slot], SYMBOLS[0]))
                    for row in range(batch) for slot in range(requests)
                ]
                expected = reference._batch_candidate_logits(memory, hidden, queries)
                actual = compiled._batch_candidate_logits(other, other_hidden, queries)
                for target, observed in zip(expected, actual, strict=True):
                    torch.testing.assert_close(observed, target, rtol=2e-5, atol=2e-6)
                torch.autograd.backward(torch.cat(expected).sum())
                torch.autograd.backward(torch.cat(actual).sum())
                torch.testing.assert_close(other_hidden.grad, hidden.grad,
                                           rtol=2e-4, atol=2e-6)
                for observed, target in zip(copied, raw, strict=True):
                    torch.testing.assert_close(observed.grad, target.grad, rtol=2e-4, atol=2e-6)
                for (name, parameter), other_parameter in zip(
                    reference.action_head.named_parameters(), compiled.action_head.parameters(),
                    strict=True,
                ):
                    torch.testing.assert_close(other_parameter.grad, parameter.grad,
                                               rtol=2e-4, atol=2e-6,
                                               msg=lambda message: f'{name}: {message}')
                if not objects:
                    reference_optimizer.step()
                    compiled_optimizer.step()
                    for parameter, other_parameter in zip(reference.action_head.parameters(),
                                                          compiled.action_head.parameters(),
                                                          strict=True):
                        torch.testing.assert_close(other_parameter, parameter,
                                                   rtol=2e-4, atol=2e-6)
            # Two semantic entries each have three stages and two batch families.
            assert captures == 12
            assert captured_entries == {'objectless_stage_logits': 6, 'fixed_stage_logits': 6}
    finally:
        torch._dynamo.reset()

@pytest.fixture
def aot_compilation(monkeypatch: pytest.MonkeyPatch) -> None:
    # AOTAutograd captures real full graphs on CPU, including their backwards.
    # It provides numerical coverage, not an Inductor/MPS performance claim.
    compile_tensor = torch.compile

    def ci_compile[**P](function: Callable[P, Tensor], *, backend: str, fullgraph: bool,
                       dynamic: bool, options: dict[str, bool] | None = None,
                       ) -> Callable[P, Tensor]:
        assert backend == 'inductor' and fullgraph and dynamic and options is None
        compiled: Callable[P, Tensor] = compile_tensor(
            function, backend='aot_eager', fullgraph=fullgraph, dynamic=dynamic,
        )
        return compiled

    monkeypatch.setattr(torch, 'compile', ci_compile)


def test_compilation_targets_preserve_state_and_are_independent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    calls: list[str] = []

    def inspect_compile[**P](function: Callable[P, Tensor], *, backend: str, fullgraph: bool,
                            dynamic: bool, options: dict[str, bool] | None = None,
                            ) -> Callable[P, Tensor]:
        assert backend == 'inductor' and fullgraph and dynamic
        assert options is None

        def run(*args: P.args, **kwargs: P.kwargs) -> Tensor:
            calls.append(str(getattr(function, '__name__')))
            return function(*args, **kwargs)

        return run

    monkeypatch.setattr(torch, 'compile', inspect_compile)
    model, traces = _case()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    parameter_ids = {name: id(value) for name, value in model.named_parameters()}
    assert model.scene._compiled_interaction is None
    assert model.action_encoder._compiled_stack is None
    assert model._compiled_query_logits is None
    expected = {'scene': '_tensor_interaction', 'action_encoder': '_tensor_stack',
                'query_head': 'fixed_stage_logits'}
    for target, function_name in expected.items():
        model.set_compilation_targets([target])
        calls.clear()
        model.supervise(model.encode(traces[:1]))
        assert set(calls) == {function_name}
        calls.clear()
        with torch.no_grad():
            model.supervise(model.encode(traces[:1]))
        assert not calls
        model.eval()
        model.supervise(model.encode(traces[:1]))
        assert not calls
        model.train()

    model.set_compilation_targets(list(expected))
    scene_compiled = model.scene._compiled_interaction
    action_compiled = model.action_encoder._compiled_stack
    model.set_query_compilation(False)
    assert 'query_head' not in model.compilation_targets
    assert model.scene._compiled_interaction is scene_compiled
    assert model.action_encoder._compiled_stack is action_compiled
    assert model._compiled_query_logits is None
    model.set_query_compilation(True)
    assert 'query_head' in model.compilation_targets
    assert model.scene._compiled_interaction is scene_compiled
    assert model.action_encoder._compiled_stack is action_compiled
    with pytest.raises(ValueError, match='unknown compilation targets: trace'):
        model.set_compilation_targets(['trace'])
    assert model.scene._compiled_interaction is scene_compiled
    assert model.action_encoder._compiled_stack is action_compiled

    assert {name: id(value) for name, value in model.named_parameters()} == parameter_ids
    assert model.state_dict().keys() == before.keys()
    assert not any(type(module).__name__ == 'OptimizedModule' for module in model.modules())
    model.save_pretrained(tmp_path)
    restored = SceneTracePolicy.from_pretrained(tmp_path)
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert restored.scene._compiled_interaction is None
    assert restored.action_encoder._compiled_stack is None
    assert restored._compiled_query_logits is None

    model.set_compilation_targets([])
    calls.clear()
    model.supervise(model.encode(traces[:1]))
    assert not calls
    assert model.scene._compiled_interaction is None
    assert model.action_encoder._compiled_stack is None
    assert model._compiled_query_logits is None


def test_shared_compilation_keeps_mps_padding_workaround(monkeypatch: pytest.MonkeyPatch) -> None:
    def inspect_compile[**P](function: Callable[P, Tensor], *, backend: str, fullgraph: bool,
                            dynamic: bool, options: dict[str, bool] | None = None,
                            ) -> Callable[P, Tensor]:
        assert backend == 'inductor' and fullgraph and dynamic
        assert options == {'comprehensive_padding': False}
        return function

    monkeypatch.setattr(torch, 'compile', inspect_compile)
    compile_training_function(torch.sin, device=torch.device('mps'))


@pytest.mark.parametrize('fails', [False, True])
def test_shared_backward_capture_restores_donation_setting(
    monkeypatch: pytest.MonkeyPatch, fails: bool,
) -> None:
    def inspect_compile[**P](function: Callable[P, Tensor], *, backend: str, fullgraph: bool,
                            dynamic: bool, options: dict[str, bool] | None = None,
                            ) -> Callable[P, Tensor]:
        return function

    def capture(value: Tensor) -> Tensor:
        assert not aot_config.donated_buffer
        if fails:
            raise ValueError('capture failed')
        return value.sin()

    monkeypatch.setattr(torch, 'compile', inspect_compile)
    with aot_config.patch(donated_buffer=True):
        function = compile_training_function(capture, device=torch.device('cpu'), retain_graph=True)
        assert aot_config.donated_buffer
        if fails:
            with pytest.raises(ValueError, match='capture failed'):
                function(torch.zeros(1))
        else:
            function(torch.zeros(1))
        assert aot_config.donated_buffer


@pytest.mark.parametrize('targets', [
    ['scene'], ['action_encoder'], ['query_head'], ['scene', 'action_encoder', 'query_head'],
])
@pytest.mark.parametrize('checkpointing', [False, True])
@pytest.mark.parametrize('amp', [False, True])
def test_compiled_public_forward_backward_matches_eager(
    monkeypatch: pytest.MonkeyPatch, aot_compilation: None,
    targets: list[str], checkpointing: bool, amp: bool,
) -> None:
    reference, traces = _case()
    compiled = SceneTracePolicy(reference.policy_config)
    compiled.load_state_dict(reference.state_dict())
    for model in (reference, compiled):
        model.set_activation_checkpointing(checkpointing)
    compiled.set_compilation_targets(targets)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        expected = reference.supervise(reference.encode(traces[:1]))
    bias_shapes: set[tuple[int, ...]] = set()
    saved_shapes: set[tuple[int, ...]] = set()
    attention_bias = compiled.scene._attention_bias

    def record_bias(batch: EntityBatch, valid: Tensor, offset: int) -> Tensor:
        bias = attention_bias(batch, valid, offset)
        bias_shapes.add(tuple(bias.shape))
        return bias

    def record_saved(tensor: Tensor) -> Tensor:
        saved_shapes.add(tuple(tensor.shape))
        return tensor

    monkeypatch.setattr(compiled.scene, '_attention_bias', record_bias)
    with (torch.autograd.graph.saved_tensors_hooks(record_saved, lambda tensor: tensor),
          torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp)):
        actual = compiled.supervise(compiled.encode(traces[:1]))
    if checkpointing:
        # The quadratic relation bias is recreated inside the original region,
        # never retained as an input when compiled attention runs within it.
        assert bias_shapes and bias_shapes.isdisjoint(saved_shapes)
    torch.testing.assert_close(actual.loss, expected.loss,
                               rtol=0.03 if amp else 2e-5, atol=0.003 if amp else 1e-6)
    torch.autograd.backward(expected.loss)
    torch.autograd.backward(actual.loss)
    assert compiled.scene.relation_bias.weight.grad is not None
    assert compiled.scene.relation_bias.weight.grad.abs().sum() > 0
    assert compiled.action_encoder.input.weight.grad is not None
    for (name, parameter), (other_name, other) in zip(
        reference.named_parameters(), compiled.named_parameters(), strict=True,
    ):
        assert name == other_name
        if parameter.grad is None:
            assert other.grad is None, name
        else:
            assert other.grad is not None, name
            torch.testing.assert_close(other.grad, parameter.grad,
                                       rtol=0.03 if amp else 2e-4, atol=0.003 if amp else 2e-6,
                                       msg=lambda message: f'{name}: {message}')


@pytest.mark.parametrize('checkpointing', [False, True])
def test_compiled_injected_scene_tokens_match_eager(
    aot_compilation: None, checkpointing: bool,
) -> None:
    reference, _ = _case()
    compiled = SceneTracePolicy(reference.policy_config)
    compiled.load_state_dict(reference.state_dict())
    compiled.set_compilation_targets(['scene'])
    for model in (reference, compiled):
        model.set_activation_checkpointing(checkpointing)
    fields = torch.randn(2, 4, reference.scene.dimension, requires_grad=True)
    other_fields = fields.detach().clone().requires_grad_()
    expected = reference.scene.forward_tokens(fields)
    actual = compiled.scene.forward_tokens(other_fields)
    for observed, target in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, target, rtol=2e-5, atol=1e-6)
    torch.autograd.backward(torch.cat(expected, dim=1)[..., 0].square().sum())
    torch.autograd.backward(torch.cat(actual, dim=1)[..., 0].square().sum())
    torch.testing.assert_close(other_fields.grad, fields.grad, rtol=2e-4, atol=2e-6)
    for parameter, other in zip(reference.scene.parameters(), compiled.scene.parameters(), strict=True):
        if parameter.grad is None:
            assert other.grad is None
        else:
            assert other.grad is not None
            torch.testing.assert_close(other.grad, parameter.grad, rtol=2e-4, atol=2e-6)


@pytest.mark.parametrize('checkpointing', [False, True])
def test_compiled_streamed_joint_update_matches_eager(
    aot_compilation: None, checkpointing: bool,
) -> None:
    reference, traces = _case()
    compiled = SceneTracePolicy(reference.policy_config)
    compiled.load_state_dict(reference.state_dict())
    for model in (reference, compiled):
        model.set_activation_checkpointing(checkpointing)
    compiled.set_compilation_targets(['scene', 'action_encoder', 'query_head'])
    donation = aot_config.donated_buffer
    # An unknown-length source requires two task backwards over shared Scene
    # and Action graphs, retaining them until the second task has run.
    expected = update(reference, [torch.optim.SGD(reference.parameters(), lr=0.01)],
                      ([trace] for trace in traces[:2]))
    actual = update(compiled, [torch.optim.SGD(compiled.parameters(), lr=0.01)],
                    ([trace] for trace in traces[:2]))
    assert aot_config.donated_buffer == donation
    assert actual['updated'] == 1
    assert actual['effective_actions'] == 4
    assert actual['value_count'] == 2
    for key in ('loss', 'action_loss', 'value_loss', 'grad_norm'):
        assert actual[key] == pytest.approx(expected[key], rel=2e-5, abs=2e-6)
    for name, value in compiled.state_dict().items():
        torch.testing.assert_close(value, reference.state_dict()[name], rtol=2e-4, atol=2e-6)
